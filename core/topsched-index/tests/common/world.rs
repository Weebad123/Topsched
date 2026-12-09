//! The four indexes driven together, next to a model that recounts
//! everything from the definitions.
//!
//! A [`World`] applies each operation to the real indexes and to a plain
//! record of what was asked (health records, occupancy, claims, committed
//! bandwidth). [`World::check`] then recomputes every answer the indexes
//! can give by brute force from that record, straight from the rules and
//! without any incremental state, and reports each disagreement.
//!
//! The recount shares no code with the indexes. In particular it finds
//! what a domain contains by walking parent pointers rather than through
//! the topology's ancestor table, and a GPU's NICs by comparing node and
//! PCIe switch rather than through `nics_of`.

use std::collections::{BTreeMap, BTreeSet};

use topsched_index::{
    BandwidthLedger, CapacityIndex, Changed, HealthView, IndexConfig, IndexError, Occupancy,
    RailIndex,
};
use topsched_model::allocation::BandwidthReservation;
use topsched_model::gpu::GpuModel;
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, Placeability, RiskScore};
use topsched_model::ids::{AllocationId, DomainId, GpuId, LinkId, NicId, PlaneId, RailId};
use topsched_model::reservation::DomainClaim;
use topsched_model::topology::{Endpoint, TopologyLevel};
use topsched_topology::Topology;

use super::record;

pub type State = (Placeability, RiskScore);

const CLEAR: State = (Placeability::Placeable, RiskScore::MIN);

/// What a recount found.
#[derive(Debug, Default)]
pub struct Report {
    /// How many answers were compared.
    pub comparisons: u64,
    /// One line per answer that disagreed with the recount.
    pub mismatches: Vec<String>,
}

impl Report {
    fn compare<T: PartialEq + std::fmt::Debug>(
        &mut self,
        got: T,
        want: T,
        what: impl FnOnce() -> String,
    ) {
        self.comparisons += 1;
        if got != want {
            self.mismatches.push(format!(
                "{}: index says {got:?}, recount says {want:?}",
                what()
            ));
        }
    }
}

/// The effective health of every component, recounted from the records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Health {
    pub gpus: Vec<State>,
    pub nics: Vec<State>,
    pub links: Vec<State>,
    pub switches: Vec<State>,
}

pub struct World {
    pub topology: Topology,
    pub config: IndexConfig,
    pub health: HealthView,
    pub capacity: CapacityIndex,
    pub rails: RailIndex,
    pub ledger: BandwidthLedger,

    // What was asked of the indexes.
    pub records: BTreeMap<ComponentRef, State>,
    pub occupancy: Vec<Occupancy>,
    pub claims: Vec<(DomainClaim, Option<GpuModel>)>,
    pub committed: Vec<u64>,

    // Fixed facts about the topology, found without its indexes.
    /// `contains[a][d]`: domain `d` is `a` or below it.
    contains: Vec<Vec<bool>>,
    /// Per GPU: the NICs on its node and PCIe switch.
    gpu_nics: Vec<Vec<NicId>>,
    /// Every model in the topology, and one that is not.
    models: Vec<GpuModel>,
    /// Every (plane, rail) a NIC is on, and one that none is.
    keys: Vec<(PlaneId, RailId)>,

    /// The recounted health after the last operation.
    expected_health: Health,
    /// Disagreements noticed while applying operations.
    notes: Report,
}

impl World {
    pub fn new(topology: Topology) -> Self {
        Self::with_config(topology, IndexConfig::default())
    }

    pub fn with_config(topology: Topology, config: IndexConfig) -> Self {
        let health = HealthView::new(&topology);
        let capacity = CapacityIndex::new(&topology, &health);
        let rails = RailIndex::new(&topology, &health, &capacity);
        let ledger = BandwidthLedger::new(&topology, &health, &config).unwrap();

        let contains = topology
            .domains()
            .map(|ancestor| {
                topology
                    .domains()
                    .map(|domain| {
                        let mut at = Some(domain.id());
                        while let Some(id) = at {
                            if id == ancestor.id() {
                                return true;
                            }
                            at = topology.domain(id).unwrap().parent();
                        }
                        false
                    })
                    .collect()
            })
            .collect();
        let gpu_nics = topology
            .gpus()
            .map(|gpu| {
                topology
                    .nics()
                    .filter(|nic| nic.node() == gpu.node && nic.pcie_switch() == gpu.pcie_switch)
                    .map(|nic| nic.id())
                    .collect()
            })
            .collect();
        let mut models: BTreeSet<GpuModel> =
            topology.gpus().map(|g| g.spec.model().clone()).collect();
        models.insert(GpuModel::other("not-in-this-cluster").unwrap());
        let mut keys: BTreeSet<(PlaneId, RailId)> =
            topology.nics().map(|n| (n.plane(), n.rail())).collect();
        keys.insert((PlaneId::new(u32::MAX), RailId::new(u16::MAX)));

        let mut world = Self {
            records: BTreeMap::new(),
            occupancy: vec![Occupancy::Free; topology.gpu_count()],
            claims: Vec::new(),
            committed: vec![0; topology.link_count()],
            contains,
            gpu_nics,
            models: models.into_iter().collect(),
            keys: keys.into_iter().collect(),
            expected_health: Health {
                gpus: Vec::new(),
                nics: Vec::new(),
                links: Vec::new(),
                switches: Vec::new(),
            },
            notes: Report::default(),
            topology,
            config,
            health,
            capacity,
            rails,
            ledger,
        };
        world.expected_health = world.recount_health();
        world
    }

    /// Every model in the topology, sorted.
    pub fn models(&self) -> &[GpuModel] {
        &self.models[..self.models.len() - 1]
    }

    // ---- Operations: applied to the indexes and to the model ----

    /// Applies a health record everywhere and checks the reported change
    /// set against the recount's before and after.
    pub fn set_health(
        &mut self,
        component: ComponentRef,
        state: HealthState,
        risk: u16,
    ) -> Changed {
        self.apply(record(component, state, risk))
    }

    pub fn apply(&mut self, record: HealthRecord) -> Changed {
        let component = record.component();
        let own = (record.placeability(), record.risk());
        let changed = self.health.apply(&self.topology, record);
        self.capacity
            .on_health_changed(&self.topology, &self.health, &changed);
        self.rails
            .on_health_changed(&self.topology, &self.health, &self.capacity, &changed);
        self.ledger
            .on_health_changed(&self.topology, &self.health, &changed);

        self.records.insert(component, own);
        let recounted = self.recount_health();
        let before = std::mem::replace(&mut self.expected_health, recounted);
        let after = &self.expected_health;
        let moved = |old: &[State], new: &[State]| -> Vec<u32> {
            (0u32..)
                .zip(old.iter().zip(new))
                .filter(|(_, (old, new))| old != new)
                .map(|(id, _)| id)
                .collect()
        };
        self.notes.compare(
            changed.gpus().iter().map(|g| g.get()).collect(),
            moved(&before.gpus, &after.gpus),
            || format!("GPUs changed by {component}"),
        );
        self.notes.compare(
            changed.nics().iter().map(|n| n.get()).collect(),
            moved(&before.nics, &after.nics),
            || format!("NICs changed by {component}"),
        );
        self.notes.compare(
            changed.links().iter().map(|l| l.get()).collect(),
            moved(&before.links, &after.links),
            || format!("links changed by {component}"),
        );
        changed
    }

    pub fn occupy(&mut self, gpu: GpuId, occupancy: Occupancy) -> Result<(), IndexError> {
        let want = match self.occupancy[gpu.get() as usize].holder() {
            Some(by) => Err(IndexError::GpuOccupied {
                gpu,
                by: by.clone(),
            }),
            None => Ok(()),
        };
        let got = self.capacity.occupy(&self.topology, gpu, occupancy.clone());
        if got.is_ok() {
            self.rails
                .on_gpu_changed(&self.topology, &self.health, &self.capacity, gpu);
        }
        if want.is_ok() {
            self.occupancy[gpu.get() as usize] = occupancy;
        }
        self.notes
            .compare(got.clone(), want, || format!("occupy gpu {gpu}"));
        got
    }

    pub fn release(&mut self, gpu: GpuId, expected: AllocationId) -> Result<(), IndexError> {
        let held = self.occupancy[gpu.get() as usize].holder() == Some(&expected);
        let want = if held {
            Ok(())
        } else {
            Err(IndexError::GpuNotHeldBy {
                gpu,
                expected: expected.clone(),
            })
        };
        let got = self.capacity.release(&self.topology, gpu, expected);
        if got.is_ok() {
            self.rails
                .on_gpu_changed(&self.topology, &self.health, &self.capacity, gpu);
        }
        if held {
            self.occupancy[gpu.get() as usize] = Occupancy::Free;
        }
        self.notes
            .compare(got.clone(), want, || format!("release gpu {gpu}"));
        got
    }

    pub fn add_claim(&mut self, domain: DomainId, gpus: u32, model: Option<GpuModel>) {
        let claim = DomainClaim::new(domain, gpus).unwrap();
        self.capacity
            .add_claim(&self.topology, &claim, model.clone())
            .unwrap();
        self.claims.push((claim, model));
    }

    /// Removes the claim at position `which` of [`World::claims`].
    pub fn remove_claim(&mut self, which: usize) {
        let (claim, model) = self.claims.swap_remove(which);
        self.capacity
            .remove_claim(&self.topology, &claim, model)
            .unwrap();
    }

    /// Reserves bandwidth and checks the verdict, down to the list of
    /// exceeded links, against the recount.
    pub fn reserve(&mut self, reservations: &[BandwidthReservation]) -> Result<(), IndexError> {
        let mut wanted: BTreeMap<LinkId, u128> = BTreeMap::new();
        for reservation in reservations {
            *wanted.entry(reservation.link()).or_default() += u128::from(reservation.mbps());
        }
        let exceeded: Vec<LinkId> = wanted
            .iter()
            .filter(|(link, mbps)| {
                let committed = u128::from(self.committed[link.get() as usize]);
                committed + **mbps > u128::from(self.recount_admissible(**link))
            })
            .map(|(link, _)| *link)
            .collect();
        let want = if exceeded.is_empty() {
            Ok(())
        } else {
            Err(exceeded)
        };

        self.notes
            .compare(self.ledger.can_reserve(reservations), want.clone(), || {
                format!("can_reserve {reservations:?}")
            });
        let got = self.ledger.reserve(reservations);
        if want.is_ok() {
            for reservation in reservations {
                self.committed[reservation.link().get() as usize] += reservation.mbps();
            }
        }
        self.notes.compare(
            got.clone(),
            want.map_err(|links| IndexError::BandwidthExceeded { links }),
            || format!("reserve {reservations:?}"),
        );
        got
    }

    pub fn release_bandwidth(&mut self, reservations: &[BandwidthReservation]) {
        self.ledger.release(reservations);
        for reservation in reservations {
            self.committed[reservation.link().get() as usize] -= reservation.mbps();
        }
    }

    // ---- The recount ----

    fn own(&self, component: ComponentRef) -> State {
        self.records.get(&component).copied().unwrap_or(CLEAR)
    }

    /// The combined state of every record of a domain at or above `domain`.
    fn domains_over(&self, domain: DomainId) -> State {
        let mut state = CLEAR;
        for (component, own) in &self.records {
            if let ComponentRef::Domain(ancestor) = component {
                if self.contains[ancestor.get() as usize][domain.get() as usize] {
                    state = join(state, *own);
                }
            }
        }
        state
    }

    /// Effective health by the six rules, from the records alone.
    pub fn recount_health(&self) -> Health {
        let topology = &self.topology;
        let switches: Vec<State> = topology
            .switches()
            .map(|switch| {
                let mut state = self.own(ComponentRef::Switch(switch.id));
                state = join(state, self.domains_over(switch.domain)); // Rule 1.
                if let Some(plane) = switch.plane {
                    state = join(state, self.own(ComponentRef::Plane(plane))); // Rule 3.
                }
                state
            })
            .collect();
        let excluded = |endpoint: Endpoint| match endpoint {
            Endpoint::Switch(id) => switches[id.get() as usize].0 == Placeability::Excluded,
            _ => false,
        };
        let links: Vec<State> = topology
            .links()
            .map(|link| {
                let (mut placeability, risk) = self.own(ComponentRef::Link(link.id()));
                if excluded(link.a()) || excluded(link.b()) {
                    placeability = Placeability::Excluded; // Rule 4.
                }
                (placeability, risk)
            })
            .collect();
        let nics = topology
            .nics()
            .map(|nic| {
                let mut state = self.own(ComponentRef::Nic(nic.id()));
                state = join(state, self.domains_over(nic.pcie_switch())); // Rule 1.
                state = join(state, self.own(ComponentRef::Node(nic.node()))); // Rule 2.
                state = join(state, self.own(ComponentRef::Plane(nic.plane()))); // Rule 3.
                let of_nic: Vec<Placeability> = topology
                    .links()
                    .filter(|link| link.touches(Endpoint::Nic(nic.id())))
                    .map(|link| links[link.id().get() as usize].0)
                    .collect();
                if !of_nic.is_empty() {
                    if of_nic.iter().all(|p| *p == Placeability::Excluded) {
                        state.0 = Placeability::Excluded; // Rule 5.
                    } else if of_nic.iter().all(|p| *p >= Placeability::Avoid) {
                        state.0 = state.0.max(Placeability::Avoid); // Rule 6.
                    }
                }
                state
            })
            .collect();
        let gpus = topology
            .gpus()
            .map(|gpu| {
                let mut state = self.own(ComponentRef::Gpu(gpu.id));
                state = join(state, self.domains_over(gpu.pcie_switch)); // Rule 1.
                join(state, self.own(ComponentRef::Node(gpu.node))) // Rule 2.
            })
            .collect();
        Health {
            gpus,
            nics,
            links,
            switches,
        }
    }

    fn recount_admissible(&self, link: LinkId) -> u64 {
        let model = self.topology.link(link).unwrap();
        let share = self
            .config
            .per_kind_share_bp
            .get(&model.kind())
            .copied()
            .unwrap_or(self.config.admissible_share_bp);
        let healthy = (u128::from(model.bandwidth_mbps()) * u128::from(share) / 10_000) as u64;
        match self.expected_health.links[link.get() as usize].0 {
            Placeability::Placeable => healthy,
            Placeability::Avoid => {
                (u128::from(healthy) * u128::from(self.config.degraded_share_bp) / 10_000) as u64
            }
            Placeability::Excluded => 0,
        }
    }

    /// Recounts every answer the indexes give and compares. Also hands
    /// over whatever disagreed while operations were applied.
    pub fn check(&mut self) -> Report {
        let mut report = std::mem::take(&mut self.notes);
        self.check_health(&mut report);
        self.check_capacity(&mut report);
        self.check_rails(&mut report);
        self.check_bandwidth(&mut report);
        report
    }

    /// Panics unless the indexes agree with the recount.
    #[track_caller]
    pub fn assert_consistent(&mut self) {
        let report = self.check();
        assert!(
            report.mismatches.is_empty(),
            "{} of {} answers disagree with the recount:\n{}",
            report.mismatches.len(),
            report.comparisons,
            report.mismatches.join("\n")
        );
    }

    fn check_health(&self, report: &mut Report) {
        let want = &self.expected_health;
        for gpu in self.topology.gpus() {
            let (got, want) = (self.health.gpu(gpu.id), want.gpus[gpu.id.get() as usize]);
            report.compare(got, want, || format!("health of gpu {}", gpu.id));
        }
        for nic in self.topology.nics() {
            let (got, want) = (
                self.health.nic(nic.id()),
                want.nics[nic.id().get() as usize],
            );
            report.compare(got, want, || format!("health of nic {}", nic.id()));
        }
        for link in self.topology.links() {
            let got = self.health.link(link.id());
            let want = want.links[link.id().get() as usize];
            report.compare(got, want, || format!("health of link {}", link.id()));
        }
        for switch in self.topology.switches() {
            let got = self.health.switch(switch.id);
            let want = want.switches[switch.id.get() as usize];
            report.compare(got, want, || format!("health of switch {}", switch.id));
        }
        let got: Vec<(ComponentRef, State)> = self
            .health
            .records()
            .map(|r| (r.component(), (r.placeability(), r.risk())))
            .collect();
        let want: Vec<(ComponentRef, State)> = self.records.iter().map(|(c, s)| (*c, *s)).collect();
        report.compare(got, want, || "stored records".into());
    }

    fn check_capacity(&self, report: &mut Report) {
        let topology = &self.topology;
        let health = &self.expected_health;
        let free = |gpu: GpuId| {
            self.occupancy[gpu.get() as usize].is_free()
                && health.gpus[gpu.get() as usize].0 != Placeability::Excluded
        };
        for gpu in topology.gpus() {
            let (got, want) = (
                self.capacity.occupancy(gpu.id),
                &self.occupancy[gpu.id.get() as usize],
            );
            report.compare(got, want, || format!("occupancy of gpu {}", gpu.id));
        }
        report.compare(self.capacity.models(), self.models(), || {
            "model table".into()
        });

        for domain in topology.domains() {
            let d = domain.id();
            let inside = |other: DomainId| self.contains[d.get() as usize][other.get() as usize];
            let gpus: Vec<_> = topology.gpus().filter(|g| inside(g.pcie_switch)).collect();

            for model in &self.models {
                let of_model: Vec<_> = gpus.iter().filter(|g| g.spec.model() == model).collect();
                let count = |keep: &dyn Fn(GpuId) -> bool| {
                    of_model.iter().filter(|g| keep(g.id)).count() as u32
                };
                let placeability = |gpu: GpuId| health.gpus[gpu.get() as usize].0;
                let want_free = count(&|g| free(g));
                report.compare(self.capacity.free(d, model), want_free, || {
                    format!("free {model} in domain {d}")
                });
                report.compare(
                    self.capacity.free_avoid(d, model),
                    count(&|g| free(g) && placeability(g) == Placeability::Avoid),
                    || format!("free_avoid {model} in domain {d}"),
                );
                report.compare(
                    self.capacity.excluded(d, model),
                    count(&|g| placeability(g) == Placeability::Excluded),
                    || format!("excluded {model} in domain {d}"),
                );
                report.compare(self.capacity.total(d, model), count(&|_| true), || {
                    format!("total {model} in domain {d}")
                });
                let in_table = self.models().contains(model);
                let reserved: u32 = self
                    .claims
                    .iter()
                    .filter(|(claim, hint)| {
                        in_table
                            && inside(claim.domain())
                            && hint.as_ref().is_none_or(|hint| hint == model)
                    })
                    .map(|(claim, _)| claim.gpus())
                    .sum();
                report.compare(self.capacity.reserved_claims(d, model), reserved, || {
                    format!("reserved {model} in domain {d}")
                });
                for others in [0, 1, want_free, want_free + 1] {
                    report.compare(
                        self.capacity.available(d, model, others),
                        want_free.saturating_sub(others),
                        || format!("available {model} in domain {d} with {others} reserved"),
                    );
                }
            }

            let free_in = |other: DomainId| {
                topology
                    .gpus()
                    .filter(|g| {
                        self.contains[other.get() as usize][g.pcie_switch.get() as usize]
                            && free(g.id)
                    })
                    .count() as u32
            };
            let total_in = |other: DomainId| {
                topology
                    .gpus()
                    .filter(|g| self.contains[other.get() as usize][g.pcie_switch.get() as usize])
                    .count() as u32
            };
            let below = |level: TopologyLevel| {
                topology
                    .domains()
                    .filter(move |other| other.level() == level && inside(other.id()))
                    .map(|other| other.id())
            };
            report.compare(self.capacity.free_all_models(d), free_in(d), || {
                format!("free of all models in domain {d}")
            });
            report.compare(
                self.capacity.max_free_in_nvlink_domain(d),
                below(TopologyLevel::NvlinkDomain)
                    .map(free_in)
                    .max()
                    .unwrap_or(0),
                || format!("max free in an NVLink domain of domain {d}"),
            );
            let fully_free = |level| {
                below(level)
                    .filter(|&other| total_in(other) > 0 && free_in(other) == total_in(other))
                    .count() as u32
            };
            report.compare(
                self.capacity.fully_free_nodes(d),
                fully_free(TopologyLevel::Node),
                || format!("fully free nodes in domain {d}"),
            );
            report.compare(
                self.capacity.fully_free_nvlink_domains(d),
                fully_free(TopologyLevel::NvlinkDomain),
                || format!("fully free NVLink domains in domain {d}"),
            );
        }
    }

    fn check_rails(&self, report: &mut Report) {
        let topology = &self.topology;
        let health = &self.expected_health;
        let planes: BTreeSet<PlaneId> = self.keys.iter().map(|(plane, _)| *plane).collect();
        let on = |gpu: GpuId, plane: PlaneId, rail: RailId| {
            self.gpu_nics[gpu.get() as usize].iter().filter(move |nic| {
                let nic = topology.nic(**nic).unwrap();
                nic.plane() == plane && nic.rail() == rail
            })
        };
        for domain in topology.domains() {
            let d = domain.id();
            let gpus: Vec<GpuId> = topology
                .gpus()
                .filter(|g| self.contains[d.get() as usize][g.pcie_switch.get() as usize])
                .map(|g| g.id)
                .collect();
            let count = |plane: PlaneId, rail: RailId| {
                gpus.iter()
                    .filter(|&&gpu| {
                        self.occupancy[gpu.get() as usize].is_free()
                            && health.gpus[gpu.get() as usize].0 != Placeability::Excluded
                            && on(gpu, plane, rail).any(|nic| {
                                health.nics[nic.get() as usize].0 != Placeability::Excluded
                            })
                    })
                    .count() as u32
            };
            for &(plane, rail) in &self.keys {
                report.compare(
                    self.rails.free_on_rail(d, plane, rail),
                    count(plane, rail),
                    || format!("free on plane {plane} rail {rail} in domain {d}"),
                );
            }
            for &plane in &planes {
                let present: Vec<RailId> = self
                    .keys
                    .iter()
                    .filter(|(p, rail)| {
                        *p == plane
                            && gpus
                                .iter()
                                .any(|&gpu| on(gpu, plane, *rail).next().is_some())
                    })
                    .map(|(_, rail)| *rail)
                    .collect();
                report.compare(self.rails.rails_in(d, plane), &present[..], || {
                    format!("rails of plane {plane} in domain {d}")
                });
                report.compare(
                    self.rails.min_rail_free(d, plane),
                    present
                        .iter()
                        .map(|&rail| count(plane, rail))
                        .min()
                        .unwrap_or(0),
                    || format!("min rail free on plane {plane} in domain {d}"),
                );
            }
        }
    }

    fn check_bandwidth(&self, report: &mut Report) {
        for link in self.topology.links() {
            let id = link.id();
            let committed = self.committed[id.get() as usize];
            let admissible = self.recount_admissible(id);
            report.compare(self.ledger.committed(id), committed, || {
                format!("committed on link {id}")
            });
            report.compare(self.ledger.admissible(id), admissible, || {
                format!("admissible on link {id}")
            });
            report.compare(
                self.ledger.headroom(id),
                admissible.saturating_sub(committed),
                || format!("headroom on link {id}"),
            );
        }
    }
}

fn join(a: State, b: State) -> State {
    (a.0.max(b.0), a.1.max(b.1))
}
