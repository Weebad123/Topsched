//! Lending and borrowing between the queues of a cohort.
//!
//! Queues that name the same cohort pool what they do not use. A queue
//! whose guarantee is not fully used *lends* the rest; a queue that holds
//! more than its guarantee has *borrowed* the difference. A
//! [`CohortView`] answers questions about that from a
//! [`QueueRegistry`] and a [`QuotaLedger`]. It keeps nothing of its own:
//! every answer is computed from the ledger as it is when asked.
//!
//! # The rule
//!
//! For one cohort and one GPU model, with `g` a queue's guarantee and `u`
//! what it holds:
//!
//! ```text
//! lendable  = Σ over members of max(0, g − u)
//! borrowed  = Σ over members of max(0, u − g)
//! available = lendable − borrowed          (= Σ g − Σ u, when positive)
//! ```
//!
//! A queue may take `n` more GPUs if that keeps it within its own limit
//! and either its own guarantee covers them, or `n ≤ available`:
//! borrowing never takes the cohort above what its members are
//! guaranteed together. A queue in no cohort can use its own guarantee
//! only.
//!
//! A guarantee is the queue's whether or not it has been lent out. A
//! queue may always take what its guarantee covers, even while other
//! members hold what they borrowed of it; whether the GPUs are there is
//! for the placer to find, and if they are not, the lender can have them
//! back. [`reclaimable_for`](CohortView::reclaimable_for) says how much:
//! the part of its unused guarantee that other members are holding.
//! Until they give it up the cohort can stand above its guarantees, and
//! nothing more can be borrowed in it.

use topsched_model::gpu::GpuModel;
use topsched_model::ids::QueueId;

use crate::queue::QueueRegistry;
use crate::quota::QuotaLedger;

fn clamp(value: u64) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// The cohorts of a registry, as a ledger shows them.
///
/// See the [module documentation](self).
#[derive(Clone, Copy, Debug)]
pub struct CohortView<'a> {
    registry: &'a QueueRegistry,
    ledger: &'a QuotaLedger,
}

impl<'a> CohortView<'a> {
    /// A view of the cohorts of `registry` with the usage in `ledger`.
    #[must_use]
    pub fn new(registry: &'a QueueRegistry, ledger: &'a QuotaLedger) -> Self {
        Self { registry, ledger }
    }

    /// The sum over the members of `cohort`, leaving out `except`.
    fn sum(&self, cohort: &str, except: Option<&QueueId>, of: impl Fn(&QueueId) -> u32) -> u64 {
        self.registry
            .cohort_members(cohort)
            .iter()
            .filter(|&member| Some(member) != except)
            .map(|member| u64::from(of(member)))
            .sum()
    }

    /// The GPUs of `model` the members of `cohort` are guaranteed and do
    /// not use: the sum of `max(0, guaranteed − in_use)`. Stops at
    /// `u32::MAX`. Zero for a cohort with no members.
    #[must_use]
    pub fn lendable(&self, cohort: &str, model: &GpuModel) -> u32 {
        clamp(self.sum(cohort, None, |queue| {
            self.ledger.guaranteed_headroom(queue, model)
        }))
    }

    /// The GPUs of `model` that `queue` holds beyond its guarantee:
    /// `max(0, in_use − guaranteed)`.
    #[must_use]
    pub fn borrowed(&self, queue: &QueueId, model: &GpuModel) -> u32 {
        self.ledger
            .in_use(queue, model)
            .saturating_sub(self.ledger.guaranteed(queue, model))
    }

    /// The GPUs of `model` that can still be borrowed in `cohort`: what
    /// is lendable less what its members have already borrowed, stopping
    /// at zero.
    #[must_use]
    pub fn available(&self, cohort: &str, model: &GpuModel) -> u32 {
        let lendable = self.sum(cohort, None, |queue| {
            self.ledger.guaranteed_headroom(queue, model)
        });
        let borrowed = self.sum(cohort, None, |queue| self.borrowed(queue, model));
        clamp(lendable.saturating_sub(borrowed))
    }

    /// Whether `queue` may take `n` more GPUs of `model`, borrowing
    /// whatever its own guarantee does not cover. See
    /// [the rule](self#the-rule).
    ///
    /// True without any borrowing when the queue's unused guarantee
    /// covers `n`. False for a queue that is not registered.
    #[must_use]
    pub fn can_borrow(&self, queue: &QueueId, model: &GpuModel, n: u32) -> bool {
        if !self.ledger.within_limit(queue, model, n) {
            return false;
        }
        if n <= self.ledger.guaranteed_headroom(queue, model) {
            return true;
        }
        self.registry
            .cohort_of(queue)
            .is_some_and(|cohort| n <= self.available(cohort, model))
    }

    /// Whether `a` and `b` are different queues of one cohort.
    #[must_use]
    pub fn lends_to(&self, a: &QueueId, b: &QueueId) -> bool {
        a != b
            && self
                .registry
                .cohort_of(a)
                .is_some_and(|cohort| self.registry.cohort_of(b) == Some(cohort))
    }

    /// The GPUs of `model` that `queue` could take back from the other
    /// members of its cohort: the smaller of its unused guarantee and
    /// what those members have borrowed. Zero for a queue in no cohort.
    #[must_use]
    pub fn reclaimable_for(&self, queue: &QueueId, model: &GpuModel) -> u32 {
        let Some(cohort) = self.registry.cohort_of(queue) else {
            return 0;
        };
        let borrowed = self.sum(cohort, Some(queue), |other| self.borrowed(other, model));
        clamp(borrowed).min(self.ledger.guaranteed_headroom(queue, model))
    }

    /// The members of `cohort` that hold more GPUs of `model` than they
    /// are guaranteed, sorted.
    #[must_use]
    pub fn borrowers_of(&self, cohort: &str, model: &GpuModel) -> Vec<QueueId> {
        self.registry
            .cohort_members(cohort)
            .iter()
            .filter(|&queue| self.borrowed(queue, model) > 0)
            .cloned()
            .collect()
    }
}
