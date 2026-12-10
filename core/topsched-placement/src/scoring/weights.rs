//! The terms of a score and the weights that combine them.

use serde::{Deserialize, Serialize};
use topsched_model::constraints::PlacementBias;

/// One term of a candidate's score. Every term is a cost: lower is
/// better. See [`terms`](crate::scoring::terms) for what each measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScoreTerm {
    /// How many switches the job's traffic passes through.
    Hops,
    /// How many communication groups leave their leaf domain.
    OversubCrossings,
    /// How much free capacity the candidate breaks up.
    Fragmentation,
    /// How risky the chosen hardware is.
    HealthRisk,
    /// How far data-parallel peers are from sharing NIC rails.
    RailMisalignment,
    /// How close an inference replica sits to its siblings.
    Spread,
    /// The estimated communication time of a step.
    Perf,
}

impl ScoreTerm {
    /// Every term, in declaration order.
    pub const ALL: [Self; 7] = [
        Self::Hops,
        Self::OversubCrossings,
        Self::Fragmentation,
        Self::HealthRisk,
        Self::RailMisalignment,
        Self::Spread,
        Self::Perf,
    ];
}

/// The weight of each [`ScoreTerm`]. A term with weight 0 is not computed.
///
/// Defaults: Hops 100, OversubCrossings 400, Fragmentation 200,
/// HealthRisk 50, RailMisalignment 150, Spread 0 and Perf 0.
/// Deserialization fills in missing fields from the defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Weights {
    /// Weight of [`ScoreTerm::Hops`].
    pub hops: u64,
    /// Weight of [`ScoreTerm::OversubCrossings`].
    pub oversub_crossings: u64,
    /// Weight of [`ScoreTerm::Fragmentation`].
    pub fragmentation: u64,
    /// Weight of [`ScoreTerm::HealthRisk`].
    pub health_risk: u64,
    /// Weight of [`ScoreTerm::RailMisalignment`].
    pub rail_misalignment: u64,
    /// Weight of [`ScoreTerm::Spread`].
    pub spread: u64,
    /// Weight of [`ScoreTerm::Perf`].
    pub perf: u64,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            hops: 100,
            oversub_crossings: 400,
            fragmentation: 200,
            health_risk: 50,
            rail_misalignment: 150,
            spread: 0,
            perf: 0,
        }
    }
}

/// The weight [`PlacementBias::Spread`] gives [`ScoreTerm::Spread`].
pub const SPREAD_BIAS_WEIGHT: u64 = 300;

impl Weights {
    /// The default weights, adjusted for `bias`; see
    /// [`with_bias`](Self::with_bias).
    #[must_use]
    pub fn for_bias(bias: PlacementBias) -> Self {
        Self::default().with_bias(bias)
    }

    /// These weights adjusted for `bias`. [`PlacementBias::Pack`] changes
    /// nothing. [`PlacementBias::Spread`] sets the Spread weight to 300
    /// and halves the Fragmentation weight, rounding down.
    #[must_use]
    pub fn with_bias(mut self, bias: PlacementBias) -> Self {
        match bias {
            PlacementBias::Pack => {}
            PlacementBias::Spread => {
                self.spread = SPREAD_BIAS_WEIGHT;
                self.fragmentation /= 2;
            }
        }
        self
    }

    /// The weight of `term`.
    #[must_use]
    pub fn get(&self, term: ScoreTerm) -> u64 {
        match term {
            ScoreTerm::Hops => self.hops,
            ScoreTerm::OversubCrossings => self.oversub_crossings,
            ScoreTerm::Fragmentation => self.fragmentation,
            ScoreTerm::HealthRisk => self.health_risk,
            ScoreTerm::RailMisalignment => self.rail_misalignment,
            ScoreTerm::Spread => self.spread,
            ScoreTerm::Perf => self.perf,
        }
    }

    /// Sets the weight of `term`.
    pub fn set(&mut self, term: ScoreTerm, weight: u64) {
        let slot = match term {
            ScoreTerm::Hops => &mut self.hops,
            ScoreTerm::OversubCrossings => &mut self.oversub_crossings,
            ScoreTerm::Fragmentation => &mut self.fragmentation,
            ScoreTerm::HealthRisk => &mut self.health_risk,
            ScoreTerm::RailMisalignment => &mut self.rail_misalignment,
            ScoreTerm::Spread => &mut self.spread,
            ScoreTerm::Perf => &mut self.perf,
        };
        *slot = weight;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let w = Weights::default();
        let got: Vec<u64> = ScoreTerm::ALL.into_iter().map(|t| w.get(t)).collect();
        assert_eq!(got, [100, 400, 200, 50, 150, 0, 0]);
    }

    #[test]
    fn spread_bias_sets_spread_and_halves_fragmentation() {
        assert_eq!(Weights::for_bias(PlacementBias::Pack), Weights::default());
        let spread = Weights::for_bias(PlacementBias::Spread);
        assert_eq!(spread.spread, 300);
        assert_eq!(spread.fragmentation, 100);
        assert_eq!(
            Weights {
                spread: 0,
                fragmentation: 200,
                ..spread
            },
            Weights::default()
        );
        // Applied to custom weights, and rounding down.
        let custom = Weights {
            fragmentation: 7,
            spread: 9,
            ..Weights::default()
        }
        .with_bias(PlacementBias::Spread);
        assert_eq!((custom.fragmentation, custom.spread), (3, 300));
    }

    #[test]
    fn get_and_set_agree() {
        let mut w = Weights::default();
        for (i, term) in ScoreTerm::ALL.into_iter().enumerate() {
            w.set(term, 1_000 + i as u64);
        }
        for (i, term) in ScoreTerm::ALL.into_iter().enumerate() {
            assert_eq!(w.get(term), 1_000 + i as u64);
        }
    }

    #[test]
    fn weights_round_trip_and_fill_defaults() {
        let w = Weights::for_bias(PlacementBias::Spread);
        let json = serde_json::to_string(&w).unwrap();
        assert_eq!(serde_json::from_str::<Weights>(&json).unwrap(), w);
        assert_eq!(
            serde_json::from_str::<Weights>("{}").unwrap(),
            Weights::default()
        );
        let partial: Weights = serde_json::from_str(r#"{"perf": 5}"#).unwrap();
        assert_eq!((partial.perf, partial.hops), (5, 100));
        assert!(serde_json::from_str::<Weights>(r#"{"speed": 1}"#).is_err());
    }

    #[test]
    fn terms_serialize_in_kebab_case_and_sort_in_declaration_order() {
        assert_eq!(
            serde_json::to_string(&ScoreTerm::OversubCrossings).unwrap(),
            r#""oversub-crossings""#
        );
        let mut sorted = ScoreTerm::ALL;
        sorted.sort();
        assert_eq!(sorted, ScoreTerm::ALL);
    }
}
