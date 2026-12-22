//! Repeatable randomness: a seed, a generator, and the line that runs
//! a failed test again.
//!
//! * [`Seed`] is 64 bits that everything random in a test follows
//!   from. It prints as `0x` and sixteen hexadecimal digits, reads
//!   back from that or from a decimal number, and comes from the
//!   environment when a variable is set there
//!   ([`Seed::from_env_or`]). [`Seed::derive`] makes the seed of a
//!   named part of a test from the test's own, so that parts do not
//!   share a stream and adding a draw to one does not move another.
//! * [`Rng`] is the generator: the core's [`SplitMix64`], with the
//!   draws tests ask for. Its outputs for a seed are the same on every
//!   run and every platform, and are pinned in this crate's tests.
//! * [`ReproLine`] prints as the shell command that runs a test again
//!   with its seed.
//!
//! # Which draws use how much of the stream
//!
//! Every draw says in its documentation when it draws nothing. Two
//! generators stay in step only while they make the same draws with
//! the same arguments: a draw that is skipped on one side, such as a
//! [`pick`](Rng::pick) from an empty slice, leaves the two apart from
//! there on.

use core::fmt;
use core::str::FromStr;
use std::collections::BTreeSet;

use topsched_core::cycle::rng::{derive_seed, DetRng, SplitMix64};

/// The environment variable a seed is read from by convention, and
/// the one a [`ReproLine`] sets.
pub const SEED_ENV: &str = "TOPSCHED_SEED";

/// One hundred percent, in basis points.
const BASIS_POINTS: u64 = 10_000;

/// What everything random in a test follows from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Seed(pub u64);

/// A text that is no [`Seed`]; holds the text and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseSeedError {
    text: String,
    reason: &'static str,
}

impl fmt::Display for ParseSeedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} is not a seed: {}", self.text, self.reason)
    }
}

impl std::error::Error for ParseSeedError {}

impl Seed {
    /// The seed `value`.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// The seed's 64 bits.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The seed of the part of a test called `label`: the core's
    /// [`derive_seed`] of this seed and the label.
    ///
    /// Different labels under one seed, and one label under different
    /// seeds, give seeds that have nothing visibly to do with each
    /// other; for a fixed label no two seeds give the same.
    #[must_use]
    pub fn derive(&self, label: &str) -> Self {
        Self(derive_seed(self.0, label))
    }

    /// The seed in the first of `vars` that `lookup` has a value for,
    /// if any has. A value of nothing but whitespace counts as not
    /// set.
    ///
    /// # Errors
    ///
    /// [`ParseSeedError`] if that value is not a seed. Later variables
    /// are not looked at: a seed that was set and cannot be read must
    /// not be passed over for another.
    pub fn from_lookup(
        vars: &[&str],
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<Self>, ParseSeedError> {
        for var in vars {
            if let Some(value) = lookup(var).filter(|value| !value.trim().is_empty()) {
                return value.parse().map(Some);
            }
        }
        Ok(None)
    }

    /// The seed in the first of the environment variables `vars` that
    /// is set, if any is. See [`from_lookup`](Self::from_lookup).
    ///
    /// # Errors
    ///
    /// [`ParseSeedError`] if that variable does not hold a seed.
    pub fn try_from_env(vars: &[&str]) -> Result<Option<Self>, ParseSeedError> {
        Self::from_lookup(vars, |var| std::env::var(var).ok())
    }

    /// The seed in the first of the environment variables `vars` that
    /// is set, or `default` if none is.
    ///
    /// ```
    /// use topsched_testkit::seed::{Seed, SEED_ENV};
    ///
    /// let seed = Seed::from_env_or(&[SEED_ENV], Seed::new(7));
    /// # let _ = seed;
    /// ```
    ///
    /// # Panics
    ///
    /// If that variable is set and does not hold a seed. Whoever set
    /// it asked for one run in particular; running another without a
    /// word would have them look for a failure that is not there.
    #[must_use]
    #[track_caller]
    pub fn from_env_or(vars: &[&str], default: Self) -> Self {
        match Self::try_from_env(vars) {
            Ok(seed) => seed.unwrap_or(default),
            Err(error) => panic!("the seed in the environment ({vars:?}): {error}"),
        }
    }
}

impl From<u64> for Seed {
    fn from(value: u64) -> Self {
        Self(value)
    }
}

impl From<Seed> for u64 {
    fn from(seed: Seed) -> Self {
        seed.0
    }
}

impl fmt::Display for Seed {
    /// `0x` and sixteen hexadecimal digits, for example
    /// `0x000000000000002a`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:016x}", self.0)
    }
}

impl FromStr for Seed {
    type Err = ParseSeedError;

    /// Reads a seed: hexadecimal after `0x` or `0X`, decimal
    /// otherwise. Whitespace around it is passed over, and so are
    /// underscores between digits.
    fn from_str(text: &str) -> Result<Self, ParseSeedError> {
        let error = |reason| ParseSeedError {
            text: text.to_owned(),
            reason,
        };
        let trimmed = text.trim();
        let (digits, radix) = match trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
        {
            Some(hex) => (hex, 16),
            None => (trimmed, 10),
        };
        if digits.is_empty() {
            return Err(error("it has no digits"));
        }
        if digits.starts_with('_') || digits.ends_with('_') {
            return Err(error("an underscore goes between digits"));
        }
        let mut value: u64 = 0;
        for digit in digits.chars().filter(|c| *c != '_') {
            let digit = digit.to_digit(radix).ok_or_else(|| {
                error(if radix == 16 {
                    "it has a character that is no hexadecimal digit"
                } else {
                    "it has a character that is no decimal digit; write hexadecimal after 0x"
                })
            })?;
            value = value
                .checked_mul(u64::from(radix))
                .and_then(|value| value.checked_add(u64::from(digit)))
                .ok_or_else(|| error("it does not fit 64 bits"))?;
        }
        Ok(Self(value))
    }
}

/// Written as its text, `0x` and sixteen hexadecimal digits, so that a
/// seed in a file reads as it prints.
impl serde::Serialize for Seed {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

/// Read from a number, or from a text as [`FromStr`] reads it:
/// `42`, `"42"` and `"0x2a"` are the same seed.
impl<'de> serde::Deserialize<'de> for Seed {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SeedVisitor;

        impl serde::de::Visitor<'_> for SeedVisitor {
            type Value = Seed;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a seed: a number, or a text of decimal digits or 0x and hexadecimal")
            }

            fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Seed, E> {
                Ok(Seed(value))
            }

            fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Seed, E> {
                u64::try_from(value)
                    .map(Seed)
                    .map_err(|_| E::custom(format!("{value} is not a seed: it is negative")))
            }

            fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<Seed, E> {
                text.parse().map_err(E::custom)
            }
        }

        deserializer.deserialize_any(SeedVisitor)
    }
}

/// A generator of random numbers that follows from a [`Seed`], and
/// the draws tests ask for. See the [module documentation](self).
///
/// It is the core's [`SplitMix64`]: a generator made from a seed gives
/// what the core's own gives from the same number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rng {
    seed: Seed,
    inner: SplitMix64,
}

impl Rng {
    /// A generator that follows from `seed`.
    #[must_use]
    pub fn new(seed: Seed) -> Self {
        Self {
            seed,
            inner: SplitMix64::new(seed.0),
        }
    }

    /// The seed the generator was made from, whatever it has drawn
    /// since.
    #[must_use]
    pub fn seed(&self) -> Seed {
        self.seed
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    /// A number below `n`, every one equally likely. Zero if `n` is
    /// zero or one, without drawing anything.
    pub fn below(&mut self, n: u64) -> u64 {
        self.inner.below(n)
    }

    /// A number from `lo` to `hi`, both included, every one equally
    /// likely. Bounds the wrong way round are taken the right way
    /// round. Draws nothing if the two are the same.
    pub fn range_inclusive(&mut self, lo: u64, hi: u64) -> u64 {
        let (lo, hi) = (lo.min(hi), lo.max(hi));
        match (hi - lo).checked_add(1) {
            Some(count) => lo + self.below(count),
            // Every number there is.
            None => self.next_u64(),
        }
    }

    /// [`range_inclusive`](Self::range_inclusive) for `u32`.
    pub fn range_inclusive_u32(&mut self, lo: u32, hi: u32) -> u32 {
        let drawn = self.range_inclusive(u64::from(lo), u64::from(hi));
        // Within the bounds, which are `u32`.
        u32::try_from(drawn).unwrap_or(u32::MAX)
    }

    /// True with a chance of `bp` basis points: never for zero, always
    /// for 10 000 or more. Always draws.
    pub fn bernoulli_bp(&mut self, bp: u32) -> bool {
        self.below(BASIS_POINTS) < u64::from(bp)
    }

    /// True with a chance of exactly `numerator / denominator`: never
    /// for a numerator of zero, always for one at or above the
    /// denominator. Draws nothing then, or for a denominator of zero,
    /// which counts as never.
    ///
    /// For chances finer than a basis point, which
    /// [`bernoulli_bp`](Self::bernoulli_bp) rounds: a fault that comes
    /// 0.93 times in ten thousand minutes would come a tenth too often
    /// as one basis point.
    pub fn chance(&mut self, numerator: u64, denominator: u64) -> bool {
        if numerator == 0 || denominator == 0 {
            return false;
        }
        if numerator >= denominator {
            return true;
        }
        self.below(denominator) < numerator
    }

    /// One of `items`, every one equally likely; `None`, without
    /// drawing anything, if there are none.
    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> Option<&'a T> {
        if items.is_empty() {
            return None;
        }
        let index = self.below(items.len() as u64);
        items.get(usize::try_from(index).ok()?)
    }

    /// One of `items`, each as likely as its weight is of the sum of
    /// all weights; an item of weight zero is never drawn. `None`,
    /// without drawing anything, if there are no items or every weight
    /// is zero.
    pub fn weighted<'a, T>(&mut self, items: &'a [(T, u32)]) -> Option<&'a T> {
        let total: u64 = items.iter().map(|(_, weight)| u64::from(*weight)).sum();
        if total == 0 {
            return None;
        }
        let mut at = self.below(total);
        for (item, weight) in items {
            let weight = u64::from(*weight);
            if at < weight {
                return Some(item);
            }
            at -= weight;
        }
        None
    }

    /// Puts `items` in a random order, every order equally likely.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        self.inner.shuffle(items);
    }

    /// `k` different numbers below `n`, sorted, every set of `k`
    /// equally likely. If `k` is more than `n` there are only `n` to
    /// have: all of them.
    ///
    /// Takes time and memory proportional to `k`, whatever `n`.
    pub fn sample_distinct(&mut self, n: u64, k: u64) -> Vec<u64> {
        let k = k.min(n);
        // Floyd's algorithm: for each of the last `k` numbers below
        // `n`, a number at or below it; one that was drawn before
        // gives way to the number itself.
        let mut chosen = BTreeSet::new();
        for top in n - k..n {
            let drawn = self.below(top + 1);
            if !chosen.insert(drawn) {
                chosen.insert(top);
            }
        }
        chosen.into_iter().collect()
    }

    /// A number from `lo` to `hi`, both included, small ones as likely
    /// as large: for sizes that span orders of magnitude, where a
    /// uniform draw would almost always be of the largest order.
    /// Bounds the wrong way round are taken the right way round.
    ///
    /// The number of binary digits is drawn first, every length from
    /// that of `lo` to that of `hi` equally likely, and then the
    /// number among those of that length within the bounds. So a
    /// number from 1 to 1 023 is below 2 one time in ten, and at or
    /// above 512 one time in ten. No floating point is involved: the
    /// result is the same on every platform.
    pub fn log_uniform(&mut self, lo: u64, hi: u64) -> u64 {
        let (lo, hi) = (lo.min(hi), lo.max(hi));
        let digits = |value: u64| u64::from(u64::BITS - value.leading_zeros());
        let length = self.range_inclusive(digits(lo), digits(hi));
        // The numbers of `length` binary digits: zero alone has none.
        let (least, most) = match length {
            0 => (0, 0),
            64 => (1 << 63, u64::MAX),
            length => (1 << (length - 1), (1 << length) - 1),
        };
        self.range_inclusive(least.max(lo), most.min(hi))
    }
}

/// The command that runs a test again with its seed. Print it when a
/// test fails:
///
/// ```
/// use topsched_testkit::{ReproLine, Seed};
///
/// let line = ReproLine::new(Seed::new(42), "soak", "topsched-sim");
/// assert_eq!(
///     line.to_string(),
///     "TOPSCHED_SEED=0x000000000000002a cargo test -p topsched-sim soak -- --nocapture"
/// );
/// ```
///
/// The test must read its seed from [`SEED_ENV`] for the line to do
/// what it says: see [`Seed::from_env_or`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReproLine {
    /// The seed the test ran with.
    pub seed: Seed,
    /// The test's name, or as much of it as picks it out.
    pub test: String,
    /// The package the test is in.
    pub package: String,
}

impl ReproLine {
    /// The line for `test` of `package`, run with `seed`.
    #[must_use]
    pub fn new(seed: Seed, test: impl Into<String>, package: impl Into<String>) -> Self {
        Self {
            seed,
            test: test.into(),
            package: package.into(),
        }
    }
}

impl fmt::Display for ReproLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{SEED_ENV}={} cargo test -p {} {} -- --nocapture",
            self.seed, self.package, self.test
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seed_is_written_as_its_text_and_read_from_a_number_or_a_text() {
        assert_eq!(
            serde_json::to_string(&Seed(42)).unwrap(),
            "\"0x000000000000002a\""
        );
        for written in ["42", "\"42\"", "\"0x2a\"", "\"0x000000000000002a\""] {
            assert_eq!(
                serde_json::from_str::<Seed>(written).unwrap(),
                Seed(42),
                "{written}"
            );
        }
        let max = serde_json::to_string(&Seed(u64::MAX)).unwrap();
        assert_eq!(serde_json::from_str::<Seed>(&max).unwrap(), Seed(u64::MAX));
        for refused in ["-1", "\"forty-two\"", "1.5", "null"] {
            assert!(serde_json::from_str::<Seed>(refused).is_err(), "{refused}");
        }
    }

    #[test]
    fn a_seed_prints_as_sixteen_hex_digits_and_reads_back() {
        for (value, text) in [
            (0, "0x0000000000000000"),
            (42, "0x000000000000002a"),
            (0xdead_beef, "0x00000000deadbeef"),
            (u64::MAX, "0xffffffffffffffff"),
        ] {
            let seed = Seed::new(value);
            assert_eq!(seed.to_string(), text);
            assert_eq!(text.parse::<Seed>(), Ok(seed));
            assert_eq!(seed.get(), value);
            assert_eq!(u64::from(seed), value);
            assert_eq!(Seed::from(value), seed);
        }
        assert_eq!(Seed::default(), Seed(0));
    }

    #[test]
    fn a_seed_reads_from_hex_and_from_decimal() {
        for (text, value) in [
            ("42", 42),
            ("0x2a", 42),
            ("0X2A", 42),
            ("0x2A", 42),
            ("  0x2a\n", 42),
            ("0", 0),
            ("0x0", 0),
            ("007", 7),
            ("18446744073709551615", u64::MAX),
            ("0xFFFF_FFFF_FFFF_FFFF", u64::MAX),
            ("1_000_000", 1_000_000),
            ("0xdead_beef", 0xdead_beef),
            // Decimal, though it looks like it could be either.
            ("10", 10),
            ("0x10", 16),
        ] {
            assert_eq!(text.parse::<Seed>(), Ok(Seed(value)), "{text:?}");
        }
    }

    #[test]
    fn what_is_no_seed_is_refused_and_says_why() {
        for (text, reason) in [
            ("", "no digits"),
            ("   ", "no digits"),
            ("0x", "no digits"),
            ("2a", "no decimal digit"),
            ("0xg", "no hexadecimal digit"),
            ("-1", "no decimal digit"),
            ("+1", "no decimal digit"),
            ("1.5", "no decimal digit"),
            ("18446744073709551616", "does not fit"),
            ("0x10000000000000000", "does not fit"),
            ("_1", "underscore"),
            ("1_", "underscore"),
            ("0x_1", "underscore"),
            ("1 2", "no decimal digit"),
        ] {
            let error = text.parse::<Seed>().unwrap_err();
            let said = error.to_string();
            assert!(said.contains(reason), "{text:?}: {said}");
            assert!(said.contains(&format!("{text:?}")), "{said}");
        }
    }

    #[test]
    fn the_first_variable_that_is_set_gives_the_seed() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |var: &str| {
                pairs
                    .iter()
                    .find(|(name, _)| *name == var)
                    .map(|(_, value)| (*value).to_owned())
            }
        };
        let vars = ["FIRST", "SECOND"];
        assert_eq!(Seed::from_lookup(&vars, env(&[])), Ok(None));
        assert_eq!(
            Seed::from_lookup(&vars, env(&[("SECOND", "7")])),
            Ok(Some(Seed(7)))
        );
        assert_eq!(
            Seed::from_lookup(&vars, env(&[("SECOND", "7"), ("FIRST", "0x10")])),
            Ok(Some(Seed(16)))
        );
        // Empty counts as not set.
        assert_eq!(
            Seed::from_lookup(&vars, env(&[("FIRST", "  "), ("SECOND", "7")])),
            Ok(Some(Seed(7)))
        );
        // One that is set and is no seed is not passed over.
        assert!(Seed::from_lookup(&vars, env(&[("FIRST", "seven"), ("SECOND", "7")])).is_err());
        assert_eq!(Seed::from_lookup(&[], env(&[("FIRST", "1")])), Ok(None));
    }

    #[test]
    fn the_environment_gives_the_seed_or_the_default() {
        // Variables of this test alone: tests share the environment.
        const UNSET: &str = "TOPSCHED_TESTKIT_SEED_TEST_UNSET";
        assert_eq!(Seed::try_from_env(&[UNSET]), Ok(None));
        assert_eq!(Seed::from_env_or(&[UNSET], Seed(9)), Seed(9));
        assert_eq!(Seed::from_env_or(&[], Seed(9)), Seed(9));
    }

    #[test]
    fn derived_seeds_differ_by_label_and_by_seed_and_are_the_cores() {
        let seed = Seed(42);
        assert_eq!(seed.derive("arrivals"), seed.derive("arrivals"));
        assert_ne!(seed.derive("arrivals"), seed.derive("faults"));
        assert_ne!(seed.derive("arrivals"), Seed(43).derive("arrivals"));
        assert_ne!(seed.derive(""), seed);
        assert_eq!(seed.derive("arrivals").0, derive_seed(42, "arrivals"));
        // And the stream a derived seed gives is the core's stream of
        // that label.
        let mut ours = Rng::new(seed.derive("arrivals"));
        let mut cores = SplitMix64::for_stream(42, "arrivals");
        for _ in 0..16 {
            assert_eq!(ours.next_u64(), cores.next_u64());
        }
    }

    #[test]
    fn a_range_holds_its_bounds_and_reaches_both() {
        let mut rng = Rng::new(Seed(1));
        let mut seen = BTreeSet::new();
        for _ in 0..2_000 {
            let drawn = rng.range_inclusive(10, 14);
            assert!((10..=14).contains(&drawn));
            seen.insert(drawn);
        }
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), [10, 11, 12, 13, 14]);
        // The wrong way round is the right way round.
        for _ in 0..100 {
            assert!((3..=5).contains(&rng.range_inclusive(5, 3)));
            assert!((3..=5).contains(&rng.range_inclusive_u32(5, 3)));
        }
        // One number draws nothing.
        let before = rng.clone();
        assert_eq!(rng.range_inclusive(7, 7), 7);
        assert_eq!(rng.range_inclusive_u32(7, 7), 7);
        assert_eq!(rng.below(0), 0);
        assert_eq!(rng.below(1), 0);
        assert_eq!(rng, before);
        // The widest ranges there are.
        let _ = rng.range_inclusive(0, u64::MAX);
        assert_eq!(rng.range_inclusive(u64::MAX, u64::MAX), u64::MAX);
        assert!(rng.range_inclusive(u64::MAX - 1, u64::MAX) >= u64::MAX - 1);
        assert!(rng.range_inclusive_u32(u32::MAX - 1, u32::MAX) >= u32::MAX - 1);
        let _ = rng.range_inclusive_u32(0, u32::MAX);
    }

    #[test]
    fn a_coin_comes_up_as_often_as_its_basis_points() {
        let mut rng = Rng::new(Seed(2));
        let mut count = |bp: u32| (0..20_000).filter(|_| rng.bernoulli_bp(bp)).count();
        assert_eq!(count(0), 0);
        assert_eq!(count(10_000), 20_000);
        assert_eq!(count(u32::MAX), 20_000);
        // 2 % of 20 000 is 400, and three standard deviations are 60;
        // a quarter is 5 000, and three are 184.
        let rare = count(200);
        assert!((330..=470).contains(&rare), "{rare}");
        let quarter = count(2_500);
        assert!((4_800..=5_200).contains(&quarter), "{quarter}");
    }

    #[test]
    fn a_chance_comes_up_as_often_as_its_ratio() {
        let mut rng = Rng::new(Seed(12));
        let before = rng.clone();
        assert!(!rng.chance(0, 7));
        assert!(!rng.chance(3, 0));
        assert!(rng.chance(7, 7));
        assert!(rng.chance(9, 7));
        assert_eq!(rng, before, "nothing was drawn");
        // One in 600: of 600 000 draws, 1 000; three standard
        // deviations are 95.
        let count = (0..600_000).filter(|_| rng.chance(1, 600)).count();
        assert!((905..=1_095).contains(&count), "{count}");
        // A chance far below a basis point.
        let count = (0..2_000_000).filter(|_| rng.chance(93, 1_000_000)).count();
        assert!((140..=232).contains(&count), "{count}");
    }

    #[test]
    fn a_pick_is_any_item_and_none_of_nothing() {
        let mut rng = Rng::new(Seed(3));
        let before = rng.clone();
        assert_eq!(rng.pick::<u8>(&[]), None);
        assert_eq!(rng, before, "nothing was drawn");
        assert_eq!(rng.pick(&["only"]), Some(&"only"));
        let items = ["a", "b", "c", "d"];
        let mut counts = [0_u32; 4];
        for _ in 0..8_000 {
            let picked = rng.pick(&items).unwrap();
            counts[items.iter().position(|item| item == picked).unwrap()] += 1;
        }
        // 2 000 each; three standard deviations are 116.
        assert!(
            counts.iter().all(|count| (1_850..=2_150).contains(count)),
            "{counts:?}"
        );
    }

    #[test]
    fn a_weighted_draw_follows_the_weights() {
        let mut rng = Rng::new(Seed(4));
        let before = rng.clone();
        assert_eq!(rng.weighted::<u8>(&[]), None);
        assert_eq!(rng.weighted(&[("a", 0), ("b", 0)]), None);
        assert_eq!(rng, before, "nothing was drawn");
        let items = [
            ("never", 0),
            ("rare", 1),
            ("often", 7),
            ("none", 0),
            ("some", 2),
        ];
        let mut counts = std::collections::BTreeMap::new();
        for _ in 0..10_000 {
            *counts
                .entry(*rng.weighted(&items).unwrap())
                .or_insert(0_u32) += 1;
        }
        assert!(!counts.contains_key("never") && !counts.contains_key("none"));
        // Tenths: 1 000, 7 000 and 2 000.
        assert!((880..=1_120).contains(&counts["rare"]), "{counts:?}");
        assert!((6_800..=7_200).contains(&counts["often"]), "{counts:?}");
        assert!((1_850..=2_150).contains(&counts["some"]), "{counts:?}");
        // Weights that together do not fit a u32.
        let heavy = [("a", u32::MAX), ("b", u32::MAX), ("c", u32::MAX)];
        assert!(rng.weighted(&heavy).is_some());
    }

    #[test]
    fn a_shuffle_keeps_every_item_and_reaches_every_order() {
        let mut rng = Rng::new(Seed(5));
        let mut orders = BTreeSet::new();
        for _ in 0..600 {
            let mut items = [1, 2, 3, 4];
            rng.shuffle(&mut items);
            let mut sorted = items;
            sorted.sort_unstable();
            assert_eq!(sorted, [1, 2, 3, 4]);
            orders.insert(items);
        }
        assert_eq!(orders.len(), 24);
        let mut none: [u8; 0] = [];
        rng.shuffle(&mut none);
        let mut one = [9];
        rng.shuffle(&mut one);
        assert_eq!(one, [9]);
    }

    #[test]
    fn a_sample_is_distinct_sorted_and_of_the_size_asked() {
        let mut rng = Rng::new(Seed(6));
        for (n, k) in [
            (0, 0),
            (1, 1),
            (10, 0),
            (10, 3),
            (10, 10),
            (1_000, 17),
            (u64::MAX, 50),
        ] {
            let sample = rng.sample_distinct(n, k);
            assert_eq!(sample.len() as u64, k, "{n} choose {k}");
            assert!(
                sample.windows(2).all(|pair| pair[0] < pair[1]),
                "{sample:?}"
            );
            assert!(sample.iter().all(|drawn| *drawn < n));
        }
        // No more than there are.
        assert_eq!(rng.sample_distinct(4, 9), [0, 1, 2, 3]);
        assert_eq!(rng.sample_distinct(0, 9), Vec::<u64>::new());
        // Every number is as likely to be in a sample as any other:
        // of 3 000 samples of 2 from 6, each is in 1 000.
        let mut counts = [0_u32; 6];
        for _ in 0..3_000 {
            for drawn in rng.sample_distinct(6, 2) {
                counts[drawn as usize] += 1;
            }
        }
        // Three standard deviations are 78.
        assert!(
            counts.iter().all(|count| (900..=1_100).contains(count)),
            "{counts:?}"
        );
    }

    #[test]
    fn a_log_uniform_draw_is_as_often_small_as_large() {
        let mut rng = Rng::new(Seed(7));
        // From 1 to 1 023: ten lengths, a tenth of the draws each.
        let mut by_length = [0_u32; 11];
        for _ in 0..10_000 {
            let drawn = rng.log_uniform(1, 1_023);
            assert!((1..=1_023).contains(&drawn));
            by_length[(u64::BITS - drawn.leading_zeros()) as usize] += 1;
        }
        assert_eq!(by_length[0], 0);
        // 1 000 each; three standard deviations are 90.
        assert!(
            by_length[1..]
                .iter()
                .all(|count| (880..=1_120).contains(count)),
            "{by_length:?}"
        );
        // Bounds inside a length, across lengths, the wrong way round,
        // and at both ends of what there is.
        for (lo, hi) in [(5, 7), (5, 5), (3, 100), (100, 3), (0, 0), (0, 1), (0, 9)] {
            for _ in 0..200 {
                let drawn = rng.log_uniform(lo, hi);
                assert!(
                    (lo.min(hi)..=lo.max(hi)).contains(&drawn),
                    "{lo}..={hi}: {drawn}"
                );
            }
        }
        for _ in 0..200 {
            let _ = rng.log_uniform(0, u64::MAX);
            assert!(rng.log_uniform(u64::MAX - 3, u64::MAX) >= u64::MAX - 3);
            assert!(rng.log_uniform(1 << 63, u64::MAX) >= 1 << 63);
        }
        // Zero is reached, and so is the top.
        let reached: BTreeSet<u64> = (0..400).map(|_| rng.log_uniform(0, 3)).collect();
        assert_eq!(reached.into_iter().collect::<Vec<_>>(), [0, 1, 2, 3]);
    }

    #[test]
    fn a_generator_remembers_its_seed() {
        let mut rng = Rng::new(Seed(11));
        let _ = rng.next_u64();
        assert_eq!(rng.seed(), Seed(11));
        // Two of one seed are in step; a clone goes on from where its
        // original stands.
        let mut other = Rng::new(Seed(11));
        assert_eq!(other.next_u64(), Rng::new(Seed(11)).next_u64());
        let mut copy = rng.clone();
        assert_eq!(rng.next_u64(), copy.next_u64());
    }

    #[test]
    fn a_repro_line_is_the_command_to_run() {
        let line = ReproLine::new(Seed(0xdead_beef), "a_stream_runs_dry", "topsched-sim");
        assert_eq!(
            line.to_string(),
            "TOPSCHED_SEED=0x00000000deadbeef cargo test -p topsched-sim a_stream_runs_dry -- \
             --nocapture"
        );
        assert_eq!(line.seed, Seed(0xdead_beef));
        assert_eq!(
            (line.test.as_str(), line.package.as_str()),
            ("a_stream_runs_dry", "topsched-sim")
        );
        // The seed in the line reads back as the seed.
        let said = line.to_string();
        let value = said
            .strip_prefix(&format!("{SEED_ENV}="))
            .and_then(|rest| rest.split(' ').next())
            .unwrap();
        assert_eq!(value.parse::<Seed>(), Ok(line.seed));
    }
}
