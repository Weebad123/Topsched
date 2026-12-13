//! Deterministic random numbers.
//!
//! A cycle that breaks ties at random must break them the same way when
//! it is replayed. So its random numbers come from a generator that is
//! seeded from the cycle's inputs and from nothing else.
//!
//! * [`DetRng`] is the interface: raw 64-bit outputs, and on top of
//!   them an unbiased [`below`](DetRng::below) and a Fisher–Yates
//!   [`shuffle`](DetRng::shuffle), the same for every generator.
//! * [`SplitMix64`] is the generator: Steele, Lea and Flood's SplitMix
//!   with the constants of Vigna's reference `splitmix64.c`, which is
//!   also the JDK's `SplittableRandom`. It is small, fast, passes
//!   BigCrush and has a full period of 2⁶⁴.
//! * [`derive_seed`] turns one seed into many: a stream for every
//!   purpose, so that drawing more numbers for one purpose does not
//!   change what another gets.
//!
//! None of this is for cryptography.

use crate::Fnv1a;

/// A deterministic source of random numbers.
///
/// An implementation supplies [`next_u64`](Self::next_u64); `below` and
/// `shuffle` are built on it and should not be overridden, so that the
/// same raw outputs always give the same choices.
pub trait DetRng {
    /// The next 64 random bits.
    fn next_u64(&mut self) -> u64;

    /// A number below `n`, every one equally likely. Zero if `n` is
    /// zero or one, without drawing anything.
    ///
    /// Reducing a random number modulo `n` favours the low results
    /// whenever `n` does not divide 2⁶⁴. This rejects the few raw
    /// outputs that would cause it and draws again: fewer than two
    /// draws on average, whatever `n`.
    fn below(&mut self, n: u64) -> u64 {
        if n < 2 {
            return 0;
        }
        // 2⁶⁴ mod n. The outputs from here up are a whole number of
        // runs of 0..n, so reducing one of them favours nothing.
        let threshold = n.wrapping_neg() % n;
        loop {
            let raw = self.next_u64();
            if raw >= threshold {
                return raw % n;
            }
        }
    }

    /// Puts `items` in a random order, every order equally likely:
    /// the Fisher–Yates shuffle, from the last item down.
    fn shuffle<T>(&mut self, items: &mut [T])
    where
        Self: Sized,
    {
        for last in (1..items.len()).rev() {
            // `last + 1` fits: it is at most the length of a slice.
            let pick = self.below(last as u64 + 1) as usize;
            items.swap(last, pick);
        }
    }
}

/// The increment of [`SplitMix64`]: 2⁶⁴ divided by the golden ratio,
/// made odd.
const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// The output function of [`SplitMix64`]: Stafford's variant 13 of the
/// MurmurHash3 finalizer. A bijection on 64 bits.
const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The SplitMix64 generator. See the [module documentation](self).
///
/// Two generators made from the same seed give the same outputs for
/// ever, on every platform.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A generator seeded with `seed`. Every seed is a good seed,
    /// zero included.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// A generator for the purpose `label` under `seed`: seeded with
    /// [`derive_seed`].
    #[must_use]
    pub fn for_stream(seed: u64, label: &str) -> Self {
        Self::new(derive_seed(seed, label))
    }
}

impl DetRng for SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GOLDEN_GAMMA);
        mix(self.state)
    }
}

/// The seed of the stream for purpose `label` under `seed`.
///
/// Different labels under one seed, and one label under different
/// seeds, give seeds that have nothing visibly to do with each other:
/// the label is hashed with FNV-1a, and seed and hash are each put
/// through the generator's output function. The result is the same on
/// every run and every platform.
///
/// For a fixed label this is a bijection on the seed: two seeds never
/// share a stream.
#[must_use]
pub fn derive_seed(seed: u64, label: &str) -> u64 {
    let mut hasher = Fnv1a::new();
    hasher.bytes(label.as_bytes());
    mix(mix(seed.wrapping_add(GOLDEN_GAMMA)) ^ mix(hasher.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first outputs for seeds 0 and 42, as Vigna's `splitmix64.c`
    /// and the JDK's `SplittableRandom` give them.
    const REFERENCE: [(u64, [u64; 5]); 2] = [
        (
            0,
            [
                0xE220_A839_7B1D_CDAF,
                0x6E78_9E6A_A1B9_65F4,
                0x06C4_5D18_8009_454F,
                0xF88B_B8A8_724C_81EC,
                0x1B39_896A_51A8_749B,
            ],
        ),
        (
            42,
            [
                13_679_457_532_755_275_413,
                2_949_826_092_126_892_291,
                5_139_283_748_462_763_858,
                6_349_198_060_258_255_764,
                701_532_786_141_963_250,
            ],
        ),
    ];

    #[test]
    fn splitmix64_matches_the_reference_outputs() {
        for (seed, expected) in REFERENCE {
            let mut rng = SplitMix64::new(seed);
            let got: [u64; 5] = std::array::from_fn(|_| rng.next_u64());
            assert_eq!(got, expected, "seed {seed}");
        }
        // The same values in the other notation, so that a typo in one
        // constant cannot hide.
        assert_eq!(REFERENCE[0].1[0], 16_294_208_416_658_607_535);
        assert_eq!(REFERENCE[1].1[0], 0xBDD7_3226_2FEB_6E95);
    }

    #[test]
    fn the_same_seed_gives_the_same_stream() {
        let mut a = SplitMix64::new(0xDEAD_BEEF);
        let mut b = SplitMix64::new(0xDEAD_BEEF);
        let mut c = a.clone();
        for _ in 0..1_000 {
            let next = a.next_u64();
            assert_eq!(next, b.next_u64());
            assert_eq!(next, c.next_u64());
        }
        assert_eq!(a, b);
        // A stream picks up where a copy of its state left off.
        let mut resumed = a.clone();
        assert_eq!(resumed.next_u64(), a.next_u64());
        assert_ne!(SplitMix64::new(1).next_u64(), SplitMix64::new(2).next_u64());
    }

    #[test]
    fn below_stays_in_range_and_handles_the_edges() {
        let mut rng = SplitMix64::new(7);
        for n in [2, 3, 5, 6, 7, 100, 1 << 32, (1 << 63) + 1, u64::MAX] {
            for _ in 0..200 {
                assert!(rng.below(n) < n, "below {n}");
            }
        }
        // Nothing to choose: nothing is drawn.
        let before = rng.clone();
        assert_eq!((rng.below(0), rng.below(1)), (0, 0));
        assert_eq!(rng, before);
        // A power of two rejects nothing: one draw each.
        let mut counted = Counting::new(SplitMix64::new(1));
        for _ in 0..1_000 {
            counted.below(1 << 20);
        }
        assert_eq!(counted.draws, 1_000);
    }

    /// Counts the raw outputs a generator hands out.
    struct Counting<R> {
        inner: R,
        draws: u64,
    }

    impl<R> Counting<R> {
        fn new(inner: R) -> Self {
            Self { inner, draws: 0 }
        }
    }

    impl<R: DetRng> DetRng for Counting<R> {
        fn next_u64(&mut self) -> u64 {
            self.draws += 1;
            self.inner.next_u64()
        }
    }

    /// Hands out a fixed list of raw outputs.
    struct Scripted(std::vec::IntoIter<u64>);

    impl DetRng for Scripted {
        fn next_u64(&mut self) -> u64 {
            self.0.next().expect("the script ran out")
        }
    }

    #[test]
    fn below_rejects_exactly_the_outputs_that_would_bias_it() {
        // For n = 6, 2⁶⁴ mod 6 = 4: the raw outputs 0 to 3 are drawn
        // again, 4 is the first that counts.
        let mut rng = Scripted(vec![0, 3, 4].into_iter());
        assert_eq!(rng.below(6), 4);
        let mut rng = Scripted(vec![3, 2, 1, 0, 11].into_iter());
        assert_eq!(rng.below(6), 5);
        let mut rng = Scripted(vec![u64::MAX].into_iter());
        assert_eq!(rng.below(6), u64::MAX % 6);
        // What is left is a whole number of runs of 0..6.
        assert_eq!((u64::MAX - 4 + 1) % 6, 0);
        // The worst case, n just over 2⁶³, rejects just under half.
        let n = (1u64 << 63) + 1;
        let mut counted = Counting::new(SplitMix64::new(3));
        for _ in 0..10_000 {
            counted.below(n);
        }
        assert!(
            (19_000..21_000).contains(&counted.draws),
            "{} draws for 10 000 numbers",
            counted.draws
        );
    }

    #[test]
    fn below_is_uniform() {
        // 600 000 draws below 6: 100 000 expected of each. The standard
        // deviation is 289, so 1 500 is more than five of them.
        let mut rng = SplitMix64::new(2026);
        let mut counts = [0u32; 6];
        for _ in 0..600_000 {
            counts[rng.below(6) as usize] += 1;
        }
        for (value, &count) in counts.iter().enumerate() {
            assert!(count.abs_diff(100_000) < 1_500, "{value}: {count}");
        }
        // And for a range that plain reduction would visibly skew:
        // three quarters of 2⁶⁴. Reduced modulo it, the lowest third
        // of the range would come up twice as often as the rest.
        let n = 3u64 << 62;
        let mut low = 0u32;
        for _ in 0..300_000 {
            low += u32::from(rng.below(n) < n / 3);
        }
        assert!(low.abs_diff(100_000) < 1_500, "{low} in the lowest third");
    }

    #[test]
    fn shuffle_is_fisher_yates() {
        // The swaps, worked by hand: for four items the picks are
        // below 4, below 3 and below 2, from the last item down.
        let mut items = ['a', 'b', 'c', 'd'];
        // Raw outputs that reduce to 1, 0 and 1 (none is rejected).
        let mut rng = Scripted(vec![5, 3, 3].into_iter());
        rng.shuffle(&mut items);
        // d and b change places, then c and a, then the item at index
        // 1 stays where it is.
        assert_eq!(items, ['c', 'd', 'a', 'b']);
        // Nothing to shuffle: nothing is drawn.
        let mut rng = Scripted(Vec::new().into_iter());
        rng.shuffle(&mut [0u8; 0]);
        rng.shuffle(&mut [1u8]);
    }

    #[test]
    fn shuffle_keeps_the_items_and_is_repeatable() {
        let original: Vec<u32> = (0..500).collect();
        let shuffled = |seed: u64| {
            let mut items = original.clone();
            SplitMix64::new(seed).shuffle(&mut items);
            items
        };
        let once = shuffled(9);
        assert_eq!(once, shuffled(9));
        assert_ne!(once, shuffled(10));
        assert_ne!(once, original);
        let mut sorted = once;
        sorted.sort_unstable();
        assert_eq!(sorted, original);
    }

    #[test]
    fn every_order_of_a_shuffle_is_equally_likely() {
        // The 24 orders of four items, 240 000 shuffles: 10 000
        // expected of each, standard deviation 98.
        let mut rng = SplitMix64::new(4);
        let mut counts = std::collections::BTreeMap::new();
        for _ in 0..240_000 {
            let mut items = [0u8, 1, 2, 3];
            rng.shuffle(&mut items);
            *counts.entry(items).or_insert(0u32) += 1;
        }
        assert_eq!(counts.len(), 24);
        for (order, count) in counts {
            assert!(count.abs_diff(10_000) < 500, "{order:?}: {count}");
        }
    }

    #[test]
    fn derived_seeds_are_pinned_and_differ_by_label_and_seed() {
        // Pinned: a replay of an old run must derive the same streams.
        assert_eq!(derive_seed(0, ""), 0xD84D_1F8E_A453_246E);
        assert_eq!(derive_seed(42, "tie-shuffle"), 0x8157_E0F6_3429_29A4);
        assert_eq!(
            derive_seed(42, "tie-shuffle"),
            derive_seed(42, "tie-shuffle")
        );

        let labels = [
            "",
            "a",
            "b",
            "ab",
            "ba",
            "tie-shuffle",
            "placement",
            "Placement",
        ];
        let mut seen = std::collections::BTreeSet::new();
        for seed in [0, 1, 2, 42, u64::MAX] {
            for label in labels {
                assert!(seen.insert(derive_seed(seed, label)), "{seed} {label:?}");
            }
        }
        // For one label, different seeds never share a stream.
        let mut seeds = std::collections::BTreeSet::new();
        for seed in 0..10_000u64 {
            assert!(seeds.insert(derive_seed(seed, "tie-shuffle")));
        }
        assert_eq!(
            SplitMix64::for_stream(42, "placement"),
            SplitMix64::new(derive_seed(42, "placement"))
        );
    }

    #[test]
    fn streams_of_neighbouring_seeds_and_labels_are_unrelated() {
        // The first outputs of two streams should differ in about half
        // of their 64 bits. Over 2 000 pairs the mean is 32 with a
        // standard deviation of 0.09.
        let mut bits = 0u32;
        for seed in 0..1_000u64 {
            let a = SplitMix64::for_stream(seed, "a").next_u64();
            let b = SplitMix64::for_stream(seed, "b").next_u64();
            let next = SplitMix64::for_stream(seed + 1, "a").next_u64();
            bits += (a ^ b).count_ones() + (a ^ next).count_ones();
        }
        let mean = f64::from(bits) / 2_000.0;
        assert!(
            (31.0..33.0).contains(&mean),
            "{mean} bits differ on average"
        );
    }
}
