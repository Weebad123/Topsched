//! A beam: the best few of the items pushed into it.
//!
//! A [`Beam`] keeps at most `width` items, ordered by a cost and then by a
//! tie-breaking key, lowest first. Pushing into a full beam replaces its
//! worst item, if the new one is better; otherwise the new one is turned
//! away.
//!
//! All the memory a beam ever uses is allocated by [`Beam::new`]. Pushing,
//! clearing and draining allocate nothing, so one beam serves any number
//! of searches.
//!
//! # Order
//!
//! Items are ordered by `(cost, tie)`. Items equal in both keep the order
//! they were pushed in, and a full beam turns away an item equal to its
//! worst: the first of equals wins. With keys that are unique, as domain
//! IDs are, the contents of a beam do not depend on the order of the
//! pushes at all.

/// One item of a beam and what it is ordered by.
#[derive(Clone, Debug)]
struct Entry<T, K> {
    cost: u64,
    tie: K,
    item: T,
}

/// A fixed-capacity container that keeps the best `width` items by
/// `(cost, tie)`, lowest first.
///
/// See the [module documentation](self).
#[derive(Clone, Debug)]
pub struct Beam<T, K = u64> {
    width: usize,
    /// Sorted by `(cost, tie)`; never longer than `width`.
    entries: Vec<Entry<T, K>>,
}

impl<T, K: Ord> Beam<T, K> {
    /// An empty beam that keeps the best `width` items. This is the only
    /// call that allocates: room for `width` items, up front.
    ///
    /// A beam of width zero keeps nothing.
    #[must_use]
    pub fn new(width: usize) -> Self {
        Self {
            width,
            entries: Vec::with_capacity(width),
        }
    }

    /// The most items the beam keeps.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The number of items kept.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the beam holds nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether the beam holds `width` items, so that a push must replace
    /// one or be turned away.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.entries.len() >= self.width
    }

    /// Empties the beam, keeping its memory.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Where an item with these keys would go: after every item that is
    /// no worse.
    fn position(&self, cost: u64, tie: &K) -> usize {
        self.entries
            .partition_point(|entry| (entry.cost, &entry.tie) <= (cost, tie))
    }

    /// Whether [`push`](Self::push) would keep an item with these keys.
    #[must_use]
    pub fn accepts(&self, cost: u64, tie: &K) -> bool {
        self.position(cost, tie) < self.width
    }

    /// Whether the beam holds an item with exactly these keys.
    #[must_use]
    pub fn contains(&self, cost: u64, tie: &K) -> bool {
        let after = self.position(cost, tie);
        after > 0 && {
            let entry = &self.entries[after - 1];
            entry.cost == cost && entry.tie == *tie
        }
    }

    /// Offers `item` to the beam.
    ///
    /// Returns what did not stay: `None` if there was room, the worst item
    /// if `item` replaced it, and `item` itself if the beam is full of
    /// items that are no worse. Does not allocate.
    pub fn push(&mut self, cost: u64, tie: K, item: T) -> Option<T> {
        let position = self.position(cost, &tie);
        if position >= self.width {
            return Some(item);
        }
        let dropped = if self.is_full() {
            self.entries.pop().map(|entry| entry.item)
        } else {
            None
        };
        // The beam now has fewer than `width` items, and room for `width`
        // was set aside at creation: the insert cannot grow the vector.
        self.entries.insert(position, Entry { cost, tie, item });
        dropped
    }

    /// The best item, if any.
    #[must_use]
    pub fn best(&self) -> Option<&T> {
        self.entries.first().map(|entry| &entry.item)
    }

    /// The cost of the worst item kept, if any.
    #[must_use]
    pub fn worst_cost(&self) -> Option<u64> {
        self.entries.last().map(|entry| entry.cost)
    }

    /// The items with their keys, best first.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (u64, &K, &T)> + '_ {
        self.entries
            .iter()
            .map(|entry| (entry.cost, &entry.tie, &entry.item))
    }

    /// Takes the items out, best first, leaving the beam empty and ready
    /// for reuse. Does not allocate. Items the iterator is dropped without
    /// yielding are dropped with it.
    pub fn drain_sorted(&mut self) -> impl ExactSizeIterator<Item = T> + '_ {
        self.entries.drain(..).map(|entry| entry.item)
    }

    /// The items, best first. Does not allocate: the iterator owns the
    /// beam's memory and frees it when dropped.
    pub fn into_sorted(self) -> impl ExactSizeIterator<Item = T> {
        self.entries.into_iter().map(|entry| entry.item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn items<T: Clone, K: Ord>(beam: &Beam<T, K>) -> Vec<T> {
        beam.iter().map(|(_, _, item)| item.clone()).collect()
    }

    #[test]
    fn keeps_the_best_in_order() {
        let mut beam: Beam<&str> = Beam::new(3);
        assert!(beam.is_empty() && !beam.is_full());
        assert_eq!((beam.width(), beam.len()), (3, 0));
        assert_eq!(beam.best(), None);
        assert_eq!(beam.worst_cost(), None);

        assert_eq!(beam.push(50, 0, "fifty"), None);
        assert_eq!(beam.push(10, 0, "ten"), None);
        assert_eq!(beam.push(30, 0, "thirty"), None);
        assert!(beam.is_full());
        assert_eq!(items(&beam), ["ten", "thirty", "fifty"]);
        assert_eq!(beam.best(), Some(&"ten"));
        assert_eq!(beam.worst_cost(), Some(50));

        // A better item replaces the worst, which is handed back.
        assert_eq!(beam.push(20, 0, "twenty"), Some("fifty"));
        assert_eq!(items(&beam), ["ten", "twenty", "thirty"]);
        // A worse one is turned away.
        assert_eq!(beam.push(40, 0, "forty"), Some("forty"));
        assert_eq!(items(&beam), ["ten", "twenty", "thirty"]);
        assert_eq!(beam.len(), 3);

        assert_eq!(
            beam.into_sorted().collect::<Vec<_>>(),
            ["ten", "twenty", "thirty"]
        );
    }

    #[test]
    fn ties_are_broken_by_the_key_and_then_by_arrival() {
        let mut beam: Beam<&str, u32> = Beam::new(3);
        beam.push(7, 9, "nine");
        beam.push(7, 2, "two");
        beam.push(7, 5, "five");
        assert_eq!(items(&beam), ["two", "five", "nine"]);
        // Equal cost, lower key: in, and the highest key goes.
        assert_eq!(beam.push(7, 1, "one"), Some("nine"));
        // Equal in both to the worst: the first of equals stays.
        assert_eq!(beam.push(7, 5, "five again"), Some("five again"));
        assert_eq!(items(&beam), ["one", "two", "five"]);
        // Equal in both to an item that is not the worst: kept, after it.
        assert_eq!(beam.push(7, 1, "one again"), Some("five"));
        assert_eq!(items(&beam), ["one", "one again", "two"]);
    }

    #[test]
    fn accepts_and_contains_agree_with_push() {
        let mut beam: Beam<u32, u32> = Beam::new(2);
        assert!(beam.accepts(u64::MAX, &u32::MAX));
        beam.push(5, 1, 0);
        beam.push(9, 1, 0);
        assert!(beam.contains(5, &1) && beam.contains(9, &1));
        assert!(!beam.contains(5, &2) && !beam.contains(6, &1));
        for (cost, tie, kept) in [(4, 0, true), (9, 0, true), (9, 1, false), (9, 2, false)] {
            assert_eq!(beam.accepts(cost, &tie), kept, "({cost}, {tie})");
            let mut copy = beam.clone();
            assert_eq!(copy.push(cost, tie, 7) != Some(7), kept, "({cost}, {tie})");
        }
    }

    #[test]
    fn a_beam_of_width_zero_keeps_nothing() {
        let mut beam: Beam<u32> = Beam::new(0);
        assert!(beam.is_full() && beam.is_empty());
        assert!(!beam.accepts(0, &0));
        assert_eq!(beam.push(0, 0, 1), Some(1));
        assert_eq!(beam.len(), 0);
        assert_eq!(beam.into_sorted().count(), 0);
    }

    #[test]
    fn the_result_does_not_depend_on_push_order_when_keys_are_unique() {
        // 40 items with distinct (cost, key); every rotation of the push
        // order must leave the same eight.
        let all: Vec<(u64, u32)> = (0..40u32).map(|i| (u64::from(i * 7 % 10), i)).collect();
        let mut expected = all.clone();
        expected.sort_unstable();
        expected.truncate(8);
        for start in 0..all.len() {
            let mut beam: Beam<(u64, u32), u32> = Beam::new(8);
            for step in 0..all.len() {
                let (cost, key) = all[(start + step) % all.len()];
                beam.push(cost, key, (cost, key));
            }
            assert_eq!(items(&beam), expected, "rotation {start}");
        }
    }

    #[test]
    fn clearing_and_draining_keep_the_memory() {
        let mut beam: Beam<u32> = Beam::new(4);
        let capacity = beam.entries.capacity();
        for round in 0..3u32 {
            for i in 0..10u32 {
                beam.push(u64::from((i * 3 + round) % 10), u64::from(i), i);
            }
            assert_eq!(beam.len(), 4);
            if round == 1 {
                beam.clear();
            } else {
                let drained: Vec<u32> = beam.drain_sorted().collect();
                assert_eq!(drained.len(), 4);
            }
            assert!(beam.is_empty());
            assert_eq!(beam.entries.capacity(), capacity);
        }
    }
}
