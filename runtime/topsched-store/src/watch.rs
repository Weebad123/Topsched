//! Prefix watches.
//!
//! A watch follows every key under a prefix. What happens to those keys
//! reaches it as a stream of [`WatchResponse`]s, one per transaction
//! that touched them, in revision order, each holding all the
//! transaction's [`WatchEvent`]s under the prefix, in the order the
//! transaction made them.
//!
//! A watch starts at a revision. The backend first replays what
//! happened from that revision on, from its history, and then passes on
//! what happens live. [`WatchHub`] is the live half, shared by every
//! backend: the backend registers a watcher with its replay as the
//! backlog, and then hands the hub the events of every transaction it
//! commits.
//!
//! # Falling behind
//!
//! Each watcher has a bounded channel. A watcher whose channel is full
//! when the next response is due is closed: its last message is
//! [`StoreError::Compacted`] whose `requested` is the revision to watch
//! again from. Nothing was lost; a new watch from that revision replays
//! the rest, from history, unless it has been compacted meanwhile.
//!
//! A progress notification is different. It carries nothing a watcher
//! needs, so a full channel just goes without it.
//!
//! # Concurrency
//!
//! The hub takes `&mut self` and holds no lock of its own; a backend
//! keeps it behind one. Two things are then the backend's to see to,
//! and [`memory`](crate::memory#locking) says how both backends do:
//!
//! * revisions are dispatched in the order they were made, since a
//!   watcher that has been sent a revision takes an older one for a
//!   repeat and drops it;
//! * a watcher is registered with a backlog that ends exactly where
//!   live dispatch begins, so that no revision falls between the two.
//!
//! Each watcher remembers the next revision it expects and ignores
//! anything older, so a revision is never delivered twice.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::{KeyValue, Result, Revision, StoreError};

/// What happened to a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EventKind {
    /// The key was created or given a new value.
    Put,
    /// The key was deleted: by a transaction, or because its lease
    /// ended.
    Delete,
}

/// One change to one key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchEvent {
    /// Whether the key was put or deleted.
    pub kind: EventKind,
    /// For a put, the key as it now is. For a delete, the key with an
    /// empty value, `mod_revision` the revision of the delete, and
    /// `create_revision` zero, `version` zero and no lease, as for a
    /// key that does not exist.
    pub kv: KeyValue,
    /// The key as it was before, if it existed.
    pub prev: Option<KeyValue>,
}

impl WatchEvent {
    /// The key the event is about.
    #[must_use]
    pub fn key(&self) -> &[u8] {
        &self.kv.key
    }

    /// The event of deleting `prev` at `revision`.
    #[must_use]
    pub fn deleted(prev: KeyValue, revision: Revision) -> Self {
        Self {
            kind: EventKind::Delete,
            kv: KeyValue {
                key: prev.key.clone(),
                value: Vec::new(),
                create_revision: Revision::ZERO,
                mod_revision: revision,
                version: 0,
                lease: None,
            },
            prev: Some(prev),
        }
    }
}

/// What a watcher receives: the events of one revision under its
/// prefix, or word that the store has reached a revision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchResponse {
    /// The revision of the transaction the events are from; for a
    /// progress notification, the store's revision.
    pub revision: Revision,
    /// The transaction's events under the watcher's prefix, in the
    /// order it made them. Never empty, except in a progress
    /// notification.
    pub events: Vec<WatchEvent>,
    /// Whether this is a progress notification: nothing happened under
    /// the prefix that the watcher has not been told of, up to and
    /// including `revision`.
    pub progress: bool,
}

impl WatchResponse {
    /// The events of one revision.
    #[must_use]
    pub fn events(revision: Revision, events: Vec<WatchEvent>) -> Self {
        Self {
            revision,
            events,
            progress: false,
        }
    }

    /// A progress notification at `revision`.
    #[must_use]
    pub fn progress(revision: Revision) -> Self {
        Self {
            revision,
            events: Vec::new(),
            progress: true,
        }
    }
}

/// The ID of a watch, unique within the hub that made it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct WatchId(u64);

impl WatchId {
    /// Returns the raw value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for WatchId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

/// The watches whose streams have been dropped, for the hub to let go.
///
/// A stream reports its own drop here, so that the hub need not look at
/// every watcher on every dispatch to find the gone ones.
#[derive(Debug, Default)]
struct Dropped {
    any: AtomicBool,
    ids: Mutex<Vec<WatchId>>,
}

impl Dropped {
    fn report(&self, id: WatchId) {
        if let Ok(mut ids) = self.ids.lock() {
            ids.push(id);
            self.any.store(true, Ordering::Release);
        }
    }

    fn take(&self) -> Vec<WatchId> {
        if !self.any.swap(false, Ordering::Acquire) {
            return Vec::new();
        }
        self.ids
            .lock()
            .map(|mut ids| std::mem::take(&mut *ids))
            .unwrap_or_default()
    }
}

/// The receiving end of a watch.
///
/// Yields responses in revision order. An `Err` is the last item: the
/// watch has been closed, and the stream ends after it. The stream also
/// ends, without an error, when the store is dropped.
///
/// Dropping the stream ends the watch; the hub lets it go on its next
/// dispatch.
#[derive(Debug)]
pub struct WatchStream {
    id: WatchId,
    rx: mpsc::Receiver<Result<WatchResponse>>,
    dropped: Arc<Dropped>,
}

impl Drop for WatchStream {
    fn drop(&mut self) {
        self.dropped.report(self.id);
    }
}

impl WatchStream {
    /// The watch's ID.
    #[must_use]
    pub fn id(&self) -> WatchId {
        self.id
    }

    /// The next response, waiting for it if there is none yet. `None`
    /// once the stream has ended.
    pub async fn next(&mut self) -> Option<Result<WatchResponse>> {
        self.rx.recv().await
    }

    /// The next response if one is waiting, without waiting. `None`
    /// both when nothing is waiting and when the stream has ended.
    pub fn try_next(&mut self) -> Option<Result<WatchResponse>> {
        self.rx.try_recv().ok()
    }
}

/// The capacity of a watcher's channel unless the hub is told
/// otherwise: the responses that may wait for a watcher to read them.
pub const DEFAULT_WATCH_CAPACITY: usize = 1_024;

/// The largest capacity a hub accepts.
pub const MAX_WATCH_CAPACITY: usize = 1 << 20;

/// One registered watcher.
#[derive(Debug)]
struct Watcher {
    tx: mpsc::Sender<Result<WatchResponse>>,
    /// The first revision the watcher has not been sent.
    next: Revision,
}

/// What became of a send.
enum Sent {
    /// The response is in the channel.
    Delivered,
    /// The channel was full; the watcher has been told to watch again
    /// and must be dropped.
    Overflowed,
    /// The receiver is gone; the watcher must be dropped.
    Gone,
}

impl Watcher {
    /// Whether the channel has room for a response besides the slot
    /// kept for the message that closes the watch.
    fn has_room(&self) -> bool {
        self.tx.capacity() > 1
    }

    fn send(&mut self, response: WatchResponse) -> Sent {
        if self.tx.is_closed() {
            return Sent::Gone;
        }
        if !self.has_room() {
            // The kept slot is free: only the hub sends, and it sends
            // into it only here and in `close_all`, each time last.
            let _ = self.tx.try_send(Err(StoreError::Compacted {
                requested: self.next,
                compacted: response.revision,
            }));
            return Sent::Overflowed;
        }
        let revision = response.revision;
        match self.tx.try_send(Ok(response)) {
            Ok(()) => {
                self.next = self.next.max(after(revision));
                Sent::Delivered
            }
            Err(mpsc::error::TrySendError::Closed(_)) => Sent::Gone,
            Err(mpsc::error::TrySendError::Full(_)) => Sent::Overflowed,
        }
    }
}

/// The revision after `revision`, or `revision` itself at the very end.
fn after(revision: Revision) -> Revision {
    revision.checked_next().unwrap_or(revision)
}

/// The live half of every watch. See the [module documentation](self).
///
/// Watchers are kept by prefix. To find the watchers of a key, the hub
/// looks the key's own prefixes up in that map, one for each length at
/// which some watcher's prefix ends, so dispatching costs a few map
/// lookups per event, and a send per watcher reached, however many
/// watchers there are.
#[derive(Debug)]
pub struct WatchHub {
    capacity: usize,
    next_id: u64,
    by_prefix: BTreeMap<Vec<u8>, BTreeMap<WatchId, Watcher>>,
    /// Per prefix length, how many entries of `by_prefix` have it.
    lengths: BTreeMap<usize, usize>,
    /// The prefix of every watcher, by ID.
    prefixes: BTreeMap<WatchId, Vec<u8>>,
    dropped: Arc<Dropped>,
}

/// Something on its way to the watchers.
#[derive(Debug)]
enum Outgoing {
    /// The events of a revision.
    Events(Revision, Vec<WatchEvent>),
    /// Word that the store has reached a revision.
    Progress(Revision),
}

/// A [`WatchHub`] with a queue in front of it, which is how a backend
/// keeps its fan-out off the lock its readers need and still delivers
/// revisions in the order they were made.
///
/// A writer [queues](Self::queue_events) what it changed while it still
/// holds the lock that put its change in order, which costs it a push;
/// it gives the lock up and then [delivers](Self::deliver). Delivery
/// takes the queue in order under the hub's lock, so whichever writer
/// gets there first sends everything queued so far, its own or not,
/// and no writer returns before its own has been sent.
#[derive(Debug)]
pub(crate) struct Outbox {
    pending: Mutex<VecDeque<Outgoing>>,
    hub: Mutex<WatchHub>,
}

impl Outbox {
    pub(crate) fn new(hub: WatchHub) -> Self {
        Self {
            pending: Mutex::new(VecDeque::new()),
            hub: Mutex::new(hub),
        }
    }

    /// The hub, to register a watcher with. Neither the hub nor the
    /// queue holds an invariant a panic could break halfway that the
    /// next dispatch does not put right, so a poisoned lock is used all
    /// the same.
    pub(crate) fn hub(&self) -> MutexGuard<'_, WatchHub> {
        self.hub.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn queue(&self, outgoing: Outgoing) {
        self.pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(outgoing);
    }

    /// Queues the events of `revision`, if there are any. To be called
    /// under the lock that orders the store's writes.
    pub(crate) fn queue_events(&self, revision: Revision, events: Vec<WatchEvent>) {
        if !events.is_empty() {
            self.queue(Outgoing::Events(revision, events));
        }
    }

    /// Queues a progress notification at `revision`, the store's
    /// revision. To be called under the same lock, so that it follows
    /// the events of every revision up to that one.
    pub(crate) fn queue_progress(&self, revision: Revision) {
        self.queue(Outgoing::Progress(revision));
    }

    /// Sends everything queued, in the order it was queued. To be
    /// called once the lock has been given up. When it returns, all
    /// that was queued before the call has been sent.
    pub(crate) fn deliver(&self) {
        let mut hub = self.hub();
        loop {
            // The queue's lock is held for the pop alone, not while the
            // hub fans the item out.
            let next = self
                .pending
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_front();
            match next {
                Some(Outgoing::Events(revision, events)) => hub.dispatch(revision, &events),
                Some(Outgoing::Progress(revision)) => hub.progress(revision),
                None => break,
            }
        }
    }
}

impl Default for WatchHub {
    fn default() -> Self {
        Self {
            capacity: DEFAULT_WATCH_CAPACITY,
            next_id: 1,
            by_prefix: BTreeMap::new(),
            lengths: BTreeMap::new(),
            prefixes: BTreeMap::new(),
            dropped: Arc::default(),
        }
    }
}

impl WatchHub {
    /// A hub whose watchers each have room for `capacity` responses.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::InvalidArgument`] unless `capacity` is
    /// from 1 to [`MAX_WATCH_CAPACITY`].
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 || capacity > MAX_WATCH_CAPACITY {
            return Err(StoreError::InvalidArgument(format!(
                "the watch capacity must be from 1 to {MAX_WATCH_CAPACITY}, got {capacity}"
            )));
        }
        Ok(Self {
            capacity,
            ..Self::default()
        })
    }

    /// The responses that may wait for each watcher.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// How many watchers are registered. A watcher whose stream was
    /// dropped counts until the next dispatch.
    #[must_use]
    pub fn len(&self) -> usize {
        self.prefixes.len()
    }

    /// Whether no watcher is registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_prefix.is_empty()
    }

    /// Registers a watcher of every key under `prefix`, from
    /// `start_revision` on.
    ///
    /// `backlog` is what happened under the prefix from
    /// `start_revision` up to the store's revision, as read from its
    /// history, in revision order. It is sent first. The watcher's
    /// channel holds the backlog and [`capacity`](Self::capacity)
    /// responses more, so a watcher that has read its backlog may fall
    /// further behind than one that had none.
    /// After it, the watcher receives what [`dispatch`](Self::dispatch)
    /// hands it, from the revision after the last of the backlog, or
    /// from `start_revision` if that is later.
    pub fn register(
        &mut self,
        prefix: Vec<u8>,
        start_revision: Revision,
        backlog: Vec<WatchResponse>,
    ) -> WatchStream {
        let id = WatchId(self.next_id);
        self.next_id += 1;
        // Room for the backlog, the live responses and the slot kept
        // for the message that closes the watch.
        let (tx, rx) = mpsc::channel(
            backlog
                .len()
                .saturating_add(self.capacity)
                .saturating_add(1),
        );
        let mut next = start_revision;
        for response in backlog {
            next = next.max(after(response.revision));
            // Cannot fail: the channel has room and the receiver is here.
            let _ = tx.try_send(Ok(response));
        }
        if !self.by_prefix.contains_key(&prefix) {
            *self.lengths.entry(prefix.len()).or_default() += 1;
        }
        self.prefixes.insert(id, prefix.clone());
        self.by_prefix
            .entry(prefix)
            .or_default()
            .insert(id, Watcher { tx, next });
        WatchStream {
            id,
            rx,
            dropped: Arc::clone(&self.dropped),
        }
    }

    /// Sends every watcher the events of `revision` under its prefix,
    /// as one response, keeping the order of `events`. Watchers with
    /// none are sent nothing, and so are those that have already been
    /// sent `revision`.
    ///
    /// Watchers whose stream has been dropped are removed, and so are
    /// those that had no room: see the
    /// [module documentation](self#falling-behind).
    pub fn dispatch(&mut self, revision: Revision, events: &[WatchEvent]) {
        self.remove_dropped();
        if events.is_empty() || self.by_prefix.is_empty() {
            return;
        }
        // The events of each watched prefix that has any, by index.
        let mut hits: BTreeMap<&[u8], Vec<usize>> = BTreeMap::new();
        for (index, event) in events.iter().enumerate() {
            let key = event.key();
            for &len in self.lengths.keys() {
                if len > key.len() {
                    break;
                }
                if let Some((prefix, _)) = self.by_prefix.get_key_value(&key[..len]) {
                    hits.entry(prefix.as_slice()).or_default().push(index);
                }
            }
        }
        let hits: Vec<(Vec<u8>, Vec<usize>)> = hits
            .into_iter()
            .map(|(prefix, indices)| (prefix.to_vec(), indices))
            .collect();
        for (prefix, indices) in hits {
            let response = WatchResponse::events(
                revision,
                indices.iter().map(|&i| events[i].clone()).collect(),
            );
            self.send_to(&prefix, |watcher| {
                (watcher.next <= revision).then(|| response.clone())
            });
        }
    }

    /// Tells every watcher that the store is at `revision`, and that
    /// nothing it has not been sent happened under its prefix up to
    /// then. A watcher with no room goes without.
    pub fn progress(&mut self, revision: Revision) {
        self.remove_dropped();
        let prefixes: Vec<Vec<u8>> = self.by_prefix.keys().cloned().collect();
        for prefix in prefixes {
            self.send_to(&prefix, |watcher| {
                watcher
                    .has_room()
                    .then(|| WatchResponse::progress(revision))
            });
        }
    }

    /// Closes every watch with [`StoreError::WatchClosed`], as the
    /// store shuts down.
    pub fn close_all(&mut self) {
        for watcher in self.by_prefix.values().flat_map(BTreeMap::values) {
            let _ = watcher.tx.try_send(Err(StoreError::WatchClosed));
        }
        self.by_prefix.clear();
        self.lengths.clear();
        self.prefixes.clear();
    }

    /// Sends each watcher of `prefix` what `make` gives it, if
    /// anything, and drops those that are gone or overflowed.
    fn send_to(&mut self, prefix: &[u8], mut make: impl FnMut(&Watcher) -> Option<WatchResponse>) {
        let Some(watchers) = self.by_prefix.get_mut(prefix) else {
            return;
        };
        let prefixes = &mut self.prefixes;
        watchers.retain(|id, watcher| {
            let keep = match make(watcher) {
                None => true,
                Some(response) => matches!(watcher.send(response), Sent::Delivered),
            };
            if !keep {
                prefixes.remove(id);
            }
            keep
        });
        if watchers.is_empty() {
            self.remove_prefix(prefix);
        }
    }

    /// Lets go of the watchers whose streams have been dropped.
    fn remove_dropped(&mut self) {
        for id in self.dropped.take() {
            let Some(prefix) = self.prefixes.remove(&id) else {
                continue;
            };
            if let Some(watchers) = self.by_prefix.get_mut(&prefix) {
                watchers.remove(&id);
                if watchers.is_empty() {
                    self.remove_prefix(&prefix);
                }
            }
        }
    }

    fn remove_prefix(&mut self, prefix: &[u8]) {
        if self.by_prefix.remove(prefix).is_some() {
            if let Some(count) = self.lengths.get_mut(&prefix.len()) {
                *count -= 1;
                if *count == 0 {
                    self.lengths.remove(&prefix.len());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LeaseId;

    fn rev(n: u64) -> Revision {
        Revision::new(n)
    }

    fn put(key: &[u8], value: &[u8], revision: u64) -> WatchEvent {
        WatchEvent {
            kind: EventKind::Put,
            kv: KeyValue {
                key: key.to_vec(),
                value: value.to_vec(),
                create_revision: rev(revision),
                mod_revision: rev(revision),
                version: 1,
                lease: None,
            },
            prev: None,
        }
    }

    /// Everything waiting in `stream`, without waiting.
    fn drain(stream: &mut WatchStream) -> Vec<Result<WatchResponse>> {
        std::iter::from_fn(|| stream.try_next()).collect()
    }

    fn keys(response: &WatchResponse) -> Vec<&[u8]> {
        response.events.iter().map(WatchEvent::key).collect()
    }

    #[test]
    fn one_response_per_revision_with_only_the_matching_events_in_order() {
        let mut hub = WatchHub::default();
        let mut queues = hub.register(b"/q/".to_vec(), rev(1), Vec::new());
        let mut all = hub.register(Vec::new(), rev(1), Vec::new());
        let mut nothing = hub.register(b"/z/".to_vec(), rev(1), Vec::new());

        let events = [
            put(b"/q/b", b"1", 1),
            put(b"/w/a", b"1", 1),
            put(b"/q/a", b"1", 1),
        ];
        hub.dispatch(rev(1), &events);

        let got = drain(&mut queues);
        assert_eq!(got.len(), 1);
        let response = got[0].as_ref().unwrap();
        assert_eq!(response.revision, rev(1));
        assert!(!response.progress);
        // Op order, not key order.
        assert_eq!(keys(response), [&b"/q/b"[..], b"/q/a"]);

        let got = drain(&mut all);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].as_ref().unwrap().events, events);

        // A watcher with nothing under its prefix is sent nothing.
        assert!(drain(&mut nothing).is_empty());
    }

    #[test]
    fn prefixes_match_bytes_not_path_segments() {
        let mut hub = WatchHub::default();
        let mut slash = hub.register(b"/a/".to_vec(), rev(1), Vec::new());
        let mut bare = hub.register(b"/a".to_vec(), rev(1), Vec::new());
        let mut exact = hub.register(b"/a/x".to_vec(), rev(1), Vec::new());
        hub.dispatch(
            rev(1),
            &[
                put(b"/a/x", b"", 1),
                put(b"/ab", b"", 1),
                put(b"/a", b"", 1),
            ],
        );
        assert_eq!(keys(drain(&mut slash)[0].as_ref().unwrap()), [&b"/a/x"[..]]);
        assert_eq!(
            keys(drain(&mut bare)[0].as_ref().unwrap()),
            [&b"/a/x"[..], b"/ab", b"/a"]
        );
        assert_eq!(keys(drain(&mut exact)[0].as_ref().unwrap()), [&b"/a/x"[..]]);
    }

    #[test]
    fn watchers_of_one_prefix_each_get_the_response() {
        let mut hub = WatchHub::default();
        let mut streams: Vec<WatchStream> = (0..5)
            .map(|_| hub.register(b"/p/".to_vec(), rev(1), Vec::new()))
            .collect();
        assert_eq!(hub.len(), 5);
        let ids: std::collections::BTreeSet<WatchId> =
            streams.iter().map(WatchStream::id).collect();
        assert_eq!(ids.len(), 5, "every watch has its own ID");
        hub.dispatch(rev(1), &[put(b"/p/1", b"x", 1)]);
        for stream in &mut streams {
            assert_eq!(drain(stream).len(), 1);
        }
    }

    #[test]
    fn the_backlog_comes_first_and_nothing_is_sent_twice() {
        let mut hub = WatchHub::new(4).unwrap();
        let backlog = vec![
            WatchResponse::events(rev(3), vec![put(b"/p/a", b"3", 3)]),
            WatchResponse::events(rev(5), vec![put(b"/p/b", b"5", 5)]),
        ];
        // Larger than the capacity: the channel grows to hold it.
        let many: Vec<WatchResponse> = (10..30)
            .map(|r| WatchResponse::events(rev(r), vec![put(b"/m/a", b"", r)]))
            .collect();
        let mut stream = hub.register(b"/p/".to_vec(), rev(2), backlog.clone());
        let mut big = hub.register(b"/m/".to_vec(), rev(10), many.clone());

        // Revisions the backlog already covered are not sent again.
        hub.dispatch(rev(5), &[put(b"/p/b", b"5", 5)]);
        hub.dispatch(rev(6), &[put(b"/p/c", b"6", 6)]);
        let got: Vec<WatchResponse> = drain(&mut stream).into_iter().map(Result::unwrap).collect();
        let revisions: Vec<u64> = got.iter().map(|r| r.revision.get()).collect();
        assert_eq!(revisions, [3, 5, 6]);
        assert_eq!(got[..2], backlog);

        let got: Vec<WatchResponse> = drain(&mut big).into_iter().map(Result::unwrap).collect();
        assert_eq!(got, many);
    }

    #[test]
    fn a_watch_from_a_future_revision_waits_for_it() {
        let mut hub = WatchHub::default();
        let mut stream = hub.register(b"".to_vec(), rev(10), Vec::new());
        for r in 8..=11 {
            hub.dispatch(rev(r), &[put(b"k", b"", r)]);
        }
        let revisions: Vec<u64> = drain(&mut stream)
            .into_iter()
            .map(|r| r.unwrap().revision.get())
            .collect();
        assert_eq!(revisions, [10, 11]);
    }

    #[test]
    fn a_full_watcher_is_closed_and_told_where_to_resume() {
        let mut hub = WatchHub::new(3).unwrap();
        let mut slow = hub.register(b"/p/".to_vec(), rev(1), Vec::new());
        let mut fast = hub.register(b"/p/".to_vec(), rev(1), Vec::new());
        for r in 1..=5 {
            hub.dispatch(rev(r), &[put(b"/p/k", b"", r)]);
            // The fast one keeps up.
            assert_eq!(drain(&mut fast).len(), 1);
        }
        let got = drain(&mut slow);
        // Three responses fit; the fourth closes the watch.
        assert_eq!(got.len(), 4);
        for (i, response) in got[..3].iter().enumerate() {
            assert_eq!(response.as_ref().unwrap().revision, rev(i as u64 + 1));
        }
        assert_eq!(
            got[3],
            Err(StoreError::Compacted {
                requested: rev(4),
                compacted: rev(4),
            })
        );
        // The stream has ended, and the hub has let the watcher go.
        assert!(slow.try_next().is_none());
        assert_eq!(hub.len(), 1);
        hub.dispatch(rev(6), &[put(b"/p/k", b"", 6)]);
        assert!(slow.try_next().is_none());
        assert_eq!(drain(&mut fast).len(), 1);
    }

    #[tokio::test]
    async fn a_stream_ends_after_its_error() {
        let mut hub = WatchHub::new(1).unwrap();
        let mut stream = hub.register(b"".to_vec(), rev(1), Vec::new());
        hub.dispatch(rev(1), &[put(b"k", b"", 1)]);
        hub.dispatch(rev(2), &[put(b"k", b"", 2)]);
        assert_eq!(stream.next().await.unwrap().unwrap().revision, rev(1));
        assert!(matches!(
            stream.next().await,
            Some(Err(StoreError::Compacted { requested, .. })) if requested == rev(2)
        ));
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn next_waits_for_a_live_response() {
        let mut hub = WatchHub::default();
        let mut stream = hub.register(b"".to_vec(), rev(1), Vec::new());
        let waiting = tokio::spawn(async move { stream.next().await });
        tokio::task::yield_now().await;
        hub.dispatch(rev(1), &[put(b"k", b"v", 1)]);
        let response = waiting.await.unwrap().unwrap().unwrap();
        assert_eq!(response.events[0].kv.value, b"v");
    }

    #[test]
    fn dropped_streams_are_removed_on_the_next_dispatch() {
        let mut hub = WatchHub::default();
        let dropped = hub.register(b"/a/".to_vec(), rev(1), Vec::new());
        let _other = hub.register(b"/abc/".to_vec(), rev(1), Vec::new());
        let gone = hub.register(b"/b/".to_vec(), rev(1), Vec::new());
        drop(dropped);
        drop(gone);
        assert_eq!(hub.len(), 3);
        // Even a dispatch that matches none of them cleans up.
        hub.dispatch(rev(1), &[put(b"/zzz", b"", 1)]);
        assert_eq!(hub.len(), 1);
        assert_eq!(hub.lengths, BTreeMap::from([(5, 1)]));
        hub.dispatch(rev(2), &[]);
        assert_eq!(hub.len(), 1);
    }

    #[test]
    fn progress_reaches_everyone_with_room_and_moves_them_on() {
        let mut hub = WatchHub::new(2).unwrap();
        let mut a = hub.register(b"/a/".to_vec(), rev(1), Vec::new());
        let mut full = hub.register(b"/b/".to_vec(), rev(1), Vec::new());
        hub.dispatch(rev(1), &[put(b"/b/x", b"", 1)]);
        hub.dispatch(rev(2), &[put(b"/b/x", b"", 2)]);
        hub.progress(rev(2));

        let got = drain(&mut a);
        assert_eq!(got, [Ok(WatchResponse::progress(rev(2)))]);
        assert!(got[0].as_ref().unwrap().events.is_empty());
        // The full watcher is not closed by a progress notification.
        assert_eq!(drain(&mut full).len(), 2);
        assert_eq!(hub.len(), 2);

        // Progress moved `a` past revision 2; a late dispatch of an old
        // revision does not reach it.
        hub.dispatch(rev(2), &[put(b"/a/x", b"", 2)]);
        assert!(drain(&mut a).is_empty());
    }

    #[test]
    fn close_all_ends_every_stream_with_watch_closed() {
        let mut hub = WatchHub::new(1).unwrap();
        let mut a = hub.register(b"/a/".to_vec(), rev(1), Vec::new());
        let mut b = hub.register(b"/b/".to_vec(), rev(1), Vec::new());
        // Even a full one: the last slot is kept for this.
        hub.dispatch(rev(1), &[put(b"/b/x", b"", 1)]);
        hub.close_all();
        assert!(hub.is_empty());
        assert_eq!(drain(&mut a), [Err(StoreError::WatchClosed)]);
        let got = drain(&mut b);
        assert_eq!(got.len(), 2);
        assert_eq!(got[1], Err(StoreError::WatchClosed));
    }

    #[test]
    fn the_outbox_delivers_in_the_order_things_were_queued() {
        let outbox = Outbox::new(WatchHub::default());
        let mut stream = outbox.hub().register(Vec::new(), rev(1), Vec::new());
        outbox.queue_events(rev(1), vec![put(b"a", b"", 1)]);
        outbox.queue_events(rev(2), Vec::new()); // nothing to send
        outbox.queue_events(rev(2), vec![put(b"b", b"", 2)]);
        outbox.queue_progress(rev(2));
        outbox.queue_events(rev(3), vec![put(b"c", b"", 3)]);
        assert!(stream.try_next().is_none(), "queued is not sent");
        outbox.deliver();
        let got: Vec<(u64, bool)> = drain(&mut stream)
            .into_iter()
            .map(|response| {
                let response = response.unwrap();
                (response.revision.get(), response.progress)
            })
            .collect();
        assert_eq!(got, [(1, false), (2, false), (2, true), (3, false)]);
        // Nothing queued: nothing to do.
        outbox.deliver();
        assert!(stream.try_next().is_none());
    }

    /// Many writers, each queueing under the lock that orders them and
    /// delivering after it: the watcher gets every revision, in order,
    /// and each writer's own has been sent by the time it is done.
    #[test]
    fn the_outbox_keeps_order_between_threads() {
        const WRITERS: u64 = 8;
        const EACH: u64 = 500;
        let outbox = Outbox::new(WatchHub::new(1 << 16).unwrap());
        let mut stream = outbox.hub().register(Vec::new(), rev(1), Vec::new());
        // The lock that stands for the store's state, and its revision.
        let order = Mutex::new(0u64);
        let delivered = std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..WRITERS {
                scope.spawn(|| {
                    for _ in 0..EACH {
                        let mut revision = order.lock().unwrap();
                        *revision += 1;
                        let mine = *revision;
                        outbox.queue_events(rev(mine), vec![put(b"k", b"", mine)]);
                        drop(revision);
                        outbox.deliver();
                        // Mine is out, whoever sent it.
                        delivered.fetch_max(mine, Ordering::SeqCst);
                    }
                });
            }
        });
        assert_eq!(delivered.load(Ordering::SeqCst), WRITERS * EACH);
        let revisions: Vec<u64> = drain(&mut stream)
            .into_iter()
            .map(|response| response.unwrap().revision.get())
            .collect();
        let expected: Vec<u64> = (1..=WRITERS * EACH).collect();
        assert_eq!(revisions, expected);
    }

    #[test]
    fn the_capacity_is_checked() {
        assert!(WatchHub::new(0).is_err());
        assert!(WatchHub::new(MAX_WATCH_CAPACITY + 1).is_err());
        assert_eq!(
            WatchHub::new(MAX_WATCH_CAPACITY).unwrap().capacity(),
            MAX_WATCH_CAPACITY
        );
        assert_eq!(WatchHub::default().capacity(), DEFAULT_WATCH_CAPACITY);
    }

    #[test]
    fn a_delete_event_has_the_shape_of_a_missing_key() {
        let mut prev = put(b"k", b"v", 3).kv;
        prev.lease = Some(LeaseId::new(2));
        let event = WatchEvent::deleted(prev.clone(), rev(9));
        assert_eq!(event.kind, EventKind::Delete);
        assert_eq!(event.key(), b"k");
        assert!(event.kv.value.is_empty());
        assert_eq!(event.kv.mod_revision, rev(9));
        assert_eq!(
            (event.kv.create_revision, event.kv.version, event.kv.lease),
            (Revision::ZERO, 0, None)
        );
        assert_eq!(event.prev, Some(prev));
    }

    #[test]
    fn responses_are_pinned_in_json() {
        let response = WatchResponse::events(
            rev(4),
            vec![WatchEvent::deleted(put(b"k", b"v", 3).kv, rev(4))],
        );
        assert_eq!(
            serde_json::to_string(&response).unwrap(),
            concat!(
                r#"{"revision":4,"events":[{"kind":"delete","kv":{"key":[107],"value":[],"#,
                r#""create_revision":0,"mod_revision":4,"version":0,"lease":null},"#,
                r#""prev":{"key":[107],"value":[118],"create_revision":3,"mod_revision":3,"#,
                r#""version":1,"lease":null}}],"progress":false}"#
            )
        );
        assert_eq!(
            serde_json::to_string(&WatchResponse::progress(rev(7))).unwrap(),
            r#"{"revision":7,"events":[],"progress":true}"#
        );
    }
}
