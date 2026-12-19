//! The streams of the API: notices and decisions, as they are sent.
//! Shared by gRPC and Server-Sent Events.
//!
//! A [`Feed`] takes everything one of the engine's broadcasts sends,
//! keeps the last of it in a ring and hands it to any number of
//! streams:
//!
//! * [`NoticeFeed`] over
//!   [`EngineHandle::subscribe_notices`](topsched_engine::EngineHandle::subscribe_notices);
//! * [`DecisionFeed`] over
//!   [`EngineHandle::subscribe_decisions`](topsched_engine::EngineHandle::subscribe_decisions).
//!
//! # How a feed works
//!
//! One **feeder** reads the engine's broadcast through one long-lived
//! receiver, gives every event a sequence number, the cycle it is of
//! and the tenant it concerns, and appends it to the **ring**, which
//! holds the last `replay` events. The feeder is a thread of its own,
//! not a task of the runtime: finding an event's tenant reads the
//! store, which may block, and a thread that may block needs no hop to
//! another for every event. It ends when the engine's broadcast does.
//!
//! A stream holds no queue of its own. It is a cursor into the ring: it
//! reads what the ring has after its cursor, a batch at a time, and
//! sleeps until the feeder appends. A thousand idle streams cost the
//! feeder nothing, and a slow one costs the server no memory.
//!
//! # Replay
//!
//! [`Feed::subscribe`] with a cycle starts the stream with the buffered
//! events of that cycle and later ones, and goes on with what is sent
//! from then, with no gap and no repeat between the two.
//!
//! The feed knows its **floor**: the lowest cycle of which it holds
//! every event. It starts at the first cycle the feed saw whole, and
//! rises past a cycle when the ring drops an event of it. A stream asked
//! from a cycle below the floor would miss events, and is refused:
//! [`ApiError::FailedPrecondition`], "requested cycle no longer
//! buffered".
//!
//! # What ends a stream
//!
//! | Cause | The stream ends with |
//! | --- | --- |
//! | The engine stops. | Its end, after everything sent. |
//! | The stream falls more than `stream_buffer` events behind the feed. | [`ApiError::ResourceExhausted`] |
//! | The feed itself fell behind the engine and lost events. | [`ApiError::Unavailable`] |
//! | The server shuts down: [`EventStream::until`]. | [`ApiError::Unavailable`] |
//!
//! Whatever ended it, [`EventStream::resume_cycle`] says where to
//! subscribe again so as to miss nothing: the cycle of the last event
//! the stream got as far as. Events of that cycle it has seen come
//! again; their IDs tell them apart.
//!
//! How far a stream is behind is counted in the events of the feed it
//! has not been handed yet, shown to it or not. A stream that replays
//! is behind by what was sent since it subscribed, and so has to read
//! its replay before as much again has been sent.
//!
//! A stream that ended with an error subscribes again, from the cycle
//! after the last it saw whole.
//!
//! # Tenants
//!
//! Every event is tagged with the tenant it concerns when it enters the
//! ring: the tenant of the workload a notice or a decision is about,
//! read from the store, where what was decided is by then. A caller
//! held to a list of tenants is shown the events of those tenants and
//! no others; events that concern no tenant, such as warnings and
//! decisions about no workload, are shown only to callers held to no
//! list. See [`EventStream::visible_to`].
//!
//! | Event | Concerns |
//! | --- | --- |
//! | `CheckpointRequested` | its workload |
//! | `PreemptRequested` | the victim: who is asked to act |
//! | `ReleaseRequested`, `RebindRequired` | the workload of its allocation |
//! | `ReservationCreated` | the workload of the reservation |
//! | `Warning` | no tenant |
//! | a decision | its workload, if it is about one |

use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use futures_core::Stream;
use tokio::sync::broadcast::error::{RecvError, TryRecvError};
use tokio::sync::{broadcast, watch};

use topsched_engine::topsched_core::prelude::{DecisionRecord, Notice};
use topsched_engine::topsched_store::codec::{AnyCodec, Codec, SCHEMA_V1};
use topsched_engine::topsched_store::keys::Key;
use topsched_engine::topsched_store::KvStore;
use topsched_engine::{NoticeId, Shutdown, WorkloadRecord};
use topsched_model::allocation::Allocation;
use topsched_model::ids::{AllocationId, ReservationId, TenantId, WorkloadId};
use topsched_model::reservation::Reservation;

use crate::auth::{Operation, Principal};
use crate::errors::ApiError;
use crate::service::Caller;
use crate::state::ApiState;

/// The message of a replay from a cycle the feed no longer holds whole.
pub const NOT_BUFFERED: &str = "requested cycle no longer buffered";

/// The message a stream ends with when its server shuts down.
pub const SHUTTING_DOWN: &str = "the server is shutting down; subscribe again";

/// The most events the feeder takes in, or a stream takes out, at once.
const BATCH: usize = 256;

// ---------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------

/// What the feed knows of an event beside the event itself.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tag {
    /// The cycle that decided it.
    pub cycle: u64,
    /// The tenant it concerns, if it concerns one.
    pub tenant: Option<TenantId>,
}

/// One event of a feed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event<T> {
    /// Its number in the feed, from zero: one higher than the event
    /// before it.
    pub seq: u64,
    /// The cycle that decided it.
    pub cycle: u64,
    /// The tenant it concerns, if it concerns one.
    pub tenant: Option<TenantId>,
    /// The event.
    pub item: T,
}

/// Says which cycle an event is of and which tenant it concerns. Called
/// on the feeder's own thread: it may read the store.
pub type Tagger<T> = Arc<dyn Fn(&T) -> Tag + Send + Sync>;

/// The sizes of a feed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeedOptions {
    /// How many events the ring holds for replay. At least
    /// `stream_buffer`: a stream is never cut off for an event the ring
    /// dropped before the stream was allowed to fall that far behind.
    pub replay: usize,
    /// How many events a stream may fall behind.
    pub stream_buffer: usize,
    /// The first cycle the feed sees whole: its floor to begin with.
    pub from_cycle: u64,
}

/// A feed at a glance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeedStats {
    /// How many events the feed has taken in since it started.
    pub received: u64,
    /// How many of them the ring holds.
    pub buffered: usize,
    /// The lowest cycle the feed can replay from; `None` while it can
    /// replay from none, after it lost events and before the next one.
    pub floor: Option<u64>,
    /// How many times the feed fell behind the engine and lost events.
    pub gaps: u64,
    /// Whether the engine's broadcast has ended.
    pub closed: bool,
}

struct Ring<T> {
    events: VecDeque<Arc<Event<T>>>,
    capacity: usize,
    /// The sequence number of the next event.
    head: u64,
    /// The lowest cycle of which every event is in `events`.
    floor: u64,
    /// The feed lost events, and has taken in none since: it cannot
    /// say yet from which cycle on it is whole again.
    after_gap: bool,
    gaps: u64,
    closed: bool,
}

struct Shared<T> {
    ring: Mutex<Ring<T>>,
    /// Bumped whenever the ring changes: what streams sleep on.
    version: watch::Sender<u64>,
    stream_buffer: u64,
}

impl<T> Shared<T> {
    fn ring(&self) -> std::sync::MutexGuard<'_, Ring<T>> {
        self.ring.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn changed(&self) {
        self.version
            .send_modify(|version| *version = version.wrapping_add(1));
    }

    fn push(&self, batch: Vec<(Tag, T)>) {
        if batch.is_empty() {
            return;
        }
        {
            let mut ring = self.ring();
            for (tag, item) in batch {
                if ring.after_gap {
                    // Events of this cycle may be among those lost.
                    ring.floor = ring.floor.max(tag.cycle.saturating_add(1));
                    ring.after_gap = false;
                }
                let seq = ring.head;
                ring.head += 1;
                ring.events.push_back(Arc::new(Event {
                    seq,
                    cycle: tag.cycle,
                    tenant: tag.tenant,
                    item,
                }));
                if ring.events.len() > ring.capacity {
                    if let Some(dropped) = ring.events.pop_front() {
                        ring.floor = ring.floor.max(dropped.cycle.saturating_add(1));
                    }
                }
            }
        }
        self.changed();
    }

    fn gap(&self, lost: u64) {
        tracing::warn!(
            lost,
            "a feed fell behind the engine's broadcast and lost events; its streams are ended"
        );
        {
            let mut ring = self.ring();
            ring.gaps += 1;
            ring.after_gap = true;
        }
        self.changed();
    }

    fn close(&self) {
        self.ring().closed = true;
        self.changed();
    }
}

/// Everything one broadcast of the engine sends, buffered for replay
/// and handed to any number of streams. See the
/// [module documentation](self). Clones are the same feed.
pub struct Feed<T> {
    shared: Arc<Shared<T>>,
}

impl<T> Clone for Feed<T> {
    fn clone(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<T> fmt::Debug for Feed<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Feed")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl<T> Feed<T> {
    /// The feed at a glance.
    #[must_use]
    pub fn stats(&self) -> FeedStats {
        let ring = self.shared.ring();
        FeedStats {
            received: ring.head,
            buffered: ring.events.len(),
            floor: (!ring.after_gap).then_some(ring.floor),
            gaps: ring.gaps,
            closed: ring.closed,
        }
    }

    /// How many events a stream of this feed may fall behind.
    #[must_use]
    pub fn stream_buffer(&self) -> u64 {
        self.shared.stream_buffer
    }
}

impl<T: Clone + Send + Sync + 'static> Feed<T> {
    /// A feed of everything `source` receives from now on, tagged by
    /// `tagger`. Starts the feeder's thread, which ends when the
    /// broadcast does.
    ///
    /// # Errors
    ///
    /// If the thread cannot be started.
    pub fn spawn(
        source: broadcast::Receiver<T>,
        tagger: Tagger<T>,
        options: FeedOptions,
    ) -> std::io::Result<Self> {
        let stream_buffer = options.stream_buffer.max(1);
        let (version, _) = watch::channel(0);
        let shared = Arc::new(Shared {
            ring: Mutex::new(Ring {
                events: VecDeque::new(),
                capacity: options.replay.max(stream_buffer),
                head: 0,
                floor: options.from_cycle,
                after_gap: false,
                gaps: 0,
                closed: false,
            }),
            version,
            stream_buffer: stream_buffer as u64,
        });
        let ring = Arc::downgrade(&shared);
        std::thread::Builder::new()
            .name("topsched-api-feed".to_owned())
            .spawn(move || feed(source, &ring, &tagger))?;
        Ok(Self { shared })
    }

    /// A stream of the feed's events: with `from_cycle`, the buffered
    /// events of that cycle and later ones first, and then, as without,
    /// what is sent from now on. Events of cycles before `from_cycle`
    /// are left out later too.
    ///
    /// # Errors
    ///
    /// [`ApiError::FailedPrecondition`], "requested cycle no longer
    /// buffered", if the feed does not hold every event of `from_cycle`
    /// and the cycles after it.
    pub fn subscribe(&self, from_cycle: Option<u64>) -> Result<EventStream<T>, ApiError> {
        let ring = self.shared.ring();
        let replay: VecDeque<Arc<Event<T>>> = match from_cycle {
            None => VecDeque::new(),
            Some(cycle) => {
                if ring.after_gap || cycle < ring.floor {
                    return Err(ApiError::failed_precondition(NOT_BUFFERED));
                }
                ring.events
                    .iter()
                    .filter(|event| event.cycle >= cycle)
                    .cloned()
                    .collect()
            }
        };
        Ok(EventStream {
            // Taken under the ring's lock: what the replay holds ends
            // where the cursor begins.
            cursor: ring.head,
            gaps: ring.gaps,
            changes: self.shared.version.subscribe(),
            shared: Arc::clone(&self.shared),
            // With nothing asked for, what comes next is of the cycle of
            // the last event sent, or a later one.
            resume: from_cycle
                .or_else(|| ring.events.back().map(|event| event.cycle))
                .unwrap_or(ring.floor),
            pending: replay,
            from_cycle,
            tenants: None,
            only: None,
            stop: None,
            done: false,
        })
    }
}

/// The feeder: everything `source` receives goes into the ring, in
/// order. Runs on a thread of its own, until the broadcast ends.
fn feed<T: Clone + Send + Sync + 'static>(
    mut source: broadcast::Receiver<T>,
    shared: &Weak<Shared<T>>,
    tagger: &Tagger<T>,
) {
    loop {
        let first = match source.blocking_recv() {
            Ok(item) => item,
            Err(RecvError::Lagged(lost)) => {
                let Some(shared) = shared.upgrade() else {
                    return;
                };
                shared.gap(lost);
                continue;
            }
            Err(RecvError::Closed) => break,
        };
        // Whatever else has arrived goes in with it: one lock of the
        // ring and one wake of the streams for all of it.
        let mut batch = vec![(tagger(&first), first)];
        let (mut lost, mut closed) = (0, false);
        while batch.len() < BATCH {
            match source.try_recv() {
                Ok(item) => batch.push((tagger(&item), item)),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Lagged(missed)) => {
                    lost = missed;
                    break;
                }
                Err(TryRecvError::Closed) => {
                    closed = true;
                    break;
                }
            }
        }
        // Nobody holds the feed any more: nothing to feed.
        let Some(shared) = shared.upgrade() else {
            return;
        };
        shared.push(batch);
        if lost > 0 {
            shared.gap(lost);
        }
        if closed {
            break;
        }
    }
    if let Some(shared) = shared.upgrade() {
        shared.close();
    }
}

// ---------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------

/// What a stream of events is boxed as, for a transport to send.
pub type BoxEventStream<T> =
    Pin<Box<dyn Stream<Item = Result<Arc<Event<T>>, ApiError>> + Send + 'static>>;

/// Says which events a stream shows, beside what its caller may see.
type Keep<T> = Box<dyn Fn(&T) -> bool + Send + Sync>;

/// One reader of a [`Feed`]. See the [module documentation](self).
pub struct EventStream<T> {
    shared: Arc<Shared<T>>,
    changes: watch::Receiver<u64>,
    /// The sequence number of the next event to take from the ring.
    cursor: u64,
    /// The feed's gaps when the stream subscribed.
    gaps: u64,
    /// Taken from the ring, or replayed, and not yet handed out.
    pending: VecDeque<Arc<Event<T>>>,
    from_cycle: Option<u64>,
    tenants: Option<BTreeSet<TenantId>>,
    only: Option<Keep<T>>,
    /// Ends the stream, with an error, when triggered.
    stop: Option<Shutdown>,
    /// The cycle of the last event the stream got as far as, shown or
    /// not; before the first, the cycle it began at.
    resume: u64,
    done: bool,
}

impl<T> fmt::Debug for EventStream<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventStream")
            .field("cursor", &self.cursor)
            .field("pending", &self.pending.len())
            .field("from_cycle", &self.from_cycle)
            .field("tenants", &self.tenants)
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

enum Refill {
    Took,
    Wait,
    End,
}

impl<T: Send + Sync + 'static> EventStream<T> {
    /// The same stream, showing only what `principal` may see: for a
    /// principal held to a list of tenants, the events that concern one
    /// of them; for any other, everything.
    #[must_use]
    pub fn visible_to(mut self, principal: &Principal) -> Self {
        self.tenants = principal.tenants.clone();
        self
    }

    /// The same stream, ended with [`ApiError::Unavailable`] as soon
    /// as `stop` is triggered, whatever it still had to show: for a
    /// server that shuts down.
    #[must_use]
    pub fn until(mut self, stop: Shutdown) -> Self {
        self.stop = Some(stop);
        self
    }

    /// The cycle to subscribe again from so as to miss nothing: that of
    /// the last event the stream got as far as, or the one it began at
    /// if it got to none. Events of that cycle the stream has shown
    /// come again.
    #[must_use]
    pub fn resume_cycle(&self) -> u64 {
        self.resume
    }

    fn stopped(&self) -> bool {
        self.stop.as_ref().is_some_and(Shutdown::is_triggered)
    }

    /// The same stream, showing only the events `keep` says to.
    #[must_use]
    pub fn only(mut self, keep: impl Fn(&T) -> bool + Send + Sync + 'static) -> Self {
        self.only = Some(Box::new(keep));
        self
    }

    fn shows(&self, event: &Event<T>) -> bool {
        self.from_cycle.is_none_or(|cycle| event.cycle >= cycle)
            && self.tenants.as_ref().is_none_or(|tenants| {
                event
                    .tenant
                    .as_ref()
                    .is_some_and(|tenant| tenants.contains(tenant))
            })
            && self.only.as_ref().is_none_or(|keep| keep(&event.item))
    }

    /// Takes what the ring has after the cursor, up to a batch.
    fn refill(&mut self) -> Result<Refill, ApiError> {
        let ring = self.shared.ring();
        if ring.gaps != self.gaps {
            return Err(ApiError::unavailable(
                "the server lost events of this stream; subscribe again",
            ));
        }
        let behind = ring.head - self.cursor;
        let oldest = ring.head - ring.events.len() as u64;
        if behind > self.shared.stream_buffer || self.cursor < oldest {
            return Err(ApiError::resource_exhausted(format!(
                "the stream fell more than {} events behind and was ended; subscribe again",
                self.shared.stream_buffer
            )));
        }
        if behind == 0 {
            return Ok(if ring.closed {
                Refill::End
            } else {
                Refill::Wait
            });
        }
        let start = usize::try_from(self.cursor - oldest).unwrap_or(usize::MAX);
        let before = self.pending.len();
        self.pending
            .extend(ring.events.iter().skip(start).take(BATCH).cloned());
        self.cursor += (self.pending.len() - before) as u64;
        Ok(Refill::Took)
    }

    /// The next event the stream shows; `None` at its end. After an
    /// error the stream has ended.
    pub async fn next(&mut self) -> Option<Result<Arc<Event<T>>, ApiError>> {
        loop {
            if self.done {
                return None;
            }
            if self.stopped() {
                self.done = true;
                self.pending.clear();
                return Some(Err(ApiError::unavailable(SHUTTING_DOWN)));
            }
            while let Some(event) = self.pending.pop_front() {
                self.resume = self.resume.max(event.cycle);
                if self.shows(&event) {
                    return Some(Ok(event));
                }
            }
            match self.refill() {
                Ok(Refill::Took) => {}
                Ok(Refill::Wait) => {
                    // A change between the look at the ring and this
                    // wait is not missed: the receiver has not seen it.
                    let closed = match &self.stop {
                        Some(stop) => tokio::select! {
                            changed = self.changes.changed() => changed.is_err(),
                            () = stop.wait() => false,
                        },
                        None => self.changes.changed().await.is_err(),
                    };
                    if closed {
                        self.done = true;
                    }
                }
                Ok(Refill::End) => {
                    self.done = true;
                    return None;
                }
                Err(error) => {
                    self.done = true;
                    self.pending.clear();
                    return Some(Err(error));
                }
            }
        }
    }

    /// The stream as a [`Stream`], for a transport to send.
    pub fn into_stream(self) -> BoxEventStream<T> {
        Box::pin(futures_util::stream::unfold(
            self,
            |mut stream| async move { stream.next().await.map(|item| (item, stream)) },
        ))
    }
}

// ---------------------------------------------------------------------
// Tenants
// ---------------------------------------------------------------------

/// Reads from the store which tenant an event concerns.
#[derive(Clone)]
pub struct StoreTenants {
    store: Arc<dyn KvStore>,
}

impl fmt::Debug for StoreTenants {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StoreTenants")
    }
}

impl StoreTenants {
    /// A reader of `store`.
    #[must_use]
    pub fn new(store: Arc<dyn KvStore>) -> Self {
        Self { store }
    }

    fn read<V: serde::de::DeserializeOwned>(&self, key: &Key) -> Option<V> {
        let kv = self.store.get(&key.to_bytes(), None).ok()??;
        AnyCodec::default().decode_as(&kv.value, SCHEMA_V1).ok()
    }

    /// The tenant of workload `id`; `None` if the store holds no such
    /// workload.
    #[must_use]
    pub fn of_workload(&self, id: &WorkloadId) -> Option<TenantId> {
        self.read::<WorkloadRecord>(&Key::workload(id))
            .map(|record| record.spec.tenant().clone())
    }

    /// The tenant of the workload allocation `id` is of.
    #[must_use]
    pub fn of_allocation(&self, id: &AllocationId) -> Option<TenantId> {
        let allocation = self.read::<Allocation>(&Key::allocation(id))?;
        self.of_workload(allocation.workload())
    }

    /// The tenant of the workload reservation `id` is held for.
    #[must_use]
    pub fn of_reservation(&self, id: &ReservationId) -> Option<TenantId> {
        let reservation = self.read::<Reservation>(&Key::reservation(id))?;
        self.of_workload(reservation.workload())
    }

    /// The tenant `notice` concerns. See the
    /// [module documentation](self#tenants). What cannot be read
    /// concerns no tenant, and so is shown to no caller held to a list.
    #[must_use]
    pub fn of_notice(&self, notice: &Notice) -> Option<TenantId> {
        match notice {
            Notice::CheckpointRequested { workload, .. } => self.of_workload(workload),
            Notice::PreemptRequested { victim, .. } => self.of_workload(victim),
            Notice::ReleaseRequested { allocation } | Notice::RebindRequired { allocation, .. } => {
                self.of_allocation(allocation)
            }
            Notice::ReservationCreated(reservation) => self.of_reservation(reservation),
            Notice::Warning { .. } => None,
        }
    }

    /// The tenant `decision` concerns: its workload's, if it is about
    /// one.
    #[must_use]
    pub fn of_decision(&self, decision: &DecisionRecord) -> Option<TenantId> {
        decision
            .workload
            .as_ref()
            .and_then(|workload| self.of_workload(workload))
    }
}

// ---------------------------------------------------------------------
// The two feeds
// ---------------------------------------------------------------------

/// A notice with the ID that tells it apart from every other.
pub type NoticeItem = (NoticeId, Notice);

/// The feed of the engine's notices.
pub type NoticeFeed = Feed<NoticeItem>;

/// A stream of notices.
pub type NoticeStream = EventStream<NoticeItem>;

/// The feed of the engine's decisions.
pub type DecisionFeed = Feed<DecisionRecord>;

/// A stream of decisions.
pub type DecisionStream = EventStream<DecisionRecord>;

impl Feed<NoticeItem> {
    /// The feed of the notices `source` receives, with the tenant of
    /// each read by `tenants`.
    ///
    /// # Errors
    ///
    /// As [`Feed::spawn`].
    pub fn notices(
        source: broadcast::Receiver<NoticeItem>,
        tenants: StoreTenants,
        options: FeedOptions,
    ) -> std::io::Result<Self> {
        Self::spawn(
            source,
            Arc::new(move |(id, notice): &NoticeItem| Tag {
                cycle: id.cycle,
                tenant: tenants.of_notice(notice),
            }),
            options,
        )
    }
}

impl Feed<DecisionRecord> {
    /// The feed of the decisions `source` receives, with the tenant of
    /// each read by `tenants`.
    ///
    /// # Errors
    ///
    /// As [`Feed::spawn`].
    pub fn decisions(
        source: broadcast::Receiver<DecisionRecord>,
        tenants: StoreTenants,
        options: FeedOptions,
    ) -> std::io::Result<Self> {
        Self::spawn(
            source,
            Arc::new(move |decision: &DecisionRecord| Tag {
                cycle: decision.cycle,
                tenant: tenants.of_decision(decision),
            }),
            options,
        )
    }
}

// ---------------------------------------------------------------------
// The endpoints
// ---------------------------------------------------------------------

/// The notices sent from now on, and with `from_cycle` the buffered
/// ones of that cycle and later first, as far as `caller` may see them.
///
/// # Errors
///
/// * [`ApiError::PermissionDenied`] below the Viewer role.
/// * [`ApiError::FailedPrecondition`], "requested cycle no longer
///   buffered", as [`Feed::subscribe`].
pub fn watch_notices(
    state: &ApiState,
    caller: &Caller,
    from_cycle: Option<u64>,
) -> Result<NoticeStream, ApiError> {
    caller.authorize(Operation::WatchNotices, None)?;
    Ok(state
        .notices
        .subscribe(from_cycle)?
        .visible_to(&caller.principal)
        .until(state.lifecycle.streams_ended()))
}

/// The decisions that commit from now on, and with `from_cycle` the
/// buffered ones of that cycle and later first, about `workload` or
/// about anything, as far as `caller` may see them.
///
/// # Errors
///
/// * [`ApiError::PermissionDenied`] below the Viewer role.
/// * [`ApiError::FailedPrecondition`], "requested cycle no longer
///   buffered", as [`Feed::subscribe`].
pub fn watch_decisions(
    state: &ApiState,
    caller: &Caller,
    workload: Option<WorkloadId>,
    from_cycle: Option<u64>,
) -> Result<DecisionStream, ApiError> {
    caller.authorize(Operation::WatchDecisions, None)?;
    let stream = state
        .decisions
        .subscribe(from_cycle)?
        .visible_to(&caller.principal)
        .until(state.lifecycle.streams_ended());
    Ok(match workload {
        Some(workload) => {
            stream.only(move |decision| decision.workload.as_ref() == Some(&workload))
        }
        None => stream,
    })
}
