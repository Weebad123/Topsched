//! Streams that survive their connection.
//!
//! The server sends notices and decisions as they happen, and ends a
//! stream when it must: the client fell too far behind, the server is
//! going, the connection broke. A [`Subscription`] hides that. It
//! remembers where it had got to, opens the stream again from there,
//! and drops what it is sent a second time, so that what it hands out
//! is **every event once, in order**, however often the connection
//! underneath was replaced.
//!
//! | | [`NoticeSubscription`] | [`DecisionSubscription`] |
//! | --- | --- | --- |
//! | RPC | `WatchNotices` | `WatchDecisions` |
//! | Items | [`NoticeItem`] | [`DecisionItem`] |
//! | A repeat is | a notice whose [`NoticeId`] is not above the last one handed out | one of the first *n* decisions of the last cycle, *n* of which were handed out |
//!
//! # Reconnecting
//!
//! A stream that ends is opened again if it ended with a
//! [transient](ClientError::is_transient) error or with none at all,
//! which is what a connection that was cut looks like. It is opened
//! from the cycle of the last event handed out: the server sends the
//! events of that cycle again, and the subscription drops the ones it
//! has handed out.
//!
//! Reconnecting follows the client's [`RetryPolicy`](super::RetryPolicy).
//! The first attempt is made at once and the later ones after a
//! backoff; after `max_attempts` in a row the subscription ends with
//! the error. An event handed out starts the count afresh, so a
//! subscription lives as long as it gets anywhere.
//!
//! # Gaps
//!
//! The server keeps a bounded number of events for replay. If the
//! cycle to resume from is no longer among them, events have been
//! missed and no reconnecting brings them back. The subscription does
//! not fail. It finds the oldest cycle the server still holds whole,
//! resumes there, and hands out a `Gap { from, to }` in the place of
//! what is missing:
//!
//! * `from` is the cycle it would have resumed from. Events of that
//!   cycle after the last one handed out may be missing.
//! * `to` is the cycle it resumed from. Every event of it, and of
//!   every cycle after, is handed out.
//!
//! So between the last item before a gap and the first after it,
//! exactly the events of cycles `from..to` that had not been handed
//! out are missing. What to do about that is the caller's: a consumer
//! that keeps state reads it afresh.
//!
//! Finding `to` takes a number of short calls that grows with the
//! logarithm of the gap.
//!
//! # What a subscription cannot know
//!
//! * A subscription that was started without a cycle and has been sent
//!   nothing yet has nowhere to resume from. If its connection is cut
//!   then, it starts afresh, and what was sent in between is missed
//!   without a `Gap` to say so. Start from a cycle to rule that out.
//! * If the server itself lost events and has sent none since, it
//!   cannot say from where it is whole again. The subscription then
//!   ends with the server's error rather than guess.

use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::pin::Pin;

use futures_core::Stream;
use futures_util::StreamExt;

use topsched_api::streams::NOT_BUFFERED;
use topsched_engine::topsched_core::prelude::{DecisionRecord, Notice, WorkloadId};
use topsched_engine::NoticeId;

use super::error::ClientError;
use super::retry::Retrier;

/// The events of one connection, decoded, until it ends.
pub type EventStream<E> = Pin<Box<dyn Stream<Item = Result<E, ClientError>> + Send>>;

/// A stream being opened.
pub type Opening<'a, E> =
    Pin<Box<dyn Future<Output = Result<EventStream<E>, ClientError>> + Send + 'a>>;

/// Where the events of a [`Subscription`] come from, and how a repeat
/// is told.
///
/// The client implements it for its two streams. Implement it to put a
/// subscription over something else: a test's script, say.
pub trait Source: Send {
    /// One event, as the server sends it.
    type Event: Send;
    /// What the subscription hands out: an event, or a gap.
    type Item;

    /// Opens a stream of the events from cycle `from_cycle` on, or of
    /// those that happen from now if it is `None`.
    ///
    /// A cycle the server no longer holds is refused with
    /// [`FailedPrecondition`](ClientError::FailedPrecondition) and the
    /// message [`NOT_BUFFERED`].
    fn open(&mut self, from_cycle: Option<u64>) -> Opening<'_, Self::Event>;

    /// The cycle `event` is of.
    fn cycle(event: &Self::Event) -> u64;

    /// Called when a stream has been opened in the place of one that
    /// ended, before its first event.
    fn reopened(&mut self);

    /// Whether `event` is new: not one handed out before the stream
    /// was last opened again. An event that is new counts as handed
    /// out.
    fn admit(&mut self, event: &Self::Event) -> bool;

    /// `event` as an item.
    fn item(event: Self::Event) -> Self::Item;

    /// The item that stands for missed events. See the
    /// [module documentation](self#gaps).
    fn gap(from: u64, to: u64) -> Self::Item;
}

/// What a subscription has been through.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubscriptionStats {
    /// How many events it has handed out.
    pub delivered: u64,
    /// How many times it opened a stream in the place of one that
    /// ended.
    pub reconnects: u64,
    /// How many gaps it has handed out.
    pub gaps: u64,
    /// How many events it was sent again and dropped.
    pub repeats: u64,
}

/// A stream of events that is opened again when it ends. See the
/// [module documentation](self).
pub struct Subscription<S: Source> {
    source: S,
    retrier: Retrier,
    stream: Option<EventStream<S::Event>>,
    /// The cycle to open the next stream from.
    resume: Option<u64>,
    /// Attempts to open a stream since the last event handed out.
    attempts: u32,
    /// Made and not yet handed out.
    pending: VecDeque<S::Item>,
    done: bool,
    stats: SubscriptionStats,
}

impl<S: Source> fmt::Debug for Subscription<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Subscription")
            .field("resume", &self.resume)
            .field("connected", &self.stream.is_some())
            .field("attempts", &self.attempts)
            .field("done", &self.done)
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

fn not_buffered() -> ClientError {
    ClientError::FailedPrecondition {
        message: NOT_BUFFERED.to_owned(),
        reasons: Vec::new(),
    }
}

fn is_not_buffered(error: &ClientError) -> bool {
    matches!(error, ClientError::FailedPrecondition { message, .. } if message == NOT_BUFFERED)
}

impl<S: Source> Subscription<S> {
    /// A subscription to `source` from cycle `from_cycle` on, or to
    /// what happens from now if it is `None`. The stream is open when
    /// this returns: nothing that happens after is missed.
    ///
    /// A `from_cycle` the server no longer holds is not an error: the
    /// subscription begins with a gap.
    ///
    /// # Errors
    ///
    /// The error the stream could not be opened with, after as many
    /// attempts as `retrier`'s policy allows.
    pub async fn start(
        source: S,
        retrier: Retrier,
        from_cycle: Option<u64>,
    ) -> Result<Self, ClientError> {
        let mut subscription = Self {
            source,
            retrier,
            stream: None,
            resume: from_cycle,
            attempts: 0,
            pending: VecDeque::new(),
            done: false,
            stats: SubscriptionStats::default(),
        };
        subscription.connect(None).await?;
        Ok(subscription)
    }

    /// What the subscription has been through.
    #[must_use]
    pub fn stats(&self) -> SubscriptionStats {
        self.stats
    }

    /// The cycle the subscription would resume from: that of the last
    /// event handed out, or the one it was started from.
    #[must_use]
    pub fn resume_cycle(&self) -> Option<u64> {
        self.resume
    }

    /// The source, with what it remembers.
    #[must_use]
    pub fn source(&self) -> &S {
        &self.source
    }

    /// Opens a stream from `self.resume`. A cycle the server no longer
    /// holds becomes a gap, and the stream opens after it.
    async fn open(&mut self) -> Result<(), ClientError> {
        match self.source.open(self.resume).await {
            Ok(stream) => {
                self.stream = Some(stream);
                Ok(())
            }
            Err(error) if is_not_buffered(&error) => {
                let Some(from) = self.resume else {
                    return Err(error);
                };
                let (to, stream) = self.oldest_held(from).await?;
                self.stream = Some(stream);
                self.resume = Some(to);
                self.pending.push_back(S::gap(from, to));
                self.stats.gaps += 1;
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    /// The oldest cycle above `refused` that the server replays from,
    /// and a stream opened from it.
    ///
    /// The server replays from every cycle at or above some floor and
    /// from none below. The floor is found by doubling the step up
    /// from `refused` until a cycle is taken, and then halving the
    /// interval between the last one refused and that one.
    async fn oldest_held(
        &mut self,
        refused: u64,
    ) -> Result<(u64, EventStream<S::Event>), ClientError> {
        let mut low = refused;
        let mut step = 1_u64;
        let (mut high, mut stream) = loop {
            let cycle = low.saturating_add(step);
            match self.source.open(Some(cycle)).await {
                Ok(stream) => break (cycle, stream),
                Err(error) if is_not_buffered(&error) => {
                    if cycle == u64::MAX {
                        // The server replays from nowhere: it lost
                        // events itself, and has sent none since.
                        return Err(error);
                    }
                    low = cycle;
                    step = step.saturating_mul(2);
                }
                Err(error) => return Err(error),
            }
        };
        while high - low > 1 {
            let middle = low + (high - low) / 2;
            match self.source.open(Some(middle)).await {
                Ok(opened) => {
                    high = middle;
                    stream = opened;
                }
                Err(error) if is_not_buffered(&error) => low = middle,
                Err(error) => return Err(error),
            }
        }
        Ok((high, stream))
    }

    /// Opens a stream, as often as the policy allows. `cause` is why
    /// there is none: the error the last one ended with, or `None`
    /// for the first.
    async fn connect(&mut self, cause: Option<ClientError>) -> Result<(), ClientError> {
        let reopening = cause.is_some();
        let mut cause = cause;
        loop {
            self.attempts += 1;
            if self.attempts > self.retrier.policy().attempts() {
                return Err(self.surfaced(cause.take().unwrap_or_else(not_buffered)));
            }
            // At once the first time, and then after a backoff.
            if self.attempts > 1 {
                self.retrier.wait(self.attempts - 1).await;
            }
            match self.open().await {
                Ok(()) => {
                    if reopening {
                        self.stats.reconnects += 1;
                        self.source.reopened();
                    }
                    return Ok(());
                }
                Err(error) if error.is_transient() || is_not_buffered(&error) => {
                    cause = Some(error);
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// `error` as the caller is told it: a stream that was too slow
    /// says where to resume.
    fn surfaced(&self, error: ClientError) -> ClientError {
        match error {
            ClientError::TooSlow { resume_from: None } => ClientError::TooSlow {
                resume_from: self.resume,
            },
            other => other,
        }
    }

    /// The next item: an event, or a gap. `None` when the subscription
    /// has ended, which it has after an error.
    pub async fn next(&mut self) -> Option<Result<S::Item, ClientError>> {
        loop {
            if let Some(item) = self.pending.pop_front() {
                return Some(Ok(item));
            }
            if self.done {
                return None;
            }
            let ended = match self.stream.as_mut() {
                Some(stream) => match stream.next().await {
                    Some(Ok(event)) => {
                        if self.source.admit(&event) {
                            self.attempts = 0;
                            self.resume = Some(S::cycle(&event));
                            self.stats.delivered += 1;
                            return Some(Ok(S::item(event)));
                        }
                        self.stats.repeats += 1;
                        continue;
                    }
                    Some(Err(error)) => error,
                    // Ended without a word: a connection that was cut.
                    None => {
                        ClientError::Unavailable("the stream ended without a status".to_owned())
                    }
                },
                None => ClientError::Unavailable("the stream is not open".to_owned()),
            };
            self.stream = None;
            let reconnected = if ended.is_transient() {
                self.connect(Some(ended)).await
            } else {
                Err(ended)
            };
            if let Err(error) = reconnected {
                self.done = true;
                return Some(Err(error));
            }
        }
    }
}

impl<S: Source + 'static> Subscription<S>
where
    S::Item: Send,
{
    /// The subscription as a [`Stream`] of its items. After an error
    /// the stream has ended.
    pub fn into_stream(self) -> impl Stream<Item = Result<S::Item, ClientError>> + Send {
        futures_util::stream::unfold(self, |mut subscription| async move {
            subscription.next().await.map(|item| (item, subscription))
        })
    }
}

// ---------------------------------------------------------------------
// Notices
// ---------------------------------------------------------------------

/// What a [`NoticeSubscription`] hands out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoticeItem {
    /// A notice, with the ID that tells it apart from every other.
    Notice(NoticeId, Notice),
    /// Notices were missed. See the [module documentation](self#gaps).
    Gap {
        /// The cycle the subscription would have resumed from.
        from: u64,
        /// The cycle it resumed from: whole, as is every one after.
        to: u64,
    },
}

/// Tells a repeated notice: one whose ID is not above the last.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoticeCursor {
    last: Option<NoticeId>,
}

impl NoticeCursor {
    /// The ID of the last notice handed out.
    #[must_use]
    pub fn last(&self) -> Option<NoticeId> {
        self.last
    }

    /// Whether the notice `id` is new; if so, it is the last now.
    pub fn admit(&mut self, id: NoticeId) -> bool {
        if self.last.is_some_and(|last| id <= last) {
            return false;
        }
        self.last = Some(id);
        true
    }
}

/// Tells a repeated decision. Decisions of one cycle have no IDs of
/// their own, but come in one order: after a stream is opened again
/// from the last cycle, as many decisions of that cycle as were handed
/// out are repeats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecisionCursor {
    /// The cycle of the last decision handed out.
    cycle: Option<u64>,
    /// How many decisions of that cycle were handed out.
    seen: u64,
    /// How many decisions of that cycle are still to be dropped.
    skip: u64,
}

impl DecisionCursor {
    /// The cycle of the last decision handed out.
    #[must_use]
    pub fn cycle(&self) -> Option<u64> {
        self.cycle
    }

    /// A stream was opened again: what was handed out of the last
    /// cycle comes again.
    pub fn reopened(&mut self) {
        self.skip = self.seen;
    }

    /// Whether a decision of `cycle` is new; if so, it counts as
    /// handed out.
    pub fn admit(&mut self, cycle: u64) -> bool {
        if self.cycle == Some(cycle) {
            if self.skip > 0 {
                self.skip -= 1;
                return false;
            }
            self.seen += 1;
        } else {
            self.cycle = Some(cycle);
            self.seen = 1;
            self.skip = 0;
        }
        true
    }
}

/// What a [`DecisionSubscription`] hands out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecisionItem {
    /// A decision that committed.
    Decision(DecisionRecord),
    /// Decisions were missed. See the [module documentation](self#gaps).
    Gap {
        /// The cycle the subscription would have resumed from.
        from: u64,
        /// The cycle it resumed from: whole, as is every one after.
        to: u64,
    },
}

/// Which decisions a [`DecisionSubscription`] is of.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecisionFilter {
    /// Only decisions about this workload.
    pub workload: Option<WorkloadId>,
    /// The decisions of this cycle and later that the server still
    /// holds first; `None` for those that commit from now.
    pub from_cycle: Option<u64>,
}

/// The client's stream of notices, as a [`Source`].
#[derive(Clone, Debug)]
pub struct NoticeSource {
    pub(super) client: super::RuntimeClient,
    pub(super) cursor: NoticeCursor,
}

impl Source for NoticeSource {
    type Event = (NoticeId, Notice);
    type Item = NoticeItem;

    fn open(&mut self, from_cycle: Option<u64>) -> Opening<'_, Self::Event> {
        Box::pin(self.client.open_notices(from_cycle))
    }

    fn cycle((id, _): &Self::Event) -> u64 {
        id.cycle
    }

    fn reopened(&mut self) {}

    fn admit(&mut self, (id, _): &Self::Event) -> bool {
        self.cursor.admit(*id)
    }

    fn item((id, notice): Self::Event) -> NoticeItem {
        NoticeItem::Notice(id, notice)
    }

    fn gap(from: u64, to: u64) -> NoticeItem {
        NoticeItem::Gap { from, to }
    }
}

/// The client's stream of decisions, as a [`Source`].
#[derive(Clone, Debug)]
pub struct DecisionSource {
    pub(super) client: super::RuntimeClient,
    pub(super) workload: Option<WorkloadId>,
    pub(super) cursor: DecisionCursor,
}

impl Source for DecisionSource {
    type Event = DecisionRecord;
    type Item = DecisionItem;

    fn open(&mut self, from_cycle: Option<u64>) -> Opening<'_, Self::Event> {
        Box::pin(
            self.client
                .open_decisions(self.workload.clone(), from_cycle),
        )
    }

    fn cycle(event: &Self::Event) -> u64 {
        event.cycle
    }

    fn reopened(&mut self) {
        self.cursor.reopened();
    }

    fn admit(&mut self, event: &Self::Event) -> bool {
        self.cursor.admit(event.cycle)
    }

    fn item(event: Self::Event) -> DecisionItem {
        DecisionItem::Decision(event)
    }

    fn gap(from: u64, to: u64) -> DecisionItem {
        DecisionItem::Gap { from, to }
    }
}

/// The notices of committed decisions, as they are sent, across
/// reconnects. See the [module documentation](self).
pub type NoticeSubscription = Subscription<NoticeSource>;

/// The decisions that commit, across reconnects. See the
/// [module documentation](self).
pub type DecisionSubscription = Subscription<DecisionSource>;

impl Subscription<NoticeSource> {
    /// The ID of the last notice handed out.
    #[must_use]
    pub fn last_id(&self) -> Option<NoticeId> {
        self.source.cursor.last()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use topsched_engine::topsched_core::cycle::rng::{DetRng, SplitMix64};

    use super::super::retry::RetryPolicy;
    use super::*;

    /// An event of the tests: its place in the log and its cycle.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Ev {
        n: usize,
        cycle: u64,
    }

    /// How a scripted stream ends.
    #[derive(Clone, Debug)]
    enum Ending {
        /// With this error.
        Error(ClientError),
        /// Without a word.
        Silence,
    }

    /// A server, scripted: a log of events, the oldest cycle it
    /// replays from, and what its streams do.
    struct Server {
        log: Vec<Ev>,
        /// Cycles at or above this are replayed; below, refused.
        floor: u64,
        /// Whether it replays from nowhere at all.
        lost: bool,
        rng: SplitMix64,
        /// In a thousand: an open fails, a stream is cut after each
        /// event, the floor rises when a stream is cut.
        fail_open: u64,
        cut: u64,
        raise_floor: u64,
        /// Every call of `open`, and what it was answered.
        opens: Vec<(Option<u64>, bool)>,
        /// Opens in a row that got the client nowhere: failed, or cut
        /// before anything past the cycle asked for. After
        /// `max_streak` of them the next gets somewhere: the faults
        /// are random, and a client that gives up after five in a row
        /// must not meet five. Zero puts no bound on them.
        streak: u32,
        max_streak: u32,
    }

    impl Server {
        fn new(log: Vec<Ev>, seed: u64) -> Self {
            Self {
                log,
                floor: 0,
                lost: false,
                rng: SplitMix64::for_stream(seed, "server"),
                fail_open: 0,
                cut: 0,
                raise_floor: 0,
                opens: Vec::new(),
                streak: 0,
                max_streak: 3,
            }
        }

        fn chance(&mut self, per_mille: u64) -> bool {
            self.rng.below(1_000) < per_mille
        }

        fn transient(&mut self) -> ClientError {
            match self.rng.below(3) {
                0 => ClientError::TooSlow { resume_from: None },
                1 => ClientError::Unavailable("going".into()),
                _ => ClientError::Transport("reset".into()),
            }
        }

        fn last_cycle(&self) -> u64 {
            self.log.last().map_or(0, |event| event.cycle)
        }
    }

    /// How the scripted source tells repeats: as notices do, by ID, or
    /// as decisions do, by count.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Kind {
        ById,
        ByCount,
    }

    struct Scripted {
        server: Arc<Mutex<Server>>,
        kind: Kind,
        last: Option<usize>,
        counted: DecisionCursor,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Item {
        Event(Ev),
        Gap { from: u64, to: u64 },
    }

    impl Source for Scripted {
        type Event = Ev;
        type Item = Item;

        fn open(&mut self, from_cycle: Option<u64>) -> Opening<'_, Ev> {
            let mut guard = self.server.lock().unwrap();
            let server = &mut *guard;
            let refused = server.lost || from_cycle.is_some_and(|cycle| cycle < server.floor);
            let lucky = server.max_streak > 0 && server.streak >= server.max_streak;
            let failed = !refused && !lucky && server.chance(server.fail_open);
            server.opens.push((from_cycle, !refused && !failed));
            if refused {
                return Box::pin(async { Err(not_buffered()) });
            }
            if failed {
                server.streak += 1;
                let error = server.transient();
                return Box::pin(async move { Err(error) });
            }
            // What it replays, until the stream is cut or the log ends.
            let mut events = Vec::new();
            let mut ending = Ending::Silence;
            let replay: Vec<Ev> = match from_cycle {
                Some(cycle) => server
                    .log
                    .iter()
                    .filter(|e| e.cycle >= cycle)
                    .copied()
                    .collect(),
                None => Vec::new(),
            };
            let mut progressed = false;
            for event in replay {
                // A lucky stream is not cut before it has got past the
                // cycle it was asked for.
                if (!lucky || progressed) && server.chance(server.cut) {
                    ending = if server.chance(500) {
                        Ending::Error(server.transient())
                    } else {
                        Ending::Silence
                    };
                    if server.chance(server.raise_floor) {
                        let last = server.last_cycle();
                        let raised = server.floor + 1 + server.rng.below(40);
                        server.floor = raised.min(last);
                    }
                    break;
                }
                progressed |= Some(event.cycle) > from_cycle;
                events.push(Ok(event));
            }
            server.streak = if progressed { 0 } else { server.streak + 1 };
            if let Ending::Error(error) = ending {
                events.push(Err(error));
            }
            Box::pin(
                async move { Ok(Box::pin(futures_util::stream::iter(events)) as EventStream<Ev>) },
            )
        }

        fn cycle(event: &Ev) -> u64 {
            event.cycle
        }

        fn reopened(&mut self) {
            self.counted.reopened();
        }

        fn admit(&mut self, event: &Ev) -> bool {
            match self.kind {
                Kind::ById => {
                    if self.last.is_some_and(|last| event.n <= last) {
                        return false;
                    }
                    self.last = Some(event.n);
                    true
                }
                Kind::ByCount => self.counted.admit(event.cycle),
            }
        }

        fn item(event: Ev) -> Item {
            Item::Event(event)
        }

        fn gap(from: u64, to: u64) -> Item {
            Item::Gap { from, to }
        }
    }

    /// A log of `count` events, `per_cycle` to a cycle, from cycle
    /// `first` on.
    fn log(count: usize, per_cycle: usize, first: u64) -> Vec<Ev> {
        (0..count)
            .map(|n| Ev {
                n,
                cycle: first + (n / per_cycle) as u64,
            })
            .collect()
    }

    fn quick() -> RetryPolicy {
        RetryPolicy {
            max_attempts: 5,
            base_delay_ms: 10,
            max_delay_ms: 100,
            jitter: true,
        }
    }

    async fn subscribe(
        server: &Arc<Mutex<Server>>,
        kind: Kind,
        from: Option<u64>,
    ) -> Result<Subscription<Scripted>, ClientError> {
        let source = Scripted {
            server: server.clone(),
            kind,
            last: None,
            counted: DecisionCursor::default(),
        };
        Subscription::start(source, Retrier::new(quick(), 1), from).await
    }

    /// Reads `subscription` until it has handed out the last event of
    /// the log or ended, and returns what it handed out.
    async fn read(
        subscription: &mut Subscription<Scripted>,
        last: usize,
    ) -> (Vec<Item>, Option<ClientError>) {
        let mut items = Vec::new();
        loop {
            match subscription.next().await {
                Some(Ok(item)) => {
                    let done = matches!(&item, Item::Event(event) if event.n == last);
                    items.push(item);
                    if done {
                        return (items, None);
                    }
                }
                Some(Err(error)) => return (items, Some(error)),
                None => return (items, None),
            }
        }
    }

    /// Checks `items` against the log they were read from: every event
    /// in order and once, and after a gap exactly the events of the
    /// cycles the gap names missing. Returns how many events are
    /// missing.
    fn check(log: &[Ev], from: u64, items: &[Item]) -> usize {
        let mut next = log
            .iter()
            .position(|event| event.cycle >= from)
            .unwrap_or(log.len());
        let mut resume = from;
        let mut missing = 0;
        for item in items {
            match item {
                Item::Event(event) => {
                    assert_eq!(
                        Some(event),
                        log.get(next),
                        "out of order, repeated or skipped"
                    );
                    next += 1;
                    resume = event.cycle;
                }
                Item::Gap { from, to } => {
                    assert_eq!(*from, resume, "the gap begins where the stream had got to");
                    assert!(to > from, "{item:?}");
                    let after = log
                        .iter()
                        .position(|event| event.cycle >= *to)
                        .unwrap_or(log.len());
                    assert!(after >= next, "a gap does not go back");
                    missing += after - next;
                    next = after;
                    resume = *to;
                }
            }
        }
        missing
    }

    #[tokio::test(start_paused = true)]
    async fn a_stream_that_is_never_cut_is_the_log() {
        for kind in [Kind::ById, Kind::ByCount] {
            let server = Arc::new(Mutex::new(Server::new(log(100, 4, 10), 1)));
            let mut subscription = subscribe(&server, kind, Some(10)).await.unwrap();
            let (items, error) = read(&mut subscription, 99).await;
            assert_eq!(error, None);
            assert_eq!(items.len(), 100);
            assert_eq!(check(&server.lock().unwrap().log, 10, &items), 0);
            assert_eq!(
                subscription.stats(),
                SubscriptionStats {
                    delivered: 100,
                    ..SubscriptionStats::default()
                }
            );
            assert_eq!(subscription.resume_cycle(), Some(34));
            assert_eq!(server.lock().unwrap().opens, [(Some(10), true)]);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cut_stream_resumes_from_the_last_cycle_and_drops_the_repeats() {
        for kind in [Kind::ById, Kind::ByCount] {
            // Cut after every third event or so, in the middle of
            // cycles of five.
            let mut script = Server::new(log(200, 5, 0), 7);
            script.cut = 300;
            let server = Arc::new(Mutex::new(script));
            let mut subscription = subscribe(&server, kind, Some(0)).await.unwrap();
            let (items, error) = read(&mut subscription, 199).await;
            assert_eq!(error, None, "{kind:?}");
            assert_eq!(items.len(), 200, "{kind:?}");
            assert_eq!(check(&server.lock().unwrap().log, 0, &items), 0);
            let stats = subscription.stats();
            assert!(stats.reconnects > 20, "{stats:?}");
            assert!(stats.repeats > 20, "{stats:?}");
            assert_eq!((stats.delivered, stats.gaps), (200, 0));
            // Every reconnect asked for the cycle of the last event
            // handed out before it.
            let opens = server.lock().unwrap().opens.clone();
            assert_eq!(opens.len() as u64, stats.reconnects + 1);
            let cycles: Vec<u64> = opens.iter().map(|(from, _)| from.unwrap()).collect();
            assert!(
                cycles.windows(2).all(|pair| pair[0] <= pair[1]),
                "{cycles:?}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cycle_the_server_no_longer_holds_is_a_gap_to_the_oldest_it_does() {
        for kind in [Kind::ById, Kind::ByCount] {
            for floor in [1, 2, 3, 7, 8, 9, 100, 999, 1_000] {
                let mut script = Server::new(log(4_004, 4, 0), 1);
                script.floor = floor;
                let server = Arc::new(Mutex::new(script));
                // Asked for from the start, it begins with the gap.
                let mut subscription = subscribe(&server, kind, Some(0)).await.unwrap();
                let first = subscription.next().await.unwrap().unwrap();
                assert_eq!(first, Item::Gap { from: 0, to: floor }, "floor {floor}");
                // And goes on with everything from there.
                let (items, error) = read(&mut subscription, 4_003).await;
                assert_eq!(error, None);
                assert_eq!(items.len(), 4_004 - floor as usize * 4, "floor {floor}");
                assert_eq!(
                    items[0],
                    Item::Event(Ev {
                        n: floor as usize * 4,
                        cycle: floor
                    })
                );
                assert_eq!(subscription.stats().gaps, 1);
                // Found in a number of calls that grows with the
                // logarithm of the gap.
                let opens = server.lock().unwrap().opens.len();
                assert!(opens <= 2 * 11 + 2, "floor {floor}: {opens} opens");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_stream_without_a_cycle_that_was_sent_nothing_starts_afresh() {
        let server = Arc::new(Mutex::new(Server::new(log(10, 2, 0), 1)));
        let mut subscription = subscribe(&server, Kind::ById, None).await.unwrap();
        // It is sent nothing, and its stream ends: five attempts, and
        // then the error.
        let next = subscription.next().await;
        assert!(
            matches!(&next, Some(Err(ClientError::Unavailable(_)))),
            "{next:?}"
        );
        assert!(subscription.next().await.is_none());
        let opens = server.lock().unwrap().opens.clone();
        assert_eq!(opens, vec![(None, true); 5]);
        assert_eq!(subscription.stats().reconnects, 4);
    }

    #[tokio::test(start_paused = true)]
    async fn attempts_start_afresh_with_every_event() {
        // Half the opens fail and the stream is cut after nearly every
        // event: far more failures than attempts, and it gets there.
        let mut script = Server::new(log(300, 3, 0), 5);
        script.cut = 600;
        script.fail_open = 400;
        let server = Arc::new(Mutex::new(script));
        let mut subscription = subscribe(&server, Kind::ById, Some(0)).await.unwrap();
        let (items, error) = read(&mut subscription, 299).await;
        assert_eq!(error, None);
        assert_eq!(check(&server.lock().unwrap().log, 0, &items), 0);
        let failed = server
            .lock()
            .unwrap()
            .opens
            .iter()
            .filter(|(_, ok)| !ok)
            .count();
        assert!(failed > 50, "{failed} opens failed");
    }

    #[tokio::test(start_paused = true)]
    async fn it_gives_up_after_as_many_attempts_as_the_policy_allows() {
        let mut script = Server::new(log(10, 2, 0), 1);
        script.fail_open = 1_000;
        script.max_streak = 0;
        let server = Arc::new(Mutex::new(script));
        let started = tokio::time::Instant::now();
        let error = subscribe(&server, Kind::ById, Some(0)).await.unwrap_err();
        assert!(error.is_transient(), "{error:?}");
        assert_eq!(server.lock().unwrap().opens.len(), 5);
        // It waited between the attempts, within the policy's ceilings.
        let most: std::time::Duration = (1..5).map(|n| quick().ceiling(n)).sum();
        assert!(started.elapsed() <= most);
    }

    #[tokio::test(start_paused = true)]
    async fn an_error_that_will_not_pass_ends_the_subscription() {
        struct Denied;
        impl Source for Denied {
            type Event = Ev;
            type Item = Item;
            fn open(&mut self, _: Option<u64>) -> Opening<'_, Ev> {
                Box::pin(async {
                    let events = vec![
                        Ok(Ev { n: 0, cycle: 1 }),
                        Err(ClientError::PermissionDenied),
                        Ok(Ev { n: 1, cycle: 1 }),
                    ];
                    Ok(Box::pin(futures_util::stream::iter(events)) as EventStream<Ev>)
                })
            }
            fn cycle(event: &Ev) -> u64 {
                event.cycle
            }
            fn reopened(&mut self) {}
            fn admit(&mut self, _: &Ev) -> bool {
                true
            }
            fn item(event: Ev) -> Item {
                Item::Event(event)
            }
            fn gap(from: u64, to: u64) -> Item {
                Item::Gap { from, to }
            }
        }
        let mut subscription = Subscription::start(Denied, Retrier::new(quick(), 1), None)
            .await
            .unwrap();
        assert_eq!(
            subscription.next().await,
            Some(Ok(Item::Event(Ev { n: 0, cycle: 1 })))
        );
        assert_eq!(
            subscription.next().await,
            Some(Err(ClientError::PermissionDenied))
        );
        assert_eq!(subscription.next().await, None);
        assert_eq!(subscription.stats().reconnects, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_stream_that_was_too_slow_says_where_to_resume_when_it_gives_up() {
        struct Slow(u32);
        impl Source for Slow {
            type Event = Ev;
            type Item = Item;
            fn open(&mut self, _: Option<u64>) -> Opening<'_, Ev> {
                self.0 += 1;
                let first = self.0 == 1;
                Box::pin(async move {
                    let events = if first {
                        vec![
                            Ok(Ev { n: 0, cycle: 42 }),
                            Err(ClientError::TooSlow { resume_from: None }),
                        ]
                    } else {
                        vec![Err(ClientError::TooSlow { resume_from: None })]
                    };
                    Ok(Box::pin(futures_util::stream::iter(events)) as EventStream<Ev>)
                })
            }
            fn cycle(event: &Ev) -> u64 {
                event.cycle
            }
            fn reopened(&mut self) {}
            fn admit(&mut self, _: &Ev) -> bool {
                true
            }
            fn item(event: Ev) -> Item {
                Item::Event(event)
            }
            fn gap(from: u64, to: u64) -> Item {
                Item::Gap { from, to }
            }
        }
        let mut subscription = Subscription::start(Slow(0), Retrier::new(quick(), 1), None)
            .await
            .unwrap();
        assert!(matches!(
            subscription.next().await,
            Some(Ok(Item::Event(_)))
        ));
        assert_eq!(
            subscription.next().await,
            Some(Err(ClientError::TooSlow {
                resume_from: Some(42)
            }))
        );
        assert_eq!(subscription.source().0, 6);
    }

    #[tokio::test(start_paused = true)]
    async fn a_server_that_replays_from_nowhere_ends_the_subscription_with_its_error() {
        let mut script = Server::new(log(10, 2, 0), 1);
        script.lost = true;
        let server = Arc::new(Mutex::new(script));
        let error = subscribe(&server, Kind::ById, Some(3)).await.unwrap_err();
        assert!(is_not_buffered(&error), "{error:?}");
        // A live subscription is still to be had.
        server.lock().unwrap().lost = false;
        subscribe(&server, Kind::ById, None).await.unwrap();
    }

    #[test]
    fn the_cursors_tell_repeats() {
        let id = |cycle, seq, index| NoticeId { cycle, seq, index };
        let mut notices = NoticeCursor::default();
        assert_eq!(notices.last(), None);
        assert!(notices.admit(id(3, 0, 0)));
        assert!(notices.admit(id(3, 0, 1)));
        assert!(notices.admit(id(3, 2, 0)));
        // Replayed from cycle 3: the three again, and then a new one.
        for repeat in [id(3, 0, 0), id(3, 0, 1), id(3, 2, 0)] {
            assert!(!notices.admit(repeat));
        }
        assert!(notices.admit(id(3, 2, 1)));
        assert!(notices.admit(id(4, 0, 0)));
        assert!(!notices.admit(id(3, 9, 9)));
        assert_eq!(notices.last(), Some(id(4, 0, 0)));

        let mut decisions = DecisionCursor::default();
        assert_eq!(decisions.cycle(), None);
        for cycle in [3, 3, 3, 4, 4] {
            assert!(decisions.admit(cycle));
        }
        // Replayed from cycle 4: the two of it again, then a third.
        decisions.reopened();
        assert_eq!(
            [decisions.admit(4), decisions.admit(4), decisions.admit(4)],
            [false, false, true]
        );
        // And again: three now.
        decisions.reopened();
        assert_eq!(
            [4, 4, 4, 4, 5].map(|cycle| decisions.admit(cycle)),
            [false, false, false, true, true]
        );
        // Reopened after a gap, nothing of the last cycle comes: the
        // next cycle's first is new.
        decisions.reopened();
        assert!(decisions.admit(9));
        assert!(decisions.admit(9));
        assert_eq!(decisions.cycle(), Some(9));
    }

    #[tokio::test(start_paused = true)]
    async fn random_runs_hand_out_every_event_once_or_say_what_is_missing() {
        const RUNS: u64 = 300;
        let (mut delivered, mut missing, mut reconnects, mut repeats, mut gaps, mut clean) =
            (0_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64);
        for seed in 0..RUNS {
            let mut rng = SplitMix64::for_stream(seed, "run");
            let kind = if seed % 2 == 0 {
                Kind::ById
            } else {
                Kind::ByCount
            };
            let count = 50 + rng.below(400) as usize;
            let per_cycle = 1 + rng.below(6) as usize;
            let first = rng.below(1_000);
            let mut script = Server::new(log(count, per_cycle, first), seed);
            script.cut = rng.below(200);
            script.fail_open = rng.below(300);
            // A third of the runs lose nothing; the others may.
            script.raise_floor = if seed % 3 == 0 { 0 } else { rng.below(300) };
            let server = Arc::new(Mutex::new(script));
            let mut subscription = subscribe(&server, kind, Some(first))
                .await
                .unwrap_or_else(|error| panic!("seed {seed}: {error:?}"));
            let (items, error) = read(&mut subscription, count - 1).await;
            assert_eq!(error, None, "seed {seed}");

            // Every event once and in order, but for what the gaps
            // say; and the last one always.
            let lost = check(&server.lock().unwrap().log, first, &items);
            let events = items
                .iter()
                .filter(|item| matches!(item, Item::Event(_)))
                .count();
            assert_eq!(events + lost, count, "seed {seed}");
            let stats = subscription.stats();
            assert_eq!(stats.delivered as usize, events, "seed {seed}");
            if server.lock().unwrap().raise_floor == 0 {
                assert_eq!((lost, stats.gaps), (0, 0), "seed {seed}");
                clean += 1;
            }
            // A gap ends at the oldest cycle the server held then: no
            // event it still had was skipped. The floor only rises, so
            // no gap ends above where it stands at the end.
            let floor = server.lock().unwrap().floor;
            for item in &items {
                if let Item::Gap { to, .. } = item {
                    assert!(*to <= floor, "seed {seed}: {item:?} past the floor {floor}");
                }
            }
            delivered += stats.delivered;
            missing += lost as u64;
            reconnects += stats.reconnects;
            repeats += stats.repeats;
            gaps += stats.gaps;
        }
        println!(
            "subscription: {RUNS} random runs: {delivered} events handed out once each, \
             {reconnects} reconnects, {repeats} repeats dropped, {gaps} gaps over {missing} \
             events; {clean} runs without loss"
        );
        assert!(reconnects > RUNS && repeats > RUNS && gaps > 20 && clean >= RUNS / 3);
    }
}
