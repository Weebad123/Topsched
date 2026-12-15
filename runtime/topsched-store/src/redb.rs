//! The persistent backend, on [redb](https://www.redb.org).
//!
//! [`RedbStore`] keeps the whole store in memory, as an [`MvccState`]
//! that answers every read, and writes every change to a redb database
//! file before the change is shown to anyone. It is for one node: the
//! file is locked, and a second open of it fails.
//!
//! # What is on disk
//!
//! | Table | Key | Value |
//! | --- | --- | --- |
//! | [`LOG_TABLE`] | revision | The [`TxnRecord`] that took the store to that revision, postcard-encoded. |
//! | [`LEASE_TABLE`] | (revision, sequence) | A [`TxnRecord`] of lease changes alone, made while the store was at that revision. |
//! | [`SNAPSHOT_TABLE`] | [`SNAPSHOT_KEY`] | The revision of the latest snapshot and its bytes, as [`MvccState::snapshot_bytes`] gives them. |
//! | [`META_TABLE`] | name | [`META_FORMAT_VERSION`], [`META_CURRENT_REVISION`], [`META_COMPACTED_REVISION`] and [`META_LEASE_RECORDS`]. |
//!
//! The state is the snapshot with every record of the two logs applied
//! to it, in the order they were made. A record that changes keys has a
//! revision of its own and goes to the log under it. A lease that is
//! granted or kept alive, or ends holding no keys, changes no key and
//! takes no revision, so its record cannot be filed under one; it goes
//! to the lease table, under the revision the store was at and its
//! position among the lease records since the last snapshot.
//!
//! # Writing
//!
//! A write
//!
//! 1. takes the writer lock, which only one writer holds at a time;
//! 2. plans the change against the state, without changing it;
//! 3. writes the record in a redb transaction and commits it durably;
//! 4. only then applies the record to the state, and
//! 5. gives up the lock and hands its events to the watchers.
//!
//! If the commit fails, the state is as it was and the write returns
//! [`StoreError::Backend`]. Nothing is ever read, or watched, that is
//! not on disk. The state is not copied to do this: the plan reads it,
//! and the record is applied to it in place.
//!
//! Reads take a read lock on the state and are held up only for the
//! moment a record is applied, not while one is written to disk. A
//! transaction that changes nothing writes nothing.
//!
//! # Checkpoints
//!
//! The logs do not grow without bound. When the two together hold
//! [`RedbConfig::checkpoint_every`] records, the next write first puts
//! a snapshot of the state in the snapshot row and empties both logs,
//! in the same redb transaction as its own record: the snapshot and the
//! records it replaces change hands at once or not at all. Compacting
//! the store does the same with the compacted state, as does
//! [`RedbStore::checkpoint`].
//!
//! # Opening
//!
//! [`RedbStore::open`] loads the snapshot and applies the records after
//! it. It trusts nothing it reads: a record that does not decode, one
//! that is not where its revision says, a revision missing from the
//! log, a lease record out of sequence, a log that ends before the
//! revision the store had reached, and a record that does not follow
//! from the state before it, are each an error that says what is wrong.
//! The store is never opened on part of its data.
//!
//! # Durability
//!
//! Every commit is synced to the device before it returns. If a commit
//! returns an error, the write is not applied, and was almost always
//! not written either; a device may however fail *after* it has taken
//! the data, and then the write is found on the next open.

use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard};

use ::redb::{
    Database, ReadableDatabase, ReadableTable, ReadableTableMetadata, TableDefinition,
    WriteTransaction,
};
use topsched_model::ids::{DurationMs, Timestamp};

use crate::codec::{Codec, PostcardCodec, SCHEMA_V1};
use crate::memory::{open_watch, poisoned};
use crate::mvcc::{MvccState, TxnRecord};
use crate::traits::{KvStore, RangePage};
use crate::txn::{TxnRequest, TxnResponse};
use crate::watch::{Outbox, WatchHub, WatchStream, DEFAULT_WATCH_CAPACITY};
use crate::{KeyValue, LeaseId, Result, Revision, StoreError, StoreLimits};

/// The version of the layout of the database file. A file of another
/// version is not opened.
pub const FORMAT_VERSION: u64 = 1;

/// The log: revision → the record that took the store to it.
pub const LOG_TABLE: TableDefinition<'static, u64, &'static [u8]> = TableDefinition::new("log");

/// The lease records: (revision the store was at, position since the
/// last snapshot) → a record of lease changes alone.
pub const LEASE_TABLE: TableDefinition<'static, (u64, u64), &'static [u8]> =
    TableDefinition::new("leases");

/// The snapshot: one row, under [`SNAPSHOT_KEY`], of the snapshot's
/// revision and its bytes.
pub const SNAPSHOT_TABLE: TableDefinition<'static, &'static str, (u64, &'static [u8])> =
    TableDefinition::new("snapshot");

/// The key of the one row of [`SNAPSHOT_TABLE`].
pub const SNAPSHOT_KEY: &str = "latest";

/// Numbers about the store, by name.
pub const META_TABLE: TableDefinition<'static, &'static str, u64> = TableDefinition::new("meta");

/// In [`META_TABLE`]: the [`FORMAT_VERSION`] the file was written in.
pub const META_FORMAT_VERSION: &str = "format_version";

/// In [`META_TABLE`]: the revision the store has reached. The log must
/// lead exactly there.
pub const META_CURRENT_REVISION: &str = "current_revision";

/// In [`META_TABLE`]: the revision the store is compacted to.
pub const META_COMPACTED_REVISION: &str = "compacted_revision";

/// In [`META_TABLE`]: how many records [`LEASE_TABLE`] holds.
pub const META_LEASE_RECORDS: &str = "lease_records";

/// Settings of a [`RedbStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RedbConfig {
    /// How many records the two logs may hold together before the next
    /// write replaces them with a snapshot. At least 1. Default 10 000.
    ///
    /// A smaller number makes opening faster and writing slower: every
    /// checkpoint writes the whole state.
    pub checkpoint_every: u64,
    /// The responses that may wait for each watcher. Default
    /// [`DEFAULT_WATCH_CAPACITY`].
    pub watch_capacity: usize,
}

impl Default for RedbConfig {
    fn default() -> Self {
        Self {
            checkpoint_every: 10_000,
            watch_capacity: DEFAULT_WATCH_CAPACITY,
        }
    }
}

impl RedbConfig {
    /// Checks that `checkpoint_every` is at least 1 and that the watch
    /// capacity is one a [`WatchHub`] takes.
    ///
    /// # Errors
    ///
    /// [`StoreError::InvalidArgument`] naming the setting.
    pub fn validate(&self) -> Result<()> {
        if self.checkpoint_every == 0 {
            return Err(StoreError::InvalidArgument(
                "checkpoint_every must be above zero".into(),
            ));
        }
        WatchHub::new(self.watch_capacity).map(|_| ())
    }
}

/// What a [`RedbStore`] holds on disk, as read from the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RedbStats {
    /// The records in the log.
    pub log_records: u64,
    /// The records in the lease table.
    pub lease_records: u64,
    /// The revision of the snapshot, if one has been written.
    pub snapshot_revision: Option<Revision>,
    /// The size of the snapshot, in bytes; zero if there is none.
    pub snapshot_bytes: u64,
    /// How many checkpoints this handle has made since it was opened.
    pub checkpoints: u64,
}

fn backend(error: impl core::fmt::Display) -> StoreError {
    StoreError::Backend(format!("redb: {error}"))
}

/// An error in what the file holds: it cannot be opened as it is.
fn corrupt(what: impl core::fmt::Display) -> StoreError {
    StoreError::Backend(format!("the store's file is inconsistent: {what}"))
}

fn encode(record: &TxnRecord) -> Result<Vec<u8>> {
    PostcardCodec.encode(record, SCHEMA_V1)
}

/// Decodes a record of one of the logs; `place` says which, for the
/// error.
fn decode(bytes: &[u8], place: impl core::fmt::Display) -> Result<TxnRecord> {
    PostcardCodec
        .decode_as(bytes, SCHEMA_V1)
        .map_err(|error| match error {
            StoreError::Codec(why) => StoreError::Codec(format!("{place}: {why}")),
            other => other,
        })
}

fn set_meta(txn: &WriteTransaction, values: &[(&str, u64)]) -> Result<()> {
    let mut meta = txn.open_table(META_TABLE).map_err(backend)?;
    for (name, value) in values {
        meta.insert(*name, *value).map_err(backend)?;
    }
    Ok(())
}

/// In `txn`: makes `snapshot`, of the state at `revision`, the snapshot
/// row, and empties both logs.
fn replace_logs(txn: &WriteTransaction, revision: Revision, snapshot: &[u8]) -> Result<()> {
    txn.delete_table(LOG_TABLE).map_err(backend)?;
    txn.delete_table(LEASE_TABLE).map_err(backend)?;
    // Made again at once, empty, so that the tables always exist.
    drop(txn.open_table(LOG_TABLE).map_err(backend)?);
    drop(txn.open_table(LEASE_TABLE).map_err(backend)?);
    let mut table = txn.open_table(SNAPSHOT_TABLE).map_err(backend)?;
    table
        .insert(SNAPSHOT_KEY, (revision.get(), snapshot))
        .map_err(backend)?;
    Ok(())
}

/// What only a writer touches. Its lock is the writer lock.
#[derive(Debug)]
struct Writer {
    /// The records in the log.
    log_records: u64,
    /// The records in the lease table; also the position of the next.
    lease_records: u64,
    checkpoints: u64,
    /// Why the store has stopped taking writes, if it has.
    broken: Option<String>,
}

struct Inner {
    db: Database,
    config: RedbConfig,
    writer: Mutex<Writer>,
    state: RwLock<MvccState>,
    /// The hub, and what is on its way to it.
    outbox: Outbox,
    /// How many of the next commits are to fail, for tests.
    fail_commits: AtomicU32,
}

impl core::fmt::Debug for Inner {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RedbStore")
            .field("config", &self.config)
            .field("writer", &self.writer)
            .finish_non_exhaustive()
    }
}

/// The persistent store. See the [module documentation](self).
///
/// Cloning gives another handle to the same store. The file is closed,
/// and may be opened again, when the last handle is dropped; watches
/// then end, without an error.
#[derive(Clone, Debug)]
pub struct RedbStore {
    inner: Arc<Inner>,
}

/// The state in `db` and how many records each log holds. See the
/// [module documentation](self#opening).
fn recover(db: &Database, limits: StoreLimits) -> Result<(MvccState, Writer)> {
    let txn = db.begin_read().map_err(backend)?;
    let meta = txn.open_table(META_TABLE).map_err(backend)?;
    let number = |name: &str| -> Result<u64> {
        meta.get(name)
            .map_err(backend)?
            .map(|value| value.value())
            .ok_or_else(|| corrupt(format_args!("it does not record its {name}")))
    };
    let current_revision = number(META_CURRENT_REVISION)?;
    let compacted_revision = number(META_COMPACTED_REVISION)?;
    let lease_records = number(META_LEASE_RECORDS)?;

    let snapshot = txn.open_table(SNAPSHOT_TABLE).map_err(backend)?;
    let mut state = match snapshot.get(SNAPSHOT_KEY).map_err(backend)? {
        None => MvccState::default(),
        Some(row) => {
            let (revision, bytes) = row.value();
            let state = MvccState::from_snapshot_bytes(bytes).map_err(|error| match error {
                StoreError::Codec(why) => StoreError::Codec(format!("snapshot: {why}")),
                other => other,
            })?;
            if state.revision().get() != revision {
                return Err(corrupt(format_args!(
                    "the snapshot row says revision {revision} and holds a state at revision {}",
                    state.revision()
                )));
            }
            state
        }
    };
    state.set_limits(limits)?;

    let log = txn.open_table(LOG_TABLE).map_err(backend)?;
    let leases = txn.open_table(LEASE_TABLE).map_err(backend)?;
    let mut lease_rows = leases.iter().map_err(backend)?.peekable();
    let mut log_rows = log.iter().map_err(backend)?;
    let mut applied_leases = 0u64;
    let mut applied_log = 0u64;
    loop {
        // The lease records made while the store was at this revision.
        while let Some(row) = lease_rows.peek() {
            let (key, _) = row.as_ref().map_err(backend)?;
            let (at, position) = key.value();
            // The table is in the order the records were made, so the
            // next row is always the next record, whenever it is due.
            if position != applied_leases {
                return Err(corrupt(format_args!(
                    "lease record {applied_leases} is missing: the next is number {position}, \
                     at revision {at}"
                )));
            }
            if at != state.revision().get() {
                break;
            }
            let Some(row) = lease_rows.next() else { break };
            let (_, value) = row.map_err(backend)?;
            let place = format!("lease record {position} at revision {at}");
            let record = decode(value.value(), &place)?;
            if record.advances() || record.revision.get() != at {
                return Err(corrupt(format_args!(
                    "{place} holds a record of revision {} that changes keys or is out of place",
                    record.revision
                )));
            }
            state.apply_record(&record)?;
            applied_leases += 1;
        }
        let Some(row) = log_rows.next() else { break };
        let (key, value) = row.map_err(backend)?;
        let revision = key.value();
        let expected = state.revision().get().checked_add(1);
        if Some(revision) != expected {
            return Err(corrupt(format_args!(
                "the log holds revision {revision} where revision {} should follow revision {}: \
                 records are missing or out of place",
                state.revision().get().saturating_add(1),
                state.revision()
            )));
        }
        let place = format!("log record of revision {revision}");
        let record = decode(value.value(), &place)?;
        if !record.advances() || record.revision.get() != revision {
            return Err(corrupt(format_args!(
                "{place} holds a record of revision {} or one that changes no key",
                record.revision
            )));
        }
        state.apply_record(&record)?;
        applied_log += 1;
    }
    if let Some(row) = lease_rows.next() {
        let (key, _) = row.map_err(backend)?;
        let (at, position) = key.value();
        return Err(corrupt(format_args!(
            "lease record {position} was made at revision {at}, which the log does not lead to"
        )));
    }

    if state.revision().get() != current_revision {
        return Err(corrupt(format_args!(
            "the log ends at revision {} and the store had reached revision {current_revision}: \
             its last records are missing",
            state.revision()
        )));
    }
    if applied_leases != lease_records {
        return Err(corrupt(format_args!(
            "{applied_leases} lease record(s) are there and {lease_records} were written"
        )));
    }
    if state.compacted().get() != compacted_revision {
        return Err(corrupt(format_args!(
            "the state is compacted to revision {} and the store was compacted to revision \
             {compacted_revision}",
            state.compacted()
        )));
    }
    let writer = Writer {
        log_records: applied_log,
        lease_records: applied_leases,
        checkpoints: 0,
        broken: None,
    };
    Ok((state, writer))
}

/// Makes the tables of a new file, and refuses a file of another format.
fn prepare(db: &Database) -> Result<()> {
    let txn = db.begin_write().map_err(backend)?;
    let format = {
        let meta = txn.open_table(META_TABLE).map_err(backend)?;
        let format = meta.get(META_FORMAT_VERSION).map_err(backend)?;
        format.map(|value| value.value())
    };
    match format {
        Some(FORMAT_VERSION) => txn.abort().map_err(backend),
        Some(other) => {
            txn.abort().map_err(backend)?;
            Err(StoreError::Backend(format!(
                "the store's file is of format version {other}; this build reads version \
                 {FORMAT_VERSION}"
            )))
        }
        None => {
            // A new file. One that holds data and no format version is
            // not ours to initialize.
            let mut holds_data = false;
            {
                let log = txn.open_table(LOG_TABLE).map_err(backend)?;
                let leases = txn.open_table(LEASE_TABLE).map_err(backend)?;
                let snapshot = txn.open_table(SNAPSHOT_TABLE).map_err(backend)?;
                for len in [log.len(), leases.len(), snapshot.len()] {
                    holds_data |= len.map_err(backend)? > 0;
                }
            }
            if holds_data {
                txn.abort().map_err(backend)?;
                return Err(corrupt("it holds data and no format version"));
            }
            set_meta(
                &txn,
                &[
                    (META_FORMAT_VERSION, FORMAT_VERSION),
                    (META_CURRENT_REVISION, 0),
                    (META_COMPACTED_REVISION, 0),
                    (META_LEASE_RECORDS, 0),
                ],
            )?;
            txn.commit().map_err(backend)
        }
    }
}

impl RedbStore {
    /// Opens the store in the file at `path`, creating it if it is not
    /// there, and recovers its state. See the
    /// [module documentation](self#opening).
    ///
    /// `limits` are what the store accepts from now on, whatever limits
    /// it was written under.
    ///
    /// # Errors
    ///
    /// * [`StoreError::InvalidArgument`] for invalid `limits` or
    ///   `config`.
    /// * [`StoreError::Backend`] if the file cannot be opened (it is
    ///   open already, in this process or another; its directory is
    ///   missing; it is not a redb database), is of another
    ///   [`FORMAT_VERSION`], or holds a log that does not lead from its
    ///   snapshot to the revision it had reached.
    /// * [`StoreError::Codec`] for a snapshot or a record that does not
    ///   decode.
    pub fn open(path: impl AsRef<Path>, limits: StoreLimits, config: RedbConfig) -> Result<Self> {
        limits.validate()?;
        config.validate()?;
        let db = Database::create(path.as_ref()).map_err(backend)?;
        prepare(&db)?;
        let (state, writer) = recover(&db, limits)?;
        Ok(Self {
            inner: Arc::new(Inner {
                db,
                config,
                writer: Mutex::new(writer),
                state: RwLock::new(state),
                outbox: Outbox::new(WatchHub::new(config.watch_capacity)?),
                fail_commits: AtomicU32::new(0),
            }),
        })
    }

    /// The settings the store was opened with.
    #[must_use]
    pub fn config(&self) -> RedbConfig {
        self.inner.config
    }

    /// The whole state as bytes, as [`MvccState::snapshot_bytes`] gives
    /// them. A store reopened from its file gives the same bytes as the
    /// store that wrote it.
    ///
    /// # Errors
    ///
    /// [`StoreError::Backend`] if the state's lock is poisoned.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>> {
        self.read()?.snapshot_bytes()
    }

    /// What the file holds, read from the file.
    ///
    /// # Errors
    ///
    /// [`StoreError::Backend`] if the file cannot be read.
    pub fn stats(&self) -> Result<RedbStats> {
        let checkpoints = self.writer_lock().checkpoints;
        let txn = self.inner.db.begin_read().map_err(backend)?;
        let log = txn.open_table(LOG_TABLE).map_err(backend)?;
        let leases = txn.open_table(LEASE_TABLE).map_err(backend)?;
        let snapshot = txn.open_table(SNAPSHOT_TABLE).map_err(backend)?;
        let row = snapshot.get(SNAPSHOT_KEY).map_err(backend)?;
        let (snapshot_revision, snapshot_bytes) = match &row {
            Some(row) => {
                let (revision, bytes) = row.value();
                (Some(Revision::new(revision)), bytes.len() as u64)
            }
            None => (None, 0),
        };
        Ok(RedbStats {
            log_records: log.len().map_err(backend)?,
            lease_records: leases.len().map_err(backend)?,
            snapshot_revision,
            snapshot_bytes,
            checkpoints,
        })
    }

    /// Writes a snapshot of the state now and empties both logs, in one
    /// redb transaction. The store does this by itself every
    /// [`RedbConfig::checkpoint_every`] records; calling it before a
    /// planned stop makes the next open quick.
    ///
    /// # Errors
    ///
    /// [`StoreError::Backend`] if the commit fails; the file is then as
    /// it was.
    pub fn checkpoint(&self) -> Result<()> {
        let mut writer = self.writer()?;
        let state = self.read()?;
        let snapshot = state.snapshot_bytes()?;
        let txn = self.inner.db.begin_write().map_err(backend)?;
        replace_logs(&txn, state.revision(), &snapshot)?;
        set_meta(&txn, &[(META_LEASE_RECORDS, 0)])?;
        self.commit(txn)?;
        writer.log_records = 0;
        writer.lease_records = 0;
        writer.checkpoints += 1;
        Ok(())
    }

    /// Makes the next `count` commits fail, as a device that refuses a
    /// write would, without writing anything. For tests of what the
    /// store does then.
    #[doc(hidden)]
    pub fn fail_next_commits(&self, count: u32) {
        self.inner.fail_commits.store(count, Ordering::SeqCst);
    }

    /// The writer lock, whatever state it was left in.
    fn writer_lock(&self) -> MutexGuard<'_, Writer> {
        self.inner
            .writer
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The writer lock, for a write. Refused once the store has stopped.
    fn writer(&self) -> Result<MutexGuard<'_, Writer>> {
        let writer = self.inner.writer.lock().map_err(|_| poisoned("writer"))?;
        match &writer.broken {
            None => Ok(writer),
            Some(why) => Err(StoreError::Backend(format!(
                "the store has stopped taking writes and must be reopened: {why}"
            ))),
        }
    }

    fn read(&self) -> Result<RwLockReadGuard<'_, MvccState>> {
        self.inner.state.read().map_err(|_| poisoned("state"))
    }

    /// Commits `txn` durably, unless a test has asked for it to fail.
    fn commit(&self, txn: WriteTransaction) -> Result<()> {
        // Only ever called under the writer lock: no other thread is
        // between this load and this store.
        let left = self.inner.fail_commits.load(Ordering::SeqCst);
        if left > 0 {
            self.inner.fail_commits.store(left - 1, Ordering::SeqCst);
            txn.abort().map_err(backend)?;
            return Err(backend("injected commit failure"));
        }
        txn.commit().map_err(backend)
    }

    /// Writes `record`, which was planned on `state`, to its log, with
    /// a checkpoint first if one is due. Durable when it returns.
    fn persist(&self, writer: &mut Writer, state: &MvccState, record: &TxnRecord) -> Result<()> {
        let bytes = encode(record)?;
        let due = writer.log_records.saturating_add(writer.lease_records)
            >= self.inner.config.checkpoint_every;
        let snapshot = if due {
            Some(state.snapshot_bytes()?)
        } else {
            None
        };
        let (mut log_records, mut lease_records) = (writer.log_records, writer.lease_records);

        let txn = self.inner.db.begin_write().map_err(backend)?;
        if let Some(snapshot) = &snapshot {
            // The state before the record, and the record after it.
            replace_logs(&txn, state.revision(), snapshot)?;
            (log_records, lease_records) = (0, 0);
        }
        if record.advances() {
            let mut log = txn.open_table(LOG_TABLE).map_err(backend)?;
            log.insert(record.revision.get(), bytes.as_slice())
                .map_err(backend)?;
            log_records += 1;
        } else {
            let mut leases = txn.open_table(LEASE_TABLE).map_err(backend)?;
            leases
                .insert((record.revision.get(), lease_records), bytes.as_slice())
                .map_err(backend)?;
            lease_records += 1;
        }
        set_meta(
            &txn,
            &[
                (META_CURRENT_REVISION, record.revision.get()),
                (META_LEASE_RECORDS, lease_records),
            ],
        )?;
        self.commit(txn)?;

        writer.log_records = log_records;
        writer.lease_records = lease_records;
        writer.checkpoints += u64::from(snapshot.is_some());
        Ok(())
    }

    /// One write: plans it, makes it durable, applies it and tells the
    /// watchers. See the [module documentation](self#writing).
    fn write<T>(&self, plan: impl FnOnce(&MvccState) -> Result<(T, TxnRecord)>) -> Result<T> {
        let mut writer = self.writer()?;
        let (out, record) = {
            let state = self.read()?;
            let (out, record) = plan(&state)?;
            if record.is_empty() {
                return Ok(out);
            }
            self.persist(&mut writer, &state, &record)?;
            (out, record)
        };
        // On disk. Now, and only now, in the state.
        let applied = self
            .inner
            .state
            .write()
            .map_err(|_| poisoned("state"))
            .and_then(|mut state| state.apply_record(&record));
        if let Err(error) = applied {
            // The file is ahead of the state, which no later write may
            // build on.
            writer.broken = Some(error.to_string());
            return Err(error);
        }
        if record.advances() {
            // Queued under the writer lock, so that revisions reach the
            // watchers in order; sent once it is given up.
            self.inner
                .outbox
                .queue_events(record.revision, record.events);
            drop(writer);
            self.inner.outbox.deliver();
        }
        Ok(out)
    }
}

impl KvStore for RedbStore {
    fn current_revision(&self) -> Revision {
        self.inner
            .state
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .revision()
    }

    fn compacted_revision(&self) -> Revision {
        self.inner
            .state
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .compacted()
    }

    fn get(&self, key: &[u8], at: Option<Revision>) -> Result<Option<KeyValue>> {
        self.read()?.get_at(key, at)
    }

    fn range(
        &self,
        prefix: &[u8],
        at: Option<Revision>,
        after_key: Option<&[u8]>,
        limit: u32,
    ) -> Result<RangePage> {
        self.read()?.range_at(prefix, at, after_key, limit)
    }

    fn txn(&self, req: TxnRequest) -> Result<TxnResponse> {
        self.write(|state| state.plan_txn(&req))
    }

    fn watch(&self, prefix: &[u8], from_revision: Revision) -> Result<WatchStream> {
        // No revision is made while the writer lock is held here.
        let _writer = self.writer_lock();
        let state = self.read()?;
        let mut hub = self.inner.outbox.hub();
        open_watch(&state, &mut hub, prefix, from_revision)
    }

    fn compact(&self, revision: Revision) -> Result<()> {
        let mut writer = self.writer()?;
        let compacted = {
            let state = self.read()?;
            if revision == state.compacted() {
                return Ok(());
            }
            // A copy, once per compaction: the compacted state must be
            // on disk before it replaces the one being read.
            let mut compacted = state.clone();
            compacted.compact(revision)?;
            compacted
        };
        let snapshot = compacted.snapshot_bytes()?;
        let txn = self.inner.db.begin_write().map_err(backend)?;
        replace_logs(&txn, compacted.revision(), &snapshot)?;
        set_meta(
            &txn,
            &[
                (META_COMPACTED_REVISION, revision.get()),
                (META_LEASE_RECORDS, 0),
            ],
        )?;
        self.commit(txn)?;
        *self.inner.state.write().map_err(|_| poisoned("state"))? = compacted;
        writer.log_records = 0;
        writer.lease_records = 0;
        writer.checkpoints += 1;
        Ok(())
    }

    fn lease_grant(&self, ttl: DurationMs, now: Timestamp) -> Result<LeaseId> {
        self.write(|state| state.plan_lease_grant(ttl, now))
    }

    fn lease_keepalive(&self, id: LeaseId, now: Timestamp) -> Result<Timestamp> {
        self.write(|state| state.plan_lease_keepalive(id, now))
    }

    fn lease_revoke(&self, id: LeaseId) -> Result<()> {
        self.write(|state| Ok(((), state.plan_lease_revoke(id)?)))
    }

    fn expire_leases(&self, now: Timestamp) -> Result<Vec<LeaseId>> {
        self.write(|state| {
            let record = state.plan_expire(now)?;
            Ok((record.ended().collect(), record))
        })
    }

    fn request_progress(&self) {
        // In line behind every revision already made, as its events are.
        let writer = self.writer_lock();
        self.inner.outbox.queue_progress(self.current_revision());
        drop(writer);
        self.inner.outbox.deliver();
    }
}
