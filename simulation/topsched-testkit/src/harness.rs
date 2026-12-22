//! Running a property over many seeds, and making what fails small.
//!
//! | Item | What it does |
//! | --- | --- |
//! | [`PropertyRun`] | Runs a property once for each of a set of seeds, on several threads, and reports every seed it fails for: the command that runs it again, what was violated, and a file with both. |
//! | [`Failure`] | What a property found wrong: violations, and whatever helps to look into them. |
//! | [`minimise`] | Delta debugging: the smallest part of a list that still fails. |
//! | [`minimise_scenario`] | The same for a scenario: its fault events first, then its workloads. |
//!
//! # A run
//!
//! ```
//! use topsched_testkit::harness::{Failure, PropertyRun};
//!
//! PropertyRun::new("my-crate", "sums_are_even")
//!     .seeds(32)
//!     .run(|_seed, rng| {
//!         let n = rng.below(1_000);
//!         if (n + n) % 2 == 0 {
//!             Ok(())
//!         } else {
//!             Err(Failure::because(format!("{n} + {n} is odd")))
//!         }
//!     });
//! ```
//!
//! # Which seeds
//!
//! The seeds of a run are those it was given with
//! [`seeds`](PropertyRun::seeds): a count `n` is the seeds `0..n`. Two
//! environment variables change that without a change to the test:
//!
//! * [`SEEDS_ENV`] (`TOPSCHED_SEEDS`) is how many: the run takes that
//!   many seeds from where it starts. A soak sets it high.
//! * [`SEED_ENV`] (`TOPSCHED_SEED`) is one seed, and the run is that
//!   seed alone. It is what a [`ReproLine`] sets.
//!
//! Which seeds are run does not depend on how many threads run them:
//! seed `i` of the set goes to thread `i mod threads`, every thread
//! runs all of its seeds whatever fails, and the failures are reported
//! in the order of the seeds.
//!
//! # What a failure leaves
//!
//! For every seed the property fails for, the run prints the
//! [`ReproLine`] and the violations, and writes
//! `target/topsched-failures/{test}-{seed}.json`: the seed, the line,
//! the violations and the failure's artefact. When all seeds are
//! through it panics once, with every failing seed in the message. A
//! property that panics has failed for that seed, with the panic's
//! message as the violation.

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::{Range, RangeInclusive};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{json, Value};

use topsched_model::workload::Workload;

use crate::gen::faults::{FaultEvent, FaultPlan};
use crate::golden::pretty_json;
use crate::invariants::{report, Severity, Violation};
use crate::seed::SEED_ENV;
use crate::{ReproLine, Result, Rng, Seed, TestkitError};

/// The environment variable that says how many seeds a
/// [`PropertyRun`] runs, instead of the number the test gave.
pub const SEEDS_ENV: &str = "TOPSCHED_SEEDS";

/// The directory, under the build's `target`, that failure files are
/// written to.
pub const FAILURE_DIR: &str = "topsched-failures";

/// The most threads a run uses unless it is told a number.
pub const MAX_DEFAULT_THREADS: usize = 8;

/// The name of the violation a property that panicked is reported
/// with.
pub const PANICKED: &str = "property_panicked";

/// The name of the violation of [`Failure::because`].
pub const PROPERTY_FAILED: &str = "property_failed";

// ---------------------------------------------------------------------
// Failures
// ---------------------------------------------------------------------

/// What a property found wrong for a seed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Failure {
    /// What was violated.
    pub violations: Vec<Violation>,
    /// Whatever helps to look into it: the scenario, a minimised case,
    /// an event log. Written to the failure file.
    pub artefact: Option<Value>,
}

impl Failure {
    /// A failure of `violations`.
    #[must_use]
    pub fn new(violations: Vec<Violation>) -> Self {
        Self {
            violations,
            artefact: None,
        }
    }

    /// A failure that is not an invariant's: one violation, named
    /// [`PROPERTY_FAILED`], that says `message`.
    #[must_use]
    pub fn because(message: impl Into<String>) -> Self {
        Self::new(vec![Violation::new(
            PROPERTY_FAILED,
            Severity::Safety,
            message,
        )])
    }

    /// The failure, with `artefact` to go with it.
    ///
    /// # Panics
    ///
    /// If `artefact` cannot be written as JSON.
    #[must_use]
    #[track_caller]
    pub fn with_artefact<T: Serialize + ?Sized>(mut self, artefact: &T) -> Self {
        let value = serde_json::to_value(artefact)
            .unwrap_or_else(|error| panic!("the artefact cannot be written as JSON: {error}"));
        self.artefact = Some(value);
        self
    }

    /// `Ok` if `violations` is empty, and the failure of them if not:
    /// what a property returns after checking a set of invariants.
    ///
    /// # Errors
    ///
    /// The failure, if anything was violated.
    pub fn check(violations: Vec<Violation>) -> core::result::Result<(), Self> {
        if violations.is_empty() {
            Ok(())
        } else {
            Err(Self::new(violations))
        }
    }
}

impl From<Vec<Violation>> for Failure {
    fn from(violations: Vec<Violation>) -> Self {
        Self::new(violations)
    }
}

impl From<Violation> for Failure {
    fn from(violation: Violation) -> Self {
        Self::new(vec![violation])
    }
}

// ---------------------------------------------------------------------
// Seeds
// ---------------------------------------------------------------------

/// The seeds of a run: so many, from one on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Seeds {
    /// The first seed.
    pub start: u64,
    /// How many.
    pub count: u64,
}

impl Seeds {
    /// The seeds, in order. The set ends at the largest seed there is.
    pub fn iter(self) -> impl Iterator<Item = Seed> {
        (0..self.count)
            .map_while(move |offset| self.start.checked_add(offset))
            .map(Seed::new)
    }
}

impl From<u64> for Seeds {
    /// A count `n`: the seeds `0..n`.
    fn from(count: u64) -> Self {
        Self { start: 0, count }
    }
}

impl From<Range<u64>> for Seeds {
    fn from(range: Range<u64>) -> Self {
        Self {
            start: range.start,
            count: range.end.saturating_sub(range.start),
        }
    }
}

impl From<RangeInclusive<u64>> for Seeds {
    fn from(range: RangeInclusive<u64>) -> Self {
        let (start, end) = (*range.start(), *range.end());
        Self {
            start,
            count: if end < start {
                0
            } else {
                (end - start).saturating_add(1)
            },
        }
    }
}

impl From<Range<Seed>> for Seeds {
    fn from(range: Range<Seed>) -> Self {
        (range.start.get()..range.end.get()).into()
    }
}

impl From<RangeInclusive<Seed>> for Seeds {
    fn from(range: RangeInclusive<Seed>) -> Self {
        (range.start().get()..=range.end().get()).into()
    }
}

impl From<Seed> for Seeds {
    /// One seed.
    fn from(seed: Seed) -> Self {
        Self {
            start: seed.get(),
            count: 1,
        }
    }
}

// ---------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------

type Lookup = Box<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// A property, run once for each of a set of seeds. See the
/// [module documentation](self).
pub struct PropertyRun {
    package: String,
    test: String,
    seeds: Seeds,
    threads: Option<usize>,
    failure_dir: Option<PathBuf>,
    lookup: Lookup,
}

impl std::fmt::Debug for PropertyRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PropertyRun")
            .field("package", &self.package)
            .field("test", &self.test)
            .field("seeds", &self.seeds)
            .field("threads", &self.threads)
            .field("failure_dir", &self.failure_dir)
            .finish_non_exhaustive()
    }
}

/// A seed a property failed for.
#[derive(Clone, Debug, PartialEq)]
pub struct SeedFailure {
    /// The seed.
    pub seed: Seed,
    /// What the property found wrong.
    pub failure: Failure,
    /// The command that runs the test again with the seed.
    pub repro: ReproLine,
    /// The failure file, or why it could not be written.
    pub file: core::result::Result<PathBuf, String>,
}

/// What a run came to.
#[derive(Clone, Debug, PartialEq)]
pub struct RunReport {
    /// The package of the test.
    pub package: String,
    /// The test.
    pub test: String,
    /// The seeds that were run, in order.
    pub seeds: Vec<Seed>,
    /// The threads they were run on.
    pub threads: usize,
    /// The seeds the property failed for, in the order of the seeds.
    pub failures: Vec<SeedFailure>,
}

impl RunReport {
    /// Whether the property held for every seed.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.failures.is_empty()
    }

    /// The summary a failed run panics with: how many seeds failed of
    /// how many, and for each its violations' invariants, its
    /// [`ReproLine`] and its failure file.
    #[must_use]
    pub fn summary(&self) -> String {
        use std::fmt::Write as _;
        let mut out = format!(
            "{}: {} of {} seed(s) failed",
            self.test,
            self.failures.len(),
            self.seeds.len()
        );
        for failed in &self.failures {
            let mut names: Vec<&str> = failed
                .failure
                .violations
                .iter()
                .map(|violation| violation.invariant)
                .collect();
            names.dedup();
            let _ = write!(
                out,
                "\n  seed {}: {} violation(s) [{}]\n    {}",
                failed.seed,
                failed.failure.violations.len(),
                names.join(", "),
                failed.repro
            );
            match &failed.file {
                Ok(path) => {
                    let _ = write!(out, "\n    {}", path.display());
                }
                Err(why) => {
                    let _ = write!(out, "\n    (no failure file: {why})");
                }
            }
        }
        out
    }
}

impl PropertyRun {
    /// A run of the test `test_name` of `package`: what its
    /// [`ReproLine`]s say. One seed, seed 0, until it is given more.
    #[must_use]
    pub fn new(package: impl Into<String>, test_name: impl Into<String>) -> Self {
        Self {
            package: package.into(),
            test: test_name.into(),
            seeds: Seeds { start: 0, count: 1 },
            threads: None,
            failure_dir: None,
            lookup: Box::new(|var| std::env::var(var).ok()),
        }
    }

    /// The seeds to run: a count `n` for the seeds `0..n`, or a range
    /// of seeds. [`SEEDS_ENV`] overrides how many, and [`SEED_ENV`]
    /// the whole set: see the [module documentation](self#which-seeds).
    #[must_use]
    pub fn seeds(mut self, seeds: impl Into<Seeds>) -> Self {
        self.seeds = seeds.into();
        self
    }

    /// How many threads to run on: by default as many as the machine
    /// runs at once, [`MAX_DEFAULT_THREADS`] at most. At least one.
    #[must_use]
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads.max(1));
        self
    }

    /// Where the failure files go, instead of `topsched-failures`
    /// under the build's `target` directory.
    #[must_use]
    pub fn failure_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.failure_dir = Some(dir.into());
        self
    }

    /// Reads [`SEEDS_ENV`] and [`SEED_ENV`] through `lookup` instead
    /// of from the environment: for a run that must not be changed
    /// from outside, and for tests of the harness itself.
    #[must_use]
    pub fn env(mut self, lookup: impl Fn(&str) -> Option<String> + Send + Sync + 'static) -> Self {
        self.lookup = Box::new(lookup);
        self
    }

    /// The seeds the run will take, in order: what it was given, as
    /// the environment changes it.
    ///
    /// # Panics
    ///
    /// If [`SEED_ENV`] is set and is not a seed, or [`SEEDS_ENV`] is
    /// set and is not a number: whoever set it asked for something in
    /// particular.
    #[must_use]
    #[track_caller]
    pub fn planned_seeds(&self) -> Vec<Seed> {
        match Seed::from_lookup(&[SEED_ENV], |var| (self.lookup)(var)) {
            Ok(Some(seed)) => return vec![seed],
            Ok(None) => {}
            Err(error) => panic!("the seed in {SEED_ENV}: {error}"),
        }
        let mut seeds = self.seeds;
        if let Some(value) = (self.lookup)(SEEDS_ENV).filter(|value| !value.trim().is_empty()) {
            let digits = value.trim().replace('_', "");
            seeds.count = digits
                .parse()
                .unwrap_or_else(|_| panic!("{SEEDS_ENV} is {value:?}, which is not a number"));
        }
        seeds.iter().collect()
    }

    /// The directory the failure files go to.
    #[must_use]
    pub fn failure_dir_path(&self) -> PathBuf {
        self.failure_dir.clone().unwrap_or_else(default_failure_dir)
    }

    /// The failure file of `seed`: `{test}-{seed}.json` in the failure
    /// directory, with what in the test's name is no letter, digit,
    /// `_`, `.` or `-` written `_`.
    #[must_use]
    pub fn failure_file(&self, seed: Seed) -> PathBuf {
        self.failure_dir_path()
            .join(format!("{}-{seed}.json", file_stem(&self.test)))
    }

    /// Runs `property` for every seed, with a generator made from the
    /// seed, and returns what came of it. Every failing seed is
    /// printed and its failure file written; nothing panics.
    ///
    /// # Panics
    ///
    /// As [`planned_seeds`](Self::planned_seeds).
    #[track_caller]
    pub fn try_run<F>(&self, property: F) -> RunReport
    where
        F: Fn(Seed, &mut Rng) -> core::result::Result<(), Failure> + Sync,
    {
        let seeds = self.planned_seeds();
        let threads = self
            .threads
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map_or(1, std::num::NonZero::get)
                    .min(MAX_DEFAULT_THREADS)
            })
            .clamp(1, seeds.len().max(1));
        let dir = self.failure_dir_path();
        let stem = file_stem(&self.test);

        // Seed i goes to thread i mod threads.
        let run_one = |seed: Seed| -> Option<Failure> {
            let context = Current {
                dir: dir.clone(),
                stem: stem.clone(),
                seed,
            };
            CURRENT.with(|current| *current.borrow_mut() = Some(context));
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                let mut rng = Rng::new(seed);
                property(seed, &mut rng)
            }));
            CURRENT.with(|current| *current.borrow_mut() = None);
            match outcome {
                Ok(Ok(())) => None,
                Ok(Err(failure)) => Some(failure),
                Err(panic) => Some(Failure::new(vec![Violation::new(
                    PANICKED,
                    Severity::Safety,
                    format!("the property panicked: {}", panic_message(&*panic)),
                )])),
            }
        };
        let mut outcomes: Vec<Option<Failure>> = vec![None; seeds.len()];
        if threads == 1 {
            for (index, seed) in seeds.iter().enumerate() {
                outcomes[index] = run_one(*seed);
            }
        } else {
            let parts: Vec<Vec<(usize, Option<Failure>)>> = std::thread::scope(|scope| {
                let workers: Vec<_> = (0..threads)
                    .map(|thread| {
                        let (seeds, run_one) = (&seeds, &run_one);
                        scope.spawn(move || {
                            (thread..seeds.len())
                                .step_by(threads)
                                .map(|index| (index, run_one(seeds[index])))
                                .collect()
                        })
                    })
                    .collect();
                workers
                    .into_iter()
                    .map(|worker| match worker.join() {
                        Ok(part) => part,
                        Err(panic) => std::panic::resume_unwind(panic),
                    })
                    .collect()
            });
            for (index, outcome) in parts.into_iter().flatten() {
                outcomes[index] = outcome;
            }
        }

        // Reported in the order of the seeds, whatever thread ran them.
        let mut failures = Vec::new();
        for (seed, outcome) in seeds.iter().zip(outcomes) {
            let Some(failure) = outcome else { continue };
            let repro = ReproLine::new(*seed, self.test.clone(), self.package.clone());
            let file = self.write_failure(*seed, &failure, &repro);
            eprintln!(
                "\n{}: seed {seed} failed\n{repro}\n{}",
                self.test,
                report(&failure.violations)
            );
            match &file {
                Ok(path) => eprintln!("written to {}", path.display()),
                Err(why) => eprintln!("the failure file could not be written: {why}"),
            }
            failures.push(SeedFailure {
                seed: *seed,
                failure,
                repro,
                file,
            });
        }
        RunReport {
            package: self.package.clone(),
            test: self.test.clone(),
            seeds,
            threads,
            failures,
        }
    }

    /// Runs `property` for every seed, with a generator made from the
    /// seed. For every seed it fails for, prints the [`ReproLine`] and
    /// the violations and writes the failure file; and when every seed
    /// is through, panics once with the [summary](RunReport::summary)
    /// if any failed.
    ///
    /// # Panics
    ///
    /// If the property failed for a seed; and as
    /// [`planned_seeds`](Self::planned_seeds).
    #[track_caller]
    pub fn run<F>(&self, property: F)
    where
        F: Fn(Seed, &mut Rng) -> core::result::Result<(), Failure> + Sync,
    {
        let report = self.try_run(property);
        assert!(report.passed(), "{}", report.summary());
    }

    /// Writes the failure file of `seed`.
    fn write_failure(
        &self,
        seed: Seed,
        failure: &Failure,
        repro: &ReproLine,
    ) -> core::result::Result<PathBuf, String> {
        let path = self.failure_file(seed);
        let content = json!({
            "package": self.package,
            "test": self.test,
            "seed": seed.to_string(),
            "repro": repro.to_string(),
            "violations": failure.violations,
            "artefact": failure.artefact,
        });
        write_file(&path, &pretty_json(&content)).map_err(|error| error.to_string())?;
        Ok(path)
    }
}

/// `name` as part of a file name.
fn file_stem(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn write_file(path: &Path, content: &str) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)
            .map_err(|error| TestkitError::Io(format!("{}: {error}", dir.display())))?;
    }
    std::fs::write(path, content)
        .map_err(|error| TestkitError::Io(format!("{}: {error}", path.display())))
}

/// What a panic said.
fn panic_message(panic: &(dyn Any + Send)) -> String {
    if let Some(text) = panic.downcast_ref::<&str>() {
        (*text).to_owned()
    } else if let Some(text) = panic.downcast_ref::<String>() {
        text.clone()
    } else {
        "(a panic that is not a string)".to_owned()
    }
}

/// `topsched-failures` under the build's `target` directory: that of
/// `CARGO_TARGET_DIR` if it is set, else the directory called `target`
/// that the running test is in, else `target` beside the nearest
/// `Cargo.lock` above the working directory, else `target` in the
/// working directory.
#[must_use]
pub fn default_failure_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("CARGO_TARGET_DIR").filter(|dir| !dir.is_empty()) {
        return PathBuf::from(dir).join(FAILURE_DIR);
    }
    if let Ok(exe) = std::env::current_exe() {
        // The outermost: a test's binary may be several directories
        // down.
        let target = exe
            .ancestors()
            .filter(|dir| dir.file_name().is_some_and(|name| name == "target"))
            .last();
        if let Some(target) = target {
            return target.join(FAILURE_DIR);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(root) = cwd.ancestors().find(|dir| dir.join("Cargo.lock").is_file()) {
            return root.join("target").join(FAILURE_DIR);
        }
    }
    PathBuf::from("target").join(FAILURE_DIR)
}

// ---------------------------------------------------------------------
// Minimisation
// ---------------------------------------------------------------------

/// How a minimisation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum MinimiseStatus {
    /// What is returned fails, and with any one item taken out it does
    /// not: it is 1-minimal.
    Minimal,
    /// The runs ran out. What is returned fails and is the smallest
    /// that was found, but may be made smaller yet.
    BudgetReached,
    /// The whole list does not fail: there is nothing to minimise, and
    /// the list is returned as it was.
    DidNotFail,
}

/// What [`minimise`] returns: the items that are left, and whether
/// they are 1-minimal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Minimised<T> {
    /// The items that are left, in the order they were in.
    pub items: Vec<T>,
    /// How the minimisation ended.
    pub status: MinimiseStatus,
    /// How many times the items were run.
    pub runs: u32,
}

impl<T> Minimised<T> {
    /// Whether the items are 1-minimal: they fail, and with any one of
    /// them taken out they do not.
    #[must_use]
    pub fn is_minimal(&self) -> bool {
        self.status == MinimiseStatus::Minimal
    }

    /// The items that are left.
    #[must_use]
    pub fn into_items(self) -> Vec<T> {
        self.items
    }
}

/// Splits `0..len` into `parts` runs as equal as can be.
fn chunks(len: usize, parts: usize) -> Vec<Range<usize>> {
    let mut out = Vec::with_capacity(parts);
    let mut start = 0;
    for part in 0..parts {
        let end = start + (len - start) / (parts - part);
        out.push(start..end);
        start = end;
    }
    out
}

/// The smallest part of `items` that still fails, found by delta
/// debugging (Zeller's *ddmin*).
///
/// `still_fails` is given a part of the items, in their order, and
/// says whether the failure is still there. The list is cut into
/// parts; if a part fails alone, the search goes on in it; if the list
/// without a part fails, the part is dropped; if neither, the parts
/// are made half as large. It ends when every part is one item and
/// none can be dropped.
///
/// What is returned is then **1-minimal**: it fails, and it does not
/// fail with any single item taken out. It need not be the smallest
/// failing part there is. If `still_fails` has been asked `max_runs`
/// times before that, the smallest failing part found so far is
/// returned instead, and the [status](Minimised::status) says so. A
/// part is never run twice: what was asked is remembered, and only
/// what is run counts.
///
/// ```
/// use topsched_testkit::harness::minimise;
///
/// // It fails whenever 3 and 7 are both there.
/// let found = minimise(
///     (0..100).collect(),
///     |part: &[u32]| part.contains(&3) && part.contains(&7),
///     1_000,
/// );
/// assert_eq!(found.items, [3, 7]);
/// assert!(found.is_minimal());
/// ```
pub fn minimise<T: Clone>(
    items: Vec<T>,
    mut still_fails: impl FnMut(&[T]) -> bool,
    max_runs: u32,
) -> Minimised<T> {
    let mut runs = 0_u32;
    let mut asked: HashMap<Vec<usize>, bool> = HashMap::new();
    // `None` when the runs have run out.
    let mut test = |indices: &[usize], runs: &mut u32| -> Option<bool> {
        if let Some(known) = asked.get(indices) {
            return Some(*known);
        }
        if *runs >= max_runs {
            return None;
        }
        *runs += 1;
        let part: Vec<T> = indices.iter().map(|index| items[*index].clone()).collect();
        let fails = still_fails(&part);
        asked.insert(indices.to_vec(), fails);
        Some(fails)
    };
    let pick = |indices: &[usize]| indices.iter().map(|index| items[*index].clone()).collect();

    let mut current: Vec<usize> = (0..items.len()).collect();
    match test(&current, &mut runs) {
        Some(true) => {}
        Some(false) => {
            return Minimised {
                items: pick(&current),
                status: MinimiseStatus::DidNotFail,
                runs,
            }
        }
        None => {
            return Minimised {
                items: pick(&current),
                status: MinimiseStatus::BudgetReached,
                runs,
            }
        }
    }

    let mut parts = 2;
    let mut status = MinimiseStatus::Minimal;
    'search: while current.len() >= 2 {
        let parts_now = parts.min(current.len());
        let ranges = chunks(current.len(), parts_now);
        // A part that fails alone.
        for range in &ranges {
            let part = &current[range.clone()];
            match test(part, &mut runs) {
                Some(true) => {
                    current = part.to_vec();
                    parts = 2;
                    continue 'search;
                }
                Some(false) => {}
                None => {
                    status = MinimiseStatus::BudgetReached;
                    break 'search;
                }
            }
        }
        // The list without a part. Of two parts, each is the other's
        // rest and has been asked.
        if parts_now > 2 {
            for range in &ranges {
                let rest: Vec<usize> = current[..range.start]
                    .iter()
                    .chain(&current[range.end..])
                    .copied()
                    .collect();
                match test(&rest, &mut runs) {
                    Some(true) => {
                        current = rest;
                        parts = (parts_now - 1).max(2);
                        continue 'search;
                    }
                    Some(false) => {}
                    None => {
                        status = MinimiseStatus::BudgetReached;
                        break 'search;
                    }
                }
            }
        }
        if parts_now >= current.len() {
            // Every part was one item, and none could be dropped.
            break;
        }
        parts = (parts_now * 2).min(current.len());
    }
    // One item is minimal only if nothing at all does not fail.
    if status == MinimiseStatus::Minimal && current.len() == 1 {
        match test(&[], &mut runs) {
            Some(true) => current.clear(),
            Some(false) => {}
            None => status = MinimiseStatus::BudgetReached,
        }
    }
    Minimised {
        items: pick(&current),
        status,
        runs,
    }
}

/// The most runs [`minimise_scenario`] spends on the fault events, and
/// again on the workloads.
pub const SCENARIO_MAX_RUNS: u32 = 2_000;

/// A scenario made small by [`minimise_scenario`].
#[derive(Clone, Debug, PartialEq)]
pub struct MinimisedScenario {
    /// The workloads that are left, in the order they were in.
    pub workloads: Vec<Workload>,
    /// The fault events that are left, in the order they were in.
    pub faults: FaultPlan,
    /// How many workloads and fault events the scenario had.
    pub original: (usize, usize),
    /// How minimising the fault events ended.
    pub faults_status: MinimiseStatus,
    /// How minimising the workloads ended.
    pub workloads_status: MinimiseStatus,
    /// How many times the scenario was run.
    pub runs: u32,
    /// The file the case was written to, if it was: see
    /// [`minimise_scenario`].
    pub written: Option<PathBuf>,
}

impl MinimisedScenario {
    /// Whether the scenario fails as it is and with any single
    /// workload or fault event taken out does not.
    #[must_use]
    pub fn is_minimal(&self) -> bool {
        self.faults_status == MinimiseStatus::Minimal
            && self.workloads_status == MinimiseStatus::Minimal
    }

    /// Whether the scenario failed at all.
    #[must_use]
    pub fn failed(&self) -> bool {
        self.faults_status != MinimiseStatus::DidNotFail
    }

    /// The case as JSON: the workloads and fault events that are left,
    /// how many there were, how many runs it took and whether what is
    /// left is minimal. What the file holds, and what a [`Failure`]
    /// takes as its artefact.
    #[must_use]
    pub fn to_json(&self) -> Value {
        json!({
            "workloads": self.workloads,
            "faults": self.faults.events,
            "original": {
                "workloads": self.original.0,
                "fault_events": self.original.1,
            },
            "status": {
                "workloads": self.workloads_status,
                "faults": self.faults_status,
            },
            "minimal": self.is_minimal(),
            "runs": self.runs,
        })
    }

    /// Writes the case beside `failure_file`, as
    /// `{name}.min.json` for a failure file `{name}.json`, and returns
    /// where.
    ///
    /// # Errors
    ///
    /// [`TestkitError::Io`] if the file cannot be written.
    pub fn write_beside(&self, failure_file: &Path) -> Result<PathBuf> {
        let path = failure_file.with_extension("min.json");
        write_file(&path, &pretty_json(&self.to_json()))?;
        Ok(path)
    }
}

/// What a [`PropertyRun`] is running on this thread.
struct Current {
    dir: PathBuf,
    stem: String,
    seed: Seed,
}

thread_local! {
    static CURRENT: RefCell<Option<Current>> = const { RefCell::new(None) };
}

/// Makes a failing scenario small: first its fault events, with every
/// workload there, then its workloads, with the fault events that are
/// left. Each is [minimised](minimise) in at most
/// [`SCENARIO_MAX_RUNS`] runs.
///
/// `run` is given workloads and a fault plan and says whether the
/// failure is still there: `true` if it is. It must depend on nothing
/// but what it is given.
///
/// Called from the property of a [`PropertyRun`], it writes the
/// minimised case next to the failure file of the seed that is being
/// run, as `{test}-{seed}.min.json`, and says where in
/// [`written`](MinimisedScenario::written). Called from anywhere else
/// it writes nothing; [`MinimisedScenario::write_beside`] does. A
/// scenario that does not fail is returned as it is, and nothing is
/// written.
pub fn minimise_scenario(
    workloads: &[Workload],
    faults: &FaultPlan,
    mut run: impl FnMut(&[Workload], &FaultPlan) -> bool,
) -> MinimisedScenario {
    let plan = |events: &[(u64, FaultEvent)]| FaultPlan {
        // A part of events in order is in order.
        events: events.to_vec(),
        arrivals: Vec::new(),
    };
    let events = minimise(
        faults.events.clone(),
        |events| run(workloads, &plan(events)),
        SCENARIO_MAX_RUNS,
    );
    let mut found = MinimisedScenario {
        workloads: workloads.to_vec(),
        faults: faults.clone(),
        original: (workloads.len(), faults.events.len()),
        faults_status: events.status,
        workloads_status: events.status,
        runs: events.runs,
        written: None,
    };
    if events.status == MinimiseStatus::DidNotFail {
        return found;
    }
    found.faults = plan(&events.items);
    let kept = minimise(
        workloads.to_vec(),
        |workloads| run(workloads, &found.faults),
        SCENARIO_MAX_RUNS,
    );
    found.runs += kept.runs;
    found.workloads_status = kept.status;
    found.workloads = kept.items;

    let beside = CURRENT.with(|current| {
        current.borrow().as_ref().map(|current| {
            current
                .dir
                .join(format!("{}-{}.json", current.stem, current.seed))
        })
    });
    if let Some(failure_file) = beside {
        match found.write_beside(&failure_file) {
            Ok(path) => found.written = Some(path),
            Err(error) => eprintln!("the minimised case could not be written: {error}"),
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_are_a_count_or_a_range() {
        let seeds = |seeds: Seeds| seeds.iter().map(Seed::get).collect::<Vec<_>>();
        assert_eq!(seeds(3.into()), [0, 1, 2]);
        assert_eq!(seeds((5..8).into()), [5, 6, 7]);
        assert_eq!(seeds((5..=8).into()), [5, 6, 7, 8]);
        assert_eq!(seeds((Seed::new(2)..Seed::new(4)).into()), [2, 3]);
        assert_eq!(seeds((Seed::new(2)..=Seed::new(4)).into()), [2, 3, 4]);
        assert_eq!(seeds(Seed::new(9).into()), [9]);
        assert!(seeds(0.into()).is_empty());
        #[allow(clippy::reversed_empty_ranges)]
        let backwards = seeds((8..5).into());
        assert!(backwards.is_empty());
        // The set ends where the seeds do.
        assert_eq!(
            seeds((u64::MAX - 1..=u64::MAX).into()),
            [u64::MAX - 1, u64::MAX]
        );
        let overrun = Seeds {
            start: u64::MAX,
            count: 5,
        };
        assert_eq!(seeds(overrun), [u64::MAX]);
    }

    #[test]
    fn chunks_cover_the_list_in_parts_as_equal_as_can_be() {
        for len in 1..40 {
            for parts in 1..=len {
                let ranges = chunks(len, parts);
                assert_eq!(ranges.len(), parts);
                assert_eq!(ranges[0].start, 0);
                assert_eq!(ranges[parts - 1].end, len);
                for pair in ranges.windows(2) {
                    assert_eq!(pair[0].end, pair[1].start);
                }
                let sizes: Vec<usize> = ranges.iter().map(ExactSizeIterator::len).collect();
                let (least, most) = (sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
                assert!(
                    *least >= 1 && most - least <= 1,
                    "{len} in {parts}: {sizes:?}"
                );
            }
        }
    }

    #[test]
    fn the_edges_of_minimise() {
        // Nothing fails: the list comes back.
        let kept = minimise(vec![1, 2, 3], |_| false, 100);
        assert_eq!(
            (kept.items.as_slice(), kept.status, kept.runs),
            (&[1, 2, 3][..], MinimiseStatus::DidNotFail, 1)
        );
        // Everything fails, the empty list too.
        let none = minimise(vec![1, 2, 3], |_| true, 100);
        assert!(none.items.is_empty() && none.is_minimal());
        // An empty list that fails.
        let empty = minimise(Vec::<u8>::new(), |_| true, 100);
        assert!(empty.items.is_empty() && empty.is_minimal() && empty.runs == 1);
        // One culprit of one.
        let one = minimise(vec![7], |part: &[u8]| part.contains(&7), 100);
        assert_eq!(one.items, [7]);
        assert!(one.is_minimal());
        // No runs at all.
        let unrun = minimise(vec![1, 2], |_| true, 0);
        assert_eq!(
            (unrun.items.as_slice(), unrun.status, unrun.runs),
            (&[1, 2][..], MinimiseStatus::BudgetReached, 0)
        );
    }

    #[test]
    fn a_budget_that_runs_out_returns_the_smallest_found() {
        let culprits = [13_u32, 400, 777];
        let fails = |part: &[u32]| culprits.iter().all(|culprit| part.contains(culprit));
        let whole = minimise((0..1_000).collect(), fails, 10_000);
        assert_eq!(whole.items, culprits);
        assert!(whole.is_minimal());
        let mut sizes = Vec::new();
        for max_runs in [1, 3, 8, 20, whole.runs - 1] {
            let cut = minimise((0..1_000).collect(), fails, max_runs);
            assert_eq!(cut.status, MinimiseStatus::BudgetReached, "{max_runs}");
            assert!(cut.runs <= max_runs);
            // What is returned still fails.
            assert!(fails(&cut.items), "{max_runs}");
            sizes.push(cut.items.len());
        }
        // More runs, no larger a result.
        assert!(sizes.windows(2).all(|pair| pair[0] >= pair[1]), "{sizes:?}");
        // With just enough it is minimal.
        assert!(minimise((0..1_000).collect(), fails, whole.runs).is_minimal());
    }

    /// For predicates of every kind — not only "these items are all
    /// there" — what comes back fails, and does not with any one item
    /// taken out.
    #[test]
    fn the_result_is_one_minimal_for_any_predicate() {
        let mut rng = Rng::new(Seed::new(2_024));
        for case in 0..400 {
            let len = 1 + rng.below(40) as usize;
            let items: Vec<u32> = (0..len as u32).collect();
            // The sum of what is there, weighted, reaches a threshold;
            // or two of three culprits are there; or the count is odd
            // and a culprit is there.
            let weights: Vec<u64> = (0..len).map(|_| rng.below(10)).collect();
            let threshold = 1 + rng.below(weights.iter().sum::<u64>().max(1));
            let culprits: Vec<u32> = (0..3).map(|_| rng.below(len as u64) as u32).collect();
            let kind = case % 3;
            let fails = |part: &[u32]| match kind {
                0 => part.iter().map(|item| weights[*item as usize]).sum::<u64>() >= threshold,
                1 => {
                    culprits
                        .iter()
                        .filter(|culprit| part.contains(culprit))
                        .count()
                        >= 2
                }
                _ => part.len() % 2 == 1 && part.contains(&culprits[0]),
            };
            let found = minimise(items.clone(), fails, 100_000);
            if !fails(&items) {
                assert_eq!(found.status, MinimiseStatus::DidNotFail);
                assert_eq!(found.items, items);
                continue;
            }
            assert!(found.is_minimal(), "case {case}");
            assert!(
                fails(&found.items),
                "case {case}: {:?} does not fail",
                found.items
            );
            for out in 0..found.items.len() {
                let mut rest = found.items.clone();
                rest.remove(out);
                assert!(
                    !fails(&rest),
                    "case {case}: {:?} fails without item {out}",
                    found.items
                );
            }
            // In the order it was in.
            assert!(found.items.windows(2).all(|pair| pair[0] < pair[1]));
        }
    }

    #[test]
    fn a_part_is_never_run_twice() {
        let mut seen = std::collections::HashSet::new();
        let found = minimise(
            (0..64_u32).collect(),
            |part: &[u32]| {
                assert!(seen.insert(part.to_vec()), "{part:?} was run twice");
                part.contains(&5) && part.contains(&40) && part.contains(&41)
            },
            10_000,
        );
        assert_eq!(found.items, [5, 40, 41]);
        assert_eq!(found.runs as usize, seen.len());
    }

    #[test]
    fn a_test_name_becomes_part_of_a_file_name() {
        assert_eq!(
            file_stem("soak::no_double_booking"),
            "soak__no_double_booking"
        );
        assert_eq!(file_stem("a b/c\\d"), "a_b_c_d");
        assert_eq!(file_stem("fine-name_1.2"), "fine-name_1.2");
    }

    #[test]
    fn the_failure_directory_is_under_target() {
        let dir = default_failure_dir();
        assert!(dir.ends_with(FAILURE_DIR), "{}", dir.display());
        assert!(dir.parent().is_some());
    }
}
