//! When a call that failed is made again.
//!
//! Two questions decide it, and both must say yes:
//!
//! * **May the error pass?** [`ClientError::is_transient`]: the server
//!   was unavailable or busy, did not lead, or could not be reached.
//! * **Is it safe to ask twice?** [`Idempotency`]: a transient error
//!   does not say whether the server carried the request out before
//!   the answer was lost. A [`Safe`](Idempotency::Safe) operation may
//!   be carried out twice without harm; an
//!   [`Unsafe`](Idempotency::Unsafe) one is never repeated by
//!   [`retry`].
//!
//! | Operation | | Why |
//! | --- | --- | --- |
//! | Every read, and every stream's opening | Safe | It changes nothing. |
//! | `WithdrawWorkload` | Safe | Withdrawn twice is withdrawn. If the first attempt was carried out before the second arrives, the second is told the workload has ended; the client's `withdraw` then looks, and takes ended for done. |
//! | `ResizeWorkload` | Safe | It sets a target count; set twice, it is that count. |
//! | `PushSignal` | Safe | A cycle takes a signal it has seen as a repeat. |
//! | `SetHealth`, `InjectFault` | Safe | They set a state; set twice, it is that state. |
//! | `TriggerCycle` | Safe | Asked twice, a cycle runs. |
//! | `Bootstrap` | Safe | It writes only what is missing. |
//! | `SubmitWorkload` | Unsafe | The second attempt finds the first one's workload and is refused. The client's `submit` has a rule of its own for it. |
//! | `SetPolicy` | Unsafe | It is a compare-and-swap: the second attempt finds what the first one wrote and is a conflict. |
//!
//! # Backoff
//!
//! Between attempts the client waits: exponentially longer, and by
//! *full jitter*, a random time between zero and the ceiling
//!
//! ```text
//! min(max_delay_ms, base_delay_ms × 2^(attempt − 1))
//! ```
//!
//! so that clients that failed together do not come back together.
//! The randomness is a [`SplitMix64`] seeded when the client is made:
//! two clients with one seed wait exactly alike, which is what a test
//! wants and a fleet does not, so every client of a fleet gets a seed
//! of its own. Waiting is `tokio::time::sleep`: under a paused clock
//! it takes no time.

use std::future::Future;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use topsched_api::Operation;
use topsched_engine::topsched_core::cycle::rng::{DetRng, SplitMix64};

use super::error::ClientError;

/// How often and how long apart a failed call is made again.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RetryPolicy {
    /// How many times a call is made at the most, the first included.
    /// Zero counts as one. Default 5.
    pub max_attempts: u32,
    /// The ceiling of the first wait, in milliseconds. Default 50.
    pub base_delay_ms: u64,
    /// The ceiling of every wait, in milliseconds. Default 2 000.
    pub max_delay_ms: u64,
    /// Whether a wait is a random part of its ceiling, or all of it.
    /// Default `true`.
    pub jitter: bool,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 5,
            base_delay_ms: 50,
            max_delay_ms: 2_000,
            jitter: true,
        }
    }
}

impl RetryPolicy {
    /// A policy that never asks again.
    pub const NEVER: Self = Self {
        max_attempts: 1,
        base_delay_ms: 0,
        max_delay_ms: 0,
        jitter: false,
    };

    /// How many times a call is made at the most: `max_attempts`, and
    /// at least once.
    #[must_use]
    pub fn attempts(&self) -> u32 {
        self.max_attempts.max(1)
    }

    /// The longest wait after failed attempt number `attempt`, from 1:
    /// `min(max_delay_ms, base_delay_ms × 2^(attempt − 1))`.
    #[must_use]
    pub fn ceiling(&self, attempt: u32) -> Duration {
        let doublings = attempt.saturating_sub(1).min(63);
        let ceiling = self
            .base_delay_ms
            .saturating_mul(1_u64 << doublings)
            .min(self.max_delay_ms);
        Duration::from_millis(ceiling)
    }
}

/// Whether an operation may be carried out twice without harm. See the
/// [module documentation](self).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Idempotency {
    /// Carried out twice, it is as if carried out once: retried.
    Safe,
    /// Carried out twice, it is not: never retried by [`retry`].
    Unsafe,
}

impl Idempotency {
    /// Whether `operation` is safe to carry out twice.
    #[must_use]
    pub fn of(operation: Operation) -> Self {
        match operation {
            Operation::SubmitWorkload | Operation::SetPolicy => Self::Unsafe,
            _ => Self::Safe,
        }
    }
}

/// A policy with the randomness its waits are drawn from. Clones draw
/// from the same generator.
#[derive(Clone, Debug)]
pub struct Retrier {
    policy: RetryPolicy,
    rng: Arc<Mutex<SplitMix64>>,
}

impl Retrier {
    /// A retrier that follows `policy`, with jitter from a generator
    /// seeded with `seed`.
    #[must_use]
    pub fn new(policy: RetryPolicy, seed: u64) -> Self {
        Self {
            policy,
            rng: Arc::new(Mutex::new(SplitMix64::for_stream(seed, "client-retry"))),
        }
    }

    /// The policy.
    #[must_use]
    pub fn policy(&self) -> &RetryPolicy {
        &self.policy
    }

    /// How long to wait after failed attempt number `attempt`, from 1:
    /// with jitter, a random time from zero to the
    /// [ceiling](RetryPolicy::ceiling), both included; without, the
    /// ceiling.
    #[must_use]
    pub fn delay(&self, attempt: u32) -> Duration {
        let ceiling = self.policy.ceiling(attempt);
        if !self.policy.jitter {
            return ceiling;
        }
        let ceiling_ms = u64::try_from(ceiling.as_millis()).unwrap_or(u64::MAX);
        let mut rng = self.rng.lock().unwrap_or_else(PoisonError::into_inner);
        Duration::from_millis(rng.below(ceiling_ms.saturating_add(1)))
    }

    /// Waits as long as [`delay`](Self::delay) says.
    pub async fn wait(&self, attempt: u32) {
        let delay = self.delay(attempt);
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
    }

    /// Makes the call `op` until it is answered, as the
    /// [module documentation](self) says: again only after a transient
    /// error, only if `idempotency` is [`Safe`](Idempotency::Safe), and
    /// at most [`attempts`](RetryPolicy::attempts) times, waiting in
    /// between.
    ///
    /// `op` is told which attempt it is, from 1.
    ///
    /// # Errors
    ///
    /// The error of the last attempt.
    pub async fn retry<F, Fut, T>(
        &self,
        idempotency: Idempotency,
        mut op: F,
    ) -> Result<T, ClientError>
    where
        F: FnMut(u32) -> Fut,
        Fut: Future<Output = Result<T, ClientError>>,
    {
        let attempts = match idempotency {
            Idempotency::Safe => self.policy.attempts(),
            Idempotency::Unsafe => 1,
        };
        let mut attempt = 1;
        loop {
            match op(attempt).await {
                Ok(answer) => return Ok(answer),
                Err(error) if error.is_transient() && attempt < attempts => {
                    self.wait(attempt).await;
                    attempt += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }
}

/// [`Retrier::retry`], as a function: makes the call `op` until it is
/// answered, again only after a transient error and only if
/// `idempotency` is [`Safe`](Idempotency::Safe).
///
/// # Errors
///
/// The error of the last attempt.
pub async fn retry<F, Fut, T>(
    retrier: &Retrier,
    idempotency: Idempotency,
    op: F,
) -> Result<T, ClientError>
where
    F: FnMut(u32) -> Fut,
    Fut: Future<Output = Result<T, ClientError>>,
{
    retrier.retry(idempotency, op).await
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use tokio::time::Instant;

    use super::*;

    fn unavailable() -> ClientError {
        ClientError::Unavailable("try again".into())
    }

    /// Every transient error there is.
    fn transient() -> [ClientError; 4] {
        [
            unavailable(),
            ClientError::NotLeader,
            ClientError::TooSlow { resume_from: None },
            ClientError::Transport("reset".into()),
        ]
    }

    /// Every error that is not.
    fn permanent() -> Vec<ClientError> {
        vec![
            ClientError::InvalidArgument {
                path: "a".into(),
                message: "b".into(),
            },
            ClientError::NotFound {
                kind: "workload".into(),
                id: "w".into(),
            },
            ClientError::AlreadyExists {
                kind: "workload".into(),
                id: "w".into(),
            },
            ClientError::FailedPrecondition {
                message: "no".into(),
                reasons: Vec::new(),
            },
            ClientError::Conflict("changed".into()),
            ClientError::Unauthenticated,
            ClientError::PermissionDenied,
            ClientError::Internal { request_id: None },
        ]
    }

    #[test]
    fn the_defaults_are_the_documented_ones() {
        let policy = RetryPolicy::default();
        assert_eq!(
            (
                policy.max_attempts,
                policy.base_delay_ms,
                policy.max_delay_ms,
                policy.jitter
            ),
            (5, 50, 2_000, true)
        );
        assert_eq!(policy.attempts(), 5);
        assert_eq!(
            RetryPolicy {
                max_attempts: 0,
                ..policy
            }
            .attempts(),
            1
        );
        assert_eq!(RetryPolicy::NEVER.attempts(), 1);
    }

    #[test]
    fn the_ceiling_doubles_up_to_the_longest_wait() {
        let policy = RetryPolicy::default();
        let ceilings: Vec<u128> = (1..=9).map(|n| policy.ceiling(n).as_millis()).collect();
        assert_eq!(
            ceilings,
            [50, 100, 200, 400, 800, 1_600, 2_000, 2_000, 2_000]
        );
        // No overflow, however often.
        assert_eq!(policy.ceiling(u32::MAX).as_millis(), 2_000);
        let huge = RetryPolicy {
            base_delay_ms: u64::MAX,
            max_delay_ms: u64::MAX,
            ..policy
        };
        assert_eq!(huge.ceiling(70).as_millis(), u128::from(u64::MAX));
        assert_eq!(policy.ceiling(0), policy.ceiling(1));
    }

    #[test]
    fn jitter_is_full_and_comes_from_the_seed() {
        let policy = RetryPolicy::default();
        let delays = |seed: u64| -> Vec<u128> {
            let retrier = Retrier::new(policy, seed);
            (0..400)
                .map(|n| retrier.delay(n % 7 + 1).as_millis())
                .collect()
        };
        // The same seed, the same waits; another seed, others.
        assert_eq!(delays(7), delays(7));
        assert_ne!(delays(7), delays(8));
        // Clones draw from one generator: together they make the
        // sequence one retrier makes alone.
        let (a, b) = (Retrier::new(policy, 7), Retrier::new(policy, 7));
        let c = a.clone();
        let split: Vec<u128> = (0..400)
            .map(|n| {
                if n % 2 == 0 { &a } else { &c }
                    .delay(n % 7 + 1)
                    .as_millis()
            })
            .collect();
        let whole: Vec<u128> = (0..400).map(|n| b.delay(n % 7 + 1).as_millis()).collect();
        assert_eq!(split, whole);

        // Full jitter: anywhere from nothing to the ceiling, all of it
        // used.
        let retrier = Retrier::new(policy, 99);
        for attempt in 1..=7 {
            let ceiling = policy.ceiling(attempt).as_millis();
            let drawn: Vec<u128> = (0..2_000)
                .map(|_| retrier.delay(attempt).as_millis())
                .collect();
            assert!(drawn.iter().all(|&delay| delay <= ceiling));
            let (low, high) = (drawn.iter().min().unwrap(), drawn.iter().max().unwrap());
            assert!(*low < ceiling / 10, "attempt {attempt}: never below {low}");
            assert!(
                *high > ceiling * 9 / 10,
                "attempt {attempt}: never above {high}"
            );
            let mean = drawn.iter().sum::<u128>() / 2_000;
            assert!(
                mean > ceiling * 4 / 10 && mean < ceiling * 6 / 10,
                "attempt {attempt}: mean {mean} of {ceiling}"
            );
        }
        // Without jitter, the ceiling itself.
        let plain = Retrier::new(
            RetryPolicy {
                jitter: false,
                ..policy
            },
            1,
        );
        assert_eq!(plain.delay(3).as_millis(), 200);
    }

    #[test]
    fn which_operations_are_safe_to_repeat() {
        let unsafe_ones = [Operation::SubmitWorkload, Operation::SetPolicy];
        for operation in Operation::ALL {
            let expected = if unsafe_ones.contains(&operation) {
                Idempotency::Unsafe
            } else {
                Idempotency::Safe
            };
            assert_eq!(Idempotency::of(operation), expected, "{operation:?}");
        }
        // By name, the ones the rules name.
        for safe in [
            Operation::GetWorkload,
            Operation::ListWorkloads,
            Operation::WithdrawWorkload,
            Operation::ResizeWorkload,
            Operation::SetHealth,
            Operation::PushSignal,
            Operation::TriggerCycle,
            Operation::WatchNotices,
        ] {
            assert_eq!(Idempotency::of(safe), Idempotency::Safe);
        }
    }

    /// Runs an operation that fails with `errors` in turn and then
    /// succeeds, and says how often it was called and how long it took.
    async fn run(
        retrier: &Retrier,
        idempotency: Idempotency,
        errors: Vec<ClientError>,
    ) -> (Result<u32, ClientError>, u32, Duration) {
        let calls = AtomicU32::new(0);
        let started = Instant::now();
        let result = retry(retrier, idempotency, |attempt| {
            let call = calls.fetch_add(1, Ordering::SeqCst);
            assert_eq!(attempt, call + 1, "attempts are numbered from one");
            let outcome = errors.get(call as usize).cloned();
            async move {
                match outcome {
                    Some(error) => Err(error),
                    None => Ok(attempt),
                }
            }
        })
        .await;
        (result, calls.load(Ordering::SeqCst), started.elapsed())
    }

    #[tokio::test(start_paused = true)]
    async fn a_safe_operation_is_made_again_after_a_transient_error() {
        let retrier = Retrier::new(RetryPolicy::default(), 3);
        for failures in 0..5 {
            for error in transient() {
                let (result, calls, took) =
                    run(&retrier, Idempotency::Safe, vec![error; failures]).await;
                assert_eq!(result, Ok(failures as u32 + 1));
                assert_eq!(calls, failures as u32 + 1);
                // It waited, and no longer than the ceilings allow.
                let most: Duration = (1..=failures as u32)
                    .map(|n| retrier.policy().ceiling(n))
                    .sum();
                assert!(took <= most, "{took:?} > {most:?}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn it_gives_up_after_the_last_attempt_with_the_last_error() {
        let retrier = Retrier::new(RetryPolicy::default(), 3);
        let mut errors = vec![unavailable(); 4];
        errors.push(ClientError::Transport("the last".into()));
        errors.push(unavailable());
        let (result, calls, _) = run(&retrier, Idempotency::Safe, errors).await;
        assert_eq!(result, Err(ClientError::Transport("the last".into())));
        assert_eq!(calls, 5);
    }

    #[tokio::test(start_paused = true)]
    async fn without_jitter_the_waits_are_the_ceilings() {
        let policy = RetryPolicy {
            jitter: false,
            ..RetryPolicy::default()
        };
        let retrier = Retrier::new(policy, 0);
        let (result, calls, took) = run(&retrier, Idempotency::Safe, vec![unavailable(); 4]).await;
        assert_eq!((result, calls), (Ok(5), 5));
        assert_eq!(took, Duration::from_millis(50 + 100 + 200 + 400));
    }

    #[tokio::test(start_paused = true)]
    async fn an_unsafe_operation_is_never_made_again() {
        let retrier = Retrier::new(RetryPolicy::default(), 3);
        for error in transient() {
            let (result, calls, took) =
                run(&retrier, Idempotency::Unsafe, vec![error.clone(); 3]).await;
            assert_eq!(result, Err(error));
            assert_eq!(calls, 1);
            assert_eq!(took, Duration::ZERO);
        }
        let (result, calls, _) = run(&retrier, Idempotency::Unsafe, Vec::new()).await;
        assert_eq!((result, calls), (Ok(1), 1));
    }

    #[tokio::test(start_paused = true)]
    async fn an_error_that_will_not_pass_is_not_asked_about_again() {
        let retrier = Retrier::new(RetryPolicy::default(), 3);
        for error in permanent() {
            for idempotency in [Idempotency::Safe, Idempotency::Unsafe] {
                let (result, calls, took) =
                    run(&retrier, idempotency, vec![error.clone(); 3]).await;
                assert_eq!(result, Err(error.clone()));
                assert_eq!((calls, took), (1, Duration::ZERO));
            }
            // Not after transient ones either: it ends the retrying.
            let (result, calls, _) = run(
                &retrier,
                Idempotency::Safe,
                vec![unavailable(), unavailable(), error.clone(), unavailable()],
            )
            .await;
            assert_eq!(result, Err(error));
            assert_eq!(calls, 3);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_policy_of_one_attempt_never_asks_again() {
        for policy in [
            RetryPolicy::NEVER,
            RetryPolicy {
                max_attempts: 0,
                ..RetryPolicy::default()
            },
        ] {
            let retrier = Retrier::new(policy, 3);
            let (result, calls, _) = run(&retrier, Idempotency::Safe, vec![unavailable(); 2]).await;
            assert_eq!((result, calls), (Err(unavailable()), 1));
        }
    }

    /// Any error, by a number.
    fn error_of(n: u64) -> ClientError {
        let (transient, permanent) = (transient(), permanent());
        let n = n as usize % (transient.len() * 3 + permanent.len());
        if n < transient.len() * 3 {
            // Three in four are transient.
            transient[n % transient.len()].clone()
        } else {
            permanent[n - transient.len() * 3].clone()
        }
    }

    #[tokio::test(start_paused = true)]
    async fn random_runs_follow_the_rules() {
        const RUNS: u64 = 2_000;
        let mut retried = 0_u64;
        let mut unsafe_calls = 0_u64;
        let mut longest = Duration::ZERO;
        for seed in 0..RUNS {
            let mut rng = SplitMix64::for_stream(seed, "script");
            let policy = RetryPolicy {
                max_attempts: rng.below(7) as u32,
                base_delay_ms: rng.below(100),
                max_delay_ms: rng.below(1_000),
                jitter: rng.below(2) == 0,
            };
            let retrier = Retrier::new(policy, seed);
            let errors: Vec<ClientError> = (0..rng.below(9))
                .map(|_| error_of(rng.next_u64()))
                .collect();
            let idempotency = if rng.below(2) == 0 {
                Idempotency::Safe
            } else {
                Idempotency::Unsafe
            };
            let (result, calls, took) = run(&retrier, idempotency, errors.clone()).await;

            // What the rules say, worked out here a second time.
            let allowed = match idempotency {
                Idempotency::Safe => policy.attempts() as usize,
                Idempotency::Unsafe => 1,
            };
            let mut expected_calls = 0;
            let mut expected = None;
            for attempt in 1..=allowed {
                expected_calls = attempt;
                match errors.get(attempt - 1) {
                    None => {
                        expected = Some(Ok(attempt as u32));
                        break;
                    }
                    Some(error) if !error.is_transient() || attempt == allowed => {
                        expected = Some(Err(error.clone()));
                        break;
                    }
                    Some(_) => {}
                }
            }
            assert_eq!(Some(result), expected, "seed {seed}");
            assert_eq!(calls as usize, expected_calls, "seed {seed}");
            let most: Duration = (1..expected_calls as u32).map(|n| policy.ceiling(n)).sum();
            assert!(took <= most, "seed {seed}: {took:?} > {most:?}");
            if !policy.jitter {
                assert_eq!(took, most, "seed {seed}");
            }
            // An unsafe operation was made once, whatever happened.
            if idempotency == Idempotency::Unsafe {
                assert_eq!(calls, 1, "seed {seed}");
                unsafe_calls += 1;
            }
            retried += u64::from(calls - 1);
            longest = longest.max(took);
        }
        println!(
            "retry: {RUNS} random runs: {retried} retries, {unsafe_calls} unsafe operations made \
             once each, the longest run waited {longest:?}"
        );
        assert!(retried > RUNS / 4 && unsafe_calls > RUNS / 4);
    }
}
