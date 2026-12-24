//! The feed of a live server, against a real one on loopback sockets:
//! a `LiveRuntime` with an `AutoAgent` beside it.
//!
//! What the feed shows is what the API says: its allocations are the
//! ones `ListAllocations` returns at the same revision. And when the
//! server goes, the feed ends.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use topsched_runtime::api::service::AllocationFilters;
use topsched_runtime::client::{ClientConfig, RetryPolicy, RuntimeClient};
use topsched_runtime::embedded::{AgentBehaviour, LiveConfig, LiveRuntime};
use topsched_runtime::prelude::*;
use topsched_runtime::testing::{BootstrapBundle, ClusterPreset, WorkloadFactory};
use topsched_viz::model::{
    CellState, ControlCmd, EventKind, Frame, FrameInput, FrameSource, JobSlots, Layout, LiveFeed,
    LiveFeedConfig, PollBudget, SourceControls, SourceUpdate,
};
use topsched_viz::topsched_core::model::allocation::{Allocation, AllocationState};
use topsched_viz::topsched_core::model::ids::AllocationId;
use topsched_viz::topsched_core::topology::loader::from_spec;
use topsched_viz::VizError;

const LONG: Duration = Duration::from_secs(60);
const WORKLOADS: usize = 20;

fn bundle() -> BootstrapBundle {
    BootstrapBundle::standard(ClusterPreset::HgxSu)
}

/// A server on the standard cluster, with an agent that answers at
/// once, cycles that do not wait long for each other, and a token to
/// be an administrator with.
async fn server() -> LiveRuntime {
    let mut config = LiveConfig {
        bundle: Some(bundle()),
        agent: Some(AgentBehaviour::instant()),
        admin_token: Some("viz-s3cret".to_owned()),
        ..LiveConfig::default()
    };
    config.api.engine.cycle.interval = DurationMs::from_millis(200);
    LiveRuntime::start(config).await.unwrap()
}

/// How a feed reaches `runtime`: as an administrator, giving up soon
/// when the server does not answer, and reading afresh ten times a
/// second.
fn feed_config(runtime: &LiveRuntime) -> LiveFeedConfig {
    let mut client = ClientConfig::new(format!("http://{}", runtime.grpc_addr()));
    client.token = Some("viz-s3cret".to_owned());
    client.request_timeout_ms = 2_000;
    client.retry = RetryPolicy {
        max_attempts: 2,
        base_delay_ms: 20,
        max_delay_ms: 50,
        jitter: false,
    };
    let mut config = LiveFeedConfig::new(client);
    config.refresh_ms = 100;
    // Small pages: twenty allocations are read in three.
    config.page_size = 8;
    config.max_failures = 2;
    config
}

async fn start(config: LiveFeedConfig) -> Result<LiveFeed, VizError> {
    tokio::task::spawn_blocking(move || LiveFeed::start(config))
        .await
        .unwrap()
}

/// Polls `feed` until `wanted` says the input is the one, and returns
/// it; `None` if none is within `limit`, or the feed ends.
async fn poll_until(
    feed: &mut LiveFeed,
    limit: Duration,
    mut wanted: impl FnMut(&FrameInput) -> bool,
) -> Option<FrameInput> {
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        match feed.poll(PollBudget::default()) {
            SourceUpdate::NewInput(input) if wanted(&input) => return Some(input),
            SourceUpdate::NewInput(_) | SourceUpdate::NoChange => {}
            SourceUpdate::Ended(_) => return None,
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    None
}

/// Every allocation the API lists, read in pages of `page_size`, with
/// the revision the server read the listing at.
async fn listed(
    client: &RuntimeClient,
    page_size: u32,
) -> (Revision, BTreeMap<AllocationId, Allocation>) {
    let mut pages = client
        .allocations(AllocationFilters::default())
        .page_size(page_size);
    let mut by_id = BTreeMap::new();
    while let Some(page) = pages.next_page().await.unwrap() {
        for allocation in page {
            by_id.insert(allocation.id().clone(), allocation);
        }
    }
    (
        pages.revision().expect("the server says the revision"),
        by_id,
    )
}

/// The measurement the crate is held to: after 20 workloads have come
/// to run, the feed's latest input lists exactly the allocations that
/// the API's `ListAllocations` returns at the same revision. And a
/// server that is shut down gives `Ended`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_feed_lists_exactly_the_allocations_the_api_lists_at_the_same_revision() {
    let runtime = server().await;
    let client = runtime.client().await.unwrap();

    // The feed is started first, so that it sees the workloads come.
    let mut feed = start(feed_config(&runtime)).await.unwrap();
    assert_eq!(
        feed.controls(),
        SourceControls {
            stop: true,
            ..SourceControls::default()
        }
    );
    // Its topology is the server's, built from the stored spec: the
    // same elements under the same IDs.
    let topology = feed.topology();
    let expected = from_spec(&bundle().topology).unwrap();
    assert_eq!(topology.gpu_count(), 256);
    assert_eq!(format!("{topology:?}"), format!("{expected:?}"));
    assert!(
        feed.describe().starts_with("live http://127.0.0.1:"),
        "{}",
        feed.describe()
    );

    // Twenty gangs of four GPUs that run until they are withdrawn.
    let mut factory = WorkloadFactory::new(&bundle(), 7);
    let mut ids = Vec::new();
    for _ in 0..WORKLOADS {
        let gang = factory.at(runtime.now()).training(4, 4, 1, None).unwrap();
        ids.push(client.submit(gang).await.unwrap().0);
    }
    for id in &ids {
        client
            .wait_for_phase(id, WorkloadPhase::Running, LONG)
            .await
            .unwrap();
    }
    // A workload runs, as the API says it, once it is placed; its
    // allocation comes to run a moment later, when the agent has
    // answered. Until all twenty have:
    let deadline = Instant::now() + LONG;
    loop {
        let (_, allocations) = listed(&client, 500).await;
        let running = allocations
            .values()
            .filter(|allocation| allocation.state() == AllocationState::Running)
            .count();
        if running == WORKLOADS {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "only {running} allocations came to run"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // The API's list, and the feed's input of the revision the API
    // read it at. The store moves on as cycles run, so the two are
    // tried until they meet.
    let deadline = Instant::now() + LONG;
    let mut tries = 0;
    let (revision, api, input) = loop {
        assert!(
            Instant::now() < deadline,
            "the feed and the API never met at one revision"
        );
        tries += 1;
        // In one page, where the feed read three: the same list.
        let (at, api) = listed(&client, 500).await;
        let met = poll_until(&mut feed, Duration::from_secs(2), |input| {
            input.revision >= at
        });
        match met.await {
            Some(input) if input.revision == at => break (at, api, input),
            // The server has moved on, or the feed has not got there.
            _ => continue,
        }
    };
    // The store itself is at that revision or past it, and held the
    // same allocations then: the revision is the store's.
    assert!(runtime.store().current_revision() >= revision);

    // Exactly the same allocations: the same IDs, and each the same.
    let feeds: Vec<&AllocationId> = input.allocations.keys().collect();
    let apis: Vec<&AllocationId> = api.keys().collect();
    assert_eq!(feeds, apis, "at revision {revision}");
    assert_eq!(*input.allocations, api, "at revision {revision}");
    let running: Vec<&Allocation> = api
        .values()
        .filter(|allocation| allocation.state() == AllocationState::Running)
        .collect();
    println!(
        "at revision {revision}, after {tries} tries: the feed lists {} allocations and the API {}, \
         {} of them running",
        input.allocations.len(),
        api.len(),
        running.len()
    );
    assert_eq!(running.len(), WORKLOADS, "the twenty run");
    for id in &ids {
        assert!(
            running.iter().any(|allocation| allocation.workload() == id),
            "{id}"
        );
    }
    assert_eq!(feed.revision(), revision.get());

    // What a frame makes of it: eighty cells with a rank running on
    // them, a legend of the twenty — and health that is not known,
    // since the API lists none.
    assert!(input.health.is_none());
    let layout = Layout::new(feed.topology());
    let frame = Frame::build(&layout, &input, &mut JobSlots::new());
    assert!(!frame.health_known);
    assert_eq!(frame.counts().running, 4 * WORKLOADS as u32);
    assert_eq!((frame.counts().down, frame.counts().free_avoid), (0, 0));
    assert_eq!(frame.legend.len(), WORKLOADS);
    assert_eq!(
        (input.summary.gpus_total, input.summary.gpus_running),
        (256, 80)
    );
    for allocation in &running {
        let detail = frame.workload_detail(allocation.workload()).unwrap();
        assert_eq!(detail.gpus, allocation.rank_gpus());
        for gpu in allocation.rank_gpus() {
            assert!(matches!(
                frame.cells[gpu.get() as usize],
                CellState::Running { .. }
            ));
            // The NIC a rank was given is one the rebuilt topology has.
            let rank = frame.gpu_detail(gpu).unwrap();
            assert_eq!(rank.nic.is_some(), rank.rail.is_some());
        }
    }
    // The streams bring the decisions and fill the log, in their own
    // time: soon every placement is there, with the decision behind
    // it.
    let placed = |input: &FrameInput, id: &WorkloadId| {
        let row = input.recent.iter().any(|row| {
            row.kind == EventKind::Decision
                && row.workload.as_ref() == Some(id)
                && row.text.starts_with("placed")
        });
        row && input.decisions.contains_key(id)
    };
    let mut last = None;
    let caught_up = poll_until(&mut feed, LONG, |input| {
        last = Some(input.clone());
        ids.iter().all(|id| placed(input, id))
    })
    .await
    .unwrap_or_else(|| {
        let last = last.expect("an input");
        let missing: Vec<&WorkloadId> = ids.iter().filter(|id| !placed(&last, id)).collect();
        panic!(
            "the streams did not bring the placements of {missing:?}; status {:?}; the log: {:#?}",
            feed.status(),
            last.recent
        )
    });
    let frame = Frame::build(&layout, &caught_up, &mut JobSlots::new());
    for id in &ids {
        let detail = frame.workload_detail(id).unwrap();
        // The decision that placed it, with its scope and its score,
        // though the scheduler has said more of the workload since.
        assert_eq!(detail.decision, Some(DecisionKind::Placed), "{id}");
        assert!(detail.scope.is_some() && detail.score.is_some(), "{id}");
    }
    // The queue the workloads are in is listed, with all twenty.
    assert_eq!(
        input.queues.iter().map(|row| row.running).sum::<u32>(),
        WORKLOADS as u32
    );
    assert!(input.pending.is_empty());
    let status = feed.status();
    assert_eq!((status.gaps, status.last_gap), (0, None));

    // A live server takes no orders but to stop.
    for cmd in [ControlCmd::Pause, ControlCmd::Seek(0)] {
        assert!(matches!(feed.control(cmd), Err(VizError::Client(_))));
    }

    // A job that is withdrawn goes from the feed as it goes from the
    // API.
    client.withdraw(&ids[0]).await.unwrap();
    let gone = poll_until(&mut feed, LONG, |input| {
        !input
            .allocations
            .values()
            .any(|allocation| allocation.workload() == &ids[0] && !allocation.state().is_terminal())
    })
    .await
    .expect("the withdrawn job leaves the feed");
    let frame = Frame::build(&layout, &gone, &mut JobSlots::new());
    assert_eq!(frame.counts().occupied(), 4 * (WORKLOADS as u32 - 1));

    // The server is shut down: the feed ends, and says why.
    runtime.shutdown().await;
    let deadline = Instant::now() + LONG;
    let why = loop {
        assert!(Instant::now() < deadline, "the feed did not end");
        match feed.poll(PollBudget::default()) {
            SourceUpdate::Ended(why) => break why,
            SourceUpdate::NewInput(_) | SourceUpdate::NoChange => {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
    };
    let why = why.expect("a server that is gone is not an end that was asked for");
    println!("ended: {why}");
    assert!(matches!(
        feed.poll(PollBudget::default()),
        SourceUpdate::Ended(Some(_))
    ));
    assert!(feed.describe().ends_with("ended"), "{}", feed.describe());
    tokio::task::spawn_blocking(move || drop(feed))
        .await
        .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_feed_that_is_stopped_ends_and_one_that_cannot_start_says_why() {
    let runtime = server().await;
    let mut feed = start(feed_config(&runtime)).await.unwrap();
    // An empty cluster comes through: nothing held, nothing known of
    // the health.
    let input = poll_until(&mut feed, LONG, |_| true)
        .await
        .expect("a first input");
    assert!(input.allocations.is_empty() && input.health.is_none());
    assert_eq!(input.summary.gpus_total, 256);

    feed.control(ControlCmd::Stop).unwrap();
    assert!(matches!(
        feed.poll(PollBudget::default()),
        SourceUpdate::Ended(None)
    ));
    assert!(matches!(
        feed.poll(PollBudget::default()),
        SourceUpdate::Ended(None)
    ));
    // Dropped, its thread is gone before the drop returns.
    tokio::task::spawn_blocking(move || drop(feed))
        .await
        .unwrap();

    // Without the administrator's token the topology is not read.
    let mut anonymous = feed_config(&runtime);
    anonymous.client.token = None;
    let refused = start(anonymous).await.unwrap_err();
    assert!(
        matches!(&refused, VizError::Client(why) if why.contains("topology")),
        "{refused:?}"
    );

    // Nobody at the address: it says so, within the time it is given.
    let mut nowhere = feed_config(&runtime);
    nowhere.client.endpoint = "http://127.0.0.1:1".to_owned();
    nowhere.client.connect_timeout_ms = 500;
    nowhere.connect_timeout = Duration::from_secs(20);
    let begun = Instant::now();
    let refused = start(nowhere).await.unwrap_err();
    assert!(matches!(refused, VizError::Client(_)), "{refused:?}");
    assert!(begun.elapsed() < Duration::from_secs(20));
    runtime.shutdown().await;
}

/// A feed follows through a client it is given, as through one it
/// connects itself.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_feed_follows_through_a_client_it_is_given() {
    use topsched_viz::model::{ClockKind, SourceMode};

    let runtime = server().await;
    let client = runtime.client().await.unwrap();
    let endpoint = client.endpoint().to_owned();
    assert_eq!(endpoint, format!("http://{}", runtime.grpc_addr()));
    let mut config = feed_config(&runtime);
    // Whatever the settings say of a client, the one given is used.
    config.client.endpoint = "http://127.0.0.1:1".to_owned();
    config.client.token = None;
    let mut feed = tokio::task::spawn_blocking(move || LiveFeed::with_client(client, config))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(feed.mode(), SourceMode::Live);
    assert_eq!(feed.mode().clock(), ClockKind::Wall);
    assert_eq!((feed.current_speed(), feed.is_paused()), (None, false));
    assert!(
        feed.describe().starts_with(&format!("live {endpoint}")),
        "{}",
        feed.describe()
    );
    let input = poll_until(&mut feed, LONG, |_| true)
        .await
        .expect("a first input");
    assert_eq!(input.summary.gpus_total, 256);
    assert!(input.health.is_none());
    feed.control(ControlCmd::Stop).unwrap();
    tokio::task::spawn_blocking(move || drop(feed))
        .await
        .unwrap();
    runtime.shutdown().await;
}
