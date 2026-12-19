//! What every handler holds: the engine's view and clock, the store,
//! the settings and the request IDs.

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;

use common::{api_config, bearer, engine, job, tokens, until, ADMIN_TOKEN, NOW};
use topsched_api::config::{ApiConfig, AuthMode, ConfigError};
use topsched_api::topsched_engine::topsched_core::prelude::{DurationMs, Timestamp, WorkloadId};
use topsched_api::topsched_engine::topsched_store::keys::Key;
use topsched_api::topsched_engine::topsched_store::KvStore;
use topsched_api::topsched_engine::WorkloadRecord;
use topsched_api::{ApiError, ApiState, RequestIds, Role, Transport};

fn wid(name: &str) -> WorkloadId {
    name.parse().unwrap()
}

#[test]
fn request_ids_are_the_node_and_a_counter() {
    let ids = RequestIds::new("scheduler-a");
    let first: Vec<String> = (0..4).map(|_| ids.next().to_string()).collect();
    assert_eq!(
        first,
        [
            "scheduler-a-1",
            "scheduler-a-2",
            "scheduler-a-3",
            "scheduler-a-4"
        ]
    );
    // A clone counts on, not over.
    let clone = ids.clone();
    assert_eq!(clone.next().as_str(), "scheduler-a-5");
    assert_eq!(ids.next().as_str(), "scheduler-a-6");
    // Nothing random: another generator of the same node starts the
    // same way.
    assert_eq!(
        RequestIds::new("scheduler-a").next().as_str(),
        "scheduler-a-1"
    );
}

#[test]
fn request_ids_are_unique_across_threads() {
    let ids = RequestIds::new("n");
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let ids = ids.clone();
            std::thread::spawn(move || (0..500).map(|_| ids.next()).collect::<Vec<_>>())
        })
        .collect();
    let mut all = BTreeSet::new();
    for thread in threads {
        for id in thread.join().unwrap() {
            assert!(all.insert(id), "an ID twice");
        }
    }
    assert_eq!(all.len(), 4_000);
    assert_eq!(ids.next().as_str(), "n-4001");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_state_is_built_from_the_engine_the_store_and_the_settings() {
    let (handle, store, _) = engine("node-a");
    let state = ApiState::new(
        handle.clone(),
        store.clone(),
        api_config("node-a", tokens()),
    )
    .unwrap();

    assert_eq!(state.config.engine.node_id, "node-a");
    assert_eq!(state.config.limits.default_page_size, 100);
    // The authenticator is the configuration's.
    assert!(!state.authenticator.is_open());
    let who = state
        .authenticator
        .authenticate(Some(&bearer(ADMIN_TOKEN)))
        .unwrap();
    assert_eq!(who.role, Role::Admin);
    assert_eq!(
        state.authenticator.authenticate(None),
        Err(ApiError::Unauthenticated)
    );
    // The store is the engine's.
    assert_eq!(state.store.current_revision(), store.current_revision());
    assert_eq!(
        state.typed.store().current_revision(),
        store.current_revision()
    );

    // Request IDs carry the node's name, and clones share the count.
    assert_eq!(state.next_request_id().as_str(), "node-a-1");
    let clone = state.clone();
    assert_eq!(clone.next_request_id().as_str(), "node-a-2");
    assert_eq!(state.next_request_id().as_str(), "node-a-3");
    // So does the layer made from the state.
    let _layer = state.auth_layer(Transport::Rest);
    assert_eq!(state.request_ids.next().as_str(), "node-a-4");

    // A clone is pointers: the same settings, not a copy of them.
    assert!(Arc::ptr_eq(&state.config, &clone.config));
    assert!(Arc::ptr_eq(&state.store, &clone.store));
    assert!(format!("{state:?}").starts_with("ApiState"));
    handle.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn settings_that_break_a_rule_make_no_state() {
    let (handle, store, _) = engine("node-a");
    let mut config = api_config("node-a", AuthMode::None);
    config.limits.max_page_size = 0;
    let ConfigError(why) = ApiState::new(handle.clone(), store.clone(), config).unwrap_err();
    assert_eq!(why, "limits.max_page_size: must be above zero");

    let mut entry = common::entry("t", "s", Role::Admin, &[]);
    entry.sha256_hex = "not a hash".into();
    let config = ApiConfig {
        auth: AuthMode::StaticTokens {
            tokens: vec![entry],
        },
        ..api_config("node-a", AuthMode::None)
    };
    assert!(ApiState::new(handle.clone(), store, config).is_err());
    handle.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_view_is_the_engines_and_follows_it() {
    let (handle, store, _) = engine("node-a");
    let state = ApiState::new(
        handle.clone(),
        store.clone(),
        api_config("node-a", tokens()),
    )
    .unwrap();

    let before = state.view();
    assert_eq!(before.topology.gpu_count(), 32);
    assert!(before.records.is_empty());
    assert!(before.queue_registry.get(&"a".parse().unwrap()).is_some());
    // The very view the handle gives.
    assert!(Arc::ptr_eq(&state.view(), &handle.mirror_view()));

    // A submission through the engine shows up in the view, and in
    // the typed store.
    let revision = state.engine.submit_workload(job("w1", 4)).unwrap();
    until("the view shows w1", || {
        state.view().records.contains_key(&wid("w1"))
    })
    .await;
    let after = state.view();
    assert!(after.revision() >= revision);
    assert_eq!(after.workloads[&wid("w1")].total_gpus(), 4);
    // The view taken before is as it was.
    assert!(before.records.is_empty());

    let stored = state
        .typed
        .get_typed::<WorkloadRecord>(&Key::workload(&wid("w1")))
        .unwrap()
        .expect("the record is in the store");
    assert_eq!(stored.value.spec.id(), &wid("w1"));
    // The engine may have placed it since: the record is the same
    // workload, written at the submission or after it.
    assert!(stored.mod_revision() >= revision);
    assert_eq!(after.records[&wid("w1")].0.spec, stored.value.spec);
    handle.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_time_is_the_engines_clock() {
    let (handle, store, clock) = engine("node-a");
    let state = ApiState::new(handle.clone(), store, api_config("node-a", AuthMode::None)).unwrap();
    assert_eq!(state.now(), Timestamp::from_millis(NOW));
    clock.advance(DurationMs::from_millis(1_500));
    assert_eq!(state.now(), Timestamp::from_millis(NOW + 1_500));
    assert_eq!(state.clone().now(), handle.now());
    clock.set(Timestamp::from_millis(7));
    assert_eq!(state.now(), Timestamp::from_millis(7));
    handle.shutdown().await;
}

#[test]
fn the_state_is_cheap_to_share() {
    fn check<T: Clone + Send + Sync + 'static>() {}
    check::<ApiState>();
    // A handful of pointers.
    assert!(std::mem::size_of::<ApiState>() <= 256);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_state_feeds_its_streams_from_the_engine() {
    let (handle, store, clock) = engine("node-a");
    let state = ApiState::new(handle.clone(), store, api_config("node-a", tokens())).unwrap();
    // Both feeds begin with nothing, at the first cycle they will see
    // whole, and let a stream fall as far behind as the settings say.
    for stats in [state.notices.stats(), state.decisions.stats()] {
        assert_eq!((stats.received, stats.buffered, stats.gaps), (0, 0, 0));
        assert!(!stats.closed);
        assert!(stats.floor.is_some_and(|floor| floor >= 1), "{stats:?}");
    }
    assert_eq!(state.decisions.stream_buffer(), 1_024);
    assert_eq!(state.notices.stream_buffer(), 1_024);
    // Clones of the state read the same feeds.
    let mut stream = state.clone().decisions.subscribe(None).unwrap();

    state.engine.submit_workload(job("w1", 2)).unwrap();
    let placed = async {
        loop {
            let event = stream
                .next()
                .await
                .expect("the feed goes on")
                .expect("no error");
            if event.item.workload == Some(wid("w1")) && state.engine.explain(&wid("w1")).is_some()
            {
                return event;
            }
        }
    };
    let drive = async {
        loop {
            clock.advance(DurationMs::from_millis(200));
            handle.wake();
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    };
    let event = tokio::select! {
        event = placed => event,
        () = drive => unreachable!(),
    };
    // Tagged with the workload's tenant, read from the store, and with
    // the cycle that decided it, which the feed can replay from.
    assert_eq!(event.tenant, Some(common::tenant_id("acme")));
    assert_eq!(event.cycle, event.item.cycle);
    let floor = state.decisions.stats().floor.unwrap();
    assert!(floor <= event.cycle);
    let mut replayed = state.decisions.subscribe(Some(floor)).unwrap();
    let first = replayed.next().await.unwrap().unwrap();
    assert!(first.seq <= event.seq);
    assert!(state.decisions.subscribe(Some(floor - 1)).is_err());

    // When the engine stops, the feeds end.
    handle.shutdown().await;
    until("the feeds are closed", || {
        state.notices.stats().closed && state.decisions.stats().closed
    })
    .await;
}
