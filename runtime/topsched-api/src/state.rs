//! What every handler holds.
//!
//! An [`ApiState`] is the engine's handle, the store, the settings and
//! the authenticator, behind pointers: cloning one is a handful of
//! reference counts, so every request may have its own.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use topsched_engine::topsched_store::{AnyCodec, KvStore, TypedStore};
use topsched_engine::{EngineHandle, MirrorView};
use topsched_model::ids::Timestamp;

use crate::auth::{AuthLayer, Authenticator, Transport};
use crate::config::{ApiConfig, ConfigError};

/// The ID of one request: `{node_id}-{counter}`. It names the request
/// in the log and in the error a client is sent.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(String);

impl RequestId {
    /// The ID as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Makes request IDs: the node's ID and a counter that only goes up,
/// from 1. Nothing random: two runs of one node hand out the same IDs
/// in the same order. Clones count together.
#[derive(Clone, Debug)]
pub struct RequestIds {
    node_id: Arc<str>,
    counter: Arc<AtomicU64>,
}

impl RequestIds {
    /// A generator for the node called `node_id`.
    #[must_use]
    pub fn new(node_id: &str) -> Self {
        Self {
            node_id: node_id.into(),
            counter: Arc::default(),
        }
    }

    /// The next ID. No two calls, on any clone, return the same.
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn next(&self) -> RequestId {
        let count = self.counter.fetch_add(1, Ordering::Relaxed) + 1;
        RequestId(format!("{}-{count}", self.node_id))
    }
}

/// The store, typed, as the API reads and writes it.
pub type ApiTypedStore = TypedStore<Arc<dyn KvStore>, AnyCodec>;

/// What every handler holds. Cheap to clone; clones share everything.
#[derive(Clone)]
pub struct ApiState {
    /// The running engine: submissions, signals, status, notices.
    pub engine: EngineHandle,
    /// The store, for the writes that go to it directly.
    pub store: Arc<dyn KvStore>,
    /// The same store, typed.
    pub typed: ApiTypedStore,
    /// The settings.
    pub config: Arc<ApiConfig>,
    /// Who is calling.
    pub authenticator: Authenticator,
    /// Where request IDs come from.
    pub request_ids: RequestIds,
}

impl fmt::Debug for ApiState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApiState")
            .field("engine", &self.engine)
            .field("authenticator", &self.authenticator)
            .field("request_ids", &self.request_ids)
            .finish_non_exhaustive()
    }
}

impl ApiState {
    /// The state of an API in front of `engine`, which runs on
    /// `store`, under `config`.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] if `config` breaks a rule of
    /// [`ApiConfig::validate`].
    pub fn new(
        engine: EngineHandle,
        store: Arc<dyn KvStore>,
        config: ApiConfig,
    ) -> Result<Self, ConfigError> {
        config.validate()?;
        Ok(Self {
            engine,
            typed: TypedStore::new(Arc::clone(&store), AnyCodec::default()),
            store,
            authenticator: Authenticator::from_config(&config.auth),
            request_ids: RequestIds::new(&config.engine.node_id),
            config: Arc::new(config),
        })
    }

    /// The cluster as the engine last saw it:
    /// [`EngineHandle::mirror_view`].
    #[must_use]
    pub fn view(&self) -> Arc<MirrorView> {
        self.engine.mirror_view()
    }

    /// The time, on the engine's clock.
    #[must_use]
    pub fn now(&self) -> Timestamp {
        self.engine.now()
    }

    /// The ID of the next request.
    #[must_use]
    pub fn next_request_id(&self) -> RequestId {
        self.request_ids.next()
    }

    /// The layer that authenticates the requests of `transport` with
    /// this state's tokens and request IDs.
    #[must_use]
    pub fn auth_layer(&self, transport: Transport) -> AuthLayer {
        AuthLayer::new(
            self.authenticator.clone(),
            self.request_ids.clone(),
            transport,
        )
    }
}
