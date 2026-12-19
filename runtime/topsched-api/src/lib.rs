//! The network front door of the topsched scheduler.
//!
//! One service layer is served over two transports:
//!
//! * **gRPC**: the `SchedulerService` and the `AdminService` generated
//!   in `topsched-proto`;
//! * **REST/JSON** over HTTP, with Server-Sent Events for streams.
//!
//! # Conventions
//!
//! * **One service layer, two transports.** Every endpoint is a method
//!   of the service layer that takes core types and returns core types
//!   or an [`ApiError`]. A gRPC handler converts protobuf messages to
//!   core types and back; a REST handler does the same with JSON.
//! * **The engine is the only way in.** The API holds an
//!   [`EngineHandle`](topsched_engine::EngineHandle) and reads the
//!   cluster through [`ApiState::view`]; it never reaches into the
//!   engine any other way.
//! * **Writes.** Submissions go through
//!   [`EngineHandle::submit_workload`](topsched_engine::EngineHandle::submit_workload),
//!   lifecycle changes through signals, and health records and the
//!   policy to the store directly, with compare-and-swap.
//! * **Roles.** [`Role::Viewer`], [`Role::User`] and [`Role::Admin`],
//!   each allowed what the one before it is; [`authorize`] says which
//!   an [`Operation`] needs.
//! * **Errors.** Everything fallible returns [`ApiError`], which maps
//!   to one gRPC status and one HTTP status.
//!
//! # Module map
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`config`] | [`ApiConfig`]: addresses, TLS, tokens, limits and the engine's settings, and their validation. |
//! | [`errors`] | [`ApiError`] and its two faces: a `tonic::Status` and an HTTP response. |
//! | [`auth`] | [`Role`], [`Principal`], [`Authenticator`], [`Operation`], [`authorize`] and [`AuthLayer`]. |
//! | [`state`] | [`ApiState`]: what every handler holds. |
//! | [`convert`] | The engine's types as messages: [`WorkloadView`], [`ClusterStatus`], [`TopologySummary`]. |
//! | [`pagination`] | [`Pager`] and [`PageToken`]: lists in pages, read at one revision. |
//! | [`service`] | [`Services`]: every endpoint, once, for both transports. |
//! | [`streams`] | [`NoticeFeed`](streams::NoticeFeed) and [`DecisionFeed`](streams::DecisionFeed): what the engine sends, buffered for replay and streamed. |
//! | [`grpc`], [`rest`] | The two transports: their routers, layers and handlers. |
//! | [`server`] | [`ApiServer`]: an engine and both transports on their sockets, started and stopped in order. |

#![forbid(unsafe_code)]
#![warn(missing_debug_implementations, rust_2018_idioms)]
#![warn(clippy::all)]

pub mod auth;
pub mod config;
pub mod convert;
pub mod errors;
pub mod grpc;
pub mod pagination;
pub mod rest;
pub mod server;
pub mod service;
pub mod state;
pub mod streams;

pub use topsched_engine;
pub use topsched_model;
pub use topsched_proto;

pub use crate::auth::{
    authorize, AuthLayer, Authenticator, Operation, Principal, Role, Transport,
};
pub use crate::config::{ApiConfig, AuthMode, ConfigError, Limits, TlsConfig, TokenEntry};
pub use crate::convert::{ClusterStatus, TopologySummary, WorkloadPhase, WorkloadView};
pub use crate::errors::ApiError;
pub use crate::pagination::{Page, PageRequest, PageToken, Pager};
pub use crate::server::{ApiServer, ApiServerHandle, ServerError, ServerShutdownReport};
pub use crate::service::{Caller, Services};
pub use crate::state::{ApiState, Lifecycle, RequestId, RequestIds};
