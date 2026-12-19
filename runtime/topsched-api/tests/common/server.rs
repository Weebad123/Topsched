//! A whole server, on sockets of its own, and clients of both its
//! transports.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tonic::transport::Channel;

use super::grpc::{Admin, Bearer, Scheduler};
use super::rest::Http;
use super::{bootstrapped, until};
use topsched_api::config::ApiConfig;
use topsched_api::topsched_engine::topsched_store::MemoryStore;
use topsched_api::topsched_model::ids::DurationMs;
use topsched_api::topsched_proto::v1::admin_service_client::AdminServiceClient;
use topsched_api::topsched_proto::v1::scheduler_service_client::SchedulerServiceClient;
use topsched_api::{ApiServer, ApiServerHandle};

/// The settings of a server for tests: ports of the system's choosing,
/// the fixtures' tokens, and an engine that runs on the wall clock with
/// short timings.
pub fn quick(node: &str) -> ApiConfig {
    let mut config = super::grpc::config(node);
    config.grpc_addr = "127.0.0.1:0".into();
    config.http_addr = "127.0.0.1:0".into();
    let ms = DurationMs::from_millis;
    config.engine.cycle.interval = ms(100);
    config.engine.cycle.min_gap = ms(5);
    config.engine.leader.ttl = ms(2_000);
    config.engine.leader.keepalive_every = ms(500);
    config.engine.leader.reaper_every = ms(200);
    config.engine.shutdown_grace = ms(10_000);
    config
}

/// A running server on a bootstrapped store in memory, and how to call
/// it.
pub struct Cluster {
    pub server: ApiServerHandle,
    pub store: Arc<MemoryStore>,
    pub http: Http,
}

impl Cluster {
    /// A server called `node`, which leads.
    pub async fn leading(node: &str) -> Self {
        Self::leading_with(quick(node)).await
    }

    /// A server with `config`, which leads.
    pub async fn leading_with(config: ApiConfig) -> Self {
        let cluster = Self::start_on(config, bootstrapped());
        let engine = cluster.server.state().engine.clone();
        until("the server's engine leads", || engine.status().leader).await;
        cluster
    }

    /// A server with `config` on `store`.
    pub fn start_on(config: ApiConfig, store: Arc<MemoryStore>) -> Self {
        let server = ApiServer::start_on(config, store.clone()).unwrap();
        Self {
            http: Http::new(server.local_http_addr()),
            server,
            store,
        }
    }

    pub fn grpc_addr(&self) -> SocketAddr {
        self.server.local_grpc_addr()
    }

    pub fn http_addr(&self) -> SocketAddr {
        self.server.local_http_addr()
    }

    pub async fn channel(&self) -> Channel {
        channel(self.grpc_addr()).await.expect("a connection")
    }

    pub async fn scheduler(&self, token: Option<&str>) -> Scheduler {
        SchedulerServiceClient::with_interceptor(self.channel().await, Bearer::new(token))
    }

    pub async fn admin(&self, token: Option<&str>) -> Admin {
        AdminServiceClient::with_interceptor(self.channel().await, Bearer::new(token))
    }

    /// Waits until workload `id` holds an allocation.
    pub async fn placed(&self, id: &str) {
        let (state, id) = (self.server.state().clone(), id.parse().unwrap());
        until(&format!("{id} is placed"), || {
            state
                .view()
                .snapshot
                .allocations()
                .values()
                .any(|allocation| allocation.workload() == &id)
        })
        .await;
    }

    /// Waits until the engine's view has caught up with its store.
    pub async fn settled(&self) {
        use topsched_api::topsched_engine::topsched_store::KvStore;
        let (state, store) = (self.server.state().clone(), self.store.clone());
        until("the view catches up with the store", || {
            state.view().revision() >= store.current_revision()
        })
        .await;
    }
}

/// A connection to the gRPC server at `addr`, if it takes one.
pub async fn channel(addr: SocketAddr) -> Result<Channel, tonic::transport::Error> {
    Channel::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect_timeout(Duration::from_secs(5))
        .connect()
        .await
}

/// A request sent by hand over a socket of its own: its head and half
/// its body at first, the rest when the test says so.
pub struct RawRequest {
    stream: tokio::net::TcpStream,
    rest: Vec<u8>,
}

impl RawRequest {
    /// Connects to `addr` and sends the head of the request and the
    /// first half of `body`.
    pub async fn begin(
        addr: SocketAddr,
        method: &str,
        path: &str,
        token: &str,
        body: &[u8],
    ) -> Self {
        use tokio::io::AsyncWriteExt;
        let mut stream = tokio::net::TcpStream::connect(addr)
            .await
            .expect("a connection");
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {token}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let (first, rest) = body.split_at(body.len() / 2);
        stream.write_all(head.as_bytes()).await.unwrap();
        stream.write_all(first).await.unwrap();
        stream.flush().await.unwrap();
        Self {
            stream,
            rest: rest.to_vec(),
        }
    }

    /// Sends the rest of the body and reads the answer: its status and
    /// its body.
    pub async fn finish(mut self) -> (u16, String) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        self.stream
            .write_all(&self.rest)
            .await
            .expect("the connection is open");
        self.stream.flush().await.unwrap();
        let mut answer = Vec::new();
        tokio::time::timeout(
            Duration::from_secs(20),
            self.stream.read_to_end(&mut answer),
        )
        .await
        .expect("an answer in time")
        .expect("an answer");
        let text = String::from_utf8_lossy(&answer).into_owned();
        let status = text
            .split(' ')
            .nth(1)
            .and_then(|code| code.parse().ok())
            .unwrap_or_else(|| panic!("no status in {text:?}"));
        let body = text
            .split_once("\r\n\r\n")
            .map_or("", |(_, body)| body)
            .to_owned();
        (status, body)
    }
}

/// Whether nothing listens on `addr` any more.
pub async fn refuses(addr: SocketAddr) -> bool {
    tokio::net::TcpStream::connect(addr).await.is_err()
}

impl RawRequest {
    /// Reads the answer without sending the rest of the body: its
    /// status and its body.
    pub async fn answer(mut self) -> (u16, String) {
        use tokio::io::AsyncReadExt;
        let mut answer = Vec::new();
        tokio::time::timeout(
            Duration::from_secs(20),
            self.stream.read_to_end(&mut answer),
        )
        .await
        .expect("an answer in time")
        .expect("an answer");
        let text = String::from_utf8_lossy(&answer).into_owned();
        let status = text
            .split(' ')
            .nth(1)
            .and_then(|code| code.parse().ok())
            .unwrap_or_else(|| panic!("no status in {text:?}"));
        let body = text
            .split_once("\r\n\r\n")
            .map_or("", |(_, body)| body)
            .to_owned();
        (status, body)
    }
}
