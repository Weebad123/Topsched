//! The API's gRPC services on a loopback socket, and the generated
//! clients that call them.

use std::net::SocketAddr;

use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::codegen::InterceptedService;
use tonic::metadata::{Ascii, MetadataValue};
use tonic::service::Interceptor;
use tonic::transport::{Channel, Server};
use tonic::{Request, Status};

use super::{api_config, entry, tokens, Harness};
use topsched_api::config::{ApiConfig, AuthMode};
use topsched_api::grpc::router;
use topsched_api::topsched_proto::v1::admin_service_client::AdminServiceClient;
use topsched_api::topsched_proto::v1::scheduler_service_client::SchedulerServiceClient;
use topsched_api::{ApiState, Role};

pub const GLOBEX_USER_TOKEN: &str = "globex-user-token-0a1b";

/// The fixtures' tokens, and a user held to the tenant `globex`, which
/// has no workloads.
pub fn grpc_tokens() -> AuthMode {
    let AuthMode::StaticTokens { mut tokens } = tokens() else {
        unreachable!()
    };
    tokens.push(entry(GLOBEX_USER_TOKEN, "gus", Role::User, &["globex"]));
    AuthMode::StaticTokens { tokens }
}

pub fn config(node: &str) -> ApiConfig {
    api_config(node, grpc_tokens())
}

/// The API's gRPC services, served on a socket of their own.
pub struct Served {
    pub addr: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
}

impl Served {
    pub async fn start(state: ApiState) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, stopped) = oneshot::channel::<()>();
        let routes = router(state);
        tokio::spawn(async move {
            Server::builder()
                .add_routes(routes)
                .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                    let _ = stopped.await;
                })
                .await
                .unwrap();
        });
        Self {
            addr,
            stop: Some(stop),
        }
    }

    pub async fn channel(&self) -> Channel {
        Channel::from_shared(format!("http://{}", self.addr))
            .unwrap()
            .connect()
            .await
            .unwrap()
    }

    pub async fn scheduler(&self, token: Option<&str>) -> Scheduler {
        SchedulerServiceClient::with_interceptor(self.channel().await, Bearer::new(token))
    }

    pub async fn admin(&self, token: Option<&str>) -> Admin {
        AdminServiceClient::with_interceptor(self.channel().await, Bearer::new(token))
    }
}

impl Drop for Served {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
    }
}

/// Puts a bearer token on every request, or none.
#[derive(Clone)]
pub struct Bearer(Option<MetadataValue<Ascii>>);

impl Bearer {
    pub fn new(token: Option<&str>) -> Self {
        Self(token.map(|token| format!("Bearer {token}").parse().unwrap()))
    }
}

impl Interceptor for Bearer {
    fn call(&mut self, mut request: Request<()>) -> Result<Request<()>, Status> {
        if let Some(token) = &self.0 {
            request
                .metadata_mut()
                .insert("authorization", token.clone());
        }
        Ok(request)
    }
}

pub type Scheduler = SchedulerServiceClient<InterceptedService<Channel, Bearer>>;
pub type Admin = AdminServiceClient<InterceptedService<Channel, Bearer>>;

/// A leading engine with the API served in front of it.
pub async fn leading(node: &str) -> (Harness, Served) {
    let h = Harness::start_with(config(node));
    h.lead().await;
    let served = Served::start(h.state.clone()).await;
    (h, served)
}
