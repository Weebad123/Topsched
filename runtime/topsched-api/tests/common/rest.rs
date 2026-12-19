//! Calling the REST API: in process, through the router, and over a
//! socket; and reading its streams of Server-Sent Events.

use std::time::Duration;

use axum::body::Body;
use axum::Router;
use http::header::CONTENT_TYPE;
use http::{HeaderMap, Method, Request, StatusCode};
use http_body_util::BodyExt;
use hyper::body::{Bytes, Incoming};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use serde_json::Value;
use tower::ServiceExt;

/// A request to the REST API.
#[derive(Clone, Debug)]
pub struct Req {
    method: Method,
    path: String,
    headers: Vec<(String, String)>,
    body: Option<Vec<u8>>,
}

pub fn get(path: &str) -> Req {
    Req::new(Method::GET, path)
}

pub fn post(path: &str) -> Req {
    Req::new(Method::POST, path)
}

pub fn put(path: &str) -> Req {
    Req::new(Method::PUT, path)
}

pub fn delete(path: &str) -> Req {
    Req::new(Method::DELETE, path)
}

impl Req {
    pub fn new(method: Method, path: &str) -> Self {
        Self {
            method,
            path: path.to_owned(),
            headers: Vec::new(),
            body: None,
        }
    }

    /// With `token` as the bearer token.
    pub fn token(self, token: &str) -> Self {
        self.header("authorization", &format!("Bearer {token}"))
    }

    /// With `token` as the bearer token, if there is one.
    pub fn maybe_token(self, token: Option<&str>) -> Self {
        match token {
            Some(token) => self.token(token),
            None => self,
        }
    }

    pub fn header(mut self, name: &str, value: &str) -> Self {
        self.headers.push((name.to_owned(), value.to_owned()));
        self
    }

    /// With `value` as the JSON body.
    pub fn json<T: serde::Serialize>(self, value: &T) -> Self {
        self.raw(serde_json::to_vec(value).unwrap())
            .header("content-type", "application/json")
    }

    /// With `bytes` as the body, whatever they are.
    pub fn raw(mut self, bytes: impl Into<Vec<u8>>) -> Self {
        self.body = Some(bytes.into());
        self
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn method(&self) -> &Method {
        &self.method
    }

    /// The request, for the URI `base` and this path.
    pub fn build<B: From<Vec<u8>>>(&self, base: &str) -> Request<B> {
        let mut builder = Request::builder()
            .method(self.method.clone())
            .uri(format!("{base}{}", self.path));
        for (name, value) in &self.headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        builder
            .body(B::from(self.body.clone().unwrap_or_default()))
            .unwrap()
    }
}

/// An answer of the REST API, read whole.
#[derive(Clone, Debug)]
pub struct Reply {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Bytes,
}

impl Reply {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|error| {
            panic!(
                "the body is not JSON ({error}): {:?}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }

    pub fn text(&self) -> String {
        String::from_utf8(self.body.to_vec()).unwrap()
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|value| value.to_str().ok())
    }

    pub fn request_id(&self) -> &str {
        self.header("x-request-id").expect("an x-request-id header")
    }

    /// The body, after checking the status is `status`.
    #[track_caller]
    pub fn expect(&self, status: u16) -> Value {
        assert_eq!(
            self.status.as_u16(),
            status,
            "{}",
            String::from_utf8_lossy(&self.body)
        );
        self.json()
    }

    /// Checks the answer is the error `code` with `status`, at
    /// `field_path` if one is given, and returns its body.
    #[track_caller]
    pub fn expect_error(&self, status: u16, code: &str, field_path: Option<&str>) -> Value {
        let body = self.expect(status);
        assert_eq!(body["code"], code, "{body}");
        assert_eq!(
            body.get("field_path").and_then(Value::as_str),
            field_path,
            "{body}"
        );
        assert!(!body["message"].as_str().unwrap_or_default().is_empty());
        // The request is named in the body as in the header.
        assert_eq!(body["request_id"], self.request_id(), "{body}");
        body
    }
}

/// Sends `request` through `router`, in process, and reads the answer
/// whole.
pub async fn call(router: &Router, request: Req) -> Reply {
    let response = router
        .clone()
        .oneshot(request.build::<Body>(""))
        .await
        .unwrap();
    let (parts, body) = response.into_parts();
    Reply {
        status: parts.status,
        headers: parts.headers,
        body: body.collect().await.unwrap().to_bytes(),
    }
}

/// Sends `request` through `router`, in process, and returns the
/// answer's head and its body as a stream of events.
pub async fn open(router: &Router, request: Req) -> (StatusCode, HeaderMap, Sse<Body>) {
    let response = router
        .clone()
        .oneshot(request.build::<Body>(""))
        .await
        .unwrap();
    let (parts, body) = response.into_parts();
    (parts.status, parts.headers, Sse::new(body))
}

/// A client of a REST API that listens on a socket.
#[derive(Clone)]
pub struct Http {
    client: Client<HttpConnector, http_body_util::Full<Bytes>>,
    base: String,
}

impl Http {
    pub fn new(addr: std::net::SocketAddr) -> Self {
        Self {
            client: Client::builder(TokioExecutor::new()).build_http(),
            base: format!("http://{addr}"),
        }
    }

    fn request(&self, request: &Req) -> Request<http_body_util::Full<Bytes>> {
        let built = request.build::<Vec<u8>>(&self.base);
        built.map(|body| http_body_util::Full::new(Bytes::from(body)))
    }

    /// Sends `request` and reads the answer whole.
    pub async fn send(&self, request: Req) -> Result<Reply, String> {
        let response = self
            .client
            .request(self.request(&request))
            .await
            .map_err(|error| format!("{error:?}"))?;
        let (parts, body) = response.into_parts();
        let body = body
            .collect()
            .await
            .map_err(|error| format!("{error:?}"))?
            .to_bytes();
        Ok(Reply {
            status: parts.status,
            headers: parts.headers,
            body,
        })
    }

    /// Sends `request`, which must be answered.
    pub async fn call(&self, request: Req) -> Reply {
        let shown = format!("{} {}", request.method(), request.path());
        self.send(request)
            .await
            .unwrap_or_else(|error| panic!("{shown}: {error}"))
    }

    /// Sends `request` and returns the answer's head and its body as a
    /// stream of events.
    pub async fn open(&self, request: Req) -> (StatusCode, HeaderMap, Sse<Incoming>) {
        self.try_open(request).await.expect("an answer")
    }

    /// As [`open`](Self::open), for a request that may find no server.
    pub async fn try_open(
        &self,
        request: Req,
    ) -> Result<(StatusCode, HeaderMap, Sse<Incoming>), String> {
        let response = self
            .client
            .request(self.request(&request))
            .await
            .map_err(|error| format!("{error:?}"))?;
        let (parts, body) = response.into_parts();
        Ok((parts.status, parts.headers, Sse::new(body)))
    }
}

/// One event of a stream, or a comment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SseEvent {
    pub id: Option<String>,
    pub event: Option<String>,
    pub data: String,
    pub comment: Option<String>,
}

impl SseEvent {
    pub fn json(&self) -> Value {
        serde_json::from_str(&self.data)
            .unwrap_or_else(|error| panic!("the data is not JSON ({error}): {:?}", self.data))
    }

    pub fn is_comment(&self) -> bool {
        self.comment.is_some() && self.event.is_none() && self.data.is_empty()
    }
}

/// A body read as Server-Sent Events.
pub struct Sse<B> {
    body: B,
    buffer: Vec<u8>,
    ended: bool,
}

impl<B> Sse<B>
where
    B: http_body::Body<Data = Bytes> + Unpin,
    B::Error: std::fmt::Debug,
{
    pub fn new(body: B) -> Self {
        Self {
            body,
            buffer: Vec::new(),
            ended: false,
        }
    }

    /// The next event or comment; `None` when the stream has closed.
    pub async fn next_any(&mut self) -> Option<SseEvent> {
        loop {
            if let Some(end) = self.buffer.windows(2).position(|pair| pair == b"\n\n") {
                let block: Vec<u8> = self.buffer.drain(..end + 2).collect();
                let text = String::from_utf8(block).unwrap();
                let mut event = SseEvent::default();
                let mut data: Vec<&str> = Vec::new();
                for line in text.lines().filter(|line| !line.is_empty()) {
                    if let Some(comment) = line.strip_prefix(':') {
                        event.comment = Some(comment.trim().to_owned());
                    } else if let Some((field, value)) = line.split_once(':') {
                        let value = value.strip_prefix(' ').unwrap_or(value);
                        match field {
                            "id" => event.id = Some(value.to_owned()),
                            "event" => event.event = Some(value.to_owned()),
                            "data" => data.push(value),
                            _ => {}
                        }
                    }
                }
                event.data = data.join("\n");
                return Some(event);
            }
            if self.ended {
                return None;
            }
            match self.body.frame().await {
                Some(Ok(frame)) => {
                    if let Ok(bytes) = frame.into_data() {
                        self.buffer.extend_from_slice(&bytes);
                    }
                }
                Some(Err(error)) => panic!("the stream broke: {error:?}"),
                None => self.ended = true,
            }
        }
    }

    /// The next event that is not a comment; `None` when the stream
    /// has closed.
    pub async fn next(&mut self) -> Option<SseEvent> {
        loop {
            let event = self.next_any().await?;
            if !event.is_comment() {
                return Some(event);
            }
        }
    }

    /// The next event, which must come within a few seconds.
    pub async fn expect(&mut self) -> SseEvent {
        tokio::time::timeout(Duration::from_secs(20), self.next())
            .await
            .expect("an event in time")
            .expect("the stream goes on")
    }

    /// That no event comes for a moment.
    pub async fn quiet(&mut self) {
        let next = tokio::time::timeout(Duration::from_millis(300), self.next()).await;
        assert!(next.is_err(), "unexpected {next:?}");
    }

    /// That the stream has closed.
    pub async fn closed(&mut self) {
        let next = tokio::time::timeout(Duration::from_secs(20), self.next())
            .await
            .expect("the end in time");
        assert_eq!(next, None);
    }
}

/// The standard headers of a JSON answer.
pub fn is_json(reply: &Reply) -> bool {
    reply.header(CONTENT_TYPE.as_str()) == Some("application/json")
}
