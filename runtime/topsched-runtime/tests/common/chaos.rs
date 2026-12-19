//! A layer that makes a network of a loopback socket: it fails
//! requests before they reach the server, loses the answers of
//! requests that did, and cuts streams, all by a seeded generator, and
//! keeps count.

use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use axum::body::{Body, Bytes};
use http::{Request, Response};
use http_body::Frame;
use tower_layer::Layer;
use tower_service::Service;

use topsched_runtime::api::ApiError;
use topsched_runtime::core::cycle::rng::{DetRng, SplitMix64};

/// What the layer does to one request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Nothing.
    Pass,
    /// Fails it before the server sees it: nothing happened.
    Before,
    /// Lets the server carry it out and loses the answer: it happened,
    /// and the client is not told.
    After,
    /// Holds it for ever: neither an answer nor an error.
    Stall,
}

/// How often the layer does what, in a thousand.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// A request is failed before the server sees it.
    pub before: u64,
    /// A request's answer is lost.
    pub after: u64,
    /// A stream is cut, at each message.
    pub cut: u64,
    /// Faults in a row, on one RPC, after which the next request of it
    /// goes through. Zero puts no bound on them.
    pub max_streak: u32,
}

/// What the layer saw of one RPC.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seen {
    /// Requests that arrived.
    pub requests: u64,
    /// Of them, those the server carried out.
    pub reached: u64,
    /// Those failed before the server saw them.
    pub before: u64,
    /// Those whose answers were lost.
    pub after: u64,
    /// Streams cut.
    pub cuts: u64,
}

impl Seen {
    /// Faults injected: failures and cuts.
    pub fn faults(&self) -> u64 {
        self.before + self.after + self.cuts
    }
}

struct State {
    rng: SplitMix64,
    plan: Plan,
    /// What to do to the next requests of an RPC, before the plan is
    /// asked.
    forced: BTreeMap<String, VecDeque<Fault>>,
    streak: BTreeMap<String, u32>,
    seen: BTreeMap<String, Seen>,
}

impl State {
    fn chance(&mut self, per_mille: u64) -> bool {
        per_mille > 0 && self.rng.below(1_000) < per_mille
    }

    fn lucky(&self, rpc: &str) -> bool {
        self.plan.max_streak > 0
            && self.streak.get(rpc).copied().unwrap_or(0) >= self.plan.max_streak
    }

    fn fault(&mut self, rpc: &str, streaming: bool) -> Fault {
        if let Some(fault) = self.forced.get_mut(rpc).and_then(VecDeque::pop_front) {
            return fault;
        }
        if self.lucky(rpc) {
            return Fault::Pass;
        }
        if self.chance(self.plan.before) {
            Fault::Before
        } else if !streaming && self.chance(self.plan.after) {
            Fault::After
        } else {
            Fault::Pass
        }
    }

    fn count(&mut self, rpc: &str) -> &mut Seen {
        self.seen.entry(rpc.to_owned()).or_default()
    }

    fn bad(&mut self, rpc: &str) {
        *self.streak.entry(rpc.to_owned()).or_default() += 1;
    }

    fn good(&mut self, rpc: &str) {
        self.streak.remove(rpc);
    }
}

/// The faults of a server's network. Clones are the same.
#[derive(Clone)]
pub struct Chaos {
    state: Arc<Mutex<State>>,
}

impl Chaos {
    /// A network that does nothing to anybody, yet.
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(State {
                rng: SplitMix64::for_stream(0, "chaos"),
                plan: Plan::default(),
                forced: BTreeMap::new(),
                streak: BTreeMap::new(),
                seen: BTreeMap::new(),
            })),
        }
    }

    /// From now on: faults as `plan` says, drawn from `seed`. The
    /// counts start afresh.
    pub fn begin(&self, plan: Plan, seed: u64) {
        let mut state = self.state.lock().unwrap();
        state.rng = SplitMix64::for_stream(seed, "chaos");
        state.plan = plan;
        state.forced.clear();
        state.streak.clear();
        state.seen.clear();
    }

    /// No more faults. The counts stay.
    pub fn calm(&self) {
        let mut state = self.state.lock().unwrap();
        state.plan = Plan::default();
        state.forced.clear();
    }

    /// The next requests of `rpc` meet `faults`, in turn, whatever the
    /// plan.
    pub fn force(&self, rpc: &str, faults: impl IntoIterator<Item = Fault>) {
        self.state
            .lock()
            .unwrap()
            .forced
            .entry(rpc.to_owned())
            .or_default()
            .extend(faults);
    }

    /// What the layer saw of `rpc`.
    pub fn seen(&self, rpc: &str) -> Seen {
        self.state
            .lock()
            .unwrap()
            .seen
            .get(rpc)
            .copied()
            .unwrap_or_default()
    }

    /// What the layer saw of every RPC together.
    pub fn total(&self) -> Seen {
        let state = self.state.lock().unwrap();
        state.seen.values().fold(Seen::default(), |sum, seen| Seen {
            requests: sum.requests + seen.requests,
            reached: sum.reached + seen.reached,
            before: sum.before + seen.before,
            after: sum.after + seen.after,
            cuts: sum.cuts + seen.cuts,
        })
    }

    pub fn layer(&self) -> ChaosLayer {
        ChaosLayer(self.clone())
    }
}

#[derive(Clone)]
pub struct ChaosLayer(Chaos);

impl<S> Layer<S> for ChaosLayer {
    type Service = ChaosService<S>;

    fn layer(&self, inner: S) -> ChaosService<S> {
        ChaosService {
            inner,
            chaos: self.0.clone(),
        }
    }
}

#[derive(Clone)]
pub struct ChaosService<S> {
    inner: S,
    chaos: Chaos,
}

/// The answer of a network that lost a request, or its answer: a gRPC
/// status with nothing of the server's in it.
fn lost(what: &str) -> Response<Body> {
    tonic::Status::unavailable(format!("chaos: {what}")).into_http::<Body>()
}

impl<S> Service<Request<Body>> for ChaosService<S>
where
    S: Service<Request<Body>, Response = Response<Body>, Error = Infallible> + Clone,
    S::Future: Send + 'static,
{
    type Response = Response<Body>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Response<Body>, Infallible>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Infallible>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: Request<Body>) -> Self::Future {
        let path = request.uri().path().to_owned();
        let Some(rpc) = path
            .strip_prefix("/topsched.v1.")
            .and_then(|rest| rest.split_once('/'))
            .map(|(_, rpc)| rpc.to_owned())
        else {
            // Health, reflection: not this layer's.
            return Box::pin(self.inner.call(request));
        };
        let streaming = rpc.starts_with("Watch");
        let (fault, immune) = {
            let mut state = self.chaos.state.lock().unwrap();
            let immune = state.lucky(&rpc);
            let fault = state.fault(&rpc, streaming);
            let seen = state.count(&rpc);
            seen.requests += 1;
            match fault {
                Fault::Before => seen.before += 1,
                Fault::After => {
                    seen.after += 1;
                    seen.reached += 1;
                }
                Fault::Pass => seen.reached += 1,
                Fault::Stall => {}
            }
            match fault {
                Fault::Before | Fault::After => state.bad(&rpc),
                // A stream is good once it has got somewhere.
                Fault::Pass if !streaming => state.good(&rpc),
                Fault::Pass | Fault::Stall => {}
            }
            (fault, immune)
        };
        let clone = self.inner.clone();
        let mut inner = std::mem::replace(&mut self.inner, clone);
        let chaos = self.chaos.clone();
        match fault {
            Fault::Before => Box::pin(async { Ok(lost("the request was lost")) }),
            Fault::Stall => Box::pin(std::future::pending()),
            Fault::After => {
                let carried_out = inner.call(request);
                Box::pin(async move {
                    // The server's answer, whatever it is, never
                    // arrives.
                    let _ = carried_out.await;
                    Ok(lost("the answer was lost"))
                })
            }
            Fault::Pass => {
                let answered = inner.call(request);
                Box::pin(async move {
                    let response = answered.await?;
                    if !streaming {
                        return Ok(response);
                    }
                    Ok(response.map(|body| {
                        Body::new(Cut {
                            inner: body,
                            chaos,
                            rpc,
                            immune,
                            messages: 0,
                            done: false,
                        })
                    }))
                })
            }
        }
    }
}

/// A stream got somewhere if it carried this many messages: more than
/// a client is sent again of the cycle it resumes from.
const SOMEWHERE: u64 = 12;

/// The body of a stream, which the layer may cut at any message.
struct Cut {
    inner: Body,
    chaos: Chaos,
    rpc: String,
    /// Not cut before it has got somewhere: the streams before it
    /// were, too often.
    immune: bool,
    messages: u64,
    done: bool,
}

impl http_body::Body for Cut {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let this = self.get_mut();
        if this.done {
            return Poll::Ready(None);
        }
        let frame = match Pin::new(&mut this.inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) if frame.is_data() => frame,
            other => return other,
        };
        let mut guard = this.chaos.state.lock().unwrap();
        let state = &mut *guard;
        // A stream that follows too many that got nowhere is not cut
        // before it has got somewhere itself.
        let spared = this.immune && this.messages < SOMEWHERE;
        if spared || !state.chance(state.plan.cut) {
            this.messages += 1;
            if this.messages == SOMEWHERE {
                state.good(&this.rpc);
            }
            return Poll::Ready(Some(Ok(frame)));
        }
        // Cut: the message is lost, and the stream ends one of the
        // ways a stream can.
        this.done = true;
        state.count(&this.rpc).cuts += 1;
        if this.messages < SOMEWHERE {
            state.bad(&this.rpc);
        }
        let ending = match state.rng.below(4) {
            // The connection breaks.
            0 => Some(Err(axum::Error::new(std::io::Error::other(
                "chaos: the stream was cut",
            )))),
            // The stream just ends, without a status.
            1 => None,
            // The server is going, or says the client is too slow.
            2 => Some(Ok(trailers(&ApiError::unavailable("chaos: going")))),
            _ => Some(Ok(trailers(&ApiError::resource_exhausted(
                "chaos: too slow",
            )))),
        };
        Poll::Ready(ending)
    }
}

/// `error` as the trailers a stream ends with.
fn trailers(error: &ApiError) -> Frame<Bytes> {
    let mut headers = http::HeaderMap::new();
    error
        .to_status()
        .add_header(&mut headers)
        .expect("a status that fits in headers");
    Frame::trailers(headers)
}
