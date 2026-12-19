//! A TCP proxy that can cut every connection through it: what a
//! network does when it drops connections.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tokio::net::{TcpListener, TcpStream};
use tokio::task::{AbortHandle, JoinHandle};

/// A proxy in front of one server.
pub struct Proxy {
    pub addr: SocketAddr,
    connections: Arc<Mutex<Vec<AbortHandle>>>,
    accepted: Arc<AtomicU64>,
    cut: AtomicU64,
    accept: JoinHandle<()>,
}

impl Proxy {
    /// A proxy on a socket of its own, in front of `upstream`.
    pub async fn start(upstream: SocketAddr) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let connections: Arc<Mutex<Vec<AbortHandle>>> = Arc::default();
        let accepted = Arc::new(AtomicU64::new(0));
        let (held, count) = (connections.clone(), accepted.clone());
        let accept = tokio::spawn(async move {
            loop {
                let Ok((mut inbound, _)) = listener.accept().await else {
                    return;
                };
                let _ = inbound.set_nodelay(true);
                count.fetch_add(1, Ordering::Relaxed);
                let connection = tokio::spawn(async move {
                    let Ok(mut outbound) = TcpStream::connect(upstream).await else {
                        return;
                    };
                    let _ = outbound.set_nodelay(true);
                    let _ = tokio::io::copy_bidirectional(&mut inbound, &mut outbound).await;
                });
                let mut held = held.lock().unwrap();
                held.retain(|connection| !connection.is_finished());
                held.push(connection.abort_handle());
            }
        });
        Self {
            addr,
            connections,
            accepted,
            cut: AtomicU64::new(0),
            accept,
        }
    }

    /// Cuts every connection there is. Returns how many there were.
    pub fn cut(&self) -> usize {
        let cut: Vec<AbortHandle> = std::mem::take(&mut *self.connections.lock().unwrap());
        let open = cut
            .iter()
            .filter(|connection| !connection.is_finished())
            .count();
        for connection in cut {
            connection.abort();
        }
        self.cut.fetch_add(open as u64, Ordering::Relaxed);
        open
    }

    /// How many connections were accepted.
    pub fn accepted(&self) -> u64 {
        self.accepted.load(Ordering::Relaxed)
    }

    /// How many connections were cut.
    pub fn cuts(&self) -> u64 {
        self.cut.load(Ordering::Relaxed)
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        self.accept.abort();
        self.cut();
    }
}
