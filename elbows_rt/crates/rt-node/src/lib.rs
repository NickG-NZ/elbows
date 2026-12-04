//! A [`Node`] is one participant in a robot's messaging: it publishes and subscribes to topics
//! (`rt_core::topics`) and calls or serves services (`rt_core::services`). Code written against a
//! node runs unchanged on the robot or on another machine; only its [`Link`] differs.
//!
//! | | topics | services |
//! |---|---|---|
//! | [`Link::Local`] (on the robot's host) | iceoryx2 shared memory (`rt-ipc`), zero-copy | Zenoh to robotd on this host |
//! | [`Link::Remote`] (another machine) | Zenoh (`rt-net`); robotd bridges them to local topics | Zenoh to robotd at the endpoint |
//!
//! The network is opened on first use, so a local node that only uses topics (the RT thread) never
//! touches it. A node that publishes, subscribes or serves over the network announces itself, and
//! shows up in `robotctl status` until it exits or its connection drops.
//!
//! Two ways to read a topic, the same on either link:
//!
//! - **Callbacks:** [`Node::subscribe`] registers a callback, and [`Node::spin`] calls the callbacks
//!   as messages arrive (checking every [`SPIN_PERIOD`]). For policies, viewers and other
//!   event-driven code.
//! - **A subscriber you read yourself:** [`Node::subscriber`] returns one to read when you choose
//!   ([`Subscriber::latest`], [`Subscriber::drain`]) or to sleep on until the next message arrives
//!   ([`Subscriber::wait`]); any number of subscribers can wait on one topic at once. The RT thread
//!   reads its topics once per cycle without waiting, so its timing stays fixed.
//!
//! ```no_run
//! # use rt_node::{Link, Node};
//! # use rt_core::topics::{PLAN, STATE};
//! # use std::sync::atomic::AtomicBool;
//! # fn main() -> Result<(), rt_node::NodeError> {
//! let node = Node::new("so101", "policy", Link::Local)?;
//! let plans = node.publisher(&PLAN)?;
//! node.subscribe(&STATE, move |state| {
//!     // compute a plan from `state`, then `plans.publish(&plan)`
//! #   let _ = (&plans, state);
//! })?;
//! node.spin(&AtomicBool::new(false))?;
//! # Ok(())
//! # }
//! ```
//!
//! A node and its ports are `!Send` (iceoryx2's are): each thread creates its own, during setup.

mod executor;
mod port;

use std::cell::{OnceCell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};

use rt_core::Message;
pub use rt_core::diagnostics::{DiagnosticEvent, Severity};
use rt_core::services::Service;
use rt_core::topics::Topic;
use rt_ipc::{IpcError, IpcNode};
pub use rt_net::{DiagnosticPublisher, DiagnosticSubscriber};
use rt_net::{LivelinessToken, NetConfig, Session};
use serde::Serialize;
use serde::de::DeserializeOwned;

use executor::Executor;
pub use executor::SPIN_PERIOD;
pub use port::{Publisher, Subscriber};
pub use rt_net::{CALL_TIMEOUT, DEFAULT_ENDPOINT, NetError, NodeEvent, NodeWatch, Server};

/// How a node reaches the robot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Link {
    /// On the robot's host: topics in shared memory, services via robotd's default endpoint.
    Local,
    /// From another machine (or process boundary), through robotd at this Zenoh endpoint, e.g.
    /// `tcp/10.0.0.5:7447`.
    Remote(String),
}

#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error(transparent)]
    Ipc(#[from] IpcError),
    #[error(transparent)]
    Net(#[from] NetError),
    /// Waiting for messages failed (`poll`).
    /// A callback tried to subscribe or spin on the node that is running it.
    #[error("can't subscribe or spin from inside one of the node's callbacks")]
    InCallback,
}

pub struct Node {
    robot: String,
    name: String,
    link: Link,
    listen: Vec<String>,
    local_endpoint: String,
    ipc: Option<IpcNode>,
    net: OnceCell<Session>,
    presence: OnceCell<LivelinessToken>,
    diagnostics: OnceCell<DiagnosticPublisher>,
    /// Callback subscriptions. Borrowed mutably while callbacks run, so a callback can't reenter it.
    executor: RefCell<Executor>,
}

impl Node {
    /// `robot` scopes every topic and service; `name` identifies this node (in `robotctl status`
    /// and iceoryx2's tooling).
    pub fn new(robot: &str, name: &str, link: Link) -> Result<Self, NodeError> {
        let ipc = match link {
            Link::Local => Some(IpcNode::new(robot, name)?),
            Link::Remote(_) => None,
        };
        Ok(Self {
            robot: robot.to_string(),
            name: name.to_string(),
            link,
            listen: Vec::new(),
            local_endpoint: DEFAULT_ENDPOINT.into(),
            ipc,
            net: OnceCell::new(),
            presence: OnceCell::new(),
            diagnostics: OnceCell::new(),
            executor: RefCell::default(),
        })
    }

    /// Accept network connections on `endpoints` instead of connecting out. For robotd.
    pub fn listen(mut self, endpoints: &[String]) -> Self {
        self.listen = endpoints.to_vec();
        self
    }

    /// Choose the local control-plane endpoint before first network use. Shared-memory topics
    /// remain local. Remote nodes use the endpoint in `Link::Remote` instead.
    pub fn local_endpoint(mut self, endpoint: &str) -> Self {
        assert!(
            self.net.get().is_none(),
            "set the local endpoint before opening the network"
        );
        self.local_endpoint = endpoint.to_string();
        self
    }

    pub fn robot(&self) -> &str {
        &self.robot
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn link(&self) -> &Link {
        &self.link
    }

    /// Publish `topic`. Each topic has one publisher on the robot: this fails if a live local
    /// process already publishes it. (A remote publisher is admitted by robotd's bridge, which
    /// refuses it while a local one holds the topic.)
    pub fn publisher<T: Message>(&self, topic: &Topic<T>) -> Result<Publisher<T>, NodeError> {
        Ok(match &self.ipc {
            Some(ipc) => Publisher::Ipc(ipc.publisher(topic)?),
            None => self.net_publisher(topic)?,
        })
    }

    /// Subscribe with the topic's default policy (`None`) or an explicit queue capacity.
    /// An explicit `max_buffer` must be 1..=topic.max_buffer and makes `wait()` return the
    /// oldest unread sample. `latest()` still selects the newest; `drain()` reads all unread.
    /// Each subscriber owns its buffer; overflow drops oldest without blocking publishers.
    pub fn subscriber<T: Message>(
        &self,
        topic: &Topic<T>,
        max_buffer: Option<usize>,
    ) -> Result<Subscriber<T>, NodeError> {
        Ok(match &self.ipc {
            Some(ipc) => Subscriber::Ipc(ipc.subscriber(topic, max_buffer)?),
            None => Subscriber::Net(rt_net::NetSubscriber::new(
                self.present()?,
                &self.robot,
                topic,
                max_buffer,
            )?),
        })
    }

    /// This node's diagnostic publisher, initialized on first use. Non-RT only.
    pub fn diagnostics(&self) -> Result<&DiagnosticPublisher, NodeError> {
        if self.diagnostics.get().is_none() {
            let publisher = DiagnosticPublisher::new(self.present()?, &self.robot, &self.name)?;
            let _ = self.diagnostics.set(publisher);
        }
        Ok(self.diagnostics.get().expect("initialized"))
    }

    /// Publish a structured diagnostic under this node's identity. Non-RT only.
    pub fn log(
        &self,
        severity: Severity,
        target: &str,
        message: &str,
        fields: serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), NodeError> {
        Ok(self.diagnostics()?.log(severity, target, message, fields)?)
    }

    /// All diagnostic publishers in this robot namespace, including nodes appearing later.
    pub fn diagnostic_subscriber(
        &self,
        capacity: usize,
    ) -> Result<DiagnosticSubscriber, NodeError> {
        Ok(DiagnosticSubscriber::new(
            self.present()?,
            &self.robot,
            capacity,
        )?)
    }

    /// Call `callback` with what arrives on `topic` while the node spins ([`spin`](Self::spin),
    /// [`spin_once`](Self::spin_once)): on a `Latest` topic the newest message (older unread ones are
    /// skipped), on a `Queue` topic every message in order. Callbacks run one at a time on the
    /// spinning thread; to answer, move a publisher into the callback. The messages came from other
    /// processes: validate them before use.
    pub fn subscribe<T: Message>(
        &self,
        topic: &Topic<T>,
        callback: impl FnMut(T) + 'static,
    ) -> Result<(), NodeError> {
        let subscriber = self.subscriber(topic, None)?;
        let mut executor = self
            .executor
            .try_borrow_mut()
            .map_err(|_| NodeError::InCallback)?;
        executor.subscribe(subscriber, topic.pattern, callback);
        Ok(())
    }

    /// Run callbacks until `stop` is set, sleeping [`SPIN_PERIOD`] whenever nothing has arrived.
    pub fn spin(&self, stop: &AtomicBool) -> Result<(), NodeError> {
        while !stop.load(Ordering::Relaxed) {
            if self.spin_once()? == 0 {
                std::thread::sleep(SPIN_PERIOD);
            }
        }
        Ok(())
    }

    /// Run the callbacks of every subscription with something new, without waiting. How many
    /// messages were handled. For callers with their own loop.
    pub fn spin_once(&self) -> Result<usize, NodeError> {
        self.executor
            .try_borrow_mut()
            .map_err(|_| NodeError::InCallback)?
            .dispatch()
    }

    /// Publish `topic` over the network whatever the link. For bridges.
    pub fn net_publisher<T: Message>(&self, topic: &Topic<T>) -> Result<Publisher<T>, NodeError> {
        let publisher = rt_net::NetPublisher::new(self.present()?, &self.robot, topic)?;
        Ok(Publisher::Net(publisher))
    }

    /// Subscribe to `topic` over the network whatever the link. For bridges.
    pub fn net_subscriber<T: Message>(&self, topic: &Topic<T>) -> Result<Subscriber<T>, NodeError> {
        let subscriber = rt_net::NetSubscriber::new(self.present()?, &self.robot, topic, None)?;
        Ok(Subscriber::Net(subscriber))
    }

    /// Call `service` on whichever node serves it, and wait (up to `rt_net::CALL_TIMEOUT`) for the
    /// response.
    pub fn call<Req, Resp>(
        &self,
        service: &Service<Req, Resp>,
        request: &Req,
    ) -> Result<Resp, NodeError>
    where
        Req: Serialize + DeserializeOwned,
        Resp: Serialize + DeserializeOwned,
    {
        Ok(rt_net::call(self.net()?, &self.robot, service, request)?)
    }

    /// A server for services this node provides: register handlers with `handle`, then `poll` it
    /// from this node's thread.
    pub fn server<Ctx>(&self) -> Result<Server<Ctx>, NodeError> {
        Ok(Server::new(self.present()?, &self.robot))
    }

    /// Watch which nodes are on the network.
    pub fn watch_nodes(&self) -> Result<NodeWatch, NodeError> {
        Ok(NodeWatch::new(self.net()?, &self.robot)?)
    }

    /// The network session, opened on first use.
    fn net(&self) -> Result<&Session, NodeError> {
        if let Some(session) = self.net.get() {
            return Ok(session);
        }
        let connect = match &self.link {
            _ if !self.listen.is_empty() => Vec::new(),
            Link::Remote(endpoint) => vec![endpoint.clone()],
            Link::Local => vec![self.local_endpoint.clone()],
        };
        let session = rt_net::open(&NetConfig {
            listen: self.listen.clone(),
            connect,
        })?;
        Ok(self.net.get_or_init(|| session))
    }

    /// The network session, with this node announced on it. Taking part in topics or services
    /// announces a node; only calling services doesn't (robotctl isn't a participant).
    fn present(&self) -> Result<&Session, NodeError> {
        let session = self.net()?;
        if self.presence.get().is_none() {
            let token = rt_net::announce(session, &self.robot, &self.name)?;
            let _ = self.presence.set(token);
        }
        Ok(session)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use rt_core::msgs::JointState;
    use rt_core::services::{ENABLE, Reply};
    use rt_core::topics::STATE;
    use std::time::Duration;

    fn robot(test: &str) -> String {
        format!("test_{}_{test}", std::process::id())
    }

    fn state(cycle: u64) -> JointState {
        JointState {
            cycle,
            ..JointState::zeroed()
        }
    }

    fn retry<T>(mut f: impl FnMut() -> Option<T>) -> Option<T> {
        (0..100).find_map(|_| {
            std::thread::sleep(Duration::from_millis(20));
            f()
        })
    }

    /// Two nodes on their own threads (a policy and a logger, say) wait on robotd's state at once;
    /// each wakes with the same new state.
    #[test]
    fn subscribers_wait_on_a_topic_together() {
        let robot = robot("wait_together");
        let publisher_node = Node::new(&robot, "robotd", Link::Local).unwrap();
        let states = publisher_node.publisher(&STATE).unwrap();
        let ready = std::sync::Arc::new(std::sync::Barrier::new(3));
        let waiters: Vec<_> = ["policy", "logger"]
            .into_iter()
            .map(|name| {
                let (robot, ready) = (robot.clone(), std::sync::Arc::clone(&ready));
                std::thread::spawn(move || {
                    let node = Node::new(&robot, name, Link::Local).unwrap();
                    let subscriber = node.subscriber(&STATE, None).unwrap();
                    ready.wait();
                    subscriber
                        .wait(Duration::from_secs(5))
                        .unwrap()
                        .map(|s| s.cycle)
                })
            })
            .collect();
        ready.wait();
        std::thread::sleep(Duration::from_millis(100));
        states.publish(&state(42)).unwrap();
        for waiter in waiters {
            assert_eq!(waiter.join().unwrap(), Some(42));
        }
    }

    #[test]
    fn local_nodes_share_topics() {
        let robot = robot("local");
        let a = Node::new(&robot, "a", Link::Local).unwrap();
        let b = Node::new(&robot, "b", Link::Local).unwrap();
        let publisher = a.publisher(&STATE).unwrap();
        let subscriber = b.subscriber(&STATE, None).unwrap();
        assert!(matches!(publisher, Publisher::Ipc(_)));
        publisher.publish(&state(3)).unwrap();
        assert_eq!(subscriber.latest().unwrap().map(|s| s.cycle), Some(3));
        assert!(a.net.get().is_none(), "topics alone never open the network");
    }

    /// Images are megabytes: they're written and read in place in shared memory, never on the stack
    /// (this thread's stack is a third of one image).
    #[test]
    fn images_go_through_shared_memory_in_place() {
        use rt_core::msgs::MAX_IMAGE_BYTES;
        let robot = robot("image");
        std::thread::Builder::new()
            .stack_size(1024 * 1024)
            .spawn(move || {
                let node = Node::new(&robot, "cam", Link::Local).unwrap();
                let topic = rt_core::topics::camera("wrist");
                let publisher = node.publisher(&topic).unwrap();
                let subscriber = node.subscriber(&topic, None).unwrap();
                publisher
                    .publish_with(|img| {
                        (img.seq, img.width, img.height) = (4, 1280, 720);
                        img.len = MAX_IMAGE_BYTES as u32;
                        img.data[MAX_IMAGE_BYTES - 1] = 7;
                    })
                    .unwrap();
                let got = subscriber
                    .latest_with(|img| {
                        (
                            img.seq,
                            img.width,
                            img.pixels().len(),
                            img.pixels()[MAX_IMAGE_BYTES - 1],
                        )
                    })
                    .unwrap();
                assert_eq!(got, Some((4, 1280, MAX_IMAGE_BYTES, 7)));
                assert_eq!(subscriber.latest_with(|_| ()).unwrap(), None, "read once");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    /// The same calls on remote nodes go over Zenoh; serving announces the node.
    #[test]
    fn remote_nodes_publish_and_call() {
        let robot = robot("remote");
        let endpoint = format!("tcp/127.0.0.1:{}", 18_000 + std::process::id() % 1000);
        let robotd = Node::new(&robot, "robotd", Link::Remote(endpoint.clone()))
            .unwrap()
            .listen(std::slice::from_ref(&endpoint));
        let policy = Node::new(&robot, "policy", Link::Remote(endpoint)).unwrap();

        let mut server = robotd.server::<()>().unwrap();
        server
            .handle(&ENABLE, |_, ()| Reply {
                ok: true,
                ..Default::default()
            })
            .unwrap();
        let states = policy.subscriber(&STATE, None).unwrap();
        let publisher = robotd.publisher(&STATE).unwrap();
        assert!(matches!(publisher, Publisher::Net(_)));
        let got = retry(|| {
            publisher.publish(&state(7)).unwrap();
            states.latest().unwrap()
        });
        assert_eq!(got.map(|s| s.cycle), Some(7));

        let watch = robotd.watch_nodes().unwrap();
        let mut seen = Vec::new();
        retry(|| {
            seen.extend(watch.drain().map(|e| e.label));
            seen.iter().any(|l| l.starts_with("policy/")).then_some(())
        })
        .expect("policy announced itself");

        let serving = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while server.poll(&mut (), Duration::from_millis(10)) == 0
                && std::time::Instant::now() < deadline
            {}
        });
        assert!(retry(|| policy.call(&ENABLE, &()).ok()).unwrap().ok);
        serving.join().unwrap();
    }
}
