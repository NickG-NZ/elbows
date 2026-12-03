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
//! - **Callbacks:** [`Node::subscribe`] registers a callback, and [`Node::spin`] sleeps until messages
//!   arrive and calls the callbacks. For policies, viewers and other event-driven code.
//! - **A subscriber you read yourself:** [`Node::subscriber`] returns one to poll
//!   ([`Subscriber::latest`]) or wait on ([`Subscriber::wait`]). The RT thread polls its topics once
//!   per cycle this way, so its timing stays fixed.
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
mod readiness;

use std::cell::{OnceCell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rt_core::Message;
use rt_core::services::Service;
use rt_core::topics::Topic;
use rt_ipc::{IpcError, IpcNode};
use rt_net::{LivelinessToken, NetConfig, Session};
use serde::Serialize;
use serde::de::DeserializeOwned;

use executor::Executor;
pub use executor::STOP_CHECK;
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
    #[error("waiting for messages: {0}")]
    Wait(std::io::Error),
    /// A callback tried to subscribe or spin on the node that is running it.
    #[error("can't subscribe or spin from inside one of the node's callbacks")]
    InCallback,
}

pub struct Node {
    robot: String,
    name: String,
    link: Link,
    listen: Vec<String>,
    ipc: Option<IpcNode>,
    net: OnceCell<Session>,
    presence: OnceCell<LivelinessToken>,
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
            ipc,
            net: OnceCell::new(),
            presence: OnceCell::new(),
            executor: RefCell::default(),
        })
    }

    /// Accept network connections on `endpoints` instead of connecting out. For robotd.
    pub fn listen(mut self, endpoints: &[String]) -> Self {
        self.listen = endpoints.to_vec();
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

    pub fn subscriber<T: Message>(&self, topic: &Topic<T>) -> Result<Subscriber<T>, NodeError> {
        Ok(match &self.ipc {
            Some(ipc) => Subscriber::Ipc(ipc.subscriber(topic)?),
            None => self.net_subscriber(topic)?,
        })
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
        let subscriber = self.subscriber(topic)?;
        let mut executor = self
            .executor
            .try_borrow_mut()
            .map_err(|_| NodeError::InCallback)?;
        executor.subscribe(subscriber, callback);
        Ok(())
    }

    /// Run callbacks until `stop` is set (checked at least every [`STOP_CHECK`]), sleeping while
    /// nothing arrives.
    pub fn spin(&self, stop: &AtomicBool) -> Result<(), NodeError> {
        while !stop.load(Ordering::Relaxed) {
            self.spin_once(Some(STOP_CHECK))?;
        }
        Ok(())
    }

    /// Wait up to `timeout` (`None`: until something arrives), then run the callbacks of every
    /// subscription with something new. How many messages were handled: 0 after a timeout or a
    /// signal.
    pub fn spin_once(&self, timeout: Option<Duration>) -> Result<usize, NodeError> {
        let ready = {
            let executor = self
                .executor
                .try_borrow()
                .map_err(|_| NodeError::InCallback)?;
            executor.wait(timeout)?
        };
        self.executor
            .try_borrow_mut()
            .map_err(|_| NodeError::InCallback)?
            .dispatch(&ready)
    }

    /// Sleep up to `timeout` until a callback subscription has something, without running any
    /// callbacks; whether one has. For bindings that must release a lock while they sleep, then
    /// `spin_once(Some(Duration::ZERO))` with it held.
    pub fn wait_for_messages(&self, timeout: Option<Duration>) -> Result<bool, NodeError> {
        let executor = self
            .executor
            .try_borrow()
            .map_err(|_| NodeError::InCallback)?;
        Ok(executor.wait(timeout)?.contains(&true))
    }

    /// Publish `topic` over the network whatever the link. For bridges.
    pub fn net_publisher<T: Message>(&self, topic: &Topic<T>) -> Result<Publisher<T>, NodeError> {
        let publisher = rt_net::NetPublisher::new(self.present()?, &self.robot, topic)?;
        Ok(Publisher::Net(publisher))
    }

    /// Subscribe to `topic` over the network whatever the link. For bridges.
    pub fn net_subscriber<T: Message>(&self, topic: &Topic<T>) -> Result<Subscriber<T>, NodeError> {
        let subscriber = rt_net::NetSubscriber::new(self.present()?, &self.robot, topic)?;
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
            Link::Local => vec![DEFAULT_ENDPOINT.to_string()],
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

    #[test]
    fn local_nodes_share_topics() {
        let robot = robot("local");
        let a = Node::new(&robot, "a", Link::Local).unwrap();
        let b = Node::new(&robot, "b", Link::Local).unwrap();
        let publisher = a.publisher(&STATE).unwrap();
        let subscriber = b.subscriber(&STATE).unwrap();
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
                let subscriber = node.subscriber(&topic).unwrap();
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
        let states = policy.subscriber(&STATE).unwrap();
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
