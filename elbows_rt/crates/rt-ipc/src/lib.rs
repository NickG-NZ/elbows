//! Typed topics over iceoryx2: zero-copy pub/sub between processes on one host. A backend of
//! `rt-node`: applications use `rt_node::Node`, which uses this for topics on a local node.
//!
//! Topics are declared in `rt_core::topics` (name, message type and pattern together). An [`IpcNode`]
//! prefixes every topic with a namespace, normally the robot name: `so101/plan`.
//!
//! - Every topic has **one publisher** and up to [`MAX_SUBSCRIBERS`] subscribers, each with its own
//!   buffer. A full buffer drops its oldest sample, so a stalled subscriber never blocks the
//!   publisher.
//! - [`Pattern::Latest`]: buffer of 1, and a late subscriber gets the last value on connecting.
//! - [`Pattern::Queue`]: buffer of `depth`, every sample in order (until it overflows).
//! - **Waking readers:** every topic has a companion iceoryx2 event service under the same name. A
//!   publish notifies it; each subscriber has a listener whose file descriptor becomes readable then,
//!   so a reader can sleep in `poll` until data arrives ([`IpcSubscriber::wake_fd`]). A notification
//!   is one non-blocking datagram, sent only if that listener hasn't been woken since it last
//!   cleared; with nobody waiting it costs nothing.
//!
//! Ports use iceoryx2's single-threaded `ipc` variant: no locks inside `publish`/`receive`, but a
//! [`IpcNode`] and its ports are `!Send`. Each thread creates its own, during setup.
//!
//! In the RT loop, `publish` and `latest`/`drain` don't allocate. They may make syscalls when a
//! peer connects or disconnects, which iceoryx2 picks up on the next call, and `publish` makes one
//! non-blocking `send` per listener that is waiting to be woken.

use std::marker::PhantomData;
use std::os::fd::BorrowedFd;
use std::sync::Once;

use iceoryx2::port::listener::Listener;
use iceoryx2::port::notifier::Notifier;
use iceoryx2::port::publisher::Publisher as IoxPublisher;
use iceoryx2::port::subscriber::Subscriber as IoxSubscriber;
use iceoryx2::prelude::*;
use iceoryx2::service::port_factory::event::PortFactory as EventPortFactory;
use iceoryx2::service::port_factory::publish_subscribe::PortFactory;
use rt_core::topics::{Pattern, Topic};

/// Subscribers per topic (policy, logger, viewer, bridges, …).
pub const MAX_SUBSCRIBERS: usize = 8;
/// Processes that may have a topic open at once.
pub const MAX_NODES: usize = 16;

pub use rt_core::Message;

#[derive(Debug, thiserror::Error)]
pub enum IpcError {
    /// Creating a node, service or port failed. Only happens during setup.
    #[error("{what}: {detail}")]
    Setup { what: String, detail: String },
    /// Sending failed. Allocation-free, so it can be returned from the RT loop.
    #[error("send failed")]
    Send,
    /// Receiving failed. Allocation-free, so it can be returned from the RT loop.
    #[error("receive failed")]
    Receive,
}

fn setup<E: std::fmt::Debug>(what: impl Into<String>) -> impl FnOnce(E) -> IpcError {
    let what = what.into();
    move |e| IpcError::Setup {
        what,
        detail: format!("{e:?}"),
    }
}

/// One participant (a process, or a thread within one). Owns its ports' resources.
pub struct IpcNode {
    node: iceoryx2::node::Node<ipc::Service>,
    namespace: String,
}

impl IpcNode {
    /// `namespace` prefixes every topic (normally the robot name); `name` identifies this node in
    /// iceoryx2's tooling (`iox2 node list`).
    pub fn new(namespace: &str, name: &str) -> Result<Self, IpcError> {
        // iceoryx2 logs routine events (dead-node cleanup, default config) as warnings with large
        // dumps. Errors only, unless IOX2_LOG_LEVEL says otherwise.
        static QUIET: Once = Once::new();
        QUIET.call_once(|| set_log_level_from_env_or(LogLevel::Error));
        let node_name = NodeName::new(name).map_err(setup(format!("node name {name:?}")))?;
        let node = NodeBuilder::new()
            .name(&node_name)
            // The application owns SIGINT/SIGTERM handling.
            .signal_handling_mode(SignalHandlingMode::Disabled)
            .create::<ipc::Service>()
            .map_err(setup("create iceoryx2 node"))?;
        Ok(Self {
            node,
            namespace: namespace.to_string(),
        })
    }

    pub fn topic_name<T>(&self, topic: &Topic<T>) -> String {
        format!("{}/{}", self.namespace, topic.name)
    }

    fn service<T: Message>(
        &self,
        topic: &Topic<T>,
    ) -> Result<PortFactory<ipc::Service, T, ()>, IpcError> {
        let name = self.topic_name(topic);
        let service_name =
            ServiceName::new(&name).map_err(setup(format!("topic name {name:?}")))?;
        let (depth, history) = match topic.pattern {
            Pattern::Latest => (1, 1),
            Pattern::Queue { depth } => (depth, 0),
        };
        // Creator and opener pass the same settings (they come from one `Topic` constant), so a
        // mismatch in type or settings means a stale or foreign build and fails here.
        self.node
            .service_builder(&service_name)
            .publish_subscribe::<T>()
            .enable_safe_overflow(true)
            .subscriber_max_buffer_size(depth)
            .history_size(history)
            .max_publishers(1)
            .max_subscribers(MAX_SUBSCRIBERS)
            .max_nodes(MAX_NODES)
            .open_or_create()
            .map_err(setup(format!("open topic {name}")))
    }

    /// The topic's event service, which wakes waiting subscribers. iceoryx2 keys services by name
    /// and messaging pattern, so it shares the topic's name.
    fn events<T>(&self, topic: &Topic<T>) -> Result<EventPortFactory<ipc::Service>, IpcError> {
        let name = self.topic_name(topic);
        let service_name =
            ServiceName::new(&name).map_err(setup(format!("topic name {name:?}")))?;
        self.node
            .service_builder(&service_name)
            .event()
            .max_listeners(MAX_SUBSCRIBERS)
            .max_nodes(MAX_NODES)
            .open_or_create()
            .map_err(setup(format!("open events of topic {name}")))
    }

    /// The topic's single publisher. Fails if another live process already publishes it.
    pub fn publisher<T: Message>(&self, topic: &Topic<T>) -> Result<IpcPublisher<T>, IpcError> {
        let port = self
            .service(topic)?
            .publisher_builder()
            .backpressure_strategy(BackpressureStrategy::DiscardData)
            .create()
            .map_err(setup(format!("publish {}", self.topic_name(topic))))?;
        let notifier = self
            .events(topic)?
            .notifier_builder()
            .create()
            .map_err(setup(format!("notify {}", self.topic_name(topic))))?;
        Ok(IpcPublisher { port, notifier })
    }

    pub fn subscriber<T: Message>(&self, topic: &Topic<T>) -> Result<IpcSubscriber<T>, IpcError> {
        let port = self
            .service(topic)?
            .subscriber_builder()
            .create()
            .map_err(setup(format!("subscribe {}", self.topic_name(topic))))?;
        let listener = self
            .events(topic)?
            .listener_builder()
            .create()
            .map_err(setup(format!("listen to {}", self.topic_name(topic))))?;
        Ok(IpcSubscriber {
            port,
            listener,
            pattern: topic.pattern,
            _msg: PhantomData,
        })
    }
}

pub struct IpcPublisher<T: Message> {
    port: IoxPublisher<ipc::Service, T, ()>,
    notifier: Notifier<ipc::Service>,
}

impl<T: Message> IpcPublisher<T> {
    /// Send a copy of `value` to every subscriber and wake those waiting. Never blocks.
    pub fn publish(&self, value: &T) -> Result<(), IpcError> {
        self.port.send_copy(*value).map_err(|_| IpcError::Send)?;
        self.wake();
        Ok(())
    }

    /// Fill a message in place in shared memory (it starts zeroed) and send it. For messages too big
    /// to copy through the stack, like images.
    pub fn publish_with(&self, fill: impl FnOnce(&mut T)) -> Result<(), IpcError> {
        let mut sample = self.port.loan_uninit().map_err(|_| IpcError::Send)?;
        let payload = sample.payload_mut().as_mut_ptr();
        // SAFETY: `payload` points to one whole, writable `T` in the loaned sample.
        unsafe { payload.write_bytes(0, 1) };
        // SAFETY: zeroed just above, and all-zero bytes are a valid `T` (it is `Pod`).
        let mut sample = unsafe { sample.assume_init() };
        fill(sample.payload_mut());
        sample.send().map_err(|_| IpcError::Send)?;
        self.wake();
        Ok(())
    }

    /// The sample is already delivered: a failed notification only delays a waiting reader until
    /// its timeout, so it isn't an error of the publish.
    fn wake(&self) {
        let _ = self.notifier.notify();
    }
}

pub struct IpcSubscriber<T: Message> {
    port: IoxSubscriber<ipc::Service, T, ()>,
    listener: Listener<ipc::Service>,
    pattern: Pattern,
    _msg: PhantomData<T>,
}

impl<T: Message> IpcSubscriber<T> {
    pub fn pattern(&self) -> Pattern {
        self.pattern
    }

    /// Readable once a publish has woken this subscriber, until [`clear_wake`](Self::clear_wake).
    /// For `poll`.
    pub fn wake_fd(&self) -> BorrowedFd<'_> {
        // SAFETY: the listener owns this descriptor and keeps it open while it lives; the borrow
        // ties it to `self`, and nothing closes it through the `BorrowedFd`.
        unsafe { BorrowedFd::borrow_raw(self.listener.file_descriptor().native_handle()) }
    }

    /// Consume the wake-ups so far. Call before reading, so a sample published after the read wakes
    /// the reader again.
    pub fn clear_wake(&self) -> Result<(), IpcError> {
        self.listener
            .try_wait(|_| {})
            .map(|_| ())
            .map_err(|_| IpcError::Receive)
    }

    /// The newest unread sample, if any; older unread ones are discarded. Copied out of shared
    /// memory: if it came from another process, validate it before use.
    pub fn latest(&self) -> Result<Option<T>, IpcError> {
        let mut last = None;
        while let Some(sample) = self.port.receive().map_err(|_| IpcError::Receive)? {
            last = Some(*sample);
        }
        Ok(last)
    }

    /// Like `latest`, but `f` reads the newest sample in place in shared memory, without copying it.
    /// For messages too big to copy through the stack, like images.
    pub fn latest_with<R>(&self, f: impl FnOnce(&T) -> R) -> Result<Option<R>, IpcError> {
        let mut last = None;
        while let Some(sample) = self.port.receive().map_err(|_| IpcError::Receive)? {
            last = Some(sample);
        }
        Ok(last.map(|sample| f(&sample)))
    }

    /// Every unread sample, oldest first. Returns how many there were.
    pub fn drain(&self, mut f: impl FnMut(T)) -> Result<usize, IpcError> {
        let mut n = 0;
        while let Some(sample) = self.port.receive().map_err(|_| IpcError::Receive)? {
            f(*sample);
            n += 1;
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iceoryx2::prelude::ZeroCopySend;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable, ZeroCopySend)]
    #[type_name("elbows.test.Counter")]
    struct Counter {
        n: u64,
    }

    const LATEST: Topic<Counter> = Topic::latest("counter");
    const QUEUE: Topic<Counter> = Topic::queue("counter_queue", 4);

    /// Each test uses its own namespace, so parallel tests (and other processes) don't collide.
    fn ns(test: &str) -> String {
        format!("test_{}_{test}", std::process::id())
    }

    #[test]
    fn latest_gives_newest_to_every_subscriber() {
        let ns = ns("latest");
        let node = IpcNode::new(&ns, "test").unwrap();
        let publisher = node.publisher(&LATEST).unwrap();
        let a = node.subscriber(&LATEST).unwrap();
        let b = node.subscriber(&LATEST).unwrap();
        assert_eq!(a.latest().unwrap(), None);
        for n in 1..=3 {
            publisher.publish(&Counter { n }).unwrap();
        }
        assert_eq!(a.latest().unwrap(), Some(Counter { n: 3 }));
        assert_eq!(a.latest().unwrap(), None);
        assert_eq!(
            b.latest().unwrap(),
            Some(Counter { n: 3 }),
            "fan-out: b has its own buffer"
        );
    }

    #[test]
    fn late_subscriber_gets_last_value() {
        let ns = ns("history");
        let node = IpcNode::new(&ns, "test").unwrap();
        let publisher = node.publisher(&LATEST).unwrap();
        publisher.publish(&Counter { n: 7 }).unwrap();
        let late = node.subscriber(&LATEST).unwrap();
        publisher.publish(&Counter { n: 8 }).unwrap(); // a send also delivers history to new subscribers
        assert_eq!(late.latest().unwrap(), Some(Counter { n: 8 }));
    }

    #[test]
    fn queue_keeps_order_and_drops_oldest_when_full() {
        let ns = ns("queue");
        let node = IpcNode::new(&ns, "test").unwrap();
        let publisher = node.publisher(&QUEUE).unwrap();
        let sub = node.subscriber(&QUEUE).unwrap();
        for n in 1..=6 {
            publisher.publish(&Counter { n }).unwrap();
        }
        let mut got = Vec::new();
        sub.drain(|c| got.push(c.n)).unwrap();
        assert_eq!(got, [3, 4, 5, 6]);
    }

    /// A publish makes the subscriber's wake descriptor readable, once, until it is cleared.
    #[test]
    fn publish_wakes_subscribers() {
        let readable = |sub: &IpcSubscriber<Counter>| {
            let mut fd = libc::pollfd {
                fd: std::os::fd::AsRawFd::as_raw_fd(&sub.wake_fd()),
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: one valid pollfd; its descriptor is borrowed from `sub`, which is alive.
            unsafe { libc::poll(&mut fd, 1, 0) == 1 }
        };
        let ns = ns("wake");
        let node = IpcNode::new(&ns, "test").unwrap();
        let publisher = node.publisher(&QUEUE).unwrap();
        let sub = node.subscriber(&QUEUE).unwrap();
        assert!(!readable(&sub));
        publisher.publish(&Counter { n: 1 }).unwrap();
        publisher.publish(&Counter { n: 2 }).unwrap();
        assert!(readable(&sub));
        sub.clear_wake().unwrap();
        assert!(!readable(&sub), "cleared");
        assert_eq!(sub.drain(|_| {}).unwrap(), 2, "clearing leaves the samples");
        publisher.publish(&Counter { n: 3 }).unwrap();
        assert!(readable(&sub), "woken again");
    }

    #[test]
    fn only_one_publisher_per_topic() {
        let ns = ns("single");
        let node = IpcNode::new(&ns, "test").unwrap();
        let _first = node.publisher(&LATEST).unwrap();
        assert!(matches!(
            node.publisher(&LATEST),
            Err(IpcError::Setup { .. })
        ));
    }
}
