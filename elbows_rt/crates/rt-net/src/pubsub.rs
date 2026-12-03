//! Publishers and subscribers for any declared topic, over Zenoh. Encoding is the codec's job
//! (`Raw` by default).
//!
//! Nothing here can block Zenoh: Zenoh delivers into each subscriber's buffer on its own receive
//! thread, and a full buffer drops its oldest message (as iceoryx2 does) rather than making that
//! thread wait, which would stall every subscriber on the session. The buffer is sized by the
//! topic's pattern: 1 for `Latest`, `depth` for `Queue`. Each delivery also wakes the subscriber's
//! owner if it sleeps in `poll` on [`NetSubscriber::wake_fd`].

use std::marker::PhantomData;
use std::os::fd::BorrowedFd;
use std::sync::Arc;

use rt_core::topics::{Pattern, Topic};
use zenoh::sample::Sample;
use zenoh::{Session, Wait};

use crate::codec::{Codec, Raw};
use crate::inbox::Inbox;
use crate::keys::topic_key;
use crate::{NetError, zerr};

pub struct NetPublisher<T, C = Raw> {
    publisher: zenoh::pubsub::Publisher<'static>,
    _types: PhantomData<fn(T, C)>,
}

impl<T, C: Codec<T>> NetPublisher<T, C> {
    pub fn new(session: &Session, robot: &str, topic: &Topic<T>) -> Result<Self, NetError> {
        let publisher = session
            .declare_publisher(topic_key(robot, topic))
            .wait()
            .map_err(zerr)?;
        Ok(Self {
            publisher,
            _types: PhantomData,
        })
    }

    pub fn publish(&self, value: &T) -> Result<(), NetError> {
        self.publisher.put(C::encode(value)).wait().map_err(zerr)
    }
}

pub struct NetSubscriber<T, C = Raw> {
    inbox: Arc<Inbox<Sample>>,
    pattern: Pattern,
    /// Delivers into `inbox` until dropped.
    _subscriber: zenoh::pubsub::Subscriber<()>,
    _types: PhantomData<fn() -> (T, C)>,
}

impl<T, C: Codec<T>> NetSubscriber<T, C> {
    pub fn new(session: &Session, robot: &str, topic: &Topic<T>) -> Result<Self, NetError> {
        let capacity = match topic.pattern {
            Pattern::Latest => 1,
            Pattern::Queue { depth } => depth,
        };
        let inbox = Arc::new(Inbox::new(capacity)?);
        let delivery = Arc::clone(&inbox);
        let subscriber = session
            .declare_subscriber(topic_key(robot, topic))
            .callback(move |sample| delivery.push(sample))
            .wait()
            .map_err(zerr)?;
        Ok(Self {
            inbox,
            pattern: topic.pattern,
            _subscriber: subscriber,
            _types: PhantomData,
        })
    }

    pub fn pattern(&self) -> Pattern {
        self.pattern
    }

    /// Readable once a message has arrived, until [`clear_wake`](Self::clear_wake). For `poll`.
    pub fn wake_fd(&self) -> BorrowedFd<'_> {
        self.inbox.wake_fd()
    }

    /// Consume the wake-ups so far. Call before reading, so a message arriving after the read wakes
    /// the reader again.
    pub fn clear_wake(&self) {
        self.inbox.clear_wake();
    }

    /// Every message still buffered, oldest first; undecodable ones as errors.
    pub fn drain(&self) -> impl Iterator<Item = Result<T, NetError>> + '_ {
        std::iter::from_fn(|| self.inbox.pop()).map(|s| C::decode(&s.payload().to_bytes()))
    }

    /// The newest valid message received since the last call, if any.
    pub fn latest(&self) -> Option<T> {
        self.drain().filter_map(Result::ok).last()
    }

    /// Like `latest`, decoding over `out` (for values too big for the stack). Whether there was one.
    pub fn latest_into(&self, out: &mut T) -> bool {
        let samples = std::iter::from_fn(|| self.inbox.pop());
        let mut got = false;
        for s in samples {
            got |= C::decode_into(&s.payload().to_bytes(), out).is_ok();
        }
        got
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{NetConfig, open};
    use bytemuck::Zeroable;
    use rt_core::msgs::JointState;
    use rt_core::topics::STATE;
    use std::time::Duration;

    const QUEUE: Topic<JointState> = Topic::queue("test_queue", 4);

    fn state(cycle: u64) -> JointState {
        JointState {
            cycle,
            ..JointState::zeroed()
        }
    }

    /// A subscriber that isn't read fills up and drops its oldest, without stalling the session:
    /// later messages still arrive, on every topic.
    #[test]
    fn unread_subscribers_drop_oldest_and_never_stall() {
        let endpoint = format!("tcp/127.0.0.1:{}", 19_000 + std::process::id() % 1000);
        let a = open(&NetConfig::server(std::slice::from_ref(&endpoint))).unwrap();
        let b = open(&NetConfig::client(&endpoint)).unwrap();
        let (latest_out, queue_out) = (
            NetPublisher::<JointState>::new(&a, "t", &STATE).unwrap(),
            NetPublisher::<JointState>::new(&a, "t", &QUEUE).unwrap(),
        );
        let latest = NetSubscriber::<JointState>::new(&b, "t", &STATE).unwrap();
        let queue = NetSubscriber::<JointState>::new(&b, "t", &QUEUE).unwrap();
        let until = |cycle: u64| {
            (0..200).any(|_| {
                latest_out.publish(&state(cycle)).unwrap();
                queue_out.publish(&state(cycle)).unwrap();
                std::thread::sleep(Duration::from_millis(10));
                latest.latest().is_some_and(|s| s.cycle == cycle)
            })
        };
        assert!(until(0), "connected");
        queue.drain().for_each(drop);

        // Far more than Zenoh's default 256-message buffer, none of it read.
        for cycle in 1..=2_000 {
            latest_out.publish(&state(cycle)).unwrap();
            queue_out.publish(&state(cycle)).unwrap();
        }
        assert!(until(2_001), "the session still delivers");
        let kept: Vec<u64> = queue.drain().map(|s| s.unwrap().cycle).collect();
        assert!(kept.len() <= 4, "a queue keeps its depth: {kept:?}");
        assert_eq!(kept.last(), Some(&2_001));
    }
}
