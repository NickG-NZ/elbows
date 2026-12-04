//! Publishers and subscribers for any declared topic, over Zenoh. Encoding is the codec's job
//! (`Raw` by default).
//!
//! Nothing here can block Zenoh: Zenoh delivers into each subscriber's buffer on its own receive
//! thread, and a full buffer drops its oldest message (as iceoryx2 does) rather than making that
//! thread wait, which would stall every subscriber on the session. The buffer is sized by the
//! topic's pattern: 1 for `Latest`, `depth` for `Queue`. Each subscriber has its own buffer, so any
//! number can [`wait`](NetSubscriber::wait) on a topic at once; the receive thread wakes each.

use std::marker::PhantomData;
use std::time::{Duration, Instant};

use rt_core::topics::{Pattern, Topic};
use zenoh::handlers::{RingChannel, RingChannelHandler};
use zenoh::sample::Sample;
use zenoh::{Session, Wait};

use crate::codec::{Codec, Raw};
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
    subscriber: zenoh::pubsub::Subscriber<RingChannelHandler<Sample>>,
    pattern: Pattern,
    _types: PhantomData<fn() -> (T, C)>,
}

impl<T, C: Codec<T>> NetSubscriber<T, C> {
    /// Use the topic default, or request a private FIFO buffer with an explicit capacity.
    pub fn new(
        session: &Session,
        robot: &str,
        topic: &Topic<T>,
        max_buffer: Option<usize>,
    ) -> Result<Self, NetError> {
        let capacity = max_buffer.unwrap_or_else(|| topic.default_buffer());
        let pattern = max_buffer.map_or(topic.pattern, |depth| Pattern::Queue { depth });
        if capacity == 0 || capacity > topic.max_buffer {
            return Err(NetError::Decode(format!(
                "subscriber capacity must be 1..={}",
                topic.max_buffer
            )));
        }
        let subscriber = session
            .declare_subscriber(topic_key(robot, topic))
            .with(RingChannel::new(capacity))
            .wait()
            .map_err(zerr)?;
        Ok(Self {
            subscriber,
            pattern,
            _types: PhantomData,
        })
    }

    /// Explicitly sized subscriptions return the oldest unread sample. Otherwise, the topic
    /// selects the policy below.
    /// The next message, sleeping up to `timeout` until one arrives: on a `Latest` topic the newest
    /// unread, on a `Queue` topic the oldest unread, so repeated calls see each in order. Messages
    /// that don't decode as `T` are skipped. `None` if nothing arrived in time.
    pub fn wait(&self, timeout: Duration) -> Option<T> {
        let deadline = Instant::now() + timeout;
        loop {
            let first = self.subscriber.recv_deadline(deadline).ok().flatten()?;
            let decode = |s: Sample| C::decode(&s.payload().to_bytes()).ok();
            let next = match self.pattern {
                Pattern::Latest => {
                    let rest = std::iter::from_fn(|| self.subscriber.try_recv().ok().flatten());
                    std::iter::once(first).chain(rest).filter_map(decode).last()
                }
                Pattern::Queue { .. } => decode(first),
            };
            if next.is_some() {
                return next;
            }
        }
    }

    /// Every message still buffered, oldest first; undecodable ones as errors.
    pub fn drain(&self) -> impl Iterator<Item = Result<T, NetError>> + '_ {
        std::iter::from_fn(|| self.subscriber.try_recv().ok().flatten())
            .map(|s| C::decode(&s.payload().to_bytes()))
    }

    /// The newest valid message received since the last call, if any.
    pub fn latest(&self) -> Option<T> {
        self.drain().filter_map(Result::ok).last()
    }

    /// Like `latest`, decoding over `out` (for values too big for the stack). Whether there was one.
    pub fn latest_into(&self, out: &mut T) -> bool {
        let samples = std::iter::from_fn(|| self.subscriber.try_recv().ok().flatten());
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

    #[test]
    fn recording_buffer_is_independent_of_latest_reader() {
        let session = open(&NetConfig::default()).unwrap();
        let publisher = NetPublisher::<JointState>::new(&session, "buffered", &STATE).unwrap();
        let latest = NetSubscriber::<JointState>::new(&session, "buffered", &STATE, None).unwrap();
        let recorder =
            NetSubscriber::<JointState>::new(&session, "buffered", &STATE, Some(4)).unwrap();
        assert!(NetSubscriber::<JointState>::new(&session, "buffered", &STATE, Some(0)).is_err());
        assert!(
            NetSubscriber::<JointState>::new(
                &session,
                "buffered",
                &STATE,
                Some(STATE.max_buffer + 1)
            )
            .is_err()
        );
        for cycle in 1..=6 {
            publisher.publish(&state(cycle)).unwrap();
        }
        assert_eq!(latest.latest().unwrap().cycle, 6);
        assert_eq!(
            recorder
                .drain()
                .map(|s| s.unwrap().cycle)
                .collect::<Vec<_>>(),
            [3, 4, 5, 6]
        );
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
        let latest = NetSubscriber::<JointState>::new(&b, "t", &STATE, None).unwrap();
        let queue = NetSubscriber::<JointState>::new(&b, "t", &QUEUE, None).unwrap();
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

    /// Several subscribers to one topic sleep in `wait` at once, and each gets the message.
    #[test]
    fn every_waiting_subscriber_gets_the_message() {
        let endpoint = format!("tcp/127.0.0.1:{}", 20_000 + std::process::id() % 1000);
        let a = open(&NetConfig::server(std::slice::from_ref(&endpoint))).unwrap();
        let b = open(&NetConfig::client(&endpoint)).unwrap();
        let out = NetPublisher::<JointState>::new(&a, "w", &QUEUE).unwrap();
        let subs: Vec<_> = (0..3)
            .map(|_| NetSubscriber::<JointState>::new(&b, "w", &QUEUE, None).unwrap())
            .collect();
        assert!(
            subs[0].wait(Duration::from_millis(20)).is_none(),
            "times out"
        );
        // Until connected, a publish goes nowhere: wait for the first to arrive, then clear.
        assert!((0..200).any(|_| {
            out.publish(&state(0)).unwrap();
            subs.iter()
                .all(|s| s.wait(Duration::from_millis(10)).is_some())
        }));
        std::thread::sleep(Duration::from_millis(50));
        subs.iter().for_each(|s| s.drain().for_each(drop));

        std::thread::scope(|scope| {
            let waiters: Vec<_> = subs
                .iter()
                .map(|s| scope.spawn(move || s.wait(Duration::from_secs(5)).map(|m| m.cycle)))
                .collect();
            std::thread::sleep(Duration::from_millis(100));
            out.publish(&state(1)).unwrap();
            out.publish(&state(2)).unwrap();
            for waiter in waiters {
                assert_eq!(waiter.join().unwrap(), Some(1), "the oldest, in order");
            }
        });
        for s in &subs {
            assert_eq!(s.wait(Duration::from_secs(1)).map(|m| m.cycle), Some(2));
        }
    }
}
