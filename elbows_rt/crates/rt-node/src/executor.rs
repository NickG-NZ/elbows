//! Callbacks on messages, for code off the RT thread: an [`Executor`] sleeps until a subscriber has
//! something new, then calls that subscriber's callback. Nothing polls while nothing arrives.
//!
//! ```no_run
//! # use rt_node::{Executor, Link, Node};
//! # use rt_core::topics::{PLAN, STATE};
//! # use std::sync::atomic::AtomicBool;
//! # fn main() -> Result<(), rt_node::NodeError> {
//! let node = Node::new("so101", "policy", Link::Local)?;
//! let plans = node.publisher(&PLAN)?;
//! let mut executor = Executor::new();
//! executor.subscribe(node.subscriber(&STATE)?, |state| {
//!     // compute a plan from `state`, then `plans.publish(&plan)`
//! #   let _ = (&plans, state);
//! });
//! executor.spin(&AtomicBool::new(false))?;
//! # Ok(())
//! # }
//! ```
//!
//! Local and network subscribers mix freely. Callbacks run on the thread that spins, one at a time,
//! so they may borrow that thread's ports (which aren't `Send`).

use std::os::fd::BorrowedFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rt_core::Message;
use rt_core::topics::Pattern;

use crate::readiness::wait_readable;
use crate::{NodeError, Subscriber};

/// How often [`Executor::spin`] checks its stop flag when nothing arrives.
pub const STOP_CHECK: Duration = Duration::from_millis(100);

/// Subscribers and their callbacks. Callbacks may borrow anything that outlives the executor
/// (`'a`), such as publishers to answer on.
#[derive(Default)]
pub struct Executor<'a> {
    subscriptions: Vec<Box<dyn Subscription + 'a>>,
}

impl<'a> Executor<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Call `callback` with what `subscriber` receives: on a `Latest` topic the newest message
    /// (older unread ones are skipped), on a `Queue` topic every message in order. The messages came
    /// from other processes: validate them before use.
    pub fn subscribe<T: Message>(
        &mut self,
        subscriber: Subscriber<T>,
        callback: impl FnMut(T) + 'a,
    ) -> &mut Self {
        self.subscriptions.push(Box::new(Callback {
            subscriber,
            callback,
        }));
        self
    }

    /// Wait up to `timeout` (`None`: until something arrives) for messages, then run the callbacks
    /// of every subscriber that has some. How many messages were handled: 0 after a timeout or a
    /// signal.
    pub fn spin_once(&mut self, timeout: Option<Duration>) -> Result<usize, NodeError> {
        let ready = {
            let fds: Vec<BorrowedFd<'_>> = self.subscriptions.iter().map(|s| s.wake_fd()).collect();
            wait_readable(&fds, timeout).map_err(NodeError::Wait)?
        };
        let mut handled = 0;
        for (subscription, ready) in self.subscriptions.iter_mut().zip(ready) {
            if ready {
                handled += subscription.dispatch()?;
            }
        }
        Ok(handled)
    }

    /// Handle messages until `stop` is set (checked at least every [`STOP_CHECK`]).
    pub fn spin(&mut self, stop: &AtomicBool) -> Result<(), NodeError> {
        while !stop.load(Ordering::Relaxed) {
            self.spin_once(Some(STOP_CHECK))?;
        }
        Ok(())
    }
}

trait Subscription {
    fn wake_fd(&self) -> BorrowedFd<'_>;
    /// Clear the wake-up and pass what arrived to the callback. How many messages it got.
    fn dispatch(&mut self) -> Result<usize, NodeError>;
}

struct Callback<T: Message, F> {
    subscriber: Subscriber<T>,
    callback: F,
}

impl<T: Message, F: FnMut(T)> Subscription for Callback<T, F> {
    fn wake_fd(&self) -> BorrowedFd<'_> {
        self.subscriber.wake_fd()
    }

    fn dispatch(&mut self) -> Result<usize, NodeError> {
        self.subscriber.clear_wake()?;
        match self.subscriber.pattern() {
            Pattern::Latest => match self.subscriber.latest()? {
                Some(message) => {
                    (self.callback)(message);
                    Ok(1)
                }
                None => Ok(0),
            },
            Pattern::Queue { .. } => self.subscriber.drain(&mut self.callback),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::time::Instant;

    use bytemuck::Zeroable;
    use rt_core::msgs::JointState;
    use rt_core::topics::{STATE, Topic};

    use super::*;
    use crate::{Link, Node};

    const EVENTS: Topic<JointState> = Topic::queue("test_events", 8);

    fn robot(test: &str) -> String {
        format!("test_{}_{test}", std::process::id())
    }

    fn state(cycle: u64) -> JointState {
        JointState {
            cycle,
            ..JointState::zeroed()
        }
    }

    /// Publishes `cycles` on a topic from another thread (its own node: ports aren't `Send`) after a
    /// delay, and keeps the publisher until dropped: iceoryx2 samples live in their publisher's
    /// memory, so unread ones go with it.
    struct LaterPublisher {
        done: std::sync::mpsc::Sender<()>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl LaterPublisher {
        fn start(
            robot: &str,
            topic: &'static Topic<JointState>,
            cycles: &[u64],
            delay: Duration,
        ) -> Self {
            let (robot, cycles) = (robot.to_string(), cycles.to_vec());
            let (done, finished) = std::sync::mpsc::channel();
            let thread = std::thread::spawn(move || {
                let node = Node::new(&robot, "publisher", Link::Local).unwrap();
                let publisher = node.publisher(topic).unwrap();
                std::thread::sleep(delay);
                for cycle in cycles {
                    publisher.publish(&state(cycle)).unwrap();
                }
                let _ = finished.recv_timeout(Duration::from_secs(10));
            });
            Self {
                done,
                thread: Some(thread),
            }
        }
    }

    impl Drop for LaterPublisher {
        fn drop(&mut self) {
            let _ = self.done.send(());
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    #[test]
    fn wait_sleeps_until_a_message_arrives() {
        let robot = robot("wait");
        let node = Node::new(&robot, "reader", Link::Local).unwrap();
        let states = node.subscriber(&STATE).unwrap();
        let started = Instant::now();
        assert!(states.wait(Duration::from_millis(50)).unwrap().is_none());
        assert!(
            started.elapsed() >= Duration::from_millis(50),
            "waited out the timeout"
        );

        let _publishing = LaterPublisher::start(&robot, &STATE, &[5], Duration::from_millis(100));
        let started = Instant::now();
        let got = states.wait(Duration::from_secs(5)).unwrap();
        assert_eq!(got.map(|s| s.cycle), Some(5));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "woken, not timed out"
        );
    }

    /// One executor serves a local queue (every message, in order) and a network topic.
    #[test]
    fn executor_calls_back_for_local_and_network_subscribers() {
        let robot = robot("executor");
        let endpoint = format!("tcp/127.0.0.1:{}", 17_000 + std::process::id() % 1000);
        let local = Node::new(&robot, "reader", Link::Local).unwrap();
        let server = Node::new(&robot, "robotd", Link::Remote(endpoint.clone()))
            .unwrap()
            .listen(std::slice::from_ref(&endpoint));
        let remote = Node::new(&robot, "remote", Link::Remote(endpoint)).unwrap();
        let net_states = server.publisher(&STATE).unwrap();

        let (events, states) = (RefCell::new(Vec::new()), RefCell::new(Vec::new()));
        let mut executor = Executor::new();
        executor
            .subscribe(local.subscriber(&EVENTS).unwrap(), |s| {
                events.borrow_mut().push(s.cycle)
            })
            .subscribe(remote.subscriber(&STATE).unwrap(), |s| {
                states.borrow_mut().push(s.cycle)
            });
        let _publishing =
            LaterPublisher::start(&robot, &EVENTS, &[1, 2, 3], Duration::from_millis(50));

        let deadline = Instant::now() + Duration::from_secs(5);
        while (events.borrow().len() < 3 || states.borrow().is_empty()) && Instant::now() < deadline
        {
            // Zenoh needs a moment to connect; until then this publish goes nowhere.
            net_states.publish(&state(9)).unwrap();
            executor.spin_once(Some(Duration::from_millis(20))).unwrap();
        }
        assert_eq!(*events.borrow(), [1, 2, 3]);
        assert_eq!(states.borrow().first(), Some(&9));
    }
}
