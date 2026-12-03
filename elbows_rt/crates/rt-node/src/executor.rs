//! The node's callback subscriptions ([`Node::subscribe`](crate::Node::subscribe)): it sleeps until
//! one of them has something new, then calls that subscription's callback. Nothing polls while
//! nothing arrives. Each node has one; the node and its callbacks stay on one thread.

use std::os::fd::BorrowedFd;
use std::time::Duration;

use rt_core::Message;
use rt_core::topics::Pattern;

use crate::readiness::wait_readable;
use crate::{NodeError, Subscriber};

/// How often [`Node::spin`](crate::Node::spin) checks its stop flag when nothing arrives.
pub const STOP_CHECK: Duration = Duration::from_millis(100);

#[derive(Default)]
pub(crate) struct Executor {
    subscriptions: Vec<Box<dyn Subscription>>,
}

impl Executor {
    pub(crate) fn subscribe<T: Message>(
        &mut self,
        subscriber: Subscriber<T>,
        callback: impl FnMut(T) + 'static,
    ) {
        self.subscriptions.push(Box::new(Callback {
            subscriber,
            callback,
        }));
    }

    /// Sleep up to `timeout` (`None`: no limit) until a subscription has something. Which do: none
    /// after a timeout or a signal.
    pub(crate) fn wait(&self, timeout: Option<Duration>) -> Result<Vec<bool>, NodeError> {
        let fds: Vec<BorrowedFd<'_>> = self.subscriptions.iter().map(|s| s.wake_fd()).collect();
        wait_readable(&fds, timeout).map_err(NodeError::Wait)
    }

    /// Run the callbacks of the subscriptions marked `ready`. How many messages they got.
    pub(crate) fn dispatch(&mut self, ready: &[bool]) -> Result<usize, NodeError> {
        let mut handled = 0;
        for (subscription, &ready) in self.subscriptions.iter_mut().zip(ready) {
            if ready {
                handled += subscription.dispatch()?;
            }
        }
        Ok(handled)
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
    use std::rc::Rc;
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

    /// Spin until `done` or 5 s pass, calling `each` before every spin.
    fn spin_until(node: &Node, mut each: impl FnMut(), done: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !done() && Instant::now() < deadline {
            each();
            node.spin_once(Some(Duration::from_millis(20))).unwrap();
        }
    }

    /// A queue's callback sees every message in order; a latest-value topic's sees the newest.
    #[test]
    fn local_callbacks_get_queues_in_order_and_the_newest_value() {
        let robot = robot("callbacks");
        let node = Node::new(&robot, "reader", Link::Local).unwrap();
        let (events, states) = (
            Rc::new(RefCell::new(Vec::new())),
            Rc::new(RefCell::new(Vec::new())),
        );
        let got = Rc::clone(&events);
        node.subscribe(&EVENTS, move |s| got.borrow_mut().push(s.cycle))
            .unwrap();
        let got = Rc::clone(&states);
        node.subscribe(&STATE, move |s| got.borrow_mut().push(s.cycle))
            .unwrap();
        let _events = LaterPublisher::start(&robot, &EVENTS, &[1, 2, 3], Duration::from_millis(50));
        let _states = LaterPublisher::start(&robot, &STATE, &[7, 8, 9], Duration::from_millis(50));
        spin_until(
            &node,
            || {},
            || events.borrow().len() == 3 && !states.borrow().is_empty(),
        );
        assert_eq!(*events.borrow(), [1, 2, 3]);
        assert_eq!(*states.borrow(), [9], "only the newest");
    }

    #[test]
    fn network_callbacks() {
        let robot = robot("net_callbacks");
        let endpoint = format!("tcp/127.0.0.1:{}", 17_000 + std::process::id() % 1000);
        let server = Node::new(&robot, "robotd", Link::Remote(endpoint.clone()))
            .unwrap()
            .listen(std::slice::from_ref(&endpoint));
        let remote = Node::new(&robot, "remote", Link::Remote(endpoint)).unwrap();
        let states = server.publisher(&STATE).unwrap();
        let got = Rc::new(RefCell::new(Vec::new()));
        let seen = Rc::clone(&got);
        remote
            .subscribe(&STATE, move |s| seen.borrow_mut().push(s.cycle))
            .unwrap();
        // Zenoh needs a moment to connect; until then a publish goes nowhere.
        spin_until(
            &remote,
            || states.publish(&state(9)).unwrap(),
            || !got.borrow().is_empty(),
        );
        assert_eq!(got.borrow().first(), Some(&9));
    }

    #[test]
    fn a_callback_cannot_reenter_its_node() {
        let robot = robot("reenter");
        let node = Rc::new(Node::new(&robot, "reader", Link::Local).unwrap());
        let outcome = Rc::new(RefCell::new(None));
        let (inner, result) = (Rc::clone(&node), Rc::clone(&outcome));
        node.subscribe(&STATE, move |_| {
            *result.borrow_mut() = Some(inner.subscribe(&EVENTS, |_| {}));
        })
        .unwrap();
        let _publishing = LaterPublisher::start(&robot, &STATE, &[1], Duration::ZERO);
        spin_until(&node, || {}, || outcome.borrow().is_some());
        assert!(matches!(
            outcome.borrow_mut().take(),
            Some(Err(NodeError::InCallback))
        ));
    }
}
