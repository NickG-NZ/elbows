//! Publishers and subscribers over whichever transport the node uses.
//!
//! Each is an enum over the two backends, so calling code sees one type. The `match` costs one
//! branch per call. A local node's ports are always the iceoryx2 variant, which never allocates,
//! encodes or blocks: that, not the enum, is what keeps the RT thread real-time safe. The Zenoh
//! variant allocates (encoding) and may lock, so it belongs off the RT thread.

use std::time::Duration;

use rt_core::Message;
use rt_ipc::{IpcPublisher, IpcSubscriber};
use rt_net::{NetPublisher, NetSubscriber};

use crate::NodeError;

// The iceoryx2 variant is ~1.5 KB (its port and event endpoint), the Zenoh one ~100 bytes. Ports are
// made once and live long, and boxing would add an indirection on the RT thread's path.
#[allow(clippy::large_enum_variant)]
pub enum Publisher<T: Message> {
    Ipc(IpcPublisher<T>),
    Net(NetPublisher<T>),
}

impl<T: Message> Publisher<T> {
    /// Send `value` to every subscriber. Never blocks: a full subscriber buffer drops its oldest.
    pub fn publish(&self, value: &T) -> Result<(), NodeError> {
        match self {
            Self::Ipc(p) => p.publish(value)?,
            Self::Net(p) => p.publish(value)?,
        }
        Ok(())
    }

    /// Fill a message in place (it starts zeroed) and send it: zero-copy in shared memory. For
    /// messages too big for the stack, like images.
    pub fn publish_with(&self, fill: impl FnOnce(&mut T)) -> Result<(), NodeError> {
        match self {
            Self::Ipc(p) => p.publish_with(fill)?,
            Self::Net(p) => {
                let mut value: Box<T> = bytemuck::zeroed_box();
                fill(&mut value);
                p.publish(&value)?;
            }
        }
        Ok(())
    }
}

// The iceoryx2 variant is ~1.5 KB (its port and event endpoint), the Zenoh one ~100 bytes. Ports are
// made once and live long, and boxing would add an indirection on the RT thread's path.
#[allow(clippy::large_enum_variant)]
pub enum Subscriber<T: Message> {
    Ipc(IpcSubscriber<T>),
    Net(NetSubscriber<T>),
}

impl<T: Message> Subscriber<T> {
    /// Explicitly sized subscriptions return the oldest unread sample. Otherwise, the topic
    /// selects the policy below.
    /// The next message, sleeping up to `timeout` until one arrives: on a `Latest` topic the newest
    /// unread (older ones are discarded), on a `Queue` topic the oldest unread, so repeated calls see
    /// each in order. `None` if nothing arrived in time, or (on a local node) a signal interrupted
    /// the sleep, so a caller can check for Ctrl-C. Each subscriber wakes on its own: any number can
    /// wait on one topic at once. Not for the RT thread. It came from another process: validate it
    /// before use.
    pub fn wait(&self, timeout: Duration) -> Result<Option<T>, NodeError> {
        match self {
            Self::Ipc(s) => Ok(s.wait(timeout)?),
            Self::Net(s) => Ok(s.wait(timeout)),
        }
    }

    /// The newest unread message, if any; older unread ones are discarded. It came from another
    /// process: validate it before use.
    pub fn latest(&self) -> Result<Option<T>, NodeError> {
        match self {
            Self::Ipc(s) => Ok(s.latest()?),
            Self::Net(s) => Ok(s.latest()),
        }
    }

    /// Like `latest`, but `f` reads the message in place (in shared memory, when local). For messages
    /// too big for the stack, like images.
    pub fn latest_with<R>(&self, f: impl FnOnce(&T) -> R) -> Result<Option<R>, NodeError> {
        match self {
            Self::Ipc(s) => Ok(s.latest_with(f)?),
            Self::Net(s) => {
                let mut value: Box<T> = bytemuck::zeroed_box();
                Ok(s.latest_into(&mut value).then(|| f(&value)))
            }
        }
    }

    /// Every unread message, oldest first. Returns how many there were. Over the network, messages
    /// that don't decode as `T` (another type or layout version) are skipped.
    pub fn drain(&self, f: impl FnMut(T)) -> Result<usize, NodeError> {
        self.drain_up_to(usize::MAX, f)
    }

    /// Process at most `limit` unread messages, bounding one capture iteration's work.
    pub fn drain_up_to(&self, limit: usize, mut f: impl FnMut(T)) -> Result<usize, NodeError> {
        match self {
            Self::Ipc(s) => Ok(s.drain_up_to(limit, f)?),
            Self::Net(s) => {
                let mut n = 0;
                for msg in s.drain().take(limit).flatten() {
                    f(msg);
                    n += 1;
                }
                Ok(n)
            }
        }
    }
}
