//! Publishers and subscribers over whichever transport the node uses.
//!
//! Each is an enum over the two backends, so calling code sees one type. The `match` costs one
//! branch per call. A local node's ports are always the iceoryx2 variant, which never allocates,
//! encodes or blocks: that, not the enum, is what keeps the RT thread real-time safe. The Zenoh
//! variant allocates (encoding) and may lock, so it belongs off the RT thread.

use std::os::fd::BorrowedFd;
use std::time::{Duration, Instant};

use rt_core::Message;
use rt_core::topics::Pattern;
use rt_ipc::{IpcPublisher, IpcSubscriber};
use rt_net::{NetPublisher, NetSubscriber};

use crate::NodeError;
use crate::readiness::wait_readable;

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
    pub fn pattern(&self) -> Pattern {
        match self {
            Self::Ipc(s) => s.pattern(),
            Self::Net(s) => s.pattern(),
        }
    }

    /// The newest unread message, waiting up to `timeout` for one if there is none yet. `None` if
    /// nothing arrived in time, or a signal interrupted the wait (so a caller can check for Ctrl-C).
    /// Sleeps while it waits. Not for the RT thread.
    pub fn wait(&self, timeout: Duration) -> Result<Option<T>, NodeError> {
        let deadline = Instant::now() + timeout;
        loop {
            self.clear_wake()?;
            if let Some(message) = self.latest()? {
                return Ok(Some(message));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Ok(None);
            }
            let ready =
                wait_readable(&[self.wake_fd()], Some(remaining)).map_err(NodeError::Wait)?;
            if !ready[0] && Instant::now() < deadline {
                return Ok(None); // a signal
            }
        }
    }

    /// Readable once something has arrived, until [`clear_wake`](Self::clear_wake): for waiting on
    /// several subscribers at once, as [`Node::spin`](crate::Node::spin) does.
    pub fn wake_fd(&self) -> BorrowedFd<'_> {
        match self {
            Self::Ipc(s) => s.wake_fd(),
            Self::Net(s) => s.wake_fd(),
        }
    }

    /// Consume the wake-ups so far. Call before reading, so a message arriving after the read wakes
    /// the reader again.
    pub fn clear_wake(&self) -> Result<(), NodeError> {
        match self {
            Self::Ipc(s) => s.clear_wake()?,
            Self::Net(s) => s.clear_wake(),
        }
        Ok(())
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
    pub fn drain(&self, mut f: impl FnMut(T)) -> Result<usize, NodeError> {
        match self {
            Self::Ipc(s) => Ok(s.drain(f)?),
            Self::Net(s) => {
                let mut n = 0;
                for msg in s.drain().flatten() {
                    f(msg);
                    n += 1;
                }
                Ok(n)
            }
        }
    }
}
