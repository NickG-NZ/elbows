//! A subscriber's buffer: filled on Zenoh's receive thread, read by the subscriber's owner. A socket
//! becomes readable when something arrives, so the owner can sleep in `poll` instead of polling.

use std::collections::VecDeque;
use std::io;
use std::os::fd::{AsFd, BorrowedFd};
use std::os::unix::net::UnixDatagram;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) struct Inbox<T> {
    items: Mutex<VecDeque<T>>,
    capacity: usize,
    /// Written once per wake-up, while `woken` is set.
    wake_tx: UnixDatagram,
    wake_rx: UnixDatagram,
    /// A wake-up is in the socket that the owner hasn't cleared: further pushes needn't send one.
    woken: AtomicBool,
}

impl<T> Inbox<T> {
    pub(crate) fn new(capacity: usize) -> io::Result<Self> {
        let (wake_tx, wake_rx) = UnixDatagram::pair()?;
        wake_tx.set_nonblocking(true)?;
        wake_rx.set_nonblocking(true)?;
        Ok(Self {
            items: Mutex::new(VecDeque::with_capacity(capacity)),
            capacity,
            wake_tx,
            wake_rx,
            woken: AtomicBool::new(false),
        })
    }

    /// Add `item`, dropping the oldest when full, and wake the owner. Never blocks Zenoh: the lock is
    /// held for a push, and the wake-up is a non-blocking send.
    pub(crate) fn push(&self, item: T) {
        {
            let mut items = self.items.lock().unwrap_or_else(|e| e.into_inner());
            if items.len() == self.capacity {
                items.pop_front();
            }
            items.push_back(item);
        }
        if !self.woken.swap(true, Ordering::AcqRel) {
            // Full socket buffer: a wake-up is already waiting there.
            let _ = self.wake_tx.send(&[0]);
        }
    }

    pub(crate) fn pop(&self) -> Option<T> {
        self.items
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
    }

    /// Readable once something has arrived, until [`clear_wake`](Self::clear_wake).
    pub(crate) fn wake_fd(&self) -> BorrowedFd<'_> {
        self.wake_rx.as_fd()
    }

    /// Consume the wake-ups so far. Call before reading, so an item pushed after the read wakes the
    /// owner again. The socket is emptied before `woken` resets, so no wake-up is lost in between.
    pub(crate) fn clear_wake(&self) {
        let mut byte = [0u8; 1];
        while self.wake_rx.recv(&mut byte).is_ok() {}
        self.woken.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether a wake-up is waiting, without consuming it: a duplicate of the receiving socket
    /// shares its queue, so read one there and put it back by sending another.
    fn readable(inbox: &Inbox<u32>) -> bool {
        let mut byte = [0u8; 1];
        let woken = inbox.wake_rx.recv(&mut byte).is_ok();
        if woken {
            inbox.wake_tx.send(&byte).unwrap();
        }
        woken
    }

    #[test]
    fn keeps_the_newest_and_wakes_once_until_cleared() {
        let inbox = Inbox::new(2).unwrap();
        assert!(!readable(&inbox));
        for n in 1..=3 {
            inbox.push(n);
        }
        assert!(readable(&inbox));
        inbox.clear_wake();
        assert!(!readable(&inbox));
        assert_eq!(
            [inbox.pop(), inbox.pop(), inbox.pop()],
            [Some(2), Some(3), None]
        );
        inbox.push(4);
        assert!(readable(&inbox), "a push after clearing wakes again");
    }
}
