//! Bounded single-producer/single-consumer queues for in-process RT links.
//!
//! Allocate before entering the RT loop. Push/pop use no locks, allocation, retry loops or
//! wakeups. Only `Copy` payloads are supported, so consuming or discarding a message cannot run
//! a destructor. Dropping endpoints can free storage: do that after leaving the RT loop.
//!
//! The acquire/release ownership handoff follows the conventional SPSC ring algorithm, also
//! used by rtrb (https://github.com/mgeier/rtrb). This implementation uses a spare slot and
//! standard Arc ownership; it has no bulk operations, borrowed slots or cached peer positions.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

// Separate the independently written cursors on common x86-64 and aarch64 cache lines.
#[repr(align(128))]
struct Cursor(AtomicUsize);

struct Shared<T: Copy> {
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
    read: Cursor,
    write: Cursor,
    producer_alive: AtomicBool,
    consumer_alive: AtomicBool,
}

// SAFETY: Only the unique producer writes slots, and only the unique consumer reads them.
// Release/acquire cursor handoffs prevent overlapping accesses to a slot. T: Send permits
// transferring values across threads; no shared references to payloads escape.
unsafe impl<T: Copy + Send> Sync for Shared<T> {}

/// The unique writer. Not cloneable; mutation requires exclusive access.
pub struct SpscProducer<T: Copy + Send> {
    shared: Arc<Shared<T>>,
}

/// The unique reader. Not cloneable; mutation requires exclusive access.
pub struct SpscConsumer<T: Copy + Send> {
    shared: Arc<Shared<T>>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PushError<T> {
    Full(T),
    Disconnected(T),
}

#[derive(Debug, PartialEq, Eq)]
pub enum PopError {
    Empty,
    Disconnected,
}

/// Allocate a queue holding exactly `capacity` messages, plus one unused sentinel slot.
/// Panics for zero capacity, capacity overflow, or an allocation exceeding addressable memory.
pub fn channel<T: Copy + Send>(capacity: usize) -> (SpscProducer<T>, SpscConsumer<T>) {
    assert!(capacity > 0, "SPSC capacity must be positive");
    let storage_len = capacity.checked_add(1).expect("SPSC capacity overflow");
    let shared = Arc::new(Shared {
        slots: (0..storage_len)
            .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
            .collect(),
        read: Cursor(AtomicUsize::new(0)),
        write: Cursor(AtomicUsize::new(0)),
        producer_alive: AtomicBool::new(true),
        consumer_alive: AtomicBool::new(true),
    });
    (
        SpscProducer {
            shared: shared.clone(),
        },
        SpscConsumer { shared },
    )
}

fn advance(index: usize, len: usize) -> usize {
    if index + 1 == len { 0 } else { index + 1 }
}

impl<T: Copy + Send> SpscProducer<T> {
    /// Return the value on full/disconnected. A concurrent peer exit can race a successful push.
    pub fn try_push(&mut self, value: T) -> Result<(), PushError<T>> {
        let shared = &self.shared;
        if !shared.consumer_alive.load(Ordering::Acquire) {
            return Err(PushError::Disconnected(value));
        }
        let write = shared.write.0.load(Ordering::Relaxed);
        let next = advance(write, shared.slots.len());
        if next == shared.read.0.load(Ordering::Acquire) {
            return Err(PushError::Full(value));
        }
        // SAFETY: The spare-slot check proves this slot is free. Only this producer writes
        // it, and acquiring read ensures the consumer's previous access has finished.
        unsafe { (*shared.slots[write].get()).write(value) };
        shared.write.0.store(next, Ordering::Release);
        Ok(())
    }
}

impl<T: Copy + Send> SpscConsumer<T> {
    /// Read in FIFO order. Buffered messages remain readable after the producer exits.
    pub fn try_pop(&mut self) -> Result<T, PopError> {
        let shared = &self.shared;
        let read = shared.read.0.load(Ordering::Relaxed);
        if read == shared.write.0.load(Ordering::Acquire) {
            if shared.producer_alive.load(Ordering::Acquire) {
                return Err(PopError::Empty);
            }
            // Recheck after acquiring the exit flag: the producer may have published its
            // final message between our first cursor load and its departure.
            if read == shared.write.0.load(Ordering::Acquire) {
                return Err(PopError::Disconnected);
            }
        }
        // SAFETY: Acquiring write proves this slot was initialized. Only this consumer
        // reads it; the producer cannot reuse it until the release of read below.
        let value = unsafe { (*shared.slots[read].get()).assume_init_read() };
        shared
            .read
            .0
            .store(advance(read, shared.slots.len()), Ordering::Release);
        Ok(value)
    }
}

impl<T: Copy + Send> Drop for SpscProducer<T> {
    fn drop(&mut self) {
        self.shared.producer_alive.store(false, Ordering::Release);
    }
}

impl<T: Copy + Send> Drop for SpscConsumer<T> {
    fn drop(&mut self) {
        self.shared.consumer_alive.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_fifo_and_wraparound() {
        for capacity in [1, 2, 3, 16] {
            let (mut producer, mut consumer) = channel(capacity);
            for round in 0..100 {
                assert_eq!(consumer.try_pop(), Err(PopError::Empty));
                for i in 0..capacity {
                    assert_eq!(producer.try_push(round * capacity + i), Ok(()));
                }
                assert_eq!(producer.try_push(999), Err(PushError::Full(999)));
                for i in 0..capacity {
                    assert_eq!(consumer.try_pop(), Ok(round * capacity + i));
                }
            }
        }
    }

    #[test]
    fn disconnect_preserves_buffered_messages() {
        let (mut producer, mut consumer) = channel(2);
        producer.try_push(42).unwrap();
        drop(producer);
        assert_eq!(consumer.try_pop(), Ok(42));
        assert_eq!(consumer.try_pop(), Err(PopError::Disconnected));
        let (mut producer, consumer) = channel(1);
        producer.try_push(1).unwrap();
        drop(consumer);
        assert_eq!(producer.try_push(2), Err(PushError::Disconnected(2)));
    }

    #[test]
    fn zero_sized_payload() {
        let (mut producer, mut consumer) = channel(1);
        producer.try_push(()).unwrap();
        assert_eq!(producer.try_push(()), Err(PushError::Full(())));
        assert_eq!(consumer.try_pop(), Ok(()));
        assert_eq!(consumer.try_pop(), Err(PopError::Empty));
    }

    #[test]
    #[should_panic(expected = "capacity must be positive")]
    fn rejects_zero_capacity() {
        let _ = channel::<u64>(0);
    }

    #[test]
    #[should_panic(expected = "capacity overflow")]
    fn rejects_capacity_overflow() {
        let _ = channel::<u64>(usize::MAX);
    }

    #[test]
    fn concurrent_fifo_and_final_message() {
        for capacity in [1, 3, 16] {
            let (mut producer, mut consumer) = channel(capacity);
            let count = if cfg!(miri) { 100 } else { 100_000 };
            let writer = std::thread::spawn(move || {
                for sequence in 0..count {
                    let value = (sequence, !sequence);
                    loop {
                        match producer.try_push(value) {
                            Ok(()) => break,
                            Err(PushError::Full(_)) => std::thread::yield_now(),
                            Err(PushError::Disconnected(_)) => panic!("reader exited early"),
                        }
                    }
                }
            });
            let mut received = 0;
            loop {
                match consumer.try_pop() {
                    Ok(value) => {
                        assert_eq!(value, (received, !received));
                        received += 1;
                    }
                    Err(PopError::Empty) => std::thread::yield_now(),
                    Err(PopError::Disconnected) => break,
                }
            }
            writer.join().unwrap();
            assert_eq!(received, count);
        }
    }
}
