//! Check the actual allocator, including full/empty/disconnected paths.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use rt_core::spsc::{PopError, PushError, channel};

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

fn record_call() {
    let _ = TRACKING.try_with(|enabled| {
        if enabled.get() {
            CALLS.with(|calls| calls.set(calls.get() + 1));
        }
    });
}

// SAFETY: Every allocation and deallocation is forwarded unchanged to System.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_call();
        // SAFETY: The caller supplies a valid allocation layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_call();
        // SAFETY: The caller supplies a live allocation with its original layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn operations_do_not_allocate_or_deallocate() {
    let (mut producer, mut consumer) = channel(1);
    let (mut orphan_producer, orphan_consumer) = channel(1);
    drop(orphan_consumer);
    let (last_producer, mut orphan_consumer) = channel::<u64>(1);
    drop(last_producer);
    CALLS.with(|calls| calls.set(0));
    TRACKING.with(|enabled| enabled.set(true));
    for value in 0..1000 {
        assert_eq!(consumer.try_pop(), Err(PopError::Empty));
        assert_eq!(producer.try_push(value), Ok(()));
        assert_eq!(producer.try_push(value), Err(PushError::Full(value)));
        assert_eq!(consumer.try_pop(), Ok(value));
    }
    assert_eq!(orphan_producer.try_push(0), Err(PushError::Disconnected(0)));
    assert_eq!(orphan_consumer.try_pop(), Err(PopError::Disconnected));
    TRACKING.with(|enabled| enabled.set(false));
    CALLS.with(|calls| assert_eq!(calls.get(), 0));
}
