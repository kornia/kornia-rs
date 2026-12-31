//! Heap-allocation tests for `Qwen35Model` and `Qwen35State`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::ptr;

use kornia_vlm::qwen35::{Qwen35Error, Qwen35Model};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const CONFIG: &str = include_str!("fixtures/qwen35/pr2_tiny_config.json");
const MODEL: &[u8] = include_bytes!("fixtures/qwen35/pr2_tiny_model.safetensors");

struct CountingAlloc;

// Per thread, so that the test harness and the other tests do not disturb a measurement.
thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    /// Size in bytes of the allocation that fails, once.
    static FAILING_SIZE: Cell<Option<usize>> = const { Cell::new(None) };
    /// Allocations of that size that succeed before it.
    static SPARED: Cell<usize> = const { Cell::new(0) };
}

/// Counts an allocation and returns whether it may succeed.
fn record_alloc(size: usize) -> bool {
    ALLOCS.set(ALLOCS.get() + 1);
    if FAILING_SIZE.get() != Some(size) {
        return true;
    }
    if let Some(spared) = SPARED.get().checked_sub(1) {
        SPARED.set(spared);
        return true;
    }
    FAILING_SIZE.set(None);
    false
}

// SAFETY: forwards every call unchanged to `System` or returns null, which reports a failed
// allocation. The thread locals are initialized at compile time and have no destructor, so using
// them never allocates.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !record_alloc(layout.size()) {
            return ptr::null_mut();
        }
        // SAFETY: upholds caller's `GlobalAlloc::alloc` contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !record_alloc(layout.size()) {
            return ptr::null_mut();
        }
        // SAFETY: upholds caller's `GlobalAlloc::alloc_zeroed` contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was allocated by `System` with `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if !record_alloc(new_size) {
            return ptr::null_mut();
        }
        // SAFETY: upholds caller's `GlobalAlloc::realloc` contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// Runs `f` and returns its result with the number of allocations it made on this thread.
fn count_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = ALLOCS.get();
    let result = f();
    (result, ALLOCS.get() - before)
}

fn tiny_model() -> TestResult<Qwen35Model> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("config.json"), CONFIG)?;
    fs::write(dir.path().join("model.safetensors"), MODEL)?;
    Ok(Qwen35Model::from_dir(dir.path())?)
}

#[test]
fn forward_and_reset_do_not_allocate() -> TestResult {
    let (_, control) = count_allocs(|| black_box(vec![1u8; 9]));
    assert_eq!(control, 1, "the allocator does not count");

    let model = tiny_model()?;
    let prompt: Vec<u32> = (0..24).collect();
    let mut state = model.new_state(prompt.len() + 1)?;
    // The second round runs after a reset.
    for round in 0..2 {
        let (result, allocs) = count_allocs(|| model.forward(&prompt, &mut state).map(drop));
        result?;
        assert_eq!(allocs, 0, "prompt, round {round}");
        let (result, allocs) = count_allocs(|| model.forward(&[5], &mut state).map(drop));
        result?;
        assert_eq!(allocs, 0, "single token, round {round}");
        assert_eq!(state.position(), state.max_context_len());
        let ((), allocs) = count_allocs(|| state.reset());
        assert_eq!(allocs, 0, "reset, round {round}");
    }
    Ok(())
}

#[test]
fn failed_allocations_of_a_new_state_are_errors() -> TestResult {
    const CONTEXT_LEN: usize = 101;
    let model = tiny_model()?;
    // Fails the allocation of `len` values that follows `spared` others of that size.
    let new_state = |len: usize, spared: usize| {
        SPARED.set(spared);
        FAILING_SIZE.set(Some(len * size_of::<f32>()));
        let result = model.new_state(CONTEXT_LEN);
        FAILING_SIZE.set(None);
        result
    };
    let assert_fails = |len, spared, expected: &str| match new_state(len, spared) {
        Err(Qwen35Error::InvalidConfig(reason)) => {
            assert!(reason.starts_with(expected), "{reason}");
        }
        other => panic!("{expected}, after {spared}: {other:?}"),
    };

    let text = &model.config().text_config;
    let cache = CONTEXT_LEN * text.num_key_value_heads * text.head_dim;
    let keys = text.linear_num_key_heads * text.linear_key_head_dim;
    let values = text.linear_num_value_heads * text.linear_value_head_dim;
    let conv = (2 * keys + values) * (text.linear_conv_kernel_dim - 1);
    let recurrent = values * text.linear_key_head_dim;
    // One full attention layer follows three linear ones, whose states come first in their size.
    for (len, count, expected) in [
        (CONTEXT_LEN, 1, "no room for 101 attention weights"),
        (cache, 2, "invalid cache size [101, 2, 32]"),
        (conv, 3, "no room for 192 convolution states"),
        (recurrent, 3, "no room for 256 recurrent states"),
    ] {
        for spared in 0..count {
            assert_fails(len, spared, expected);
        }
    }
    // Scratch buffers of the layers have these sizes too, but come earlier.
    for (len, last, expected) in [
        (text.hidden_size, 2, "no room for 16 hidden states"),
        (text.vocab_size, 1, "no room for 32 logits"),
    ] {
        new_state(len, usize::MAX)?;
        let count = usize::MAX - SPARED.get();
        assert!(count > last, "{expected}: {count} allocations");
        for spared in count - last..count {
            assert_fails(len, spared, expected);
        }
    }
    model.new_state(CONTEXT_LEN)?;
    Ok(())
}
