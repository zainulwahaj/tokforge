//! The demo page's bridge to the engine. The page writes bytes into memory it
//! gets from `alloc`, calls `load` once per vocabulary and `run` per request,
//! and reads the JSON answer from `result_ptr` and `result_len`.
//!
//! The engine is the crate's own source, not a copy. Only the server, the batch
//! pipeline and the worker pool are left out, because they need threads and a
//! network.
#![allow(dead_code)]

#[path = "../../../src/bytelevel/mod.rs"]
pub mod bytelevel;
#[path = "../../../src/engine.rs"]
mod engine;

use std::cell::RefCell;

use engine::{EncodeOptions, Engine};
use serde_json::{json, Value};

thread_local! {
    static ENGINES: RefCell<Vec<Engine>> = const { RefCell::new(Vec::new()) };
    static RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// The hash maps ask for random seeds when they are made. Nothing here is secret
/// and each visitor has their own copy, so a fixed pattern does.
#[no_mangle]
unsafe extern "Rust" fn __getrandom_v03_custom(
    dest: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> {
    for index in 0..len {
        dest.add(index)
            .write((index as u8).wrapping_mul(167) ^ 0x5c);
    }
    Ok(())
}

#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// Takes back a buffer from `alloc`.
unsafe fn take(ptr: *mut u8, len: usize) -> Vec<u8> {
    Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)).into_vec()
}

fn answer(value: Result<Value, String>) -> bool {
    let ok = value.is_ok();
    let body = value.unwrap_or_else(|message| json!({ "error": { "message": message } }));
    RESULT.with(|slot| *slot.borrow_mut() = body.to_string().into_bytes());
    ok
}

#[no_mangle]
pub extern "C" fn result_ptr() -> *const u8 {
    RESULT.with(|slot| slot.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn result_len() -> usize {
    RESULT.with(|slot| slot.borrow().len())
}

/// Loads a tokenizer.json and answers with its handle.
///
/// # Safety
/// `ptr` and `len` must come from one `alloc` call and are used up here.
#[no_mangle]
pub unsafe extern "C" fn load(ptr: *mut u8, len: usize) -> bool {
    let bytes = take(ptr, len);
    answer(
        Engine::from_bytes(&bytes, EncodeOptions::default())
            .map_err(|error| error.to_string())
            .map(|engine| {
                let core = engine.artifact().core.clone();
                let handle = ENGINES.with(|all| {
                    all.borrow_mut().push(engine);
                    all.borrow().len() - 1
                });
                json!({ "handle": handle, "core": core })
            }),
    )
}

/// Runs one operation: 0 counts, 1 encodes, 2 cuts into chunks of `max_tokens`.
///
/// # Safety
/// `ptr` and `len` must come from one `alloc` call and are used up here.
#[no_mangle]
pub unsafe extern "C" fn run(
    handle: usize,
    operation: u32,
    ptr: *mut u8,
    len: usize,
    max_tokens: usize,
) -> bool {
    let bytes = take(ptr, len);
    answer(ENGINES.with(|all| {
        let all = all.borrow();
        let engine = all.get(handle).ok_or("the vocabulary is not loaded")?;
        let text = std::str::from_utf8(&bytes).map_err(|error| error.to_string())?;
        match operation {
            0 => engine.count(text).map(|count| json!({ "count": count })),
            1 => engine
                .encode(text)
                .map(|encoding| json!({ "encoding": encoding })),
            2 => engine
                .chunk(text, max_tokens)
                .map(|chunks| json!({ "chunks": chunks })),
            _ => return Err("unknown operation".to_owned()),
        }
        .map_err(|error| error.to_string())
    }))
}
