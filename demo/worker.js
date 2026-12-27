// Runs the engine off the main thread. Vocabularies are fetched the first time
// they are needed, one at a time, so the one on screen is never kept waiting by
// the other two.
"use strict";
const OPERATIONS = { count: 0, encode: 1, chunk: 2 };
const wasm = WebAssembly.instantiateStreaming(fetch("tokforge.wasm"), {}).then((r) => r.instance.exports);
const loaded = new Map();
let queue = Promise.resolve();

function call(engine, name, bytes, before = [], after = []) {
  const at = engine.alloc(bytes.length);
  new Uint8Array(engine.memory.buffer, at, bytes.length).set(bytes);
  const ok = engine[name](...before, at, bytes.length, ...after);
  const reply = JSON.parse(new TextDecoder().decode(new Uint8Array(engine.memory.buffer, engine.result_ptr(), engine.result_len())));
  if (!ok) throw new Error(reply.error.message);
  return reply;
}

function vocabulary(encoding) {
  if (!loaded.has(encoding)) {
    const ready = queue.then(async () => {
      const res = await fetch(`models/${encoding}.tokenizer.json`);
      if (!res.ok) throw new Error(`The ${encoding} vocabulary did not load (${res.status}).`);
      return call(await wasm, "load", new Uint8Array(await res.arrayBuffer())).handle;
    });
    loaded.set(encoding, ready);
    // a failed download is tried again on the next request
    ready.catch(() => loaded.delete(encoding));
    queue = ready.catch(() => {});
  }
  return loaded.get(encoding);
}

onmessage = async ({ data: { id, encoding, operation, text, max_tokens = 0 } }) => {
  try {
    const handle = await vocabulary(encoding);
    postMessage({ id, reply: call(await wasm, "run", new TextEncoder().encode(text), [handle, OPERATIONS[operation]], [max_tokens]) });
  } catch (error) {
    postMessage({ id, error: error.message });
  }
};
