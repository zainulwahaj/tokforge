// Builds the demo into demo/dist, ready for any static host:
//   python -I models/fetch.py
//   (cd demo/wasm && cargo build --release)
//   node demo/build.mjs
import { createHash } from "node:crypto";
import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";

const at = (path) => new URL(path, import.meta.url);
await rm(at("dist"), { recursive: true, force: true });
await mkdir(at("dist/models"), { recursive: true });
await cp(at("assets"), at("dist/assets"), { recursive: true });
await cp(at("worker.js"), at("dist/worker.js"));
await cp(at("wasm/target/wasm32-unknown-unknown/release/tokforge_demo.wasm"), at("dist/tokforge.wasm"));

const { artifacts } = JSON.parse(await readFile(at("../models/MANIFEST.json"), "utf8"));
for (const name of ["gpt2", "cl100k_base", "o200k_base"]) {
  const bytes = await readFile(at(`../models/${name}.tokenizer.json`));
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  if (!JSON.stringify(artifacts.find((a) => a.name === name)).includes(sha256)) throw new Error(`${name} does not match models/MANIFEST.json`);
  await writeFile(at(`dist/models/${name}.tokenizer.json`), bytes);
}

const page = (await readFile(at("index.html"), "utf8")).replaceAll("\r\n", "\n");
await writeFile(at("dist/index.html"), page);
const scripts = [...page.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(([, body]) => `'sha256-${createHash("sha256").update(body).digest("base64")}'`);
const policy = [
  "default-src 'none'",
  `script-src 'self' 'wasm-unsafe-eval' ${scripts.join(" ")}`,
  "worker-src 'self'",
  "connect-src 'self'",
  "style-src 'unsafe-inline' https://fonts.googleapis.com",
  "font-src https://fonts.gstatic.com",
  "img-src 'self' data:",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'",
].join("; ");
await writeFile(at("dist/_headers"), `/*
  Content-Security-Policy: ${policy}
  Strict-Transport-Security: max-age=31536000
  X-Content-Type-Options: nosniff
  Referrer-Policy: strict-origin-when-cross-origin
  Permissions-Policy: camera=(), microphone=(), geolocation=()

/models/*
  Cache-Control: public, max-age=604800
`);
