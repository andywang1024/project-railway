// Checks the TS entity Transformer (src/ai/entity.ts) against PyTorch float64 outputs and times it.
//   node tools/entity-parity.ts <weights.json> <dump.json> [entity_wasm.wasm]
// The dump comes from a Python script running entity_net in float64 on recorded observations
// (rows {obs, policy, value, aux}). The JS path (double accumulators) must be within 1e-4, the
// WebAssembly encoder (float32 SIMD, optional build not included here) within 2e-3.
import { readFileSync } from "node:fs";
import { type EntityJson, type EntityModel, entityForward, loadEntity, useWasm } from "../src/ai/entity.ts";

// node's global (the engine's tsconfig has no DOM types)
declare const WebAssembly: { instantiate(b: Uint8Array): Promise<{ instance: { exports: Record<string, unknown> } }> };

const [weights, dump, wasm] = process.argv.slice(2);
if (!weights || !dump) {
	throw new Error("usage: node tools/entity-parity.ts <weights.json> <dump.json> [entity_wasm.wasm]");
}
const json = JSON.parse(readFileSync(weights, "utf8")) as EntityJson;
const rows = JSON.parse(readFileSync(dump, "utf8")) as { obs: number[]; policy: number[]; value: number[]; aux: number[] }[];

function check(name: string, m: EntityModel, tol: number): boolean {
	let maxDiff = 0;
	for (const r of rows) {
		const out = entityForward(m, Float32Array.from(r.obs));
		for (const [k, ref] of [["policy", r.policy], ["value", r.value], ["aux", r.aux]] as const) {
			const got = out[k];
			for (let i = 0; i < ref.length; i++) maxDiff = Math.max(maxDiff, Math.abs((got[i] as number) - (ref[i] as number)));
		}
	}
	const xs = rows.map((r) => Float32Array.from(r.obs));
	for (let i = 0; i < 20; i++) entityForward(m, xs[0] as Float32Array);
	const n = 300;
	const t0 = performance.now();
	for (let i = 0; i < n; i++) entityForward(m, xs[i % xs.length] as Float32Array);
	const ms = (performance.now() - t0) / n;
	console.log(JSON.stringify({ path: name, positions: rows.length, maxDiff, tolerance: tol, ok: maxDiff <= tol, msPerEval: Number(ms.toFixed(2)) }));
	return maxDiff <= tol;
}

let ok = check("js", loadEntity(json), 1e-4);
if (wasm) {
	const m = loadEntity(json);
	const { instance } = await WebAssembly.instantiate(readFileSync(wasm));
	useWasm(m, instance.exports);
	ok = check("wasm", m, 2e-3) && ok;
}
process.exit(ok ? 0 : 1);
