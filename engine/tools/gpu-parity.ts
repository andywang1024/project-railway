// Does ai/infer_server.py compute what the engine's own inference does?
// Usage: node tools/gpu-parity.ts --gpu PORT --w weights.json [--states 200]
// Prints the largest difference in policy logits and in win shares over positions from
// random games (fp32 on the GPU differs from the engine's double accumulation by ~1e-5;
// --half on the server by ~1e-2).

import { parseArgs } from "node:util";
import { netEvaluator, toEvaluation } from "../src/ai/az.ts";
import { POLICY_SIZE } from "../src/encoding.ts";
import { type GameState, type Step, applyStep, legalSteps, newGame, toMove } from "../src/game.ts";
import { nextU32, seedRng } from "../src/rng.ts";
import { netFor } from "./agents.ts";
import { GpuClient } from "./gpu.ts";

const { values } = parseArgs({ options: { gpu: { type: "string" }, w: { type: "string" }, states: { type: "string", default: "200" } } });
if (!values.gpu || !values.w) {
	throw new Error("--gpu and --w are required");
}
const states: GameState[] = [];
const rng = seedRng(5);
for (let g = 0; states.length < Number(values.states); g++) {
	const s = newGame(4, 900 + g);
	while (!s.over && states.length < Number(values.states)) {
		const l = legalSteps(s);
		applyStep(s, l[nextU32(rng) % l.length] as Step);
		if (!s.over && nextU32(rng) % 4 === 0) {
			states.push(structuredClone(s));
		}
	}
}
const client = await GpuClient.open(Number(values.gpu), [values.w]);
const t0 = performance.now();
const a = await client.evaluate(0, states);
const ms = performance.now() - t0;
client.close();
const local = netEvaluator(netFor(values.w));
let policyDiff = 0;
let valueDiff = 0;
let auxDiff = 0;
states.forEach((s, i) => {
	const want = local(s);
	const got = toEvaluation(a.policy.subarray(i * POLICY_SIZE, (i + 1) * POLICY_SIZE), a.value.subarray(i * 4, (i + 1) * 4), toMove(s), s.numPlayers, a.aux.subarray(i * 4, (i + 1) * 4));
	for (let k = 0; k < POLICY_SIZE; k++) {
		policyDiff = Math.max(policyDiff, Math.abs((want.policy[k] as number) - (got.policy[k] as number)));
	}
	want.value.forEach((v, k) => {
		valueDiff = Math.max(valueDiff, Math.abs(v - (got.value[k] as number)));
	});
	want.aux?.forEach((v, k) => {
		auxDiff = Math.max(auxDiff, Math.abs(v - (got.aux?.[k] as number)));
	});
});
console.log(JSON.stringify({ states: states.length, policyDiff, valueDiff, auxDiff, batchMs: +ms.toFixed(1) }));
