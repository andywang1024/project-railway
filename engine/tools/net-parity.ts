// Dumps network outputs for fixed positions so ai/parity.py can compare them with PyTorch.
// Usage: node tools/net-parity.ts --w weights.json --out dump.json [--positions 300]
// Positions come from seeded random games (all three random policies, 2-4 players).

import { writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { forward } from "../src/ai/net.ts";
import { type GameState, cloneState, toMove } from "../src/game.ts";
import { encodeObservation } from "../src/observation.ts";
import { playRandom } from "../src/random-play.ts";
import { netFor } from "./agents.ts";

const { values } = parseArgs({
	options: { w: { type: "string" }, out: { type: "string" }, positions: { type: "string", default: "300" } },
});
if (!values.w || !values.out) {
	throw new Error("--w and --out are required");
}
const net = netFor(values.w);
const want = Number(values.positions);
const states: GameState[] = [];
for (let g = 0; states.length < want; g++) {
	let i = 0;
	playRandom(2 + (g % 3), 424242 + g, (s) => {
		if (!s.over && i++ % 11 === 5 && states.length < want) {
			states.push(cloneState(s));
		}
	});
}
const rows = states.map((s) => {
	const obs = encodeObservation(s, toMove(s), net.ext);
	const out = forward(net, obs);
	return { obs: Array.from(obs), policy: Array.from(out.policy), value: Array.from(out.value), aux: Array.from(out.aux) };
});
writeFileSync(values.out, JSON.stringify(rows));
console.log(`wrote ${rows.length} positions to ${values.out}`);
