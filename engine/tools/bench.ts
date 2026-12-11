// Single-thread speed of complete random 4p games.
// Usage: node tools/bench.ts [--games 200] [--seed 1]

import { parseArgs } from "node:util";
import { playRandom } from "../src/random-play.ts";
import { type GameState, type Step, applyStep, cloneState, legalSteps } from "../src/game.ts";

const { values } = parseArgs({ options: { games: { type: "string", default: "200" }, seed: { type: "string", default: "1" } } });
const games = Number(values.games);
const seed0 = Number(values.seed);

// warm up the JIT
for (let i = 0; i < 20; i++) {
	playRandom(4, 1_000_000 + i);
}

let steps = 0;
const t0 = performance.now();
for (let g = 0; g < games; g++) {
	steps += playRandom(4, seed0 + g).steps.length;
}
const ms = performance.now() - t0;

// Per-operation costs that matter for tree search, averaged over positions sampled
// from random games (every 10th step).
const positions: GameState[] = [];
for (let g = 0; g < 30; g++) {
	let i = 0;
	playRandom(4, 5000 + g, (st) => {
		if (i++ % 10 === 0 && !st.over) {
			positions.push(cloneState(st));
		}
	});
}
function perOp(fn: (st: GameState) => void): number {
	const t = performance.now();
	let n = 0;
	while (performance.now() - t < 1000) {
		for (const st of positions) {
			fn(st);
			n++;
		}
	}
	return ((performance.now() - t) * 1000) / n;
}
const cloneUs = perOp((st) => cloneState(st));
const legalUs = perOp((st) => legalSteps(st));
let branching = 0;
for (const st of positions) {
	branching += legalSteps(st).length;
}
const applyUs = perOp((st) => {
	const c = cloneState(st);
	const steps = legalSteps(c);
	applyStep(c, steps[steps.length >> 1] as Step);
});

console.log(
	JSON.stringify(
		{
			games,
			steps,
			seconds: +(ms / 1000).toFixed(2),
			gamesPerSec: +((games * 1000) / ms).toFixed(1),
			stepsPerSec: Math.round((steps * 1000) / ms),
			stepsPerGame: +(steps / games).toFixed(1),
			sampledPositions: positions.length,
			meanLegalSteps: +(branching / positions.length).toFixed(1),
			cloneUs: +cloneUs.toFixed(2),
			legalStepsUs: +legalUs.toFixed(2),
			cloneLegalApplyUs: +applyUs.toFixed(2),
		},
		null,
		1,
	),
);
