// Cost of one network evaluation vs one search, per network size: node tools/_net-bench.ts
import { azSearch, netEvaluator, AZ_DEFAULTS } from "../src/ai/az.ts";
import { forward, randomNet } from "../src/ai/net.ts";
import { applyStep, legalSteps, newGame } from "../src/game.ts";
import { encodeObservation } from "../src/observation.ts";
import { seedRng } from "../src/rng.ts";

const s = newGame(4, 7);
const rng = seedRng(1);
for (let i = 0; i < 60 && !s.over; i++) {
	const l = legalSteps(s);
	applyStep(s, l[i % l.length]!);
}
const x = encodeObservation(s, 0);
for (const [h, b] of [[256, 3], [384, 4], [512, 4], [512, 6]]) {
	const net = randomNet(h!, b!, 3);
	for (let i = 0; i < 200; i++) forward(net, x);
	let t = performance.now();
	for (let i = 0; i < 2000; i++) forward(net, x);
	const fw = (performance.now() - t) / 2000;
	const ev = netEvaluator(net);
	azSearch(s, ev, { ...AZ_DEFAULTS, sims: 200 }, rng);
	t = performance.now();
	for (let i = 0; i < 5; i++) azSearch(s, ev, { ...AZ_DEFAULTS, sims: 200 }, rng);
	console.log(`${h}x${b}: forward ${fw.toFixed(3)} ms, search200 ${((performance.now() - t) / 5).toFixed(1)} ms`);
}
