// Gumbel root vs PUCT root on positions from self-play-like games: how far each search's
// policy moves from the network's prior, and how the root visits are spread.
// node tools/_gumbel-check.ts <weights.json> [sims] [cscale] [rescale]
import { AZ_DEFAULTS, azSearch, netEvaluator } from "../src/ai/az.ts";
import { flatTokens } from "../src/encoding.ts";
import { type GameState, type Step, applyStep, legalSteps, newGame } from "../src/game.ts";
import { nextU32, seedRng } from "../src/rng.ts";
import { netFor } from "./agents.ts";

const [w, simsArg, scaleArg, rescaleArg] = process.argv.slice(2) as [string, string?, string?, string?];
const sims = Number(simsArg ?? 200);
const ev = netEvaluator(netFor(w));
const rng = seedRng(4);
const states: GameState[] = [];
for (let g = 0; states.length < 40; g++) {
	const s = newGame(4, 4000 + g);
	let k = 0;
	while (!s.over) {
		const l = legalSteps(s);
		applyStep(s, l[nextU32(rng) % l.length] as Step);
		if (!s.over && legalSteps(s).length >= 8 && ++k % 25 === 0) {
			states.push(structuredClone(s));
		}
	}
}
const kl = (p: number[], q: number[]) => p.reduce((a, x, i) => (x > 0 ? a + x * Math.log(x / Math.max(q[i] as number, 1e-12)) : a), 0);
const sum = { puctKL: 0, gumbelKL: 0, agree: 0, puctTop: 0, gumbelTop: 0, legal: 0 };
for (const s of states) {
	const steps = legalSteps(s);
	const e = ev(s);
	const logits = steps.map((st) => flatTokens(st).reduce((a, f) => a + (e.policy[f] as number), 0));
	const m = Math.max(...logits);
	const pz = logits.map((l) => Math.exp(l - m));
	const prior = pz.map((x) => x / pz.reduce((a, b) => a + b, 0));
	const puct = azSearch(s, ev, { ...AZ_DEFAULTS, sims, c: 0.5 }, seedRng(1));
	const gum = azSearch(s, ev, { ...AZ_DEFAULTS, sims, c: 0.5, gumbel: 16, cScale: Number(scaleArg ?? 1), rescale: Number(rescaleArg ?? 1) }, seedRng(1));
	const pt = puct.visits.reduce((a, b) => a + b, 0);
	const pp = puct.visits.map((v) => v / pt);
	sum.puctKL += kl(pp, prior);
	sum.gumbelKL += kl(gum.visits, prior);
	sum.agree += puct.step === gum.step || JSON.stringify(puct.step) === JSON.stringify(gum.step) ? 1 : 0;
	sum.puctTop += Math.max(...pp);
	sum.gumbelTop += Math.max(...gum.visits);
	sum.legal += steps.length;
}
const n = states.length;
console.log({
	positions: n,
	avgLegal: +(sum.legal / n).toFixed(1),
	klFromPrior: { puct: +(sum.puctKL / n).toFixed(3), gumbel: +(sum.gumbelKL / n).toFixed(3) },
	topShare: { puct: +(sum.puctTop / n).toFixed(3), gumbel: +(sum.gumbelTop / n).toFixed(3) },
	sameMove: +(sum.agree / n).toFixed(2),
});
