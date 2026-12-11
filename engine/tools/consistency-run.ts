// node tools/consistency-run.ts [games] [seed0] [players] [every]
import { checkConsistency } from "../src/consistency.ts";
import { applyStep, legalSteps, newGame } from "../src/game.ts";
import { pickByPolicy, seedPolicy } from "../src/random-play.ts";
import { seedRng } from "../src/rng.ts";
const games = Number(process.argv[2] ?? 50);
const seed0 = Number(process.argv[3] ?? 0);
const players = Number(process.argv[4] ?? 4);
const every = Number(process.argv[5] ?? 10);
const counts = new Map<string, number>();
const first = new Map<string, string>();
let checked = 0;
const kinds: Record<string, number> = {};
for (let g = 0; g < games; g++) {
	const seed = seed0 + g;
	const s = newGame(players, seed);
	const rng = seedRng(seed ^ 0x5bd1e995);
	let i = 0;
	while (!s.over) {
		if (i++ % every === 0) {
			checked++;
			const k = s.shortfall.length ? "shortfall" : s.pending ? s.pending.k : "main";
			kinds[k] = (kinds[k] ?? 0) + 1;
			for (const prob of checkConsistency(s)) {
				const key = prob.replace(/\d+/g, "#").slice(0, 80);
				counts.set(key, (counts.get(key) ?? 0) + 1);
				if (!first.has(key)) first.set(key, `seed ${seed} step ${i}: ${prob}`);
			}
		}
		applyStep(s, pickByPolicy(s, legalSteps(s), rng, seedPolicy(seed)));
	}
}
console.log(`games ${games}, positions checked ${checked}, kinds ${JSON.stringify(kinds)}, distinct problems ${counts.size}`);
for (const [k, v] of [...counts].sort((a, b) => b[1] - a[1])) console.log(v, first.get(k));
