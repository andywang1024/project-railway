// Quick audited random games: node tools/audit-run.ts [games] [seed0] [players]
import { auditedApply } from "../src/audit.ts";
import { checkInvariants } from "../src/invariants.ts";
import { legalSteps, newGame } from "../src/game.ts";
import { pickByPolicy, seedPolicy } from "../src/random-play.ts";
import { seedRng } from "../src/rng.ts";
const games = Number(process.argv[2] ?? 200);
const seed0 = Number(process.argv[3] ?? 0);
const players = Number(process.argv[4] ?? 4);
const counts = new Map<string, number>();
const first = new Map<string, string>();
let steps = 0;
for (let g = 0; g < games; g++) {
	const seed = seed0 + g;
	const s = newGame(players, seed);
	const rng = seedRng(seed ^ 0x5bd1e995);
	let n = 0;
	while (!s.over) {
		if (++n > 3000) { counts.set("game did not end", 1); first.set("game did not end", `seed ${seed}`); break; }
		const st = pickByPolicy(s, legalSteps(s), rng, seedPolicy(seed));
		for (const prob of [...auditedApply(s, st), ...checkInvariants(s)]) {
			const key = prob.replace(/\d+/g, "#");
			counts.set(key, (counts.get(key) ?? 0) + 1);
			if (!first.has(key)) first.set(key, `seed ${seed} step ${steps}: ${prob} :: ${JSON.stringify(st)}`);
		}
		steps++;
	}
}
console.log(`games ${games}, steps ${steps}, distinct problems ${counts.size}`);
for (const [k, v] of [...counts].sort((a, b) => b[1] - a[1])) console.log(v, first.get(k));
