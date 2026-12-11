// How rich are random games under each policy? node tools/policy-stats.ts [games]
import { applyStep, legalSteps, newGame } from "../src/game.ts";
import { type Policy, pickByPolicy } from "../src/random-play.ts";
import { seedRng } from "../src/rng.ts";

const N = Number(process.argv[2] ?? 300);
for (const policy of ["uniform", "builder", "sensible"] as Policy[]) {
	const c: Record<string, number> = {};
	let vp = 0;
	let flipped = 0;
	let pendSell = 0;
	for (let g = 0; g < N; g++) {
		const s = newGame(4, 900000 + g);
		const rng = seedRng(g);
		while (!s.over) {
			if (s.pending?.k === "sell") {
				pendSell++;
			}
			const st = pickByPolicy(s, legalSteps(s), rng, policy);
			c[st.a] = (c[st.a] ?? 0) + 1;
			applyStep(s, st);
		}
		vp += s.players.reduce((a, p) => a + p.vp, 0) / 4;
		flipped += s.slots.filter((t) => t?.flipped).length;
	}
	const per = Object.fromEntries(Object.entries(c).map(([k, v]) => [k, +(v / N).toFixed(1)]));
	console.log(
		policy,
		JSON.stringify({ avgVp: +(vp / N).toFixed(1), flippedAtEnd: +(flipped / N).toFixed(1), sellPendingPerGame: +(pendSell / N).toFixed(2), perGame: per }),
	);
}
