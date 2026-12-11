// Replay an arena game and trace one seat: node tools/trace-game.ts <seed> <seat> <candidate> <opponent>
import { makeAgent } from "../src/ai/registry.ts";
import { incomeLevel } from "../src/data.ts";
import { applyStep, legalSteps, newGame, toMove } from "../src/game.ts";
import { seedRng } from "../src/rng.ts";
const [seed, seat, cand, opp] = [Number(process.argv[2]), Number(process.argv[3]), process.argv[4] ?? "heuristic", process.argv[5] ?? "random"];
const agents = [0, 1, 2, 3].map((q) => makeAgent(q === seat ? cand : opp));
const rngs = agents.map((_, q) => seedRng(seed * 7 + q + 1));
const s = newGame(4, seed);
while (!s.over) {
	const p = toMove(s);
	const legal = legalSteps(s);
	const st = legal.length > 1 ? agents[p]!.choose(s, rngs[p]!) : legal[0]!;
	if (p === seat) {
		const pl = s.players[p]!;
		console.log(`e${s.era} r${s.round} £${pl.money} inc${incomeLevel(pl.incomeSpace)} vp${pl.vp} own${s.slots.filter((t) => t?.owner === p).length} -> ${st.a}${"ind" in st ? ` ind${st.ind}` : ""}`);
	}
	applyStep(s, st);
}
console.log("final vp", s.result?.vp.join(","));
