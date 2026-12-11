// What does an agent do in self-play? node tools/profile-agent.ts heuristic [games]
import { makeAgent } from "../src/ai/registry.ts";
import { INDUSTRY_IDS } from "../src/data.ts";
import { applyStep, legalSteps, newGame, toMove } from "../src/game.ts";
import { seedRng } from "../src/rng.ts";

const spec = process.argv[2] ?? "heuristic";
const games = Number(process.argv[3] ?? 10);
const counts: Record<string, number> = {};
const built: Record<string, number> = {};
let vp = 0;
let maxVp = 0;
let money = 0;
let loansCanal = 0;
let loansRail = 0;
let industryVp = 0;
let linkVp = 0;
const t0 = performance.now();
for (let g = 0; g < games; g++) {
	const agents = [0, 1, 2, 3].map(() => makeAgent(spec));
	const rngs = [0, 1, 2, 3].map((q) => seedRng(g * 10 + q));
	const s = newGame(4, 31000 + g);
	while (!s.over) {
		const p = toMove(s);
		const legal = legalSteps(s);
		const st = legal.length === 1 ? legal[0]! : agents[p]!.choose(s, rngs[p]!);
		counts[st.a] = (counts[st.a] ?? 0) + 1;
		if (st.a === "build") {
			const k = `${s.era ? "rail" : "canal"}:${INDUSTRY_IDS[st.ind]}`;
			built[k] = (built[k] ?? 0) + 1;
		}
		if (st.a === "loan") {
			if (s.era) loansRail++;
			else loansCanal++;
		}
		applyStep(s, st);
	}
	vp += s.players.reduce((a, p) => a + p.vp, 0) / 4;
	maxVp += Math.max(...s.players.map((p) => p.vp));
	money += s.players.reduce((a, p) => a + p.money, 0) / 4;
	for (const e of s.eraScores) {
		industryVp += e.industry.reduce((a, b) => a + b, 0) / 4;
		linkVp += e.link.reduce((a, b) => a + b, 0) / 4;
	}
}
const per = (x: number) => +(x / games).toFixed(1);
console.log(
	JSON.stringify(
		{
			spec,
			games,
			avgVp: per(vp),
			winnerVp: per(maxVp),
			endMoney: per(money),
			industryVpPerPlayer: per(industryVp),
			linkVpPerPlayer: per(linkVp),
			loansPerPlayer: { canal: +(loansCanal / games / 4).toFixed(2), rail: +(loansRail / games / 4).toFixed(2) },
			stepsPerGame: Object.fromEntries(Object.entries(counts).map(([k, v]) => [k, per(v)])),
			buildsPerGame: Object.fromEntries(Object.entries(built).sort().map(([k, v]) => [k, per(v)])),
			secPerGame: +((performance.now() - t0) / games / 1000).toFixed(2),
		},
		null,
		1,
	),
);
