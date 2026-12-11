// Where the points go: plays games with one agent in every seat and reports, per seat,
// money left at the end, actions by type and era, builds by industry/era/level, tiles
// sold, unflipped tiles at the end and the VP split (link / industry per era, the rest
// banked during play: merchant bonuses). Used to look for leaks such as unspent money or
// high-level sellable tiles that are developed but never built.
// With --others, one candidate seat (rotating) plays --agent against --others in the
// other seats; the summary then covers the candidate seats, the others and the
// candidate's win share.
// Usage: node tools/funnel.ts --agent <spec> [--others <spec>] [--games 28] [--players 4] [--threads 14] [--seed 1] [--out file.json]

import { writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { parseArgs } from "node:util";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { COTTON, INDUSTRY_IDS, MAT, NUM_INDUSTRIES, incomeLevel } from "../src/data.ts";
import { CANAL, type Step, applyStep, legalSteps, newGame, toMove } from "../src/game.ts";
import { seedRng } from "../src/rng.ts";
import { adoptNets, makeAgent, shareNets } from "./agents.ts";

const ERAS = ["canal", "rail"] as const;

interface SeatStats {
	cand: boolean;
	vp: number;
	money: number;
	incomeLevel: number;
	win: number;
	unflipped: number;
	unflippedVp: number;
	// per era
	actions: Record<string, number>[];
	builds: number[][];
	buildVpFace: number[];
	sold: number[][];
	linkVp: number[];
	industryVp: number[];
	// Cotton Mill tiles removed by develops (any kind), level-3+ Cotton Mills built per era,
	// and Cotton Mills left unflipped at the end
	cottonDev: number;
	cottonHi: number[];
	cottonUnflipped: number;
}

function playGame(spec: string, others: string | undefined, players: number, seed: number, index: number): SeatStats[] {
	const candSeat = others ? index % players : -1;
	const agents = Array.from({ length: players }, (_, q) => makeAgent(others && q !== candSeat ? others : spec));
	const rngs = agents.map((_, q) => seedRng(seed * 7 + q + 1));
	const s = newGame(players, seed);
	const st: SeatStats[] = Array.from({ length: players }, (_, q) => ({
		cand: q === candSeat,
		vp: 0,
		money: 0,
		incomeLevel: 0,
		win: 0,
		unflipped: 0,
		unflippedVp: 0,
		actions: ERAS.map(() => ({})),
		builds: ERAS.map(() => new Array(NUM_INDUSTRIES).fill(0)),
		buildVpFace: ERAS.map(() => 0),
		sold: ERAS.map(() => new Array(NUM_INDUSTRIES).fill(0)),
		linkVp: [0, 0],
		industryVp: [0, 0],
		cottonDev: 0,
		cottonHi: [0, 0],
		cottonUnflipped: 0,
	}));
	while (!s.over) {
		const p = toMove(s);
		const legal = legalSteps(s);
		const step = (legal.length > 1 ? (agents[p] as ReturnType<typeof makeAgent>).choose(s, rngs[p] as ReturnType<typeof seedRng>) : legal[0]) as Step;
		const e = s.era === CANAL ? 0 : 1;
		const seat = st[p] as SeatStats;
		const acts = seat.actions[e] as Record<string, number>;
		// count a compound action once; its follow-ups (link2, develop2, sell2) separately
		acts[step.a] = (acts[step.a] ?? 0) + 1;
		if ((step.a === "develop" || step.a === "develop2" || step.a === "freeDev") && step.ind === COTTON) {
			seat.cottonDev++;
		}
		if (step.a === "build") {
			const tile = (MAT[step.ind] as readonly { vp: number; level: number }[])[(s.players[p] as { mat: number[] }).mat[step.ind] as number];
			if (step.ind === COTTON && (tile?.level ?? 0) >= 3) {
				seat.cottonHi[e] = (seat.cottonHi[e] as number) + 1;
			}
			const b = seat.builds[e] as number[];
			b[step.ind] = (b[step.ind] as number) + 1;
			seat.buildVpFace[e] = (seat.buildVpFace[e] as number) + (tile?.vp ?? 0);
		}
		if (step.a === "sell" || step.a === "sell2") {
			const t = s.slots[step.slot];
			if (t) {
				const sold = seat.sold[e] as number[];
				sold[t.type] = (sold[t.type] as number) + 1;
			}
		}
		applyStep(s, step);
	}
	const r = s.result as NonNullable<typeof s.result>;
	for (let p = 0; p < players; p++) {
		const seat = st[p] as SeatStats;
		seat.vp = r.vp[p] as number;
		seat.money = r.money[p] as number;
		seat.incomeLevel = incomeLevel((s.players[p] as { incomeSpace: number }).incomeSpace);
		seat.win = r.shares[p] as number;
		for (const sc of s.eraScores) {
			seat.linkVp[sc.era] = sc.link[p] as number;
			seat.industryVp[sc.era] = sc.industry[p] as number;
		}
	}
	for (const t of s.slots) {
		if (t && !t.flipped) {
			const seat = st[t.owner] as SeatStats;
			seat.unflipped++;
			if (t.type === COTTON) {
				seat.cottonUnflipped++;
			}
			seat.unflippedVp += (MAT[t.type] as readonly { level: number; vp: number }[]).find((x) => x.level === t.level)?.vp ?? 0;
		}
	}
	return st;
}

function summarize(all: SeatStats[], players: number) {
	const n = all.length;
	const mean = (f: (x: SeatStats) => number) => +(all.reduce((a, x) => a + f(x), 0) / n).toFixed(2);
	const actionNames = [...new Set(all.flatMap((x) => x.actions.flatMap((a) => Object.keys(a))))].sort();
	const winners = all.filter((x) => x.win > 0);
	const shareSd = Math.sqrt(all.reduce((a, x) => a + (x.win - mean((y) => y.win)) ** 2, 0) / Math.max(1, n - 1));
	const developedCotton = all.filter((x) => nextLevelAfter(x.cottonDev) >= 3);
	return {
		seats: n,
		winShare: mean((x) => x.win),
		winShareCi95: +((1.96 * shareSd) / Math.sqrt(n)).toFixed(3),
		baseline: 1 / players,
		vp: mean((x) => x.vp),
		vpWinners: +(winners.reduce((a, x) => a + x.vp, 0) / Math.max(1, winners.length)).toFixed(1),
		vpMax: Math.max(...all.map((x) => x.vp)),
		share150: +(all.filter((x) => x.vp >= 150).length / n).toFixed(3),
		moneyLeft: mean((x) => x.money),
		incomeLevel: mean((x) => x.incomeLevel),
		unflipped: mean((x) => x.unflipped),
		unflippedVpFace: mean((x) => x.unflippedVp),
		cotton: {
			developed: mean((x) => x.cottonDev),
			// seats that developed past levels 1-2 (5 tiles) at all
			reachedLevel3: +(developedCotton.length / n).toFixed(3),
			hiBuiltCanal: mean((x) => x.cottonHi[0] as number),
			hiBuiltRail: mean((x) => x.cottonHi[1] as number),
			// of the seats that reached level 3: none of it ever built (the plan failed)
			reachedButNoneBuilt: +(developedCotton.filter((x) => (x.cottonHi[0] as number) + (x.cottonHi[1] as number) === 0).length / Math.max(1, developedCotton.length)).toFixed(3),
			unflippedAtEnd: mean((x) => x.cottonUnflipped),
		},
		vpSplit: {
			canalLink: mean((x) => x.linkVp[0] as number),
			canalIndustry: mean((x) => x.industryVp[0] as number),
			railLink: mean((x) => x.linkVp[1] as number),
			railIndustry: mean((x) => x.industryVp[1] as number),
			banked: mean((x) => x.vp - x.linkVp.reduce((a, b) => a + b, 0) - x.industryVp.reduce((a, b) => a + b, 0)),
		},
		actions: Object.fromEntries(
			ERAS.map((era, e) => [era, Object.fromEntries(actionNames.map((a) => [a, mean((x) => (x.actions[e] as Record<string, number>)[a] ?? 0)]))]),
		),
		builds: Object.fromEntries(
			ERAS.map((era, e) => [era, Object.fromEntries(INDUSTRY_IDS.map((id, i) => [id, mean((x) => (x.builds[e] as number[])[i] as number)]))]),
		),
		buildVpFace: Object.fromEntries(ERAS.map((era, e) => [era, mean((x) => x.buildVpFace[e] as number)])),
		sold: Object.fromEntries(
			ERAS.map((era, e) => [era, Object.fromEntries(INDUSTRY_IDS.map((id, i) => [id, mean((x) => (x.sold[e] as number[])[i] as number)]))]),
		),
	};
}

// level of the next Cotton Mill once `removed` tiles are gone from the stack
function nextLevelAfter(removed: number): number {
	return (MAT[COTTON] as readonly { level: number }[])[removed]?.level ?? 99;
}

if (!isMainThread) {
	const { spec, others, players, games, nets } = workerData as {
		spec: string;
		others: string | undefined;
		players: number;
		games: { seed: number; index: number }[];
		nets: ReturnType<typeof shareNets>;
	};
	adoptNets(nets);
	for (const g of games) {
		parentPort?.postMessage(playGame(spec, others, players, g.seed, g.index));
	}
} else {
	const { values } = parseArgs({
		options: {
			agent: { type: "string" },
			others: { type: "string" },
			games: { type: "string", default: "28" },
			players: { type: "string", default: "4" },
			threads: { type: "string", default: String(availableParallelism()) },
			seed: { type: "string", default: "1" },
			out: { type: "string" },
		},
	});
	if (!values.agent) {
		throw new Error("--agent <spec> is required");
	}
	const spec = values.agent;
	const others = values.others;
	const players = Number(values.players);
	const count = Number(values.games);
	const games = Array.from({ length: count }, (_, index) => ({ seed: Number(values.seed) * 100_000 + index, index }));
	const threads = Math.min(Number(values.threads), count);
	const nets = shareNets([spec, others]);
	const all: SeatStats[] = [];
	const t0 = performance.now();
	await Promise.all(
		Array.from({ length: threads }, (_, w) => {
			return new Promise<void>((resolve, reject) => {
				const worker = new Worker(new URL(import.meta.url), {
					workerData: { spec, others, players, games: games.filter((_, i) => i % threads === w), nets },
				});
				worker.on("message", (m: SeatStats[]) => {
					all.push(...m);
					process.stdout.write(".");
				});
				worker.on("error", reject);
				worker.on("exit", () => resolve());
			});
		}),
	);
	process.stdout.write("\n");

	const summary = others
		? {
				agent: spec,
				others,
				games: all.length / players,
				candidate: summarize(all.filter((x) => x.cand), players),
				opponents: summarize(all.filter((x) => !x.cand), players),
				minutes: +((performance.now() - t0) / 60000).toFixed(1),
			}
		: { agent: spec, games: all.length / players, ...summarize(all, players), minutes: +((performance.now() - t0) / 60000).toFixed(1) };
	console.log(JSON.stringify(summary, null, 1));
	if (values.out) {
		writeFileSync(values.out, JSON.stringify({ summary, seats: all }));
	}
}
