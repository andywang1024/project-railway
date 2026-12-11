// Arena: one candidate agent against opponents, candidate seat rotated every game.
// Reports the candidate's win share per game (ties split) with a 95% confidence interval;
// the baseline is 1/players. Resumable: chunks of games are saved under out/arena/<tag>/.
// Usage: node tools/arena.ts --candidate heuristic --opponents random [--games 400]
//        (several opponents: "a;b;c", or "a,b,c" without options) [--players 4] [--threads 16] [--seed 1] [--tag name] [--quick]
//        [--gpu PORT --parallel 64]   (networks evaluated in batches by ai/infer_server.py; the
//        games are the same, up to the GPU's rounding, but msPerDecision is then wall time)
//        [--chunk 25] (games per saved chunk; smaller chunks spread few slow games over more threads)

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { parseArgs } from "node:util";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import type { Evaluation } from "../src/ai/az.ts";
import { adoptNets, makeAgent, shareNets } from "./agents.ts";
import { type EvalRequest, GpuClient, type Player, Players, choose, runBatched } from "./gpu.ts";
import { type Step, applyStep, legalSteps, newGame, toMove } from "../src/game.ts";
import { type RngState, seedRng } from "../src/rng.ts";

const DEFAULT_CHUNK = 25;

interface GameRecord {
	seed: number;
	seat: number;
	shares: number[];
	vp: number[];
	steps: number;
	ms: number;
	candidateMs: number;
	decisions: number;
}

interface Job {
	chunk: number;
	candidate: string;
	opponents: string[];
	players: number;
	seed: number;
	size: number;
}

function playChunk(job: Job): GameRecord[] {
	const out: GameRecord[] = [];
	for (let g = 0; g < job.size; g++) {
		const index = job.chunk * job.size + g;
		const seed = job.seed * 1_000_000 + index;
		const seat = index % job.players;
		const agents = Array.from({ length: job.players }, (_, q) =>
			makeAgent(q === seat ? job.candidate : (job.opponents[(q - (q > seat ? 1 : 0)) % job.opponents.length] as string)),
		);
		const rngs = agents.map((_, q) => seedRng(seed * 7 + q + 1));
		const s = newGame(job.players, seed);
		const t0 = performance.now();
		let steps = 0;
		let candidateMs = 0;
		let decisions = 0;
		while (!s.over) {
			const p = toMove(s);
			const legal = legalSteps(s);
			let step = legal[0];
			if (legal.length > 1) {
				const t = performance.now();
				step = (agents[p] as ReturnType<typeof makeAgent>).choose(s, rngs[p] as ReturnType<typeof seedRng>);
				if (p === seat) {
					candidateMs += performance.now() - t;
					decisions++;
				}
			}
			applyStep(s, step as NonNullable<typeof step>);
			if (++steps > 4000) {
				throw new Error(`game ${seed} too long`);
			}
		}
		out.push({
			seed,
			seat,
			shares: s.result?.shares ?? [],
			vp: s.result?.vp ?? [],
			steps,
			ms: performance.now() - t0,
			candidateMs,
			decisions,
		});
	}
	return out;
}

// Game `index` with every seat's network evaluated by the driver (GPU mode). The time
// fields are wall time shared with the games played alongside.
function* playGame(job: Job, ps: Players, index: number): Generator<EvalRequest, GameRecord, Evaluation> {
	const seed = job.seed * 1_000_000 + index;
	const seat = index % job.players;
	const agents = Array.from({ length: job.players }, (_, q) =>
		ps.player(q === seat ? job.candidate : (job.opponents[(q - (q > seat ? 1 : 0)) % job.opponents.length] as string)),
	);
	const rngs = agents.map((_, q) => seedRng(seed * 7 + q + 1));
	const s = newGame(job.players, seed);
	const t0 = performance.now();
	let steps = 0;
	let candidateMs = 0;
	let decisions = 0;
	while (!s.over) {
		const p = toMove(s);
		const legal = legalSteps(s);
		let step = legal[0] as Step;
		if (legal.length > 1) {
			const t = performance.now();
			step = yield* choose(agents[p] as Player, s, rngs[p] as RngState);
			if (p === seat) {
				candidateMs += performance.now() - t;
				decisions++;
			}
		}
		applyStep(s, step);
		if (++steps > 4000) {
			throw new Error(`game ${seed} too long`);
		}
	}
	return { seed, seat, shares: s.result?.shares ?? [], vp: s.result?.vp ?? [], steps, ms: performance.now() - t0, candidateMs, decisions };
}

async function playChunksBatched(jobs: Job[], port: number, parallel: number): Promise<void> {
	if (jobs.length === 0) {
		return;
	}
	// every job names the same agents: a network's index is the same in all
	const ps = new Players();
	for (const spec of [(jobs[0] as Job).candidate, ...(jobs[0] as Job).opponents]) {
		ps.player(spec);
	}
	const client = await GpuClient.open(port, ps.nets);
	const results = jobs.map((job) => ({ left: job.size, games: new Array<GameRecord>(job.size) }));
	const queue = jobs.flatMap((job, j) => Array.from({ length: job.size }, (_, g) => ({ j, g })));
	let at = 0;
	await runBatched(
		client,
		() => {
			const t = queue[at++];
			if (!t) {
				return null;
			}
			return (function* () {
				const job = jobs[t.j] as Job;
				const res = results[t.j] as (typeof results)[number];
				res.games[t.g] = yield* playGame(job, ps, job.chunk * job.size + t.g);
				if (--res.left === 0) {
					parentPort?.postMessage({ chunk: job.chunk, games: res.games });
				}
			})();
		},
		parallel,
	);
	client.close();
}

if (!isMainThread) {
	const { jobs, nets, gpu, parallel } = workerData as { jobs: Job[]; nets: ReturnType<typeof shareNets>; gpu: number | null; parallel: number };
	if (gpu) {
		await playChunksBatched(jobs, gpu, parallel);
	} else {
		adoptNets(nets);
		for (const job of jobs) {
			parentPort?.postMessage({ chunk: job.chunk, games: playChunk(job) });
		}
	}
} else {
	const { values } = parseArgs({
		options: {
			candidate: { type: "string", default: "heuristic" },
			opponents: { type: "string", default: "random" },
			games: { type: "string", default: "400" },
			players: { type: "string", default: "4" },
			threads: { type: "string", default: String(availableParallelism()) },
			seed: { type: "string", default: "1" },
			tag: { type: "string" },
			gpu: { type: "string" },
			parallel: { type: "string", default: "64" },
			chunk: { type: "string", default: String(DEFAULT_CHUNK) },
			quick: { type: "boolean", default: false },
		},
	});
	const players = Number(values.players);
	const CHUNK = Number(values.chunk);
	const games = Math.max(CHUNK, Math.round(Number(values.games) / (values.quick ? 10 : 1)));
	// several opponents are separated by ";" (or by "," when no agent has options)
	const opponents = (values.opponents as string).split((values.opponents as string).includes(":") ? ";" : ",");
	const tag = values.tag ?? `${values.candidate}-vs-${values.opponents}-p${players}-s${values.seed}`.replace(/[^\w.=-]+/g, "_");
	const dir = new URL(`../out/arena/${tag}/`, import.meta.url);
	mkdirSync(dir, { recursive: true });
	const file = (c: number) => new URL(`chunk-${String(c).padStart(4, "0")}.json`, dir);
	const nChunks = Math.ceil(games / CHUNK);
	const todo: Job[] = [];
	for (let c = 0; c < nChunks; c++) {
		if (!existsSync(file(c))) {
			todo.push({ chunk: c, candidate: values.candidate as string, opponents, players, seed: Number(values.seed), size: CHUNK });
		}
	}
	const threads = Math.max(1, Math.min(Number(values.threads), todo.length));
	console.log(`arena ${tag}: ${nChunks * CHUNK} games, ${nChunks - todo.length} chunks done, ${threads} threads`);
	const t0 = performance.now();
	if (todo.length > 0) {
		const gpu = values.gpu ? Number(values.gpu) : null;
		const nets = gpu ? {} : shareNets([values.candidate as string, ...opponents]);
		await Promise.all(
			Array.from({ length: threads }, (_, w) => {
				const mine = todo.filter((_, i) => i % threads === w);
				return new Promise<void>((resolve, reject) => {
					const worker = new Worker(new URL(import.meta.url), { workerData: { jobs: mine, nets, gpu, parallel: Number(values.parallel) } });
					worker.on("message", (m: { chunk: number; games: GameRecord[] }) => {
						writeFileSync(file(m.chunk), JSON.stringify(m.games));
						process.stdout.write(".");
					});
					worker.on("error", reject);
					worker.on("exit", () => resolve());
				});
			}),
		);
		process.stdout.write("\n");
	}
	const all: GameRecord[] = [];
	for (let c = 0; c < nChunks; c++) {
		all.push(...(JSON.parse(readFileSync(file(c), "utf8")) as GameRecord[]));
	}
	const share = all.map((g) => g.shares[g.seat] as number);
	const n = share.length;
	const mean = share.reduce((a, b) => a + b, 0) / n;
	const sd = Math.sqrt(share.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, n - 1));
	const ci = (1.96 * sd) / Math.sqrt(n);
	const candVp = all.reduce((a, g) => a + (g.vp[g.seat] as number), 0) / n;
	const oppVp = all.reduce((a, g) => a + (g.vp.reduce((x, y) => x + y, 0) - (g.vp[g.seat] as number)) / (players - 1), 0) / n;
	// VP margin of the candidate over the table average: steadier than the share, since a
	// game's share flips on a point or two
	const margin = all.map((g) => (g.vp[g.seat] as number) - g.vp.reduce((x, y) => x + y, 0) / players);
	const marginMean = margin.reduce((a, b) => a + b, 0) / n;
	const marginSd = Math.sqrt(margin.reduce((a, b) => a + (b - marginMean) ** 2, 0) / Math.max(1, n - 1));
	const decisions = all.reduce((a, g) => a + g.decisions, 0);
	const candMs = all.reduce((a, g) => a + g.candidateMs, 0);
	const bySeat = Array.from({ length: players }, (_, k) => {
		const gs = all.filter((g) => g.seat === k);
		return +(gs.reduce((a, g) => a + (g.shares[g.seat] as number), 0) / Math.max(1, gs.length)).toFixed(3);
	});
	const baseline = 1 / players;
	const verdict = mean - ci > baseline ? "significantly above baseline" : mean + ci < baseline ? "significantly below baseline" : "not significant";
	const summary = {
		tag,
		candidate: values.candidate,
		opponents,
		games: n,
		share: +mean.toFixed(4),
		ci95: +ci.toFixed(4),
		baseline,
		verdict,
		candidateVp: +candVp.toFixed(1),
		opponentVp: +oppVp.toFixed(1),
		margin: +marginMean.toFixed(2),
		marginCi95: +((1.96 * marginSd) / Math.sqrt(n)).toFixed(2),
		shareBySeatIndex: bySeat,
		msPerDecision: +(candMs / Math.max(1, decisions)).toFixed(2),
		secPerGame: +(all.reduce((a, g) => a + g.ms, 0) / n / 1000).toFixed(2),
		wallSeconds: +((performance.now() - t0) / 1000).toFixed(1),
	};
	console.log(JSON.stringify(summary, null, 1));
	writeFileSync(new URL("summary.json", dir), JSON.stringify(summary, null, 1));
}
