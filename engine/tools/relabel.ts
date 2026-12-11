// Search-to-learning test data: one frozen network plays self-play games (every seat, moves
// by the fast search as in self-play, the first --temp-moves sampled by visits); at a random
// share of its decisions (--label-prob) the same position is searched several ways and each
// search is recorded in its own record set, so the sets hold the same positions in the same
// order and differ only in their policy targets (and q):
//   a200n  --sims-a with root noise (the self-play training label)
//   c200   --sims-a without noise
//   b800   --sims-b without noise (the deeper teacher)
// and, on a further share (--repeat-prob) of the labelled positions, two more searches of
// each kind for the teacher's own run-to-run noise: r200a/r200b (--sims-a, no noise) and
// r800a/r800b (--sims-b). At labelled positions the game moves by the a200n search, as in
// self-play. Value targets are the game outcome, as always.
// Usage: node tools/relabel.ts --w weights.json --games 800 --out DIR --gpu PORT
//        [--sims-a 200] [--sims-b 800] [--fast 50] [--c 0.5] [--noise 10] [--label-prob 0.15]
//        [--repeat-prob 0.2] [--temp-moves 20] [--seed 1] [--threads 15] [--chunk 10] [--parallel 64]
// Resumable by chunk like selfplay.ts.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import type { Evaluation } from "../src/ai/az.ts";
import { netExt } from "./agents.ts";
import { type EvalRequest, GpuClient, type Player, Players, runBatched, search } from "./gpu.ts";
import { type Step, applyStep, legalSteps, newGame, toMove } from "../src/game.ts";
import { type RngState, nextU32, seedRng } from "../src/rng.ts";
import { RecordWriter } from "./records.ts";

const SETS = ["a200n", "c200", "b800", "r200a", "r200b", "r800a", "r800b"] as const;
type SetName = (typeof SETS)[number];

interface Job {
	chunk: number;
	chunkSize: number;
	seed: number;
	w: string;
	simsA: number;
	simsB: number;
	fast: number;
	c: number;
	noise: number;
	labelProb: number;
	repeatProb: number;
	tempMoves: number;
}

interface GameStat {
	seed: number;
	vp: number[];
	decisions: number;
	labelled: number;
	repeated: number;
	ms: number;
}

const uniform = (rng: RngState) => nextU32(rng) / 4294967296;

function sampleByVisits(steps: Step[], visits: number[], rng: RngState): Step {
	const total = visits.reduce((a, b) => a + b, 0);
	let r = uniform(rng) * total;
	for (let i = 0; i < steps.length; i++) {
		r -= visits[i] as number;
		if (r < 0) {
			return steps[i] as Step;
		}
	}
	let last = 0;
	visits.forEach((v, i) => {
		if (v > 0) {
			last = i;
		}
	});
	return steps[last] as Step;
}

interface Seats {
	nets: string[];
	ext: number;
	fast: Player;
	a200n: Player;
	a200: Player;
	b800: Player;
}

function seats(job: Job): Seats {
	const ps = new Players();
	const az = (sims: number, noise: number) => `az:w=${job.w},sims=${sims},c=${job.c}` + (noise > 0 ? `,noise=${noise}` : "");
	const fast = ps.player(az(job.fast, 0));
	const a200n = ps.player(az(job.simsA, job.noise));
	const a200 = ps.player(az(job.simsA, 0));
	const b800 = ps.player(az(job.simsB, 0));
	return { nets: ps.nets, ext: netExt(job.w), fast, a200n, a200, b800 };
}

type Writers = Record<SetName, RecordWriter>;

function* playGame(job: Job, ps: Seats, g: number, wr: Writers): Generator<EvalRequest, GameStat, Evaluation> {
	const seed = job.seed * 1_000_000 + job.chunk * job.chunkSize + g;
	const rng = seedRng(seed * 13 + 5);
	// labelling draws have their own stream, so they do not depend on the searches' use of rng
	const lrng = seedRng(seed * 19 + 7);
	const s = newGame(4, seed);
	const t0 = performance.now();
	let decisions = 0;
	let labelled = 0;
	let repeated = 0;
	while (!s.over) {
		const legal = legalSteps(s);
		if (legal.length === 1) {
			applyStep(s, legal[0] as Step);
			continue;
		}
		const me = toMove(s);
		const label = uniform(lrng) < job.labelProb;
		const info = yield* search(label ? ps.a200n : ps.fast, s, rng);
		if (!info) {
			throw new Error("the network agent reported no search");
		}
		if (label) {
			const c = (yield* search(ps.a200, s, rng)) as NonNullable<typeof info>;
			const b = (yield* search(ps.b800, s, rng)) as NonNullable<typeof info>;
			wr.a200n.add(s, me, info.steps, info.visits, info.rootValue);
			wr.c200.add(s, me, c.steps, c.visits, c.rootValue);
			wr.b800.add(s, me, b.steps, b.visits, b.rootValue);
			labelled++;
			if (uniform(lrng) < job.repeatProb) {
				const c2 = (yield* search(ps.a200, s, rng)) as NonNullable<typeof info>;
				const b2 = (yield* search(ps.b800, s, rng)) as NonNullable<typeof info>;
				wr.r200a.add(s, me, c.steps, c.visits, c.rootValue);
				wr.r200b.add(s, me, c2.steps, c2.visits, c2.rootValue);
				wr.r800a.add(s, me, b.steps, b.visits, b.rootValue);
				wr.r800b.add(s, me, b2.steps, b2.visits, b2.rootValue);
				repeated++;
			}
		}
		applyStep(s, decisions < job.tempMoves ? sampleByVisits(info.steps, info.visits, rng) : info.step);
		decisions++;
	}
	for (const name of SETS) {
		wr[name].finishGame(s, seed);
	}
	const r = s.result as NonNullable<typeof s.result>;
	return { seed, vp: r.vp, decisions, labelled, repeated, ms: Math.round(performance.now() - t0) };
}

const newWriters = (ext: number): Writers => Object.fromEntries(SETS.map((n) => [n, new RecordWriter(ext)])) as Writers;

async function playChunksBatched(jobs: Job[], port: number, parallel: number, report: (chunk: number, buffers: Record<SetName, Buffer>, stats: GameStat[]) => void): Promise<void> {
	if (jobs.length === 0) {
		return;
	}
	const ps = jobs.map(seats);
	const client = await GpuClient.open(port, (ps[0] as Seats).nets);
	const results = jobs.map((job) => ({ left: job.chunkSize, games: new Array<{ wr: Writers; stat: GameStat }>(job.chunkSize) }));
	const queue = jobs.flatMap((job, j) => Array.from({ length: job.chunkSize }, (_, g) => ({ j, g })));
	let at = 0;
	await runBatched(
		client,
		() => {
			const t = queue[at++];
			if (!t) {
				return null;
			}
			return (function* () {
				const sp = ps[t.j] as Seats;
				const wr = newWriters(sp.ext);
				const stat = yield* playGame(jobs[t.j] as Job, sp, t.g, wr);
				const res = results[t.j] as (typeof results)[number];
				res.games[t.g] = { wr, stat };
				if (--res.left === 0) {
					const all = newWriters(sp.ext);
					// games in index order, so every set lists the positions in the same order
					res.games.forEach((x) => SETS.forEach((n) => all[n].absorb(x.wr[n])));
					const buffers = Object.fromEntries(SETS.map((n) => [n, all[n].toBuffer()])) as Record<SetName, Buffer>;
					report((jobs[t.j] as Job).chunk, buffers, res.games.map((x) => x.stat));
				}
			})();
		},
		parallel,
	);
	client.close();
}

if (!isMainThread) {
	const { jobs, gpu, parallel } = workerData as { jobs: Job[]; gpu: number; parallel: number };
	await playChunksBatched(jobs, gpu, parallel, (chunk, buffers, stats) => parentPort?.postMessage({ chunk, buffers, stats }));
} else {
	const { values } = parseArgs({
		options: {
			w: { type: "string" },
			games: { type: "string", default: "800" },
			out: { type: "string" },
			gpu: { type: "string" },
			"sims-a": { type: "string", default: "200" },
			"sims-b": { type: "string", default: "800" },
			fast: { type: "string", default: "50" },
			c: { type: "string", default: "0.5" },
			noise: { type: "string", default: "10" },
			"label-prob": { type: "string", default: "0.15" },
			"repeat-prob": { type: "string", default: "0.2" },
			"temp-moves": { type: "string", default: "20" },
			seed: { type: "string", default: "1" },
			threads: { type: "string", default: "15" },
			chunk: { type: "string", default: "10" },
			parallel: { type: "string", default: "64" },
		},
	});
	if (!values.out || !values.w || !values.gpu) {
		throw new Error("--w, --out and --gpu are required");
	}
	const out = values.out;
	for (const n of SETS) {
		mkdirSync(join(out, n), { recursive: true });
	}
	const chunkSize = Number(values.chunk);
	const nChunks = Math.ceil(Number(values.games) / chunkSize);
	const file = (set: string, c: number, ext: string) => join(out, set, `chunk-${String(c).padStart(4, "0")}.${ext}`);
	const stats = (c: number) => join(out, `stats-${String(c).padStart(4, "0")}.json`);
	const todo: Job[] = [];
	for (let c = 0; c < nChunks; c++) {
		if (!existsSync(stats(c))) {
			todo.push({
				chunk: c,
				chunkSize,
				seed: Number(values.seed),
				w: values.w,
				simsA: Number(values["sims-a"]),
				simsB: Number(values["sims-b"]),
				fast: Number(values.fast),
				c: Number(values.c),
				noise: Number(values.noise),
				labelProb: Number(values["label-prob"]),
				repeatProb: Number(values["repeat-prob"]),
				tempMoves: Number(values["temp-moves"]),
			});
		}
	}
	const threads = Math.max(1, Math.min(Number(values.threads), todo.length));
	console.log(`relabel ${values.w} -> ${out}: ${nChunks * chunkSize} games, ${nChunks - todo.length} chunks done, ${threads} threads`);
	const t0 = performance.now();
	let finished = 0;
	await Promise.all(
		Array.from({ length: threads }, (_, w) => {
			const mine = todo.filter((_, i) => i % threads === w);
			return new Promise<void>((resolve, reject) => {
				const worker = new Worker(new URL(import.meta.url), { workerData: { jobs: mine, gpu: Number(values.gpu), parallel: Number(values.parallel) } });
				worker.on("message", (m: { chunk: number; buffers: Record<SetName, Uint8Array>; stats: GameStat[] }) => {
					// ai/records.py reads a chunk's .bin only next to its .json
					for (const n of SETS) {
						writeFileSync(file(n, m.chunk, "bin"), m.buffers[n]);
						writeFileSync(file(n, m.chunk, "json"), JSON.stringify(m.stats));
					}
					// the stats file marks the chunk as done, so write it last
					writeFileSync(stats(m.chunk), JSON.stringify(m.stats));
					finished++;
					const min = (performance.now() - t0) / 60000;
					process.stdout.write(`\r${finished}/${todo.length} chunks, ${((finished * chunkSize) / min).toFixed(1)} games/min   `);
				});
				worker.on("error", reject);
				worker.on("exit", () => resolve());
			});
		}),
	);
	process.stdout.write("\n");
	const all: GameStat[] = [];
	for (let c = 0; c < nChunks; c++) {
		all.push(...(JSON.parse(readFileSync(stats(c), "utf8")) as GameStat[]));
	}
	const meta = {
		w: values.w,
		games: all.length,
		labelled: all.reduce((a, g) => a + g.labelled, 0),
		repeated: all.reduce((a, g) => a + g.repeated, 0),
		decisionsPerGame: +(all.reduce((a, g) => a + g.decisions, 0) / all.length).toFixed(1),
		wallSeconds: +((performance.now() - t0) / 1000).toFixed(1),
		options: values,
	};
	writeFileSync(join(out, "meta.json"), JSON.stringify(meta, null, 1));
	console.log(JSON.stringify(meta, null, 1));
}
