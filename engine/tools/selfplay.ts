// Self-play data for training: every seat is played by the same searching agent and its
// root visit counts are recorded (format in tools/records.ts).
// Usage: node tools/selfplay.ts --agent "mcts:sims=200" --games 2000 --out DIR
//        [--fast-agent SPEC --full-prob 0.25] [--temp-moves 20] [--seed 100]
//        [--players 4] [--threads 16] [--chunk 10] [--quick]
// Playout-cap randomization: with --fast-agent, a decision gets the full search (and is
// recorded) with probability --full-prob; otherwise the cheap search only moves the game on.
// With --fast-record p, a fast decision is also recorded with probability p, as a
// value-only sample (no policy target: nLegal 0), so the value head sees more positions per
// game; the draw uses its own random stream, so the games are the same as without it.
// The first --temp-moves decisions of a game are sampled in proportion to the visits, the
// rest take the search's choice. Resumable: finished chunks are skipped; meta.json is
// written when all chunks exist.
// League: with --league "specA;specB" --league-prob p, a game is, with probability p, a
// league game: one or two random seats are played by agents drawn from the league (past
// champions, heuristic-mcts). Their moves are not recorded; they keep the network from
// only learning to beat itself.
// v6: --league-seats k fixes the number of league seats (default: one or two at random; 3 for
// exploiter runs: one recorded seat against three copies of a frozen network), and
// --league-weights "w1;w2;..." draws each league seat's agent in proportion to these weights
// (default: uniform; loop.py sets them by PFSP). meta.json reports, per league agent, its
// games and the per-seat win share of its seats and of the network's seats in those games.
// When the recorded agent has a style bonus (az ...,bonus=..., src/ai/style.ts), the value
// targets are the variant's result.
// GPU: with --gpu PORT (ai/infer_server.py listening there) each thread plays --parallel
// games side by side and the networks are evaluated in batches on the GPU (a game's ms is
// then wall time shared with the other games).

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import type { Agent } from "../src/ai/agents.ts";
import type { Evaluation } from "../src/ai/az.ts";
import { adoptNets, azSpec, netExt, shareNets } from "./agents.ts";
import { type EvalRequest, GpuClient, type Player, Players, choose, runBatched, runLocally, search } from "./gpu.ts";
import { type Step, applyStep, legalSteps, newGame, toMove } from "../src/game.ts";
import { type RngState, nextU32, seedRng } from "../src/rng.ts";
import { RecordWriter } from "./records.ts";
import { type StyleBonus, styledResult } from "../src/ai/style.ts";

interface Job {
	chunk: number;
	agent: string;
	fastAgent: string | null;
	fullProb: number;
	fastRecord: number;
	tempMoves: number;
	players: number;
	seed: number;
	chunkSize: number;
	league: string[];
	leagueProb: number;
	// 0: one or two seats at random
	leagueSeats: number;
	// sampling weights of the league agents (null: uniform)
	leagueWeights: number[] | null;
}

interface GameStat {
	seed: number;
	vp: number[];
	shares: number[];
	decisions: number;
	samples: number;
	valueSamples: number;
	ms: number;
	// seat -> league agent spec, for league games
	league?: Record<number, string>;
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
	// rounding: fall back to the last visited step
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
	// records in the extended observation layout (the recorded network's)
	ext: number;
	full: Player;
	fast: Player | null;
	league: Player[];
	// the recorded agent's style bonus: its value targets are the variant's result
	bonus: StyleBonus | null;
}

function seats(job: Job): Seats {
	const ps = new Players();
	const full = ps.player(job.agent);
	if ("agent" in full && !full.agent.search) {
		throw new Error(`${job.agent} does not report its search`);
	}
	const az = azSpec(job.agent);
	return {
		nets: ps.nets,
		ext: az ? netExt(az.w) : 0,
		full,
		fast: job.fastAgent ? ps.player(job.fastAgent) : null,
		league: job.league.map((spec) => ps.player(spec)),
		bonus: az?.opt.bonus ?? null,
	};
}

// Index of a league agent for a uniform draw u in [0, 1).
function leagueIndex(job: Job, u: number): number {
	const w = job.leagueWeights;
	if (!w) {
		return Math.floor(u * job.league.length);
	}
	let r = u * w.reduce((a, b) => a + b, 0);
	for (let i = 0; i < w.length; i++) {
		r -= w[i] as number;
		if (r < 0) {
			return i;
		}
	}
	return w.length - 1;
}

// Game g of the job; its decisions go to `writer`.
function* playGame(job: Job, ps: Seats, g: number, writer: RecordWriter): Generator<EvalRequest, GameStat, Evaluation> {
	const seed = job.seed * 1_000_000 + job.chunk * job.chunkSize + g;
	const rng = seedRng(seed * 13 + 5);
	const vrng = seedRng(seed * 17 + 3);
	const s = newGame(job.players, seed);
	const t0 = performance.now();
	const before = writer.samples;
	let decisions = 0;
	let valueSamples = 0;
	const seatAgent = new Map<number, number>();
	if (ps.league.length > 0 && uniform(rng) < job.leagueProb) {
		const seats = Array.from({ length: job.players }, (_, q) => q);
		const k = job.leagueSeats > 0 ? Math.min(job.leagueSeats, job.players - 1) : uniform(rng) < 0.5 ? 1 : 2;
		for (let i = 0; i < k; i++) {
			const [q] = seats.splice(Math.floor(uniform(rng) * seats.length), 1);
			seatAgent.set(q as number, leagueIndex(job, uniform(rng)));
		}
	}
	while (!s.over) {
		const legal = legalSteps(s);
		if (legal.length === 1) {
			applyStep(s, legal[0] as Step);
			continue;
		}
		const me = toMove(s);
		const la = seatAgent.get(me);
		if (la !== undefined) {
			applyStep(s, yield* choose(ps.league[la] as Player, s, rng));
			decisions++;
			continue;
		}
		const record = !ps.fast || uniform(rng) < job.fullProb;
		const player = (record ? ps.full : ps.fast) as Player;
		const info = yield* search(player, s, rng);
		let step: Step;
		if (info) {
			if (record) {
				writer.add(s, me, info.steps, info.visits, info.rootValue);
			} else if (job.fastRecord > 0 && uniform(vrng) < job.fastRecord) {
				writer.addValueOnly(s, me, info.rootValue);
				valueSamples++;
			}
			step = decisions < job.tempMoves ? sampleByVisits(info.steps, info.visits, rng) : info.step;
		} else {
			step = (player as { agent: Agent }).agent.choose(s, rng);
		}
		applyStep(s, step);
		decisions++;
	}
	writer.finishGame(s, seed, ps.bonus ? styledResult(s, ps.bonus) : undefined);
	const r = s.result as NonNullable<typeof s.result>;
	const league = seatAgent.size > 0 ? Object.fromEntries([...seatAgent].map(([q, i]) => [q, job.league[i] as string])) : undefined;
	return { seed, vp: r.vp, shares: r.shares, decisions, samples: writer.samples - before, valueSamples, ms: Math.round(performance.now() - t0), league };
}

// One game after the other, the networks evaluated on this thread.
function playChunk(job: Job): { buffer: Buffer; stats: GameStat[] } {
	const ps = seats(job);
	const writer = new RecordWriter(ps.ext);
	const stats: GameStat[] = [];
	for (let g = 0; g < job.chunkSize; g++) {
		stats.push(runLocally(ps.nets, playGame(job, ps, g, writer)));
	}
	return { buffer: writer.toBuffer(), stats };
}

// All games of the jobs side by side, the networks evaluated in batches on the GPU; a
// chunk is reported once all its games are over.
async function playChunksBatched(jobs: Job[], port: number, parallel: number, report: (chunk: number, buffer: Buffer, stats: GameStat[]) => void): Promise<void> {
	if (jobs.length === 0) {
		return;
	}
	// every job names the same agents, so the network list is the same for all
	const ps = jobs.map(seats);
	const client = await GpuClient.open(port, (ps[0] as Seats).nets);
	const results = jobs.map((job) => ({ left: job.chunkSize, games: new Array<{ writer: RecordWriter; stat: GameStat }>(job.chunkSize) }));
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
				const writer = new RecordWriter(sp.ext);
				const stat = yield* playGame(jobs[t.j] as Job, ps[t.j] as Seats, t.g, writer);
				const res = results[t.j] as (typeof results)[number];
				res.games[t.g] = { writer, stat };
				if (--res.left === 0) {
					const all = new RecordWriter(sp.ext);
					res.games.forEach((x) => all.absorb(x.writer));
					report((jobs[t.j] as Job).chunk, all.toBuffer(), res.games.map((x) => x.stat));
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
		await playChunksBatched(jobs, gpu, parallel, (chunk, buffer, stats) => parentPort?.postMessage({ chunk, buffer, stats }));
	} else {
		adoptNets(nets);
		for (const job of jobs) {
			const { buffer, stats } = playChunk(job);
			parentPort?.postMessage({ chunk: job.chunk, buffer, stats });
		}
	}
} else {
	const { values } = parseArgs({
		options: {
			agent: { type: "string", default: "mcts:sims=200" },
			"fast-agent": { type: "string" },
			"full-prob": { type: "string", default: "0.25" },
			"fast-record": { type: "string", default: "0" },
			"temp-moves": { type: "string", default: "20" },
			games: { type: "string", default: "100" },
			out: { type: "string" },
			seed: { type: "string", default: "100" },
			players: { type: "string", default: "4" },
			threads: { type: "string", default: String(availableParallelism()) },
			chunk: { type: "string", default: "10" },
			league: { type: "string", default: "" },
			"league-prob": { type: "string", default: "0" },
			"league-seats": { type: "string", default: "0" },
			"league-weights": { type: "string", default: "" },
			gpu: { type: "string" },
			parallel: { type: "string", default: "64" },
			quick: { type: "boolean", default: false },
		},
	});
	if (!values.out) {
		throw new Error("--out is required");
	}
	const out = values.out;
	mkdirSync(out, { recursive: true });
	const chunkSize = Number(values.chunk);
	const games = Math.max(chunkSize, Math.round(Number(values.games) / (values.quick ? 10 : 1)));
	const nChunks = Math.ceil(games / chunkSize);
	const file = (c: number, ext: string) => join(out, `chunk-${String(c).padStart(4, "0")}.${ext}`);
	const leagueSpecs = (values.league as string).split(";").filter(Boolean);
	const leagueWeights = (values["league-weights"] as string) ? (values["league-weights"] as string).split(";").map(Number) : null;
	if (leagueWeights && (leagueWeights.length !== leagueSpecs.length || leagueWeights.some((x) => !(x >= 0)) || !leagueWeights.some((x) => x > 0))) {
		throw new Error(`--league-weights needs one weight >= 0 per league agent (${leagueSpecs.length}), not all 0`);
	}
	const todo: Job[] = [];
	for (let c = 0; c < nChunks; c++) {
		if (!existsSync(file(c, "json"))) {
			todo.push({
				chunk: c,
				agent: values.agent as string,
				fastAgent: values["fast-agent"] ?? null,
				fullProb: Number(values["full-prob"]),
				fastRecord: Number(values["fast-record"]),
				tempMoves: Number(values["temp-moves"]),
				players: Number(values.players),
				seed: Number(values.seed),
				chunkSize,
				league: leagueSpecs,
				leagueProb: Number(values["league-prob"]),
				leagueSeats: Number(values["league-seats"]),
				leagueWeights,
			});
		}
	}
	const threads = Math.max(1, Math.min(Number(values.threads), todo.length));
	console.log(`selfplay ${values.agent} -> ${out}: ${nChunks * chunkSize} games, ${nChunks - todo.length} chunks done, ${threads} threads`);
	const t0 = performance.now();
	let finished = 0;
	if (todo.length > 0) {
		const gpu = values.gpu ? Number(values.gpu) : null;
		const nets = gpu ? {} : shareNets([values.agent, values["fast-agent"], ...(values.league as string).split(";")]);
		await Promise.all(
			Array.from({ length: threads }, (_, w) => {
				const mine = todo.filter((_, i) => i % threads === w);
				return new Promise<void>((resolve, reject) => {
					const worker = new Worker(new URL(import.meta.url), { workerData: { jobs: mine, nets, gpu, parallel: Number(values.parallel) } });
					worker.on("message", (m: { chunk: number; buffer: Uint8Array; stats: GameStat[] }) => {
						// the stats file marks the chunk as done, so write it last
						writeFileSync(file(m.chunk, "bin"), m.buffer);
						writeFileSync(file(m.chunk, "json"), JSON.stringify(m.stats));
						finished++;
						const min = (performance.now() - t0) / 60000;
						process.stdout.write(`\r${finished}/${todo.length} chunks, ${((finished * chunkSize) / min).toFixed(0)} games/min   `);
					});
					worker.on("error", reject);
					worker.on("exit", () => resolve());
				});
			}),
		);
		process.stdout.write("\n");
	}
	const all: GameStat[] = [];
	for (let c = 0; c < nChunks; c++) {
		all.push(...(JSON.parse(readFileSync(file(c, "json"), "utf8")) as GameStat[]));
	}
	const n = all.length;
	const meta = {
		agent: values.agent,
		fastAgent: values["fast-agent"] ?? null,
		fullProb: values["fast-agent"] ? Number(values["full-prob"]) : 1,
		players: Number(values.players),
		seed: Number(values.seed),
		games: n,
		chunks: nChunks,
		samples: all.reduce((a, g) => a + g.samples, 0),
		valueOnlySamples: all.reduce((a, g) => a + (g.valueSamples ?? 0), 0),
		fastRecord: Number(values["fast-record"]),
		avgVp: +(all.reduce((a, g) => a + g.vp.reduce((x, y) => x + y, 0) / g.vp.length, 0) / n).toFixed(1),
		winnerVp: +(all.reduce((a, g) => a + Math.max(...g.vp), 0) / n).toFixed(1),
		decisionsPerGame: +(all.reduce((a, g) => a + g.decisions, 0) / n).toFixed(1),
		secPerGameThread: +(all.reduce((a, g) => a + g.ms, 0) / n / 1000).toFixed(2),
		wallSeconds: +((performance.now() - t0) / 1000).toFixed(1),
		league: (values.league as string).split(";").filter(Boolean),
		leagueProb: Number(values["league-prob"]),
		leagueGames: all.filter((g) => g.league).length,
		// average win share of the league seats in league games (the network's seats share the rest)
		leagueSeatShare: (() => {
			const seats = all.flatMap((g) => Object.keys(g.league ?? {}).map((q) => g.shares[Number(q)] as number));
			return seats.length ? +(seats.reduce((a, b) => a + b, 0) / seats.length).toFixed(3) : null;
		})(),
		...(Number(values["league-seats"]) > 0 ? { leagueSeats: Number(values["league-seats"]) } : {}),
		...(leagueWeights ? { leagueWeights } : {}),
		// per league agent: games it played in, its seats, and the average win share per seat of
		// its seats and of the network's seats in those games (PFSP in loop.py reads these)
		leagueStats: (() => {
			const acc: Record<string, { games: number; seats: number; seatShare: number; netSeats: number; netSeatShare: number }> = {};
			for (const g of all) {
				if (!g.league) {
					continue;
				}
				const leagueSeatsOf = new Set(Object.keys(g.league).map(Number));
				const netSeats = g.shares.map((_, q) => q).filter((q) => !leagueSeatsOf.has(q));
				const netShare = netSeats.reduce((a, q) => a + (g.shares[q] as number), 0);
				for (const spec of new Set(Object.values(g.league))) {
					const mine = Object.entries(g.league).filter(([, sp]) => sp === spec).map(([q]) => Number(q));
					const a = (acc[spec] ??= { games: 0, seats: 0, seatShare: 0, netSeats: 0, netSeatShare: 0 });
					a.games++;
					a.seats += mine.length;
					a.seatShare += mine.reduce((x, q) => x + (g.shares[q] as number), 0);
					a.netSeats += netSeats.length;
					a.netSeatShare += netShare;
				}
			}
			return Object.fromEntries(
				Object.entries(acc).map(([spec, a]) => [
					spec,
					{ games: a.games, seats: a.seats, seatShare: +(a.seatShare / a.seats).toFixed(4), netSeatShare: a.netSeats ? +(a.netSeatShare / a.netSeats).toFixed(4) : null },
				]),
			);
		})(),
	};
	writeFileSync(join(out, "meta.json"), JSON.stringify(meta, null, 1));
	console.log(JSON.stringify(meta, null, 1));
}
