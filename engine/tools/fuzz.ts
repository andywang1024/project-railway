// Random-game fuzzer: plays random legal games on worker threads and checks every
// invariant after every step, plus replay determinism on a sample of games.
// Resumable: each finished chunk of games writes out/fuzz/chunk-NNNN.json and is skipped
// on restart.
// Usage: node tools/fuzz.ts [--games 100000] [--quick] [--threads 16] [--players 4]
//        [--no-audit] [--deep N] [--explicit 0.15] [--tag name]
// Every step is checked against the structural invariants and (unless --no-audit) the
// independent step auditor; --deep N also runs the generator/validator consistency
// check every N steps; --explicit is the share of steps replaced by a variant with
// player-chosen resource sources (valid or not).

import { mkdirSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { parseArgs } from "node:util";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { isDeepStrictEqual } from "node:util";
import { auditedApply, sourceVariants } from "../src/audit.ts";
import { checkConsistency } from "../src/consistency.ts";
import {
	type GameState,
	IllegalStep,
	STATE_VERSION,
	type Step,
	applyStep,
	cloneState,
	legalSteps,
	newGame,
	replay,
	toMove,
} from "../src/game.ts";
import { checkInvariants } from "../src/invariants.ts";
import type { Agent } from "../src/ai/agents.ts";
import { makeAgent } from "../src/ai/registry.ts";
import { MAX_STEPS, pickByPolicy, seedPolicy } from "../src/random-play.ts";
import { randInt, seedRng } from "../src/rng.ts";

let CHUNK = 1000;
const OUT = new URL("../out/fuzz/", import.meta.url);

interface ChunkResult {
	chunk: number;
	players: number;
	games: number;
	steps: number;
	violations: { seed: number; step: number; problems: string[] }[];
	violationCount: number;
	errors: { seed: number; message: string }[];
	replayChecked: number;
	deepChecked: number;
	explicitAccepted: number;
	explicitRejected: number;
	stepCounts: { min: number; max: number };
	actionCounts: Record<string, number>;
}

// main actions per game and rounds per era, fixed by the deck size (ruling 12/14)
const MAIN_ACTIONS: Record<number, number> = { 2: 78, 3: 105, 4: 124 };
const ROUNDS_PER_ERA: Record<number, number> = { 2: 10, 3: 9, 4: 8 };
const MAIN = new Set(["build", "link", "develop", "sell", "loan", "scout", "pass"]);

interface Options {
	audit: boolean;
	// check generator/validator consistency every N steps (0 = never)
	deep: number;
	// chance of replacing a step with an explicit resource-source variant
	explicit: number;
	// play with these agents (one spec per seat, cycled) instead of random policies
	agents: string[];
}

function playChecked(players: number, seed: number, opt: Options, res: ChunkResult): { state: GameState; steps: Step[] } {
	const s = newGame(players, seed);
	const rng = seedRng(seed ^ 0x5bd1e995);
	const policy = seedPolicy(seed);
	const agents = opt.agents.length ? Array.from({ length: players }, (_, q) => makeAgent(opt.agents[q % opt.agents.length] as string)) : null;
	const steps: Step[] = [];
	const report = (problems: string[]) => {
		if (problems.length > 0) {
			res.violationCount++;
			if (res.violations.length < 20) {
				res.violations.push({ seed, step: steps.length, problems: problems.slice(0, 5) });
			}
		}
	};
	const lastRound = [0, 0];
	while (!s.over) {
		if (steps.length >= MAX_STEPS) {
			throw new Error(`game ${seed} did not end within ${MAX_STEPS} steps`);
		}
		if (opt.deep > 0 && steps.length % opt.deep === 0) {
			res.deepChecked++;
			report(checkConsistency(s));
		}
		lastRound[s.era] = Math.max(lastRound[s.era] as number, s.round);
		const legal = legalSteps(s);
		let step = agents && legal.length > 1 ? (agents[toMove(s)] as Agent).choose(s, rng) : pickByPolicy(s, legal, rng, policy);
		if (opt.explicit > 0 && randInt(rng, 1000) < opt.explicit * 1000) {
			const variants = sourceVariants(s, step, (k) => randInt(rng, k));
			const v = variants[randInt(rng, Math.max(1, variants.length))];
			if (v) {
				const before = JSON.stringify(s);
				try {
					const probs = opt.audit ? auditedApply(s, v) : (applyStep(s, v), []);
					res.explicitAccepted++;
					step = v;
					steps.push(step);
					res.actionCounts[step.a] = (res.actionCounts[step.a] ?? 0) + 1;
					report(probs);
					report(checkInvariants(s));
					continue;
				} catch (e) {
					if (!(e instanceof IllegalStep)) {
						throw e;
					}
					res.explicitRejected++;
					if (JSON.stringify(s) !== before) {
						report(["rejected explicit step mutated the state"]);
					}
				}
			}
		}
		const probs = opt.audit ? auditedApply(s, step) : (applyStep(s, step), []);
		steps.push(step);
		res.actionCounts[step.a] = (res.actionCounts[step.a] ?? 0) + 1;
		report(probs);
		report(checkInvariants(s));
		if (steps.length % 37 === 0 && !isDeepStrictEqual(cloneState(s), s)) {
			report(["clone differs"]);
		}
	}
	const main = steps.filter((st) => MAIN.has(st.a)).length;
	if (main !== MAIN_ACTIONS[players]) {
		report([`${main} main actions, expected ${MAIN_ACTIONS[players]}`]);
	}
	if (lastRound[0] !== ROUNDS_PER_ERA[players] || lastRound[1] !== ROUNDS_PER_ERA[players]) {
		report([`rounds ${lastRound.join("+")}, expected ${ROUNDS_PER_ERA[players]} each`]);
	}
	return { state: s, steps };
}

function runChunk(chunk: number, players: number, opt: Options): ChunkResult {
	const res: ChunkResult = {
		chunk,
		players,
		games: 0,
		steps: 0,
		violations: [],
		violationCount: 0,
		errors: [],
		replayChecked: 0,
		deepChecked: 0,
		explicitAccepted: 0,
		explicitRejected: 0,
		stepCounts: { min: Infinity, max: 0 },
		actionCounts: {},
	};
	for (let g = 0; g < CHUNK; g++) {
		const seed = chunk * CHUNK + g;
		try {
			const game = playChecked(players, seed, opt, res);
			res.games++;
			res.steps += game.steps.length;
			res.stepCounts.min = Math.min(res.stepCounts.min, game.steps.length);
			res.stepCounts.max = Math.max(res.stepCounts.max, game.steps.length);
			if (g % 50 === 0) {
				const again = replay({ v: STATE_VERSION, numPlayers: players, seed, steps: game.steps });
				res.replayChecked++;
				if (!isDeepStrictEqual(again, game.state)) {
					res.violationCount++;
					res.violations.push({ seed, step: -1, problems: ["replay differs"] });
				}
			}
			if (!game.state.result || Math.abs(game.state.result.shares.reduce((a, b) => a + b, 0) - 1) > 1e-9) {
				res.violationCount++;
				res.violations.push({ seed, step: -1, problems: ["bad result"] });
			}
		} catch (e) {
			if (res.errors.length < 20) {
				res.errors.push({ seed, message: (e as Error).stack ?? (e as Error).message });
			}
		}
	}
	return res;
}

if (!isMainThread) {
	const { chunks, players, opt, chunk } = workerData as { chunks: number[]; players: number; opt: Options; chunk: number };
	CHUNK = chunk;
	for (const c of chunks) {
		parentPort?.postMessage(runChunk(c, players, opt));
	}
} else {
	const { values } = parseArgs({
		options: {
			games: { type: "string", default: "100000" },
			quick: { type: "boolean", default: false },
			threads: { type: "string", default: String(availableParallelism()) },
			players: { type: "string", default: "4" },
			// independent step audit on every step (slower, much stronger)
			audit: { type: "boolean", default: true },
			"no-audit": { type: "boolean", default: false },
			deep: { type: "string", default: "0" },
			explicit: { type: "string", default: "0.15" },
			tag: { type: "string", default: "" },
			agents: { type: "string", default: "" },
			chunk: { type: "string", default: "1000" },
		},
	});
	const players = Number(values.players);
	CHUNK = Number(values.chunk);
	const opt: Options = {
		audit: !values["no-audit"],
		deep: Number(values.deep),
		explicit: Number(values.explicit),
		agents: values.agents ? (values.agents as string).split(",") : [],
	};
	const games = values.quick ? Number(values.games) / 10 : Number(values.games);
	const nChunks = Math.ceil(games / CHUNK);
	const dir = new URL(`p${players}${values.tag ? `-${values.tag}` : ""}/`, OUT);
	mkdirSync(dir, { recursive: true });
	const chunkFile = (c: number) => new URL(`chunk-${String(c).padStart(4, "0")}.json`, dir);
	const todo: number[] = [];
	for (let c = 0; c < nChunks; c++) {
		if (!existsSync(chunkFile(c))) {
			todo.push(c);
		}
	}
	const threads = Math.min(Number(values.threads), Math.max(1, todo.length));
	console.log(`fuzz: ${players}p, ${nChunks} chunks of ${CHUNK} games, ${nChunks - todo.length} already done, ${threads} threads, options ${JSON.stringify(opt)}`);
	const t0 = performance.now();
	await Promise.all(
		Array.from({ length: threads }, (_, w) => {
			const mine = todo.filter((_, i) => i % threads === w);
			return new Promise<void>((resolve, reject) => {
				const worker = new Worker(new URL(import.meta.url), { workerData: { chunks: mine, players, opt, chunk: CHUNK } });
				worker.on("message", (r: ChunkResult) => {
					writeFileSync(chunkFile(r.chunk), JSON.stringify(r));
					process.stdout.write(".");
				});
				worker.on("error", reject);
				worker.on("exit", () => resolve());
			});
		}),
	);
	const secs = (performance.now() - t0) / 1000;

	const total = {
		games: 0,
		steps: 0,
		violations: 0,
		errors: 0,
		replayChecked: 0,
		deepChecked: 0,
		explicitAccepted: 0,
		explicitRejected: 0,
		min: Infinity,
		max: 0,
	};
	const actions: Record<string, number> = {};
	const samples: unknown[] = [];
	for (let c = 0; c < nChunks; c++) {
		const r = JSON.parse(readFileSync(chunkFile(c), "utf8")) as ChunkResult;
		total.games += r.games;
		total.steps += r.steps;
		total.violations += r.violationCount;
		total.errors += r.errors.length;
		total.replayChecked += r.replayChecked;
		total.deepChecked += r.deepChecked;
		total.explicitAccepted += r.explicitAccepted;
		total.explicitRejected += r.explicitRejected;
		total.min = Math.min(total.min, r.stepCounts.min);
		total.max = Math.max(total.max, r.stepCounts.max);
		for (const [k, v] of Object.entries(r.actionCounts)) {
			actions[k] = (actions[k] ?? 0) + v;
		}
		if (samples.length < 5) {
			samples.push(...r.violations.slice(0, 2), ...r.errors.slice(0, 2));
		}
	}
	console.log(`\n${JSON.stringify({ ...total, wallSeconds: +secs.toFixed(1), actions }, null, 1)}`);
	if (samples.length > 0) {
		console.log("first problems:", JSON.stringify(samples, null, 1));
		process.exitCode = 1;
	}
}
