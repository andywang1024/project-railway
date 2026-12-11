// Reference self-play for the Rust port (engine-rs, `selfplay --fake`): the game loop of
// tools/selfplay.ts (playGame, without style bonuses) with the TypeScript search, every
// network replaced by the deterministic fake network below, which engine-rs/src/selfplay.rs
// computes identically. The chunk .bin files of both must be byte-identical.
// Usage: node tools/rs-selfplay-ref.ts --agent "az:w=x,sims=40,c=0.5" [--fast-agent SPEC
//        --full-prob 0.25] [--fast-record 1] [--temp-moves 20] [--games 20] [--chunk 10]
//        [--seed 100] [--players 4] [--league "az:w=y,sims=10"] [--league-prob 0.3]
//        [--league-seats k] [--fake-base] --out DIR

import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { AZ_DEFAULTS, type AzOptions, type Evaluation, toEvaluation } from "../src/ai/az.ts";
import { parseSpec } from "../src/ai/registry.ts";
import { POLICY_SIZE } from "../src/encoding.ts";
import { type GameState, type Step, applyStep, legalSteps, newGame, toMove } from "../src/game.ts";
import { encodeObservation } from "../src/observation.ts";
import { type RngState, nextU32, seedRng } from "../src/rng.ts";
import { type EvalRequest, type Player, search } from "./gpu.ts";
import { RecordWriter } from "./records.ts";

const { values } = parseArgs({
	options: {
		agent: { type: "string" },
		"fast-agent": { type: "string" },
		"full-prob": { type: "string", default: "0.25" },
		"fast-record": { type: "string", default: "0" },
		"temp-moves": { type: "string", default: "20" },
		games: { type: "string", default: "20" },
		chunk: { type: "string", default: "10" },
		seed: { type: "string", default: "100" },
		players: { type: "string", default: "4" },
		league: { type: "string", default: "" },
		"league-prob": { type: "string", default: "0" },
		"league-seats": { type: "string", default: "0" },
		"fake-base": { type: "boolean", default: false },
		"fake-beer": { type: "boolean", default: false },
		out: { type: "string" },
	},
});

const ext = values["fake-base"] ? 0 : values["fake-beer"] ? 2 : 1;

export function fakeEval(s: GameState): Evaluation {
	const me = toMove(s);
	const obs = encodeObservation(s, me, ext);
	const bits = new Uint32Array(obs.buffer, obs.byteOffset, obs.length);
	let h = 2166136261;
	for (const x of bits) {
		h = (h ^ x) >>> 0;
		h = Math.imul(h, 16777619) >>> 0;
	}
	const mix = (i: number, salt: number) => {
		let x = (h ^ Math.imul(i, 2654435761) ^ salt) >>> 0;
		x = (x ^ (x >>> 15)) >>> 0;
		x = Math.imul(x, 2246822507) >>> 0;
		x = (x ^ (x >>> 13)) >>> 0;
		return x;
	};
	const policy = Float32Array.from({ length: POLICY_SIZE }, (_, i) => (mix(i, 0) % 1000) / 250 - 2);
	const value = Float32Array.from({ length: 4 }, (_, k) => (mix(k, 0x9e3779b9) % 1000) / 500 - 1);
	const aux = Float32Array.from({ length: 4 }, (_, k) => (mix(k, 0x85ebca6b) % 1000) / 1000 - 0.5);
	return toEvaluation(policy, value, me, s.numPlayers, aux);
}

const nets: string[] = [];
function player(spec: string): Player {
	const { opts, strs } = parseSpec(spec);
	const w = strs.w as string;
	if (!nets.includes(w)) {
		nets.push(w);
	}
	const opt: AzOptions = {
		sims: opts.sims ?? AZ_DEFAULTS.sims,
		c: opts.c ?? AZ_DEFAULTS.c,
		noiseAlpha: opts.noise ?? AZ_DEFAULTS.noiseAlpha,
		noiseFrac: opts.noiseFrac ?? AZ_DEFAULTS.noiseFrac,
		fpu: opts.fpu ?? AZ_DEFAULTS.fpu,
		score: opts.score ?? AZ_DEFAULTS.score,
	};
	return { net: nets.indexOf(w), opt };
}

const full = player(values.agent as string);
const fast = values["fast-agent"] ? player(values["fast-agent"]) : null;
const leagueSpecs = (values.league as string).split(";").filter(Boolean);
const league = leagueSpecs.map(player);
const fullProb = Number(values["full-prob"]);
const fastRecord = Number(values["fast-record"]);
const tempMoves = Number(values["temp-moves"]);
const players = Number(values.players);
const seed0 = Number(values.seed);
const chunkSize = Number(values.chunk);
const leagueProb = Number(values["league-prob"]);
const leagueSeats = Number(values["league-seats"]);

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

// playGame of tools/selfplay.ts (uniform league weights, no style bonus)
function* playGame(chunk: number, g: number, writer: RecordWriter): Generator<EvalRequest, void, Evaluation> {
	const seed = seed0 * 1_000_000 + chunk * chunkSize + g;
	const rng = seedRng(seed * 13 + 5);
	const vrng = seedRng(seed * 17 + 3);
	const s = newGame(players, seed);
	let decisions = 0;
	const seatAgent = new Map<number, number>();
	if (league.length > 0 && uniform(rng) < leagueProb) {
		const seats = Array.from({ length: players }, (_, q) => q);
		const k = leagueSeats > 0 ? Math.min(leagueSeats, players - 1) : uniform(rng) < 0.5 ? 1 : 2;
		for (let i = 0; i < k; i++) {
			const [q] = seats.splice(Math.floor(uniform(rng) * seats.length), 1);
			seatAgent.set(q as number, Math.floor(uniform(rng) * league.length));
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
			const info = yield* search(league[la] as Player, s, rng);
			applyStep(s, (info as NonNullable<typeof info>).step);
			decisions++;
			continue;
		}
		const record = !fast || uniform(rng) < fullProb;
		const p = (record ? full : fast) as Player;
		const info = (yield* search(p, s, rng)) as NonNullable<Awaited<ReturnType<typeof search>> extends Generator<unknown, infer R, unknown> ? R : never>;
		if (record) {
			writer.add(s, me, info.steps, info.visits, info.rootValue);
		} else if (fastRecord > 0 && uniform(vrng) < fastRecord) {
			writer.addValueOnly(s, me, info.rootValue);
		}
		const step = decisions < tempMoves ? sampleByVisits(info.steps, info.visits, rng) : info.step;
		applyStep(s, step);
		decisions++;
	}
	writer.finishGame(s, seed);
}

const out = values.out as string;
mkdirSync(out, { recursive: true });
const nChunks = Math.ceil(Number(values.games) / chunkSize);
const t0 = performance.now();
for (let c = 0; c < nChunks; c++) {
	const all = new RecordWriter(ext);
	for (let g = 0; g < chunkSize; g++) {
		const w = new RecordWriter(ext);
		const task = playGame(c, g, w);
		let r = task.next();
		while (!r.done) {
			r = task.next(fakeEval(r.value.state));
		}
		all.absorb(w);
	}
	writeFileSync(join(out, `chunk-${String(c).padStart(4, "0")}.bin`), all.toBuffer());
}
console.log(`${nChunks * chunkSize} games in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
