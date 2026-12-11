// Reference arena for the Rust port (engine-rs `arena --fake`): playGame of tools/arena.ts with
// the TypeScript search and the deterministic fake network of rs-selfplay-ref.ts. Prints one
// JSON line per game (seed, seat, shares, vp, steps, decisions) for comparison.
// Usage: node tools/rs-arena-ref.ts --candidate "az:w=x,sims=40" --opponents "az:w=y,sims=20;..."
//        [--games 20] [--players 4] [--seed 1] [--fake-base | --fake-beer]

import { parseArgs } from "node:util";
import { AZ_DEFAULTS, type AzOptions, type Evaluation, toEvaluation } from "../src/ai/az.ts";
import { parseSpec } from "../src/ai/registry.ts";
import { POLICY_SIZE } from "../src/encoding.ts";
import { type GameState, type Step, applyStep, legalSteps, newGame, toMove } from "../src/game.ts";
import { encodeObservation } from "../src/observation.ts";
import { type RngState, seedRng } from "../src/rng.ts";
import { type Player, choose } from "./gpu.ts";

const { values } = parseArgs({
	options: {
		candidate: { type: "string" },
		opponents: { type: "string" },
		games: { type: "string", default: "20" },
		players: { type: "string", default: "4" },
		seed: { type: "string", default: "1" },
		"fake-base": { type: "boolean", default: false },
		"fake-beer": { type: "boolean", default: false },
	},
});
const ext = values["fake-base"] ? 0 : values["fake-beer"] ? 2 : 1;

function fakeEval(s: GameState): Evaluation {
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

function player(spec: string): Player {
	const { opts } = parseSpec(spec);
	const opt: AzOptions = {
		sims: opts.sims ?? AZ_DEFAULTS.sims,
		c: opts.c ?? AZ_DEFAULTS.c,
		noiseAlpha: opts.noise ?? AZ_DEFAULTS.noiseAlpha,
		noiseFrac: opts.noiseFrac ?? AZ_DEFAULTS.noiseFrac,
		fpu: opts.fpu ?? AZ_DEFAULTS.fpu,
		score: opts.score ?? AZ_DEFAULTS.score,
	};
	return { net: 0, opt };
}

const players = Number(values.players);
const seed0 = Number(values.seed);
const cand = player(values.candidate as string);
const opps = (values.opponents as string).split(";").filter(Boolean).map(player);
for (let index = 0; index < Number(values.games); index++) {
	const seed = seed0 * 1_000_000 + index;
	const seat = index % players;
	const agents = Array.from({ length: players }, (_, q) => (q === seat ? cand : (opps[(q - (q > seat ? 1 : 0)) % opps.length] as Player)));
	const rngs = agents.map((_, q) => seedRng(seed * 7 + q + 1));
	const s = newGame(players, seed);
	let steps = 0;
	let decisions = 0;
	while (!s.over) {
		const p = toMove(s);
		const legal = legalSteps(s);
		let step = legal[0] as Step;
		if (legal.length > 1) {
			const task = choose(agents[p] as Player, s, rngs[p] as RngState);
			let r = task.next();
			while (!r.done) {
				r = task.next(fakeEval(r.value.state));
			}
			step = r.value;
			if (p === seat) {
				decisions++;
			}
		}
		applyStep(s, step);
		steps++;
	}
	console.log(JSON.stringify({ seed, seat, shares: s.result?.shares, vp: s.result?.vp, steps, decisions }));
}
