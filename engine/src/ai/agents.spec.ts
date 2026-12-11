import assert from "node:assert/strict";
import { test } from "node:test";
import { type GameState, applyStep, legalSteps, newGame, toMove } from "../game.ts";
import { determinize } from "../observation.ts";
import { pickByPolicy, seedPolicy } from "../random-play.ts";
import { seedRng } from "../rng.ts";
import { AZ_DEFAULTS, azAgent, azSearch, netEvaluator } from "./az.ts";
import { randomNet } from "./net.ts";
import { makeAgent } from "./registry.ts";

const azNet = netEvaluator(randomNet(32, 1, 7));
const az = azAgent(azNet, { ...AZ_DEFAULTS, sims: 24 });

function positions(games: number, every: number): GameState[] {
	const out: GameState[] = [];
	for (let g = 0; g < games; g++) {
		const s = newGame(4, 60000 + g);
		const rng = seedRng(g);
		let i = 0;
		while (!s.over) {
			if (i++ % every === 0 && legalSteps(s).length > 1) {
				out.push(structuredClone(s));
			}
			applyStep(s, pickByPolicy(s, legalSteps(s), rng, seedPolicy(g)));
		}
	}
	return out;
}

const sample = positions(6, 9);

test("every agent returns one of the legal steps", () => {
	for (const spec of ["random", "greedy", "heuristic", "mcts:sims=12,depth=4"]) {
		const agent = makeAgent(spec);
		for (const s of sample.slice(0, spec.startsWith("mcts") ? 25 : sample.length)) {
			const legal = legalSteps(s).map((st) => JSON.stringify(st));
			const pick = JSON.stringify(agent.choose(structuredClone(s), seedRng(1)));
			assert.ok(legal.includes(pick), `${spec} chose an illegal step ${pick}`);
		}
	}
});

test("no peeking: agents decide the same when all hidden information is redrawn", () => {
	for (const spec of ["greedy", "heuristic", "mcts:sims=10,depth=3", "az"]) {
		const agent = spec === "az" ? az : makeAgent(spec);
		for (const s of spec === "greedy" || spec === "heuristic" ? sample : sample.slice(0, 20)) {
			const me = toMove(s);
			const a = JSON.stringify(agent.choose(structuredClone(s), seedRng(4)));
			const d = determinize(s, me, seedRng(9));
			const b = JSON.stringify(agent.choose(d, seedRng(4)));
			assert.equal(b, a, `${spec} depends on hidden information`);
		}
	}
});

test("agents do not modify the state they are given", () => {
	for (const spec of ["greedy", "heuristic", "mcts:sims=8,depth=4", "az"]) {
		const agent = spec === "az" ? az : makeAgent(spec);
		for (const s of sample.slice(0, 15)) {
			const before = JSON.stringify(s);
			agent.choose(s, seedRng(2));
			assert.equal(JSON.stringify(s), before, spec);
		}
	}
});

test("az search: legal choice, visits add up to the simulations, root value is a share vector", () => {
	for (const s of sample.slice(0, 30)) {
		const info = azSearch(structuredClone(s), azNet, { ...AZ_DEFAULTS, sims: 40, noiseAlpha: 10 }, seedRng(3));
		const legal = legalSteps(s).map((st) => JSON.stringify(st));
		assert.deepEqual(info.steps.map((st) => JSON.stringify(st)), legal);
		assert.ok(legal.includes(JSON.stringify(info.step)));
		assert.equal(info.visits.reduce((a, b) => a + b, 0), 40);
		const v = info.rootValue ?? [];
		assert.equal(v.length, s.numPlayers);
		assert.ok(Math.abs(v.reduce((a, b) => a + b, 0) - 1) < 1e-9);
	}
});

test("az search plays whole games to the end", () => {
	for (let g = 0; g < 2; g++) {
		const s = newGame(4, 61000 + g);
		const rng = seedRng(g);
		const agent = azAgent(azNet, { ...AZ_DEFAULTS, sims: 6 });
		while (!s.over) {
			const legal = legalSteps(s);
			applyStep(s, legal.length === 1 ? (legal[0] as (typeof legal)[0]) : agent.choose(s, rng));
		}
		assert.ok(s.result);
	}
});
