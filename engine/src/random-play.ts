// Random legal play, used by the fuzzer and the benchmark. Picks an action type first,
// then a step of that type, so rare actions still get exercised.

import { BREWERY, COAL, IRON, LINKS, MERCHANT_SLOTS, SLOTS, incomeLevel, isSellable } from "./data.ts";
import { type GameState, type Step, applyStep, buildCost, distances, legalSteps, newGame, toMove } from "./game.ts";
import { type RngState, randInt, seedRng } from "./rng.ts";

// Weights for the "builder" policy: favour building and selling so games reach rich
// late-game positions (overbuilds, double rails, multi-tile sales, Gloucester bonuses).
const BUILDER_WEIGHTS: Record<string, number> = {
	build: 6,
	sell: 8,
	sell2: 6,
	link: 2,
	link2: 4,
	develop: 1,
	develop2: 1,
	freeDev: 1,
	loan: 0.6,
	scout: 0.3,
	pass: 0.1,
	stop: 0.5,
	shortSell: 1,
};

// "Sensible" random play: a crude score per step plus noise, so games look like real
// ones (industries connected to merchants, many sales, few loans) and reach the rich
// late-game positions the other two policies rarely produce.
export function pickSensible(s: GameState, steps: Step[], rng: RngState): Step {
	const p = toMove(s);
	const money = (s.players[p] as { money: number }).money;
	const merchantDist = distances(
		s,
		MERCHANT_SLOTS.map((m) => m.loc),
	);
	let best = steps[0] as Step;
	let bestScore = -Infinity;
	for (const st of steps) {
		let score: number;
		switch (st.a) {
			case "sell":
			case "sell2":
				score = 100 + (st.mbeer ? 10 : 0);
				break;
			case "build": {
				const loc = (SLOTS[st.slot] as { loc: number }).loc;
				const cost = buildCost(s, p, st.slot, st.ind)?.total ?? 99;
				const connected = (merchantDist[loc] as number) >= 0;
				score =
					30 +
					(isSellable(st.ind) && connected ? 35 : 0) +
					(st.ind === BREWERY ? 25 : 0) +
					(st.ind === COAL || st.ind === IRON ? 15 : 0) -
					cost / 2 -
					(money - cost < 2 ? 15 : 0);
				break;
			}
			case "link2":
				score = 45;
				break;
			case "link":
				score = 25 + ((LINKS[st.link] as { ends: readonly number[] }).ends.some((e) => (merchantDist[e] as number) >= 0) ? 10 : 0);
				break;
			case "develop":
			case "develop2":
				score = 15;
				break;
			case "freeDev":
				score = 10;
				break;
			case "loan": {
				const level = incomeLevel((s.players[p] as { incomeSpace: number }).incomeSpace);
				score = money < 15 && level > -3 ? 55 : -50;
				break;
			}
			case "scout":
				score = 2;
				break;
			case "stop":
				score = 5;
				break;
			case "pass":
				score = -20;
				break;
			default:
				score = 0;
		}
		score += randInt(rng, 25);
		if (score > bestScore) {
			bestScore = score;
			best = st;
		}
	}
	return best;
}

export function pickRandom(steps: Step[], rng: RngState, builder = false): Step {
	const byType = new Map<string, Step[]>();
	for (const st of steps) {
		let list = byType.get(st.a);
		if (!list) {
			list = [];
			byType.set(st.a, list);
		}
		list.push(st);
	}
	const types = [...byType.entries()];
	let group: Step[];
	if (builder) {
		const total = types.reduce((sum, [k]) => sum + (BUILDER_WEIGHTS[k] ?? 1), 0);
		let r = (randInt(rng, 1 << 30) / (1 << 30)) * total;
		group = (types[types.length - 1] as [string, Step[]])[1];
		for (const [k, list] of types) {
			r -= BUILDER_WEIGHTS[k] ?? 1;
			if (r < 0) {
				group = list;
				break;
			}
		}
	} else {
		group = (types[randInt(rng, types.length)] as [string, Step[]])[1];
	}
	return group[randInt(rng, group.length)] as Step;
}

// seed % 3: 0 = uniform by action type, 1 = builder weights, 2 = sensible
export type Policy = "uniform" | "builder" | "sensible";

export function seedPolicy(seed: number): Policy {
	return (["uniform", "builder", "sensible"] as const)[seed % 3] as Policy;
}

export function pickByPolicy(s: GameState, steps: Step[], rng: RngState, policy: Policy): Step {
	return policy === "sensible" ? pickSensible(s, steps, rng) : pickRandom(steps, rng, policy === "builder");
}

export interface RandomGame {
	state: GameState;
	steps: Step[];
}

export const MAX_STEPS = 3000;

export function playRandom(numPlayers: number, seed: number, onStep?: (s: GameState, step: Step) => void): RandomGame {
	const s = newGame(numPlayers, seed);
	const rng = seedRng(seed ^ 0x5bd1e995);
	const policy = seedPolicy(seed);
	const steps: Step[] = [];
	while (!s.over) {
		if (steps.length >= MAX_STEPS) {
			throw new Error(`game ${seed} did not end within ${MAX_STEPS} steps`);
		}
		const legal = legalSteps(s);
		if (legal.length === 0) {
			throw new Error(`game ${seed}: no legal steps`);
		}
		const step = pickByPolicy(s, legal, rng, policy);
		applyStep(s, step);
		steps.push(step);
		onStep?.(s, step);
	}
	return { state: s, steps };
}
