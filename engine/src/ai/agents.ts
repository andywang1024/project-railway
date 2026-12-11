// Baseline opponents. Every agent decides from the position through legalSteps and
// public information; none reads opponents' hands or the deck.

import { type GameState, type Step, applyStep, cloneState, legalSteps, toMove } from "../game.ts";
import { pickRandom } from "../random-play.ts";
import { type RngState, randInt } from "../rng.ts";
import { lead, naiveEval, richEval } from "./evaluate.ts";

export interface Agent {
	name: string;
	choose(s: GameState, rng: RngState): Step;
	// Searching agents also report how their search spread over the legal steps (the
	// training target for self-play records).
	search?(s: GameState, rng: RngState): SearchInfo;
}

export interface SearchInfo {
	// every legal step, in legalSteps order
	steps: Step[];
	visits: number[];
	step: Step;
	// expected win share per absolute seat at the root, when the search estimates it
	rootValue?: number[];
}

function after(s: GameState, st: Step): GameState {
	const c = cloneState(s);
	applyStep(c, st);
	return c;
}

const noise = (rng: RngState) => randInt(rng, 1000) / 1e6;

export const randomAgent: Agent = {
	name: "random",
	choose: (s, rng) => pickRandom(legalSteps(s), rng),
};

// One step ahead with the simple evaluation.
export const greedyAgent: Agent = {
	name: "greedy",
	choose(s, rng) {
		const me = toMove(s);
		let best: Step | null = null;
		let bestV = -Infinity;
		for (const st of legalSteps(s)) {
			const v = lead(naiveEval(after(s, st)), me) + noise(rng);
			if (v > bestV) {
				bestV = v;
				best = st;
			}
		}
		return best as Step;
	},
};

// Best value reachable by the same player while it keeps the move: follow-up steps of
// the same action are searched fully; `actions` more main actions (the rest of the turn)
// are searched with a beam.
function turnValue(s: GameState, me: number, actions: number, beam: number): number {
	if (s.over || toMove(s) !== me || s.shortfall.length > 0) {
		return lead(richEval(s), me);
	}
	const continuing = s.pending !== null;
	if (!continuing && actions <= 0) {
		return lead(richEval(s), me);
	}
	const scored = legalSteps(s).map((st) => {
		const c = after(s, st);
		return { c, v: lead(richEval(c), me) };
	});
	scored.sort((a, b) => b.v - a.v);
	let best = -Infinity;
	for (const { c } of scored.slice(0, continuing ? 4 : beam)) {
		const stillMine = !c.over && toMove(c) === me;
		const v = stillMine ? turnValue(c, me, continuing ? actions : actions - 1, Math.max(2, beam >> 1)) : lead(richEval(c), me);
		best = Math.max(best, v);
	}
	return best;
}

export function heuristicAgent(beam = 6): Agent {
	return {
		name: "heuristic",
		choose(s, rng) {
			const me = toMove(s);
			const legal = legalSteps(s);
			if (legal.length === 1) {
				return legal[0] as Step;
			}
			const turnActions = (s.firstRound ? 1 : 2) - s.actionsDone;
			const first = legal.map((st) => {
				const c = after(s, st);
				return { st, c, v: lead(richEval(c), me) };
			});
			first.sort((a, b) => b.v - a.v);
			let best = first[0] as (typeof first)[number];
			let bestV = -Infinity;
			for (const cand of first.slice(0, beam)) {
				const continuing = cand.c.pending !== null;
				const left = continuing ? turnActions : turnActions - 1;
				const v =
					!cand.c.over && toMove(cand.c) === me ? turnValue(cand.c, me, left, beam >> 1) : cand.v;
				const vn = v + noise(rng);
				if (vn > bestV) {
					bestV = vn;
					best = cand;
				}
			}
			return best.st;
		},
	};
}
