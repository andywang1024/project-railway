// heuristic-mcts: search at the root with the heuristic evaluation at the leaves.
//
// The candidates are the most promising root steps by the rich evaluation. Each
// simulation redraws all hidden information for the searching player (determinize, with
// a fresh random state), plays the candidate, lets everyone continue for `depth` steps
// with a fast sampled-greedy policy, and scores the leaf as win shares. Simulations are
// spread over the candidates with UCB1 on the searcher's share. This is a one-level
// search (no tree below the root), meant as a baseline; the AlphaZero search of M3 builds
// a full tree with network priors.

import { type GameState, type Step, applyStep, cloneState, legalSteps, toMove } from "../game.ts";
import { determinize } from "../observation.ts";
import { type RngState, randInt } from "../rng.ts";
import type { Agent, SearchInfo } from "./agents.ts";
import { lead, richEval, sharesFromEstimate } from "./evaluate.ts";

export interface MctsOptions {
	sims: number;
	depth: number;
	c: number;
	candidates?: number;
	rolloutWidth?: number;
}

// Fast rollout policy: the best of a few random legal steps by the rich evaluation.
export function sampledGreedy(s: GameState, rng: RngState, width: number): Step {
	const legal = legalSteps(s);
	if (legal.length <= 1) {
		return legal[0] as Step;
	}
	const me = toMove(s);
	let best = legal[0] as Step;
	let bestV = -Infinity;
	for (let i = 0; i < width; i++) {
		const st = legal[randInt(rng, legal.length)] as Step;
		const c = cloneState(s);
		applyStep(c, st);
		const v = lead(richEval(c), me);
		if (v > bestV) {
			bestV = v;
			best = st;
		}
	}
	return best;
}

export function mctsAgent(opt: MctsOptions): Agent {
	const k = opt.candidates ?? 8;
	const width = opt.rolloutWidth ?? 4;
	const search = (s: GameState, rng: RngState): SearchInfo => {
		const me = toMove(s);
		const legal = legalSteps(s);
		if (legal.length === 1) {
			return { steps: legal, visits: [1], step: legal[0] as Step };
		}
		const ranked = legal
			.map((st, i) => {
				const c = cloneState(s);
				applyStep(c, st);
				return { i, v: lead(richEval(c), me) };
			})
			.sort((a, b) => b.v - a.v)
			.slice(0, k);
		const visits = new Array<number>(ranked.length).fill(0);
		const total = new Array<number>(ranked.length).fill(0);
		for (let i = 0; i < opt.sims; i++) {
			let pick = 0;
			if (i < ranked.length) {
				pick = i;
			} else {
				let bestU = -Infinity;
				for (let j = 0; j < ranked.length; j++) {
					const u = (total[j] as number) / (visits[j] as number) + opt.c * Math.sqrt(Math.log(i) / (visits[j] as number));
					if (u > bestU) {
						bestU = u;
						pick = j;
					}
				}
			}
			const d = determinize(s, me, rng);
			applyStep(d, legal[(ranked[pick] as { i: number }).i] as Step);
			for (let t = 0; t < opt.depth && !d.over; t++) {
				applyStep(d, sampledGreedy(d, rng, width));
			}
			const shares = d.over && d.result ? d.result.shares : sharesFromEstimate(richEval(d));
			visits[pick] = (visits[pick] as number) + 1;
			total[pick] = (total[pick] as number) + (shares[me] as number);
		}
		let best = 0;
		for (let j = 1; j < ranked.length; j++) {
			if ((visits[j] as number) > (visits[best] as number)) {
				best = j;
			}
		}
		const all = new Array<number>(legal.length).fill(0);
		ranked.forEach((r, j) => {
			all[r.i] = visits[j] as number;
		});
		return { steps: legal, visits: all, step: legal[(ranked[best] as { i: number }).i] as Step };
	};
	return { name: "heuristic-mcts", choose: (s, rng) => search(s, rng).step, search };
}
