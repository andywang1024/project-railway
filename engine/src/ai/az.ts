// AlphaZero-style search: information-set MCTS with PUCT selection and network priors and
// values.
//
// Each simulation first redraws everything the searching player cannot see (determinize),
// then walks the tree from the root. A tree node stands for a sequence of steps from the
// root; its edges are keyed by step (stepKey), so one tree is shared by all redraws, and at
// each node only the steps legal in the current redraw are candidates (opponents' hands
// differ between redraws). Values are win-share vectors over all seats, backed up whole;
// each node selects by the share of the player to move there.
//
// The policy prior of a step is the softmax over the legal steps of the sum of its token
// logits (one network output per layer entry, see encoding.ts).

import { type GameState, type Step, applyStep, legalSteps, toMove } from "../game.ts";
import { flatTokens, stepKey } from "../encoding.ts";
import { determinize, encodeObservation } from "../observation.ts";
import { type RngState, nextU32 } from "../rng.ts";
import type { Agent, SearchInfo } from "./agents.ts";
import { type Net, forward } from "./net.ts";
import { type StyleBonus, styledResult } from "./style.ts";

export interface Evaluation {
	// logits over the concatenated action layers
	policy: ArrayLike<number>;
	// expected win share per absolute seat
	value: number[];
	// expected (final VP - average VP) / 20 per absolute seat, when the network predicts it
	aux?: number[];
}

export type Evaluator = (s: GameState) => Evaluation;

// The network's outputs for player `me` to move in an n-player game as an Evaluation (the
// value logits and aux outputs are rotated so 0 = player to move).
export function toEvaluation(policy: ArrayLike<number>, valueLogits: ArrayLike<number>, me: number, n: number, auxOut?: ArrayLike<number>): Evaluation {
	let max = -Infinity;
	for (let k = 0; k < n; k++) {
		max = Math.max(max, valueLogits[k] as number);
	}
	const e = Array.from({ length: n }, (_, k) => Math.exp((valueLogits[k] as number) - max));
	const z = e.reduce((a, b) => a + b, 0);
	const value = new Array<number>(n);
	for (let k = 0; k < n; k++) {
		value[(me + k) % n] = (e[k] as number) / z;
	}
	if (!auxOut) {
		return { policy, value };
	}
	const aux = new Array<number>(n);
	for (let k = 0; k < n; k++) {
		aux[(me + k) % n] = auxOut[k] as number;
	}
	return { policy, value, aux };
}

export function netEvaluator(net: Net): Evaluator {
	return (s) => {
		const me = toMove(s);
		const out = forward(net, encodeObservation(s, me, net.ext));
		return toEvaluation(out.policy, out.value, me, s.numPlayers, out.aux);
	};
}

export interface AzOptions {
	sims: number;
	// exploration constant (values are win shares in [0, 1])
	c: number;
	// Dirichlet noise at the root for self-play: total concentration and mixing weight
	noiseAlpha: number;
	noiseFrac: number;
	// first-play urgency: an unvisited step is valued at the visited average minus this
	fpu: number;
	// score utility: a seat's value is its win share plus this times its expected
	// (final VP - average VP) / 20, so the search also plays for points (0: shares only)
	score: number;
	// v6 style opponents: terminal states are valued under this scoring variant (style.ts)
	bonus?: StyleBonus;
}

export const AZ_DEFAULTS: AzOptions = { sims: 200, c: 1.25, noiseAlpha: 0, noiseFrac: 0.25, fpu: 0.1, score: 0 };

// An edge stands for a step up to interchangeable cards: in another redraw the same edge
// may be played with a different card of the same class, so the step to apply always
// comes from the current redraw's legal steps.
interface Edge {
	logit: number;
	n: number;
	// sums of the backed-up win shares and VP margins per seat
	w: Float64Array;
	a: Float64Array;
	child: TreeNode | null;
}

class TreeNode {
	readonly edges = new Map<number, Edge>();
	n = 0;
	readonly policy: ArrayLike<number>;
	readonly value: number[];
	readonly aux: number[];
	constructor(ev: Evaluation) {
		this.policy = ev.policy;
		this.value = ev.value;
		this.aux = ev.aux ?? new Array<number>(ev.value.length).fill(0);
	}

	// The edges for the steps legal in this redraw, aligned with `steps` (created on first sight).
	legalEdges(steps: readonly Step[], seats: number): Edge[] {
		return steps.map((st) => {
			const key = stepKey(st);
			let e = this.edges.get(key);
			if (!e) {
				let logit = 0;
				for (const f of flatTokens(st)) {
					logit += this.policy[f] as number;
				}
				e = { logit, n: 0, w: new Float64Array(seats), a: new Float64Array(seats), child: null };
				this.edges.set(key, e);
			}
			return e;
		});
	}
}

const uniform = (rng: RngState) => (nextU32(rng) + 0.5) / 4294967296;

function normal(rng: RngState): number {
	return Math.sqrt(-2 * Math.log(uniform(rng))) * Math.cos(2 * Math.PI * uniform(rng));
}

// Marsaglia-Tsang; for shape < 1 boost with U^(1/shape).
function gamma(rng: RngState, shape: number): number {
	if (shape < 1) {
		return gamma(rng, shape + 1) * uniform(rng) ** (1 / shape);
	}
	const d = shape - 1 / 3;
	const c = 1 / Math.sqrt(9 * d);
	for (;;) {
		const x = normal(rng);
		const v = (1 + c * x) ** 3;
		if (v > 0 && Math.log(uniform(rng)) < 0.5 * x * x + d - d * v + d * Math.log(v)) {
			return d * v;
		}
	}
}

function priors(edges: Edge[]): number[] {
	let max = -Infinity;
	for (const e of edges) {
		max = Math.max(max, e.logit);
	}
	const p = edges.map((e) => Math.exp(e.logit - max));
	const z = p.reduce((a, b) => a + b, 0);
	return p.map((x) => x / z);
}

function select(node: TreeNode, edges: Edge[], prior: number[], mover: number, opt: AzOptions): number {
	let visitedN = 0;
	let visitedW = 0;
	let total = 0;
	for (const e of edges) {
		total += e.n;
		if (e.n > 0) {
			visitedN += e.n;
			visitedW += (e.w[mover] as number) + opt.score * (e.a[mover] as number);
		}
	}
	const own = (node.value[mover] as number) + opt.score * (node.aux[mover] as number);
	const fpu = (visitedN > 0 ? visitedW / visitedN : own) - opt.fpu;
	const sqrtTotal = Math.sqrt(total + 1);
	let best = 0;
	let bestScore = -Infinity;
	edges.forEach((e, i) => {
		const q = e.n > 0 ? ((e.w[mover] as number) + opt.score * (e.a[mover] as number)) / e.n : fpu;
		const score = q + (opt.c * (prior[i] as number) * sqrtTotal) / (1 + e.n);
		if (score > bestScore) {
			bestScore = score;
			best = i;
		}
	});
	return best;
}

// The search as a generator: it yields each state it needs evaluated and is resumed with
// that state's Evaluation, so a driver can evaluate the states of many searches in one
// batch. A yielded state is only valid until the generator is resumed.
export function* azSearchSteps(s: GameState, opt: AzOptions, rng: RngState): Generator<GameState, SearchInfo, Evaluation> {
	const me = toMove(s);
	const seats = s.numPlayers;
	const rootSteps = legalSteps(s);
	if (rootSteps.length === 1) {
		return { steps: rootSteps, visits: [1], step: rootSteps[0] as Step };
	}
	const root = new TreeNode(yield s);
	// the searcher's own legal steps do not depend on hidden information
	const rootEdges = root.legalEdges(rootSteps, seats);
	let rootPrior = priors(rootEdges);
	if (opt.noiseAlpha > 0) {
		const g = rootEdges.map(() => gamma(rng, opt.noiseAlpha / rootEdges.length));
		const z = g.reduce((a, b) => a + b, 0) || 1;
		rootPrior = rootPrior.map((p, i) => (1 - opt.noiseFrac) * p + (opt.noiseFrac * (g[i] as number)) / z);
	}
	const path: Edge[] = [];
	const nodes: TreeNode[] = [];
	for (let sim = 0; sim < opt.sims; sim++) {
		const d = determinize(s, me, rng);
		let node = root;
		path.length = 0;
		nodes.length = 0;
		let value: number[];
		let margin: number[];
		for (;;) {
			const isRoot = node === root;
			const steps = isRoot ? rootSteps : legalSteps(d);
			const edges = isRoot ? rootEdges : node.legalEdges(steps, seats);
			const i = select(node, edges, isRoot ? rootPrior : priors(edges), toMove(d), opt);
			const e = edges[i] as Edge;
			path.push(e);
			nodes.push(node);
			applyStep(d, steps[i] as Step);
			if (d.over) {
				const r = opt.bonus ? styledResult(d, opt.bonus) : (d.result as NonNullable<typeof d.result>);
				const mean = r.vp.reduce((x, y) => x + y, 0) / seats;
				value = r.shares;
				margin = r.vp.map((v) => (v - mean) / 20);
				break;
			}
			if (e.child) {
				node = e.child;
				continue;
			}
			e.child = new TreeNode(yield d);
			value = e.child.value;
			margin = e.child.aux;
			break;
		}
		for (let i = 0; i < path.length; i++) {
			const e = path[i] as Edge;
			e.n++;
			(nodes[i] as TreeNode).n++;
			for (let q = 0; q < seats; q++) {
				e.w[q] = (e.w[q] as number) + (value[q] as number);
				e.a[q] = (e.a[q] as number) + (margin[q] as number);
			}
		}
	}
	let best = 0;
	rootEdges.forEach((e, i) => {
		const b = rootEdges[best] as Edge;
		if (e.n > b.n || (e.n === b.n && e.logit > b.logit)) {
			best = i;
		}
	});
	const rootValue = new Array<number>(seats).fill(0);
	for (const e of rootEdges) {
		for (let q = 0; q < seats; q++) {
			rootValue[q] = (rootValue[q] as number) + (e.w[q] as number) / Math.max(1, root.n);
		}
	}
	const visits = rootEdges.map((e) => e.n);
	return { steps: rootSteps, visits, step: rootSteps[best] as Step, rootValue };
}

export function azSearch(s: GameState, evaluate: Evaluator, opt: AzOptions, rng: RngState): SearchInfo {
	const it = azSearchSteps(s, opt, rng);
	let r = it.next();
	while (!r.done) {
		r = it.next(evaluate(r.value));
	}
	return r.value;
}

export function azAgent(evaluate: Evaluator, opt: AzOptions): Agent {
	const search = (s: GameState, rng: RngState) => azSearch(s, evaluate, opt, rng);
	return { name: "az", choose: (s, rng) => search(s, rng).step, search };
}

// The network's own choice without search: the legal step with the highest prior.
export function policyAgent(evaluate: Evaluator): Agent {
	return {
		name: "az-policy",
		choose(s) {
			const steps = legalSteps(s);
			const ev = evaluate(s);
			let best = steps[0] as Step;
			let bestLogit = -Infinity;
			for (const st of steps) {
				let logit = 0;
				for (const f of flatTokens(st)) {
					logit += ev.policy[f] as number;
				}
				if (logit > bestLogit) {
					bestLogit = logit;
					best = st;
				}
			}
			return best;
		},
	};
}
