// Entity Transformer inference (weights trained by ai/train.py --arch entity, format "brass-entity-1",
// ai/entity_net.py; 2026-11-20, for in-browser play). Only the layout the main line uses is supported:
// compact tokens (72) with or without the entity policy head, observation layout level 2 (1523 inputs).
//
//   tokens: class (zero), global (+ 81 card counts), 27 locations (+ their industry spaces and merchant
//           slots, entity_net.compact_index), 39 links, 4 players; each kind its own projection, plus a
//           learned embedding per token
//   pre-norm encoder layers: h += attn(LN1 h); h += W2 gelu(W1 LN2 h)
//   pooled = relu(W_trunk [LN(h)[class], mean LN(h)]); policy / value / aux heads on pooled
//   entity policy head: policy[e] += location / link token logit at entity_net.policy_index
//
// Weights are PyTorch state_dict tensors ([out][in]); everything runs in float32 arrays with double
// accumulators, within ~1e-5 of PyTorch float64 (tools/entity-parity.ts).

import { ACTION_VERSION } from "../encoding.ts";
import { toMove } from "../game.ts";
import { encodeObservation, obsLayoutHash } from "../observation.ts";
import { type Evaluator, toEvaluation } from "./az.ts";

export const ENTITY_FORMAT = "brass-entity-1";
const OBS = 1523;
const SEATS = 4;
const POLICY = 228;
const GLOBAL: [number, number][] = [[0, 20], [1494, 1497], [1521, 1523]];
const PLAYERS: [number, number][] = [[1185, 45], [1446, 12], [1497, 6]];
const CARDS_START = 1365;
const CARDS = 27;
const SLOTS = { start: 20, n: 49, f: 16 };
const LINKS = { start: 804, n: 39, f: 4 };
const LOCS = { start: 960, n: 27, f: 6 };
const MERCH = { start: 1122, n: 9, f: 7 };
const LOC_SLOTS = [[0, 1, 2], [3, 4, 5], [6, 7], [8, 9, 10], [11, 12], [13, 14], [15, 16], [17, 18], [19, 20], [21, 22], [23, 24], [25, 26],
	[27, 28, 29], [30, 31], [32, 33], [34, 35], [36, 37, 38, 39], [40, 41, 42], [43, 44], [45, 46], [47], [48], [], [], [], [], []];
const MERCHANT_LOC = [22, 23, 23, 24, 24, 25, 25, 26, 26];
const BUILD_OFF = 40;
const LINK_OFF = 116;
const SLOT_OFF = 161;
const MERCH_OFF = 210;
const BUILD_TARGETS = [[0, 0], [0, 3], [1, 1], [2, 4], [3, 0], [3, 5], [4, 0], [4, 3], [5, 2], [6, 0], [6, 3], [7, 0], [7, 1], [8, 0], [8, 3], [9, 4],
	[9, 2], [10, 3], [11, 0], [11, 5], [12, 3], [12, 1], [13, 3], [13, 5], [14, 0], [14, 5], [15, 3], [15, 5], [16, 4], [17, 3],
	[17, 1], [18, 5], [19, 3], [19, 1], [20, 1], [21, 0], [21, 1], [22, 0], [22, 1], [23, 2], [23, 3], [24, 3], [24, 5], [25, 3],
	[26, 3], [26, 1], [27, 2], [27, 5], [28, 2], [29, 1], [30, 1], [31, 2], [32, 0], [32, 1], [33, 0], [34, 0], [35, 0], [36, 0],
	[36, 3], [37, 3], [38, 2], [39, 3], [40, 4], [41, 3], [41, 1], [42, 2], [42, 3], [43, 3], [43, 5], [44, 0], [44, 1], [45, 3],
	[45, 1], [46, 2], [47, 5], [48, 5]] as const;
const LOC_POLICY = 32;

export interface EntityJson {
	format: string;
	obsHash: string;
	actionVersion: number;
	inputSize: number;
	policySize: number;
	config: { d: number; layers: number; heads: number; hidden: number; tokens: string; policy: string };
	dtype: "f32";
	shapes: Record<string, number[]>;
	tensors: Record<string, string>;
	meta?: Record<string, unknown>;
}

interface Lin {
	inSize: number;
	outSize: number;
	w: Float32Array; // [out][in]
	b: Float32Array;
}

interface Layer {
	n1w: Float32Array;
	n1b: Float32Array;
	qkv: Lin;
	out: Lin;
	n2w: Float32Array;
	n2b: Float32Array;
	ff1: Lin;
	ff2: Lin;
}

export interface EntityModel {
	d: number;
	heads: number;
	hidden: number;
	tokens: number;
	entityPolicy: boolean;
	global: Lin;
	locs: Lin;
	links: Lin;
	players: Lin;
	embed: Float32Array;
	layers: Layer[];
	nw: Float32Array;
	nb: Float32Array;
	trunk: Lin;
	policy: Lin;
	value: Lin;
	aux: Lin;
	locPol: Lin | null;
	linkPol: Lin | null;
	locIndex: Int32Array; // [27][84] into the input, OBS = zero
	polIndex: Int32Array; // [228] into [27 x 32 loc logits, 39 link logits, zero]
	kernel?: EntityKernel;
	// scratch
	h: Float32Array;
	x: Float32Array;
	qkvBuf: Float32Array;
	att: Float32Array;
	ff: Float32Array;
	scores: Float64Array;
	inBuf: Float32Array;
}

function decodeF32(b64: string): Float32Array {
	const binary = atob(b64);
	const bytes = new Uint8Array(binary.length);
	for (let i = 0; i < binary.length; i++) {
		bytes[i] = binary.charCodeAt(i);
	}
	return new Float32Array(bytes.buffer);
}

function compactIndex(): Int32Array {
	const width = LOCS.f + 4 * SLOTS.f + 2 * MERCH.f;
	const out = new Int32Array(27 * width);
	let k = 0;
	for (let loc = 0; loc < 27; loc++) {
		for (let j = 0; j < LOCS.f; j++) out[k++] = LOCS.start + loc * LOCS.f + j;
		const sl = LOC_SLOTS[loc] as number[];
		for (let q = 0; q < 4; q++) {
			const s = sl[q];
			for (let j = 0; j < SLOTS.f; j++) out[k++] = s === undefined ? OBS : SLOTS.start + s * SLOTS.f + j;
		}
		const ml = MERCHANT_LOC.flatMap((l, m) => (l === loc ? [m] : []));
		for (let q = 0; q < 2; q++) {
			const m = ml[q];
			for (let j = 0; j < MERCH.f; j++) out[k++] = m === undefined ? OBS : MERCH.start + m * MERCH.f + j;
		}
	}
	return out;
}

function policyIndex(): Int32Array {
	const zero = 27 * LOC_POLICY + 39;
	const idx = new Int32Array(POLICY).fill(zero);
	const where = new Map<number, [number, number]>();
	LOC_SLOTS.forEach((ss, loc) => ss.forEach((s, j) => where.set(s, [loc, j])));
	BUILD_TARGETS.forEach(([s, ind], k) => {
		const [loc, j] = where.get(s) as [number, number];
		idx[BUILD_OFF + k] = loc * LOC_POLICY + j * 6 + ind;
	});
	for (let li = 0; li < 39; li++) idx[LINK_OFF + li] = 27 * LOC_POLICY + li;
	for (const [s, [loc, j]] of where) idx[SLOT_OFF + s] = loc * LOC_POLICY + 24 + j;
	MERCHANT_LOC.forEach((loc, m) => {
		const jm = MERCHANT_LOC.flatMap((l, x) => (l === loc ? [x] : [])).indexOf(m);
		for (const beer of [0, 1]) idx[MERCH_OFF + m * 2 + beer] = loc * LOC_POLICY + 28 + jm * 2 + beer;
	});
	return idx;
}

export function loadEntity(json: EntityJson): EntityModel {
	const c = json.config;
	if (json.format !== ENTITY_FORMAT || c.tokens !== "compact" || json.inputSize !== OBS || json.policySize !== POLICY) {
		throw new Error(`entity net: only compact tokens on the ${OBS}-input layout are supported (${json.format}, ${c.tokens})`);
	}
	if (json.obsHash !== obsLayoutHash(2) || json.actionVersion !== ACTION_VERSION) {
		throw new Error(`entity net: trained on observation ${json.obsHash} / actions v${json.actionVersion}, this engine has ${obsLayoutHash(2)} / v${ACTION_VERSION}`);
	}
	const t = (name: string, n: number) => {
		const a = decodeF32(json.tensors[name] ?? "");
		if (a.length !== n) throw new Error(`entity net: bad tensor ${name} (${a.length}, expected ${n})`);
		return a;
	};
	const lin = (name: string, inSize: number, outSize: number): Lin => ({
		inSize, outSize, w: t(`${name}.weight`, inSize * outSize), b: t(`${name}.bias`, outSize),
	});
	const d = c.d;
	const ff = 4 * d;
	const nGlob = GLOBAL.reduce((a, [s, e]) => a + e - s, 0);
	const locW = LOCS.f + 4 * SLOTS.f + 2 * MERCH.f;
	const nTok = 2 + 27 + LINKS.n + SEATS;
	const entityPolicy = c.policy === "entity";
	return {
		d, heads: c.heads, hidden: c.hidden, tokens: nTok, entityPolicy,
		global: lin("proj.global", nGlob + 3 * CARDS, d),
		locs: lin("proj.locs", locW, d),
		links: lin("proj.links", LINKS.f, d),
		players: lin("proj.players", PLAYERS.reduce((a, [, f]) => a + f, 0), d),
		embed: t("embed", nTok * d),
		layers: Array.from({ length: c.layers }, (_, i) => {
			const p = `encoder.layers.${i}`;
			return {
				n1w: t(`${p}.norm1.weight`, d), n1b: t(`${p}.norm1.bias`, d),
				qkv: { inSize: d, outSize: 3 * d, w: t(`${p}.self_attn.in_proj_weight`, 3 * d * d), b: t(`${p}.self_attn.in_proj_bias`, 3 * d) },
				out: lin(`${p}.self_attn.out_proj`, d, d),
				n2w: t(`${p}.norm2.weight`, d), n2b: t(`${p}.norm2.bias`, d),
				ff1: lin(`${p}.linear1`, d, ff),
				ff2: lin(`${p}.linear2`, ff, d),
			};
		}),
		nw: t("norm.weight", d), nb: t("norm.bias", d),
		trunk: lin("trunk", 2 * d, c.hidden),
		policy: lin("policy", c.hidden, POLICY),
		value: lin("value", c.hidden, SEATS),
		aux: lin("aux", c.hidden, SEATS),
		locPol: entityPolicy ? lin("loc_pol", d, LOC_POLICY) : null,
		linkPol: entityPolicy ? lin("link_pol", d, 1) : null,
		locIndex: compactIndex(),
		polIndex: policyIndex(),
		h: new Float32Array(nTok * d),
		x: new Float32Array(nTok * d),
		qkvBuf: new Float32Array(nTok * 3 * d),
		att: new Float32Array(nTok * d),
		ff: new Float32Array(nTok * ff),
		scores: new Float64Array(nTok),
		inBuf: new Float32Array(Math.max(locW, nGlob + 3 * CARDS, 63)),
	};
}

// Y[t] = b + W X[t] for T rows (W [out][in]); four rows at a time share each weight row read
function matmul(L: Lin, X: Float32Array, xOff: number, T: number, Y: Float32Array, yOff: number): void {
	const { inSize: n, outSize: m, w, b } = L;
	let t = 0;
	for (; t + 4 <= T; t += 4) {
		const x0 = xOff + t * n, x1 = x0 + n, x2 = x1 + n, x3 = x2 + n;
		const y0 = yOff + t * m;
		for (let o = 0; o < m; o++) {
			const r = o * n;
			let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
			for (let i = 0; i < n; i++) {
				const wi = w[r + i] as number;
				s0 += wi * (X[x0 + i] as number);
				s1 += wi * (X[x1 + i] as number);
				s2 += wi * (X[x2 + i] as number);
				s3 += wi * (X[x3 + i] as number);
			}
			const bo = b[o] as number;
			Y[y0 + o] = s0 + bo;
			Y[y0 + m + o] = s1 + bo;
			Y[y0 + 2 * m + o] = s2 + bo;
			Y[y0 + 3 * m + o] = s3 + bo;
		}
	}
	for (; t < T; t++) {
		const x0 = xOff + t * n;
		const y0 = yOff + t * m;
		for (let o = 0; o < m; o++) {
			const r = o * n;
			let s = 0;
			for (let i = 0; i < n; i++) s += (w[r + i] as number) * (X[x0 + i] as number);
			Y[y0 + o] = s + (b[o] as number);
		}
	}
}

function layerNorm(X: Float32Array, T: number, d: number, g: Float32Array, b: Float32Array, Y: Float32Array): void {
	for (let t = 0; t < T; t++) {
		const o = t * d;
		let mu = 0;
		for (let i = 0; i < d; i++) mu += X[o + i] as number;
		mu /= d;
		let v = 0;
		for (let i = 0; i < d; i++) {
			const z = (X[o + i] as number) - mu;
			v += z * z;
		}
		const inv = 1 / Math.sqrt(v / d + 1e-5);
		for (let i = 0; i < d; i++) Y[o + i] = ((X[o + i] as number) - mu) * inv * (g[i] as number) + (b[i] as number);
	}
}

// erf, |error| < 1.2e-7 (Numerical Recipes erfc Chebyshev fit)
function erf(x: number): number {
	const z = Math.abs(x);
	const t = 1 / (1 + 0.5 * z);
	const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
		t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
	return x >= 0 ? 1 - r : r - 1;
}

export interface EntityOutput {
	policy: Float64Array;
	value: Float64Array;
	aux: Float64Array;
}

// the optional WebAssembly build in engine/wasm-net (Rust, SIMD): the encoder layers ~10x faster than the JS loops below
export interface EntityKernel {
	memory: { buffer: ArrayBuffer };
	hPtr: number;
	encode: (h: number) => void;
}

interface WasmExports {
	memory: { buffer: ArrayBuffer };
	alloc: (n: number) => number;
	set_weights: (w: number, d: number, layers: number, heads: number, tokens: number) => void;
	encode: (h: number) => void;
}

// Moves the encoder weights (transposed to [in][out]) into the module and makes entityForward use it.
export function useWasm(m: EntityModel, exports: Record<string, unknown>): void {
	const e = exports as unknown as WasmExports;
	const { d, heads: H, tokens: T } = m;
	if (d % 16 !== 0 || (d / H) % 4 !== 0 || d / H > 32) {
		throw new Error(`entity wasm: needs d % 16 == 0 and head size a multiple of 4 up to 32 (d ${d}, heads ${H})`);
	}
	const parts: [Float32Array, number, number][] = []; // (tensor, in, out); out 0 = vector
	for (const L of m.layers) {
		parts.push([L.n1w, 0, 0], [L.n1b, 0, 0], [L.qkv.w, L.qkv.inSize, L.qkv.outSize], [L.qkv.b, 0, 0], [L.out.w, d, d], [L.out.b, 0, 0],
			[L.n2w, 0, 0], [L.n2b, 0, 0], [L.ff1.w, L.ff1.inSize, L.ff1.outSize], [L.ff1.b, 0, 0], [L.ff2.w, L.ff2.inSize, L.ff2.outSize], [L.ff2.b, 0, 0]);
	}
	parts.push([m.nw, 0, 0], [m.nb, 0, 0]);
	const n = parts.reduce((a, [t]) => a + t.length, 0);
	const wPtr = e.alloc(n);
	const hPtr = e.alloc(T * d);
	e.set_weights(wPtr, d, m.layers.length, H, T); // allocates scratch: views only after this
	const view = new Float32Array(e.memory.buffer, wPtr, n);
	let k = 0;
	for (const [t, nIn, nOut] of parts) {
		if (!nOut) {
			view.set(t, k);
		} else {
			for (let i = 0; i < nIn; i++) for (let o = 0; o < nOut; o++) view[k + i * nOut + o] = t[o * nIn + i] as number;
		}
		k += t.length;
	}
	m.kernel = { memory: e.memory, hPtr, encode: e.encode };
}

// the search's evaluator (like az.netEvaluator for the MLP); observation layout level 2
export function entityEvaluator(m: EntityModel): Evaluator {
	return (s) => {
		const me = toMove(s);
		const out = entityForward(m, encodeObservation(s, me, 2));
		return toEvaluation(out.policy, out.value, me, s.numPlayers, out.aux);
	};
}

export function entityForward(m: EntityModel, obs: Float32Array): EntityOutput {
	const { d, tokens: T, h, x, inBuf } = m;
	const at = (i: number) => (i < OBS ? (obs[i] as number) : 0);
	// tokens
	h.fill(0, 0, d);
	let k = 0;
	for (const [s, e] of GLOBAL) for (let i = s; i < e; i++) inBuf[k++] = obs[i] as number;
	for (let i = 0; i < 3 * CARDS; i++) inBuf[k++] = obs[CARDS_START + i] as number;
	matmul(m.global, inBuf, 0, 1, h, d);
	const locW = m.locs.inSize;
	const locIn = new Float32Array(27 * locW);
	for (let i = 0; i < locIn.length; i++) locIn[i] = at(m.locIndex[i] as number);
	matmul(m.locs, locIn, 0, 27, h, 2 * d);
	matmul(m.links, obs, LINKS.start, LINKS.n, h, 29 * d);
	const pf = m.players.inSize;
	const plIn = new Float32Array(SEATS * pf);
	for (let seat = 0; seat < SEATS; seat++) {
		let q = seat * pf;
		for (const [s, f] of PLAYERS) for (let j = 0; j < f; j++) plIn[q++] = obs[s + seat * f + j] as number;
	}
	matmul(m.players, plIn, 0, SEATS, h, (29 + LINKS.n) * d);
	for (let i = 0; i < T * d; i++) h[i] = (h[i] as number) + (m.embed[i] as number);
	if (m.kernel) {
		// WebAssembly encoder (layers + final LayerNorm), result into x
		const k = m.kernel;
		new Float32Array(k.memory.buffer, k.hPtr, T * d).set(h);
		k.encode(k.hPtr);
		x.set(new Float32Array(k.memory.buffer, k.hPtr, T * d));
	} else {
		encodeJs(m);
	}
	return heads(m);
}

function encodeJs(m: EntityModel): void {
	const { d, tokens: T, h, x, qkvBuf, att, ff, scores } = m;
	const H = m.heads;
	const hd = d / H;
	const scale = 1 / Math.sqrt(hd);
	const F = 4 * d;
	for (const L of m.layers) {
		layerNorm(h, T, d, L.n1w, L.n1b, x);
		matmul(L.qkv, x, 0, T, qkvBuf, 0);
		for (let head = 0; head < H; head++) {
			const qo = head * hd, ko = d + head * hd, vo = 2 * d + head * hd;
			for (let i = 0; i < T; i++) {
				const qi = i * 3 * d + qo;
				let mx = -Infinity;
				for (let j = 0; j < T; j++) {
					const kj = j * 3 * d + ko;
					let s = 0;
					for (let c = 0; c < hd; c++) s += (qkvBuf[qi + c] as number) * (qkvBuf[kj + c] as number);
					s *= scale;
					scores[j] = s;
					if (s > mx) mx = s;
				}
				let z = 0;
				for (let j = 0; j < T; j++) {
					const e = Math.exp((scores[j] as number) - mx);
					scores[j] = e;
					z += e;
				}
				const ao = i * d + head * hd;
				for (let c = 0; c < hd; c++) att[ao + c] = 0;
				for (let j = 0; j < T; j++) {
					const p = (scores[j] as number) / z;
					const vj = j * 3 * d + vo;
					for (let c = 0; c < hd; c++) att[ao + c] = (att[ao + c] as number) + p * (qkvBuf[vj + c] as number);
				}
			}
		}
		matmul(L.out, att, 0, T, x, 0);
		for (let i = 0; i < T * d; i++) h[i] = (h[i] as number) + (x[i] as number);
		layerNorm(h, T, d, L.n2w, L.n2b, x);
		matmul(L.ff1, x, 0, T, ff, 0);
		for (let i = 0; i < T * F; i++) {
			const v = ff[i] as number;
			ff[i] = 0.5 * v * (1 + erf(v * Math.SQRT1_2));
		}
		matmul(L.ff2, ff, 0, T, x, 0);
		for (let i = 0; i < T * d; i++) h[i] = (h[i] as number) + (x[i] as number);
	}
	layerNorm(h, T, d, m.nw, m.nb, x);
}

function heads(m: EntityModel): EntityOutput {
	const { d, tokens: T, x } = m;
	// pooled = relu(trunk([class token, mean of tokens]))
	const cat = new Float32Array(2 * d);
	for (let c = 0; c < d; c++) {
		cat[c] = x[c] as number;
		let s = 0;
		for (let t = 0; t < T; t++) s += x[t * d + c] as number;
		cat[d + c] = s / T;
	}
	const pooled = new Float32Array(m.hidden);
	matmul(m.trunk, cat, 0, 1, pooled, 0);
	for (let i = 0; i < pooled.length; i++) if ((pooled[i] as number) < 0) pooled[i] = 0;
	const p32 = new Float32Array(POLICY);
	const v32 = new Float32Array(SEATS);
	const a32 = new Float32Array(SEATS);
	matmul(m.policy, pooled, 0, 1, p32, 0);
	matmul(m.value, pooled, 0, 1, v32, 0);
	matmul(m.aux, pooled, 0, 1, a32, 0);
	const policy = Float64Array.from(p32);
	if (m.locPol && m.linkPol) {
		const e = new Float32Array(27 * LOC_POLICY + LINKS.n + 1);
		matmul(m.locPol, x, 2 * d, 27, e, 0);
		matmul(m.linkPol, x, 29 * d, LINKS.n, e, 27 * LOC_POLICY);
		for (let i = 0; i < POLICY; i++) policy[i] = (policy[i] as number) + (e[m.polIndex[i] as number] as number);
	}
	return { policy, value: Float64Array.from(v32), aux: Float64Array.from(a32) };
}
