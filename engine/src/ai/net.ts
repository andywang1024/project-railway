// Residual MLP inference (weights trained by ai/train.py, format "brass-resmlp-1").
//
//   h = relu(W_in x + b_in)
//   per block: h = relu(h + W2 relu(W1 h + b1) + b2)
//   policy = W_p h + b_p   (POLICY_SIZE logits: all action layers concatenated)
//   value  = W_v h + b_v   (4 logits: win share per seat, rotated so 0 = player to move)
//   aux    = W_a h + b_a   (4 outputs: (final VP - average) / 20 per seat)
//
// Weights are stored input-major ([in][out]) so zero inputs skip whole rows (the
// observation is mostly zeros). Activations are accumulated in double precision, which
// keeps this within 1e-5 of the PyTorch reference (ai/parity.py).

import { ACTION_VERSION, POLICY_SIZE } from "../encoding.ts";
import { OBS_SIZE, obsLayoutHash, obsSize } from "../observation.ts";

export const NET_FORMAT = "brass-resmlp-1";
const SEATS = 4;

export interface WeightsJson {
	format: string;
	obsHash: string;
	actionVersion: number;
	inputSize: number;
	policySize: number;
	hidden: number;
	blocks: number;
	dtype: "f32" | "f16";
	// base64 little-endian, input-major: "in.w", "in.b", "b0.1.w", "b0.1.b", "b0.2.w", ...,
	// "policy.w", "policy.b", "value.w", "value.b", "aux.w", "aux.b"
	tensors: Record<string, string>;
	meta?: Record<string, unknown>;
}

interface Layer {
	inSize: number;
	outSize: number;
	w: Float32Array;
	b: Float32Array;
}

export interface Net {
	hidden: number;
	// input layout: the extended observation (encodeObservation(s, me, true)) or the base one
	ext: number;
	input: Layer;
	blocks: { fc1: Layer; fc2: Layer }[];
	policy: Layer;
	value: Layer;
	aux: Layer;
	h: Float64Array;
	t: Float64Array;
	u: Float64Array;
	meta: Record<string, unknown>;
}

export interface NetOutput {
	policy: Float64Array;
	value: Float64Array;
	aux: Float64Array;
}

function halfToFloat(h: number): number {
	const sign = h & 0x8000 ? -1 : 1;
	const exponent = (h >> 10) & 0x1f;
	const fraction = h & 0x3ff;
	if (exponent === 0) {
		return sign * 2 ** -14 * (fraction / 1024);
	}
	if (exponent === 0x1f) {
		return fraction ? Number.NaN : sign * Number.POSITIVE_INFINITY;
	}
	return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

// `shared`: put the weights in shared memory, so worker threads can use one copy (one
// copy stays in the CPU cache; one per thread does not).
function decodeFloats(b64: string, dtype: "f32" | "f16", shared: boolean): Float32Array {
	const binary = atob(b64);
	const bytes = new Uint8Array(binary.length);
	for (let i = 0; i < binary.length; i++) {
		bytes[i] = binary.charCodeAt(i);
	}
	const n = dtype === "f32" ? bytes.length / 4 : bytes.length / 2;
	const out = new Float32Array(shared ? new SharedArrayBuffer(n * 4) : new ArrayBuffer(n * 4));
	if (dtype === "f32") {
		out.set(new Float32Array(bytes.buffer));
		return out;
	}
	for (let i = 0; i < out.length; i++) {
		out[i] = halfToFloat((bytes[i * 2] as number) | ((bytes[i * 2 + 1] as number) << 8));
	}
	return out;
}

export function loadNet(json: WeightsJson, shared = false): Net {
	if (json.format !== NET_FORMAT) {
		throw new Error(`unknown weights format ${json.format}`);
	}
	// observation layout level (0 base, 1 extended, 2 extended + beer)
	const ext = [0, 1, 2].find((lv) => json.obsHash === obsLayoutHash(lv) && json.inputSize === obsSize(lv));
	if (ext === undefined) {
		throw new Error(`weights were trained on observation layout ${json.obsHash}, this engine has ${obsLayoutHash()}`);
	}
	if (json.actionVersion !== ACTION_VERSION || json.policySize !== POLICY_SIZE) {
		throw new Error(`weights use action encoding v${json.actionVersion}, this engine has v${ACTION_VERSION}`);
	}
	const layer = (name: string, inSize: number, outSize: number): Layer => {
		const w = decodeFloats(json.tensors[`${name}.w`] ?? "", json.dtype, shared);
		const b = decodeFloats(json.tensors[`${name}.b`] ?? "", json.dtype, shared);
		if (w.length !== inSize * outSize || b.length !== outSize) {
			throw new Error(`bad tensor shape for ${name}`);
		}
		return { inSize, outSize, w, b };
	};
	const H = json.hidden;
	return {
		hidden: H,
		ext,
		input: layer("in", obsSize(ext), H),
		blocks: Array.from({ length: json.blocks }, (_, i) => ({ fc1: layer(`b${i}.1`, H, H), fc2: layer(`b${i}.2`, H, H) })),
		policy: layer("policy", H, POLICY_SIZE),
		value: layer("value", H, SEATS),
		aux: layer("aux", H, SEATS),
		h: new Float64Array(H),
		t: new Float64Array(H),
		u: new Float64Array(H),
		meta: json.meta ?? {},
	};
}

// y = b + x W (no activation)
function dense(layer: Layer, x: ArrayLike<number>, y: Float64Array): void {
	const { inSize, outSize, w, b } = layer;
	for (let o = 0; o < outSize; o++) {
		y[o] = b[o] as number;
	}
	for (let i = 0; i < inSize; i++) {
		const xi = x[i] as number;
		if (xi === 0) {
			continue;
		}
		const row = i * outSize;
		for (let o = 0; o < outSize; o++) {
			y[o] = (y[o] as number) + xi * (w[row + o] as number);
		}
	}
}

function relu(y: Float64Array): void {
	for (let o = 0; o < y.length; o++) {
		if ((y[o] as number) < 0) {
			y[o] = 0;
		}
	}
}

export function forward(net: Net, x: Float32Array): NetOutput {
	const { h, t, u } = net;
	dense(net.input, x, h);
	relu(h);
	for (const blk of net.blocks) {
		dense(blk.fc1, h, t);
		relu(t);
		dense(blk.fc2, t, u);
		for (let o = 0; o < net.hidden; o++) {
			const v = (h[o] as number) + (u[o] as number);
			h[o] = v > 0 ? v : 0;
		}
	}
	const policy = new Float64Array(POLICY_SIZE);
	const value = new Float64Array(SEATS);
	const aux = new Float64Array(SEATS);
	dense(net.policy, h, policy);
	dense(net.value, h, value);
	dense(net.aux, h, aux);
	return { policy, value, aux };
}

// A small randomly initialised network, for tests and benchmarks.
export function randomNet(hidden: number, blocks: number, seed: number): Net {
	let x = seed >>> 0 || 1;
	const rand = () => {
		x ^= x << 13;
		x ^= x >>> 17;
		x ^= x << 5;
		return (x >>> 0) / 4294967296 - 0.5;
	};
	const layer = (inSize: number, outSize: number): Layer => ({
		inSize,
		outSize,
		w: Float32Array.from({ length: inSize * outSize }, () => (2 * rand()) / Math.sqrt(inSize)),
		b: Float32Array.from({ length: outSize }, () => 0.1 * rand()),
	});
	return {
		hidden,
		ext: 0,
		input: layer(OBS_SIZE, hidden),
		blocks: Array.from({ length: blocks }, () => ({ fc1: layer(hidden, hidden), fc2: layer(hidden, hidden) })),
		policy: layer(hidden, POLICY_SIZE),
		value: layer(hidden, SEATS),
		aux: layer(hidden, SEATS),
		h: new Float64Array(hidden),
		t: new Float64Array(hidden),
		u: new Float64Array(hidden),
		meta: {},
	};
}
