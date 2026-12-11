// Training records written by self-play and read by ai/train.py.
//
// One file holds the samples of a few whole games. Layout: one JSON header line (padded
// with spaces so the binary part starts at a multiple of 8), then these arrays, each
// starting at a multiple of 4 bytes, little-endian:
//   obs     f16 [n * obsSize]    observation of the player to move (encodeObservation)
//   value   f32 [n * 4]          final win share by seat, rotated so 0 = player to move
//   aux     f32 [n * 4]          final (VP - average VP) / 20, same rotation
//   q       f32 [n * 4]          the search's root estimate of the win shares, same rotation
//                                (NaN when the search gives none)
//   game    i32 [n]              game seed (validation sets are split by game)
//   nLegal  u16 [n]              number of legal steps (0: a value-only sample, no policy target)
//   tokens  u8  [t * 4]          each legal step's flat policy indices, padded with POLICY_SIZE
//   policy  f32 [t]              search visit share per legal step
// where t is the sum of nLegal.

import { ACTION_VERSION, MAX_TOKENS, POLICY_SIZE, flatTokens } from "../src/encoding.ts";
import type { GameState, Step } from "../src/game.ts";
import { encodeObservation, obsLayoutHash, obsSize as obsSizeOf } from "../src/observation.ts";

export const RECORD_FORMAT = "brass-records-2";
const SEATS = 4;

interface Pending {
	obs: Float32Array;
	me: number;
	q: Float32Array;
	tokens: Uint8Array;
	policy: Float32Array;
}

interface Done extends Pending {
	value: Float32Array;
	aux: Float32Array;
	game: number;
}

// the search's root estimate rotated so 0 = player to move (NaN when there is none)
function rotatedQ(s: GameState, me: number, rootValue?: readonly number[]): Float32Array {
	const q = new Float32Array(SEATS).fill(Number.NaN);
	if (rootValue) {
		q.fill(0);
		for (let k = 0; k < s.numPlayers; k++) {
			q[k] = rootValue[(me + k) % s.numPlayers] as number;
		}
	}
	return q;
}

export class RecordWriter {
	private pending: Pending[] = [];
	private done: Done[] = [];
	// observations in the extended layout (the recording network's)
	readonly ext: number;

	constructor(ext: boolean | number = false) {
		this.ext = ext === true ? 1 : ext === false ? 0 : ext;
	}

	// A decision by the player to move in `s`, with the search's visit counts per legal step.
	add(s: GameState, me: number, steps: readonly Step[], visits: readonly number[], rootValue?: readonly number[]): void {
		const total = visits.reduce((a, b) => a + b, 0);
		const tokens = new Uint8Array(steps.length * MAX_TOKENS).fill(POLICY_SIZE);
		steps.forEach((st, i) => {
			flatTokens(st).forEach((f, j) => {
				tokens[i * MAX_TOKENS + j] = f;
			});
		});
		const policy = Float32Array.from(visits, (v) => v / total);
		this.pending.push({ obs: encodeObservation(s, me, this.ext), me, q: rotatedQ(s, me, rootValue), tokens, policy });
	}

	// A position without a policy target (a fast search's decision): only the value and
	// auxiliary heads train on it.
	addValueOnly(s: GameState, me: number, rootValue?: readonly number[]): void {
		this.pending.push({ obs: encodeObservation(s, me, this.ext), me, q: rotatedQ(s, me, rootValue), tokens: new Uint8Array(0), policy: new Float32Array(0) });
	}

	// The game is over: fill in the outcome for its decisions.
	// `result`: targets other than the real result (v6 style bonus: the recorded agent's variant)
	finishGame(s: GameState, game: number, result?: { vp: number[]; shares: number[] }): void {
		const r = result ?? s.result;
		if (!r) {
			throw new Error("game not over");
		}
		const n = s.numPlayers;
		const mean = r.vp.reduce((a, b) => a + b, 0) / n;
		for (const p of this.pending) {
			const value = new Float32Array(SEATS);
			const aux = new Float32Array(SEATS);
			for (let k = 0; k < n; k++) {
				const q = (p.me + k) % n;
				value[k] = r.shares[q] as number;
				aux[k] = ((r.vp[q] as number) - mean) / 20;
			}
			this.done.push({ ...p, value, aux, game });
		}
		this.pending = [];
	}

	// Appends the finished games of another writer (games played side by side each have
	// their own writer).
	absorb(other: RecordWriter): void {
		if (other.ext !== this.ext) {
			throw new Error("records of different observation layouts");
		}
		this.done.push(...other.done);
	}

	get samples(): number {
		return this.done.length;
	}

	toBuffer(): Buffer {
		const n = this.done.length;
		const t = this.done.reduce((a, d) => a + d.policy.length, 0);
		const obsSize = obsSizeOf(this.ext);
		const sizes: [string, number][] = [
			["obs", n * obsSize * 2],
			["value", n * SEATS * 4],
			["aux", n * SEATS * 4],
			["q", n * SEATS * 4],
			["game", n * 4],
			["nLegal", n * 2],
			["tokens", t * MAX_TOKENS],
			["policy", t * 4],
		];
		const offsets: Record<string, number> = {};
		let at = 0;
		for (const [name, bytes] of sizes) {
			offsets[name] = at;
			at += Math.ceil(bytes / 4) * 4;
		}
		const header = {
			format: RECORD_FORMAT,
			obsHash: obsLayoutHash(this.ext),
			obsSize,
			// the extended layout starts with the base one: older records are padded with zeros
			obsBase: obsLayoutHash(),
			actionVersion: ACTION_VERSION,
			policySize: POLICY_SIZE,
			maxTokens: MAX_TOKENS,
			seats: SEATS,
			n,
			t,
			offsets,
		};
		let line = JSON.stringify(header);
		line += " ".repeat(7 - ((line.length + 1 + 7) % 8)) + "\n";
		const head = Buffer.from(line, "utf8");
		const body = Buffer.alloc(at);
		const obs = new Float16Array(body.buffer, body.byteOffset + (offsets.obs as number), n * obsSize);
		const value = new Float32Array(body.buffer, body.byteOffset + (offsets.value as number), n * SEATS);
		const aux = new Float32Array(body.buffer, body.byteOffset + (offsets.aux as number), n * SEATS);
		const q = new Float32Array(body.buffer, body.byteOffset + (offsets.q as number), n * SEATS);
		const game = new Int32Array(body.buffer, body.byteOffset + (offsets.game as number), n);
		const nLegal = new Uint16Array(body.buffer, body.byteOffset + (offsets.nLegal as number), n);
		const tokens = new Uint8Array(body.buffer, body.byteOffset + (offsets.tokens as number), t * MAX_TOKENS);
		const policy = new Float32Array(body.buffer, body.byteOffset + (offsets.policy as number), t);
		let j = 0;
		this.done.forEach((d, i) => {
			obs.set(d.obs, i * obsSize);
			value.set(d.value, i * SEATS);
			aux.set(d.aux, i * SEATS);
			q.set(d.q, i * SEATS);
			game[i] = d.game;
			nLegal[i] = d.policy.length;
			tokens.set(d.tokens, j * MAX_TOKENS);
			policy.set(d.policy, j);
			j += d.policy.length;
		});
		return Buffer.concat([head, body]);
	}
}
