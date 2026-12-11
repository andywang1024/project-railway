// Batched network evaluation through ai/infer_server.py (protocol described there).
//
// A worker plays many games side by side. Each game is a generator that yields the states
// it needs evaluated (EvalRequest) and is resumed with their Evaluation; runBatched sends
// the waiting states of all games as one request per network. The games are split into two
// lanes, so one lane's search runs on the CPU while the other's batch is on the GPU.

import { Socket, connect } from "node:net";
import type { Agent, SearchInfo } from "../src/ai/agents.ts";
import { type AzOptions, type Evaluation, type Evaluator, azSearchSteps, netEvaluator, toEvaluation } from "../src/ai/az.ts";
import { POLICY_SIZE } from "../src/encoding.ts";
import { type GameState, type Step, toMove } from "../src/game.ts";
import { OBS_BEER_SIZE, OBS_EXT_SIZE, OBS_SIZE, encodeObservation, obsSize } from "../src/observation.ts";
import type { RngState } from "../src/rng.ts";
import { azSpec, makeAgent, netFor } from "./agents.ts";

const SEATS = 4;

export interface EvalRequest {
	// index into the client's network list
	net: number;
	state: GameState;
}

export type BatchedTask = Generator<EvalRequest, void, Evaluation>;

// A seat's player: a network search, evaluated by whoever drives the generators below, or
// any other agent, which plays on its own.
export type Player = { net: number; opt: AzOptions } | { agent: Agent };

// The players of agent specs; the networks they use are numbered in `nets`.
export class Players {
	readonly nets: string[] = [];

	player(spec: string): Player {
		const az = azSpec(spec);
		if (!az) {
			return { agent: makeAgent(spec) };
		}
		if (!this.nets.includes(az.w)) {
			this.nets.push(az.w);
		}
		return { net: this.nets.indexOf(az.w), opt: az.opt };
	}
}

export function* search(p: Player, s: GameState, rng: RngState): Generator<EvalRequest, SearchInfo | null, Evaluation> {
	if ("agent" in p) {
		return p.agent.search?.(s, rng) ?? null;
	}
	const it = azSearchSteps(s, p.opt, rng);
	let r = it.next();
	while (!r.done) {
		r = it.next(yield { net: p.net, state: r.value });
	}
	return r.value;
}

export function* choose(p: Player, s: GameState, rng: RngState): Generator<EvalRequest, Step, Evaluation> {
	return "agent" in p ? p.agent.choose(s, rng) : ((yield* search(p, s, rng)) as SearchInfo).step;
}

// Drives a game generator with the networks evaluated on this thread.
export function runLocally<T>(nets: readonly string[], task: Generator<EvalRequest, T, Evaluation>): T {
	const evaluators = nets.map((w) => netEvaluator(netFor(w)));
	let r = task.next();
	while (!r.done) {
		r = task.next((evaluators[r.value.net] as Evaluator)(r.value.state));
	}
	return r.value;
}

interface Answer {
	policy: Float32Array;
	value: Float32Array;
	aux: Float32Array;
}

export class GpuClient {
	private chunks: Buffer[] = [];
	private buffered = 0;
	private waiting: ((frame: Buffer) => void)[] = [];
	private readonly sock: Socket;
	// per network: whether it reads the extended observation
	private ext: number[] = [];

	private constructor(sock: Socket) {
		this.sock = sock;
		sock.setNoDelay(true);
		sock.on("data", (d: Buffer) => {
			this.chunks.push(d);
			this.buffered += d.length;
			this.drain();
		});
	}

	static async open(port: number, nets: readonly string[]): Promise<GpuClient> {
		const sock = await new Promise<Socket>((resolve, reject) => {
			const s = connect(port, "127.0.0.1", () => resolve(s));
			s.once("error", reject);
		});
		const client = new GpuClient(sock);
		const hello = JSON.parse((await client.request(Buffer.from(JSON.stringify({ nets })))).toString("utf8")) as { ok: boolean; inputSizes?: number[] };
		if (!hello.ok) {
			throw new Error("inference server refused the networks");
		}
		client.ext = nets.map((_, i) => Math.max(0, [OBS_SIZE, OBS_EXT_SIZE, OBS_BEER_SIZE].indexOf(hello.inputSizes?.[i] ?? OBS_SIZE)));
		return client;
	}

	close(): void {
		this.sock.end();
	}

	private drain(): void {
		for (;;) {
			if (this.buffered < 4) {
				return;
			}
			const head = this.chunks.length === 1 ? (this.chunks[0] as Buffer) : Buffer.concat(this.chunks);
			const n = head.readUInt32LE(0);
			if (head.length < 4 + n) {
				this.chunks = [head];
				return;
			}
			const frame = head.subarray(4, 4 + n);
			const rest = head.subarray(4 + n);
			this.chunks = rest.length > 0 ? [rest] : [];
			this.buffered = rest.length;
			(this.waiting.shift() as (frame: Buffer) => void)(frame);
		}
	}

	private request(payload: Buffer): Promise<Buffer> {
		const head = Buffer.alloc(4);
		head.writeUInt32LE(payload.length, 0);
		this.sock.write(Buffer.concat([head, payload]));
		return new Promise((resolve) => this.waiting.push(resolve));
	}

	async evaluate(net: number, states: readonly GameState[]): Promise<Answer> {
		const count = states.length;
		const ext = this.ext[net] ?? 0;
		const size = obsSize(ext);
		const payload = Buffer.alloc(8 + count * size * 2);
		payload.writeUInt32LE(net, 0);
		payload.writeUInt32LE(count, 4);
		const obs = new Float16Array(payload.buffer, payload.byteOffset + 8, count * size);
		states.forEach((s, i) => obs.set(encodeObservation(s, toMove(s), ext), i * size));
		const frame = await this.request(payload);
		// copy out of the socket buffer: the policy views outlive the frame
		const bytes = new Uint8Array(frame.subarray(4));
		if (frame.readUInt32LE(0) !== count || bytes.length !== count * (POLICY_SIZE + 2 * SEATS) * 4) {
			throw new Error("bad answer from the inference server");
		}
		return {
			policy: new Float32Array(bytes.buffer, 0, count * POLICY_SIZE),
			value: new Float32Array(bytes.buffer, count * POLICY_SIZE * 4, count * SEATS),
			aux: new Float32Array(bytes.buffer, count * (POLICY_SIZE + SEATS) * 4, count * SEATS),
		};
	}
}

interface Slot {
	task: BatchedTask;
	request: EvalRequest;
}

// Runs the tasks `next` hands out, `parallel` at a time, until it returns null.
export async function runBatched(client: GpuClient, next: () => BatchedTask | null, parallel: number): Promise<void> {
	// start a task and run it to its first request; null if there are no more tasks
	const start = (): Slot | null => {
		for (;;) {
			const task = next();
			if (!task) {
				return null;
			}
			const r = task.next();
			if (!r.done) {
				return { task, request: r.value };
			}
		}
	};
	const lanes: Slot[][] = [[], []];
	for (let i = 0; i < parallel; i++) {
		const slot = start();
		if (!slot) {
			break;
		}
		(lanes[i % 2] as Slot[]).push(slot);
	}
	const send = async (lane: Slot[]): Promise<Evaluation[]> => {
		const out = new Array<Evaluation>(lane.length);
		const byNet = new Map<number, number[]>();
		lane.forEach((sl, i) => {
			const list = byNet.get(sl.request.net) ?? [];
			list.push(i);
			byNet.set(sl.request.net, list);
		});
		await Promise.all(
			[...byNet].map(async ([net, idx]) => {
				const states = idx.map((i) => (lane[i] as Slot).request.state);
				const a = await client.evaluate(net, states);
				idx.forEach((i, k) => {
					const s = states[k] as GameState;
					out[i] = toEvaluation(a.policy.subarray(k * POLICY_SIZE, (k + 1) * POLICY_SIZE), a.value.subarray(k * SEATS, (k + 1) * SEATS), toMove(s), s.numPlayers, a.aux.subarray(k * SEATS, (k + 1) * SEATS));
				});
			}),
		);
		return out;
	};
	// resume each slot with its answer; finished tasks make room for new ones
	const advance = (lane: Slot[], answers: Evaluation[]): Slot[] => {
		const kept: Slot[] = [];
		lane.forEach((sl, i) => {
			const r = sl.task.next(answers[i] as Evaluation);
			if (!r.done) {
				kept.push({ task: sl.task, request: r.value });
				return;
			}
			const fresh = start();
			if (fresh) {
				kept.push(fresh);
			}
		});
		return kept;
	};
	const pending: (Promise<Evaluation[]> | null)[] = lanes.map((l) => (l.length > 0 ? send(l) : null));
	while (pending.some((p) => p)) {
		for (let k = 0; k < 2; k++) {
			const p = pending[k];
			if (!p) {
				continue;
			}
			lanes[k] = advance(lanes[k] as Slot[], await p);
			pending[k] = (lanes[k] as Slot[]).length > 0 ? send(lanes[k] as Slot[]) : null;
		}
	}
}
