// Agents for the Node tools: everything in src/ai/registry.ts plus the network agents,
// whose weights are read from disk (once per thread).
//   az:w=<weights.json>[,sims=200,c=1.25,noise=10,noiseFrac=0.25,fpu=0.1,score=0]
//      [,bonus=brewery.cotton,bonusW=1]   (v6 style opponents: scoring variant, src/ai/style.ts)
//   az-policy:w=<weights.json>   (the network's prior alone, no search)

import { readFileSync } from "node:fs";
import type { Agent } from "../src/ai/agents.ts";
import { AZ_DEFAULTS, type AzOptions, azAgent, netEvaluator, policyAgent } from "../src/ai/az.ts";
import { type Net, type WeightsJson, loadNet } from "../src/ai/net.ts";
import { makeAgent as makeBaseAgent, parseSpec } from "../src/ai/registry.ts";
import { parseBonusTypes } from "../src/ai/style.ts";
import { obsLayoutHash } from "../src/observation.ts";

const nets = new Map<string, Net>();

export function netFor(path: string): Net {
	let net = nets.get(path);
	if (!net) {
		net = loadNet(JSON.parse(readFileSync(path, "utf8")) as WeightsJson);
		nets.set(path, net);
	}
	return net;
}

// Whether the network in this weights file reads the extended observation (without
// loading it when it is evaluated elsewhere, e.g. on the GPU).
const exts = new Map<string, number>();
export function netExt(path: string): number {
	let ext = nets.get(path)?.ext ?? exts.get(path);
	if (ext === undefined) {
		const hash = (JSON.parse(readFileSync(path, "utf8")) as WeightsJson).obsHash;
		ext = Math.max(0, [0, 1, 2].findIndex((lv) => hash === obsLayoutHash(lv)));
		exts.set(path, ext);
	}
	return ext;
}

// Main thread: load the networks named in the agent specs into shared memory, to pass to
// workers in workerData. Worker: adopt them (structured clone keeps the weights shared; the
// small activation buffers are copied, so each thread has its own).
export function shareNets(specs: readonly (string | null | undefined)[]): Record<string, Net> {
	const out: Record<string, Net> = {};
	for (const spec of specs) {
		const w = spec ? parseSpec(spec).strs.w : undefined;
		if (w && !out[w]) {
			out[w] = loadNet(JSON.parse(readFileSync(w, "utf8")) as WeightsJson, true);
		}
	}
	return out;
}

export function adoptNets(shared: Record<string, Net> | undefined): void {
	for (const [path, net] of Object.entries(shared ?? {})) {
		nets.set(path, net);
	}
}

// The weights and search options of an "az:..." spec, null for any other agent.
export function azSpec(spec: string): { w: string; opt: AzOptions } | null {
	const { name, opts, strs } = parseSpec(spec);
	if (name !== "az") {
		return null;
	}
	if (!strs.w) {
		throw new Error(`${spec}: missing w=<weights.json>`);
	}
	return {
		w: strs.w,
		opt: {
			sims: opts.sims ?? AZ_DEFAULTS.sims,
			c: opts.c ?? AZ_DEFAULTS.c,
			noiseAlpha: opts.noise ?? AZ_DEFAULTS.noiseAlpha,
			noiseFrac: opts.noiseFrac ?? AZ_DEFAULTS.noiseFrac,
			fpu: opts.fpu ?? AZ_DEFAULTS.fpu,
			score: opts.score ?? AZ_DEFAULTS.score,
			...(strs.bonus ? { bonus: { types: parseBonusTypes(strs.bonus), w: opts.bonusW ?? 1 } } : {}),
		},
	};
}

export function makeAgent(spec: string): Agent {
	const { name, strs } = parseSpec(spec);
	if (name === "az-policy") {
		if (!strs.w) {
			throw new Error(`${spec}: missing w=<weights.json>`);
		}
		return policyAgent(netEvaluator(netFor(strs.w)));
	}
	const az = azSpec(spec);
	return az ? azAgent(netEvaluator(netFor(az.w)), az.opt) : makeBaseAgent(spec);
}
