import { type Agent, greedyAgent, heuristicAgent, randomAgent } from "./agents.ts";
import { mctsAgent } from "./mcts.ts";

export function parseSpec(spec: string): { name: string; opts: Record<string, number>; strs: Record<string, string> } {
	const at = spec.indexOf(":");
	const name = at < 0 ? spec : spec.slice(0, at);
	const opts: Record<string, number> = {};
	const strs: Record<string, string> = {};
	for (const kv of (at < 0 ? "" : spec.slice(at + 1)).split(",").filter(Boolean)) {
		const eq = kv.indexOf("=");
		strs[kv.slice(0, eq)] = kv.slice(eq + 1);
		opts[kv.slice(0, eq)] = Number(kv.slice(eq + 1));
	}
	return { name, opts, strs };
}

// name[:key=value,...], e.g. "mcts:sims=200" (only the first ":" separates the name, so
// values may be Windows paths; they must not contain ",")
export function makeAgent(spec: string): Agent {
	const { name, opts } = parseSpec(spec);
	switch (name) {
		case "random":
			return randomAgent;
		case "greedy":
			return greedyAgent;
		case "heuristic":
			return heuristicAgent(opts.beam ?? 6);
		case "mcts":
		case "heuristic-mcts":
			return mctsAgent({ sims: opts.sims ?? 200, depth: opts.depth ?? 12, c: opts.c ?? 0.7 });
		default:
			throw new Error(`unknown agent ${spec}`);
	}
}
