// DIAGNOSTIC: how often does the engine's canonical resource-source pick hide a real choice?
// Needs a temporary patch in engine/src/game.ts (revert afterwards):
//
//   export const canonicalLog: { on: boolean; events: { type: number; owners: number[]; cubes: number[]; pick: number; p: number }[] } = { on: false, events: [] };
//   // at the end of canonical(), before `return best`:
//   if (canonicalLog.on && candidates.length > 1) {
//     canonicalLog.events.push({ type: (s.slots[best] as Tile).type, owners: candidates.map((si) => (s.slots[si] as Tile).owner),
//       cubes: candidates.map((si) => (s.slots[si] as Tile).cubes as number), pick: candidates.indexOf(best), p });
//   }
//
// Copy to engine/tools/ and run: node tools/_resource-ties.ts <weights.json> [games]
// Types: 1 = coal, 2 = iron, 5 = brewery.
import { applyStep, canonicalLog, legalSteps, newGame } from "../src/game.ts";
import { seedRng } from "../src/rng.ts";
import { makeAgent } from "./agents.ts";

const [w, gamesArg] = process.argv.slice(2) as [string, string?];
const games = Number(gamesArg ?? 200);
const agent = makeAgent(`az-policy:w=${w}`);
let steps = 0;
let stepsWithChoice = 0;
let stepsMaterial = 0;
const kinds = new Map<string, number>();
for (let g = 0; g < games; g++) {
	const s = newGame(4, 50_000 + g);
	const rng = seedRng(g + 1);
	while (!s.over) {
		legalSteps(s);
		const step = agent.choose(s, rng);
		canonicalLog.events.length = 0;
		canonicalLog.on = true;
		applyStep(s, step);
		canonicalLog.on = false;
		steps++;
		if (canonicalLog.events.length === 0) {
			continue;
		}
		stepsWithChoice++;
		let material = false;
		for (const e of canonicalLog.events) {
			const distinct = new Set(e.owners);
			const flipPick = e.cubes[e.pick] === 1;
			const flipOther = e.cubes.some((c, i) => i !== e.pick && (c === 1) !== flipPick);
			let kind: string;
			if (distinct.size > 1 && e.owners.includes(e.p)) {
				kind = "own vs opponent (engine takes own)";
			} else if (distinct.size > 1) {
				kind = "between opponents (engine takes lowest slot)";
			} else if (flipOther) {
				kind = "same owner, flip differs";
			} else {
				kind = "same owner, no difference";
			}
			const key = `type${e.type} | ${kind}`;
			kinds.set(key, (kinds.get(key) ?? 0) + 1);
			if (kind !== "same owner, no difference") {
				material = true;
			}
		}
		if (material) {
			stepsMaterial++;
		}
	}
}
console.log({ games, steps, stepsPerGame: +(steps / games).toFixed(1), stepsWithTie: stepsWithChoice, stepsMaterial, materialPerGame: +(stepsMaterial / games).toFixed(2), materialShareOfSteps: +(stepsMaterial / steps).toFixed(3) });
console.log([...kinds.entries()].sort((a, b) => b[1] - a[1]));
