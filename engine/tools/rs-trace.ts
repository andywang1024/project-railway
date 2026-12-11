// Reference traces for the Rust engine (engine-rs, bin/trace.rs prints the same format).
// Plays random games and prints, per position, the full state and the legal steps in a
// canonical text form, and (with --obs) the observation's f32 bit patterns; the two outputs
// must be identical.
// Usage: node tools/rs-trace.ts --games 20 --seed 1 [--players 4] [--obs] [--det]
//   --det: also print a determinized copy (seat to move) of every position

import { parseArgs } from "node:util";
import { type GameState, type Step, applyStep, legalSteps, newGame, toMove } from "../src/game.ts";
import { determinize, encodeObservation } from "../src/observation.ts";
import { randInt, seedRng } from "../src/rng.ts";

const { values } = parseArgs({
	options: {
		games: { type: "string", default: "20" },
		seed: { type: "string", default: "1" },
		players: { type: "string", default: "4" },
		obs: { type: "boolean", default: false },
		det: { type: "boolean", default: false },
	},
});

const b = (x: boolean) => (x ? 1 : 0);

export function stateLine(s: GameState): string {
	const o: number[] = [s.numPlayers, ...s.rng.map((x) => x >>> 0), s.era, s.round, b(s.firstRound), ...s.order, s.turnPos, s.actionsDone];
	for (const p of s.players) {
		o.push(p.money, p.incomeSpace, p.vp, p.hand.length, ...p.hand, p.discard.length, ...p.discard, ...p.mat, p.spent);
	}
	for (const t of s.slots) {
		if (t) {
			o.push(t.owner, t.type, t.level, b(t.flipped), t.cubes);
		} else {
			o.push(-1);
		}
	}
	o.push(...s.links, s.coalMarket, s.ironMarket, ...s.merchTiles, ...s.merchBeer.map(b), s.deck.length, ...s.deck, s.wildLocPile, s.wildIndPile);
	const pk = s.pending;
	o.push(!pk ? 0 : pk.k === "rail2" ? 1 : pk.k === "dev2" ? 2 : pk.k === "sell" ? 3 : 4, pk?.k === "sell" ? pk.freeDev : pk?.k === "freeDev" ? pk.n : 0);
	o.push(s.shortfall.length, ...s.shortfall, b(s.eraEnding), s.eraScores.length);
	for (const e of s.eraScores) {
		o.push(e.era, ...e.link, ...e.industry);
	}
	o.push(b(s.over));
	if (s.result) {
		o.push(...s.result.vp, ...s.result.incomeLevel, ...s.result.money, ...s.result.ranking, s.result.winners.length, ...s.result.winners);
	}
	return o.join(",");
}

export function stepText(st: Step): string {
	switch (st.a) {
		case "build":
			return `B:${st.card}:${st.slot}:${st.ind}`;
		case "link":
			return `L:${st.card}:${st.link}`;
		case "link2":
			return `L2:${st.link}`;
		case "develop":
			return `D:${st.card}:${st.ind}`;
		case "develop2":
			return `D2:${st.ind}`;
		case "sell":
			return `S:${st.card}:${st.slot}:${st.merchant}:${b(st.mbeer)}`;
		case "sell2":
			return `S2:${st.slot}:${st.merchant}:${b(st.mbeer)}`;
		case "freeDev":
			return `F:${st.ind}`;
		case "loan":
			return `N:${st.card}`;
		case "scout":
			return `C:${st.cards.join(":")}`;
		case "pass":
			return `P:${st.card}`;
		case "stop":
			return "X";
		case "shortSell":
			return `SS:${st.slot}`;
	}
}

function obsLine(s: GameState, me: number): string {
	const f = encodeObservation(s, me, 2);
	return Array.from(new Uint32Array(f.buffer, f.byteOffset, f.length), (x) => x.toString(16)).join(",");
}

const games = Number(values.games);
const seed0 = Number(values.seed);
const players = Number(values.players);
const out: string[] = [];
for (let g = 0; g < games; g++) {
	const s = newGame(players, seed0 + g);
	const rng = seedRng((seed0 + g) * 7 + 1);
	const drng = seedRng((seed0 + g) * 11 + 3);
	let n = 0;
	while (!s.over) {
		out.push(`g${g} n${n} S ${stateLine(s)}`);
		const legal = legalSteps(s);
		out.push(`g${g} n${n} L ${legal.map(stepText).join(" ")}`);
		if (values.obs) {
			out.push(`g${g} n${n} O ${obsLine(s, toMove(s))}`);
		}
		if (values.det) {
			const d = determinize(s, toMove(s), drng);
			out.push(`g${g} n${n} D ${stateLine(d)}`);
		}
		applyStep(s, legal[randInt(rng, legal.length)] as Step);
		n++;
	}
	out.push(`g${g} end ${stateLine(s)}`);
	if (out.length > 20000) {
		process.stdout.write(`${out.join("\n")}\n`);
		out.length = 0;
	}
}
process.stdout.write(`${out.join("\n")}\n`);
