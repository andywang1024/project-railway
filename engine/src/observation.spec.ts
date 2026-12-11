import assert from "node:assert/strict";
import { test } from "node:test";
import { WILD_IND_CARD, WILD_LOC_CARD } from "./data.ts";
import { type GameState, CANAL, RAIL, applyStep, legalSteps, newGame, toMove } from "./game.ts";
import { checkInvariants } from "./invariants.ts";
import { OBS_NAMES, OBS_SIZE, determinize, encodeObservation, obsLayoutHash, publicDiscards } from "./observation.ts";
import { pickByPolicy, seedPolicy } from "./random-play.ts";
import { seedRng } from "./rng.ts";

function positions(games: number, every: number): GameState[] {
	const out: GameState[] = [];
	for (let g = 0; g < games; g++) {
		const s = newGame(2 + (g % 3), 50000 + g);
		const rng = seedRng(g + 7);
		let i = 0;
		while (!s.over) {
			if (i++ % every === 0) {
				out.push(structuredClone(s));
			}
			applyStep(s, pickByPolicy(s, legalSteps(s), rng, seedPolicy(g)));
		}
	}
	return out;
}

const sample = positions(30, 5);

test("observation layout: fixed size, unique names, versioned hash", () => {
	assert.equal(new Set(OBS_NAMES).size, OBS_SIZE);
	assert.match(obsLayoutHash(), /^obs1-\d+-[0-9a-f]+$/);
	for (const s of sample.slice(0, 50)) {
		const o = encodeObservation(s, toMove(s));
		assert.equal(o.length, OBS_SIZE);
		assert.ok(o.every((x) => Number.isFinite(x)));
	}
});

test("no leak: redrawing everything hidden leaves the observation and the legal steps unchanged", () => {
	let checked = 0;
	for (const s of sample) {
		const me = toMove(s);
		const before = encodeObservation(s, me);
		const legal = JSON.stringify(legalSteps(s));
		for (let k = 0; k < 3; k++) {
			const d = determinize(s, me, seedRng(k * 7919 + checked));
			assert.deepEqual(encodeObservation(d, me), before, "observation depends on hidden information");
			assert.equal(JSON.stringify(legalSteps(d)), legal, "legal steps depend on hidden information");
			checked++;
		}
	}
	assert.ok(checked > 1000);
});

test("determinize keeps everything public, conserves cards, changes the hidden parts and the rng", () => {
	let deckChanged = 0;
	let handsChanged = 0;
	let total = 0;
	for (const s of sample) {
		const me = toMove(s);
		const d = determinize(s, me, seedRng(total + 1));
		const d2 = determinize(s, me, seedRng(total + 2));
		total++;
		assert.deepEqual(checkInvariants(d), [], "card multiset or other invariant broken");
		assert.deepEqual(d.players[me]!.hand, s.players[me]!.hand, "own hand changed");
		s.players.forEach((pl, q) => {
			assert.equal(d.players[q]!.hand.length, pl.hand.length);
			assert.equal(d.players[q]!.hand.includes(WILD_LOC_CARD), pl.hand.includes(WILD_LOC_CARD));
			assert.equal(d.players[q]!.hand.includes(WILD_IND_CARD), pl.hand.includes(WILD_IND_CARD));
			assert.deepEqual(publicDiscards(d, q), publicDiscards(s, q));
		});
		assert.equal(d.deck.length, s.deck.length);
		assert.deepEqual({ ...d, players: null, deck: null, rng: null }, { ...s, players: null, deck: null, rng: null }, "board or markets changed");
		assert.notDeepEqual(d.rng, s.rng, "rng not reseeded");
		assert.notDeepEqual(d.rng, d2.rng);
		if (d.deck.join() !== s.deck.join()) {
			deckChanged++;
		}
		if (s.players.some((pl, q) => q !== me && pl.hand.join() !== d.players[q]!.hand.join())) {
			handsChanged++;
		}
	}
	assert.ok(deckChanged > total * 0.5, `deck reshuffled in ${deckChanged}/${total}`);
	assert.ok(handsChanged > total * 0.9, `opponent hands redrawn in ${handsChanged}/${total}`);
});

test("the Rail Era deal of a determinized game differs from the real one", () => {
	const s = newGame(4, 77);
	const rng = seedRng(3);
	while (s.era === CANAL && !(s.deck.length === 0 && s.round >= 6)) {
		applyStep(s, pickByPolicy(s, legalSteps(s), rng, "uniform"));
	}
	const me = toMove(s);
	const real = structuredClone(s);
	const d = determinize(s, me, seedRng(99));
	const finish = (x: GameState) => {
		const r = seedRng(5);
		while (x.era === CANAL) {
			const steps = legalSteps(x).filter((st) => st.a === "pass" || st.a === "stop" || st.a === "shortSell" || st.a === "freeDev");
			applyStep(x, steps[0] ?? (pickByPolicy(x, legalSteps(x), r, "uniform")));
		}
	};
	finish(real);
	finish(d);
	assert.equal(real.era, RAIL);
	assert.notDeepEqual(d.players[me]!.hand, real.players[me]!.hand, "the searcher would know its own rail hand");
});

test("public information does change the observation", () => {
	const s = newGame(4, 5);
	const me = toMove(s);
	const base = encodeObservation(s, me);
	const t = structuredClone(s);
	t.players[(me + 1) % 4]!.money += 5;
	assert.notDeepEqual(encodeObservation(t, me), base);
	const u = structuredClone(s);
	u.players[me]!.hand[0] = u.deck[0]!;
	assert.notDeepEqual(encodeObservation(u, me), base, "own hand is visible");
});
