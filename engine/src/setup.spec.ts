import assert from "node:assert/strict";
import { test } from "node:test";
import { CARDS, MERCHANT_SLOTS, MERCHANT_TILE_MIX, SELLABLE_MASK, COTTON, MANUFACTURER, POTTERY, deckFor } from "./data.ts";
import { CANAL, RAIL, actionsPerTurn, cloneState, newGame, toMove, applyStep, legalSteps, replay } from "./game.ts";
import { passTurn } from "./test-kit.ts";

test("4p deck has 64 cards; 2p 40; 3p 54", () => {
	assert.equal(deckFor(4).length, 64);
	assert.equal(deckFor(3).length, 54);
	assert.equal(deckFor(2).length, 40);
	assert.equal(CARDS.length, 66);
});

test("ruling 12: setup deals 8 each and one face-down discard each", () => {
	const s = newGame(4, 3);
	for (const p of s.players) {
		assert.equal(p.hand.length, 8);
		assert.equal(p.discard.length, 1);
		assert.equal(p.money, 17);
		assert.equal(p.incomeSpace, 10);
		assert.equal(p.vp, 0);
	}
	assert.equal(s.deck.length, 64 - 32 - 4);
	const all = [...s.deck, ...s.players.flatMap((p) => [...p.hand, ...p.discard])].sort((a, b) => a - b);
	assert.deepEqual(all, deckFor(4));
	assert.equal(s.coalMarket, 13);
	assert.equal(s.ironMarket, 8);
	assert.equal(s.wildLocPile, 4);
	assert.equal(s.wildIndPile, 4);
});

test("ruling 8: 4p merchant tiles are blank x3, any x1, cotton x2, manufacturer x2, pottery x1; beer only beside non-blank", () => {
	for (let seed = 0; seed < 20; seed++) {
		const s = newGame(4, seed);
		const tiles = s.merchTiles.slice().sort((a, b) => a - b);
		const expected = [0, 0, 0, 1 << COTTON, 1 << COTTON, 1 << MANUFACTURER, 1 << MANUFACTURER, 1 << POTTERY, SELLABLE_MASK].sort(
			(a, b) => a - b,
		);
		assert.deepEqual(tiles, expected);
		s.merchTiles.forEach((t, i) => assert.equal(s.merchBeer[i], t > 0));
	}
	assert.equal(MERCHANT_TILE_MIX[4]?.length, 9);
	assert.equal(MERCHANT_SLOTS.length, 9);
});

test("2p leaves Warrington and Nottingham out; 3p leaves Nottingham out", () => {
	const two = newGame(2, 1);
	const three = newGame(3, 1);
	MERCHANT_SLOTS.forEach((m, i) => {
		assert.equal(two.merchTiles[i] === -1, m.minPlayers > 2);
		assert.equal(three.merchTiles[i] === -1, m.minPlayers > 3);
	});
});

test("same seed gives the same game; clone continues the same random stream", () => {
	const a = newGame(4, 42);
	const b = newGame(4, 42);
	assert.deepEqual(a, b);
	assert.notDeepEqual(newGame(4, 43).deck, a.deck);
	const c = cloneState(a);
	assert.deepEqual(c, a);
	c.players[0]!.hand.push(99);
	assert.notEqual(a.players[0]!.hand.length, c.players[0]!.hand.length);
});

test("ruling 14: only canal round 1 has one action; every later round (rail round 1 too) has two", () => {
	const s = newGame(4, 5);
	assert.equal(actionsPerTurn(s), 1);
	const first = toMove(s);
	passTurn(s);
	assert.notEqual(toMove(s), first, "one action ends the turn in round 1");
	while (s.round === 1) {
		passTurn(s);
	}
	assert.equal(actionsPerTurn(s), 2);
	const p = toMove(s);
	passTurn(s);
	assert.equal(toMove(s), p, "second action still pending");
	while (s.era === CANAL) {
		passTurn(s);
	}
	assert.equal(s.era, RAIL);
	assert.equal(s.round, 1);
	assert.equal(actionsPerTurn(s), 2);
});

test("all-pass game: canal lasts 8 rounds and rail 8 rounds at 4 players; hands refill to 8", () => {
	const s = newGame(4, 9);
	let canalRounds = 0;
	while (s.era === CANAL) {
		canalRounds = s.round;
		const p = toMove(s);
		const before = s.deck.length;
		passTurn(s);
		if (toMove(s) !== p && before > 0) {
			assert.equal(s.players[p]!.hand.length, 8);
		}
	}
	assert.equal(canalRounds, 8);
	let railRounds = 0;
	while (!s.over) {
		railRounds = s.round;
		passTurn(s);
	}
	assert.equal(railRounds, 8);
});

test("turn order: least spent goes first, ties keep previous relative order", () => {
	const s = newGame(4, 11);
	const order = s.order.slice();
	// round 1: player in seat order[2] spends 3 on a canal link (anywhere: no presence yet)
	for (let i = 0; i < 4; i++) {
		const p = toMove(s);
		if (i === 2) {
			const step = legalSteps(s).find((st) => st.a === "link");
			assert.ok(step);
			applyStep(s, step);
			assert.equal(s.players[p]!.money, 14);
		} else {
			passTurn(s);
		}
	}
	assert.deepEqual(s.order, [order[0], order[1], order[3], order[2]]);
});

test("ruling 12: rail era reshuffles all 64 cards and deals 8 each with no face-down discard", () => {
	const s = newGame(4, 13);
	while (s.era === CANAL) {
		passTurn(s);
	}
	for (const p of s.players) {
		assert.equal(p.hand.length, 8);
		assert.equal(p.discard.length, 0);
	}
	assert.equal(s.deck.length, 32);
});

test("replay reproduces a game from its log", () => {
	const s = newGame(4, 21);
	const steps = [];
	for (let i = 0; i < 40; i++) {
		const legal = legalSteps(s);
		const st = legal[(i * 7) % legal.length]!;
		steps.push(st);
		applyStep(s, st);
	}
	assert.deepEqual(replay({ v: 1, numPlayers: 4, seed: 21, steps }), s);
});
