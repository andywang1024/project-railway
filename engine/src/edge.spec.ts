// Rare situations an AI could stumble into (or exploit) during training.

import assert from "node:assert/strict";
import { test } from "node:test";
import { BREWERY, COAL, COTTON, IRON, MANUFACTURER, POTTERY, SELLABLE_MASK, WILD_IND_CARD, WILD_LOC_CARD } from "./data.ts";
import { CANAL, MARKET, RAIL, applyStep, coalPrice, ironPrice, legalSteps, type GameState } from "./game.ts";
import { isLegal, linkId, locCard, matTo, me, passTurn, put, road, scenario, setHand, slot, tryStep } from "./test-kit.ts";

function railScenario(): GameState {
	const s = scenario();
	s.era = RAIL;
	s.firstRound = false;
	return s;
}

test("market prices: 2 coal bought across the empty edge cost 7 + 8; iron 5 + 6", () => {
	assert.equal(coalPrice(1), 7);
	assert.equal(coalPrice(0), 8);
	assert.equal(ironPrice(1), 5);
	assert.equal(ironPrice(0), 6);
	const s = scenario();
	const p = me(s);
	s.players[p]!.money = 100;
	s.coalMarket = 1;
	road(s, "birmingham", "oxford", (p + 1) % 4);
	matTo(s, p, MANUFACTURER, 3);
	setHand(s, p, [locCard("birmingham")]);
	applyStep(s, { a: "build", card: locCard("birmingham"), slot: slot("birmingham", 1), ind: MANUFACTURER });
	assert.equal(s.players[p]!.spent, 12 + 7 + 8);
	assert.equal(s.coalMarket, 0);
});

test("a full market takes no cubes from a new mine; a nearly full one only fills its gaps", () => {
	const s = scenario();
	const p = me(s);
	road(s, "coalbrookdale", "shrewsbury", (p + 1) % 4);
	s.coalMarket = 14;
	setHand(s, p, [locCard("coalbrookdale"), locCard("coalbrookdale", 1)]);
	applyStep(s, { a: "build", card: locCard("coalbrookdale"), slot: slot("coalbrookdale", 2), ind: COAL });
	const t = s.slots[slot("coalbrookdale", 2)]!;
	assert.equal(t.cubes, 2);
	assert.ok(!t.flipped);
	assert.equal(s.players[p]!.money, 12);
	const r = scenario();
	const q = me(r);
	r.ironMarket = 9;
	setHand(r, q, [locCard("dudley")]);
	put(r, slot("dudley", 0), (q + 1) % 4, COAL, 2, { cubes: 3 });
	applyStep(r, { a: "build", card: locCard("dudley"), slot: slot("dudley", 1), ind: IRON });
	assert.equal(r.ironMarket, 10);
	assert.equal(r.slots[slot("dudley", 1)]!.cubes, 3, "one cube moved into the single £1 gap");
	assert.equal(r.players[q]!.money, 17 - 5 + 1);
});

test("income level caps at 30 (space 99) and a loan exactly to -10 is allowed", () => {
	const s = scenario();
	const p = me(s);
	s.firstRound = false;
	s.players[p]!.incomeSpace = 97;
	put(s, slot("birmingham", 0), p, COTTON, 1);
	road(s, "birmingham", "oxford", (p + 1) % 4);
	s.merchTiles = new Array(9).fill(SELLABLE_MASK);
	s.merchBeer = new Array(9).fill(true);
	setHand(s, p, [locCard("dudley"), locCard("dudley", 1)]);
	applyStep(s, { a: "sell", card: locCard("dudley"), slot: slot("birmingham", 0), merchant: 3, mbeer: true });
	assert.equal(s.players[p]!.incomeSpace, 99);
	s.players[p]!.incomeSpace = 3; // level -7
	applyStep(s, { a: "loan", card: locCard("dudley", 1) });
	assert.equal(s.players[p]!.incomeSpace, 0);
	assert.equal(s.players[p]!.money, 17 + 30);
});

test("double rail: both links' coal from one mine empties it mid-action and pays its owner", () => {
	const r = railScenario();
	const p = me(r);
	const o = (p + 1) % 4;
	r.players[p]!.money = 40;
	put(r, slot("birmingham", 0), p, COTTON, 2, { flipped: true });
	put(r, slot("dudley", 0), o, COAL, 2, { cubes: 2 });
	put(r, slot("stafford", 0), p, BREWERY, 2, { cubes: 2 });
	const income = r.players[o]!.incomeSpace;
	setHand(r, p, [locCard("stafford", 1)]);
	applyStep(r, { a: "link", card: locCard("stafford", 1), link: linkId("birmingham", "dudley") });
	applyStep(r, { a: "link2", link: linkId("dudley", "wolverhampton") });
	const mine = r.slots[slot("dudley", 0)]!;
	assert.equal(mine.cubes, 0);
	assert.ok(mine.flipped);
	assert.equal(r.players[o]!.incomeSpace, income + 7);
	assert.equal(r.players[p]!.spent, 15);
});

test("one rail-era brewery can supply both beers of a 2-beer sale, and flips once emptied", () => {
	const r = railScenario();
	const p = me(r);
	r.merchTiles = new Array(9).fill(SELLABLE_MASK);
	r.merchBeer = new Array(9).fill(false);
	put(r, slot("birmingham", 3), p, MANUFACTURER, 5);
	put(r, slot("worcester", 0), p, COTTON, 2, { flipped: true });
	put(r, slot("stafford", 0), p, BREWERY, 2, { cubes: 2 });
	road(r, "birmingham", "oxford", (p + 1) % 4);
	setHand(r, p, [locCard("dudley")]);
	applyStep(r, { a: "sell", card: locCard("dudley"), slot: slot("birmingham", 3), merchant: 3, mbeer: false, beer: [slot("stafford", 0), slot("stafford", 0)] });
	assert.ok(r.slots[slot("stafford", 0)]!.flipped);
	assert.ok(r.slots[slot("birmingham", 3)]!.flipped);
});

test("explicit sources that break the rules are rejected without changing anything", () => {
	const r = railScenario();
	const p = me(r);
	const o = (p + 1) % 4;
	r.merchTiles = new Array(9).fill(SELLABLE_MASK);
	r.merchBeer = new Array(9).fill(false);
	put(r, slot("birmingham", 0), p, COTTON, 2);
	put(r, slot("stafford", 0), o, BREWERY, 2, { cubes: 2 }); // opponent, not connected
	put(r, slot("worcester", 0), p, BREWERY, 2, { cubes: 1 });
	road(r, "birmingham", "oxford", o);
	setHand(r, p, [locCard("dudley")]);
	const before = structuredClone(r);
	const base = { a: "sell", card: locCard("dudley"), slot: slot("birmingham", 0), merchant: 3, mbeer: false } as const;
	assert.ok(!tryStep(r, { ...base, beer: [slot("stafford", 0)] }), "unconnected opponent brewery");
	assert.ok(!tryStep(r, { ...base, beer: [slot("birmingham", 0)] }), "not a brewery");
	assert.ok(!tryStep(r, { ...base, beer: [] }), "too few");
	assert.ok(!tryStep(r, { ...base, beer: [slot("worcester", 0), slot("worcester", 0)] }), "too many / more than the tile holds");
	assert.deepEqual(r, before);
	assert.ok(tryStep(r, { ...base, beer: [slot("worcester", 0)] }));
});

test("explicit coal: a tie may be broken either way, a farther mine or the market may not", () => {
	const r = railScenario();
	const p = me(r);
	put(r, slot("birmingham", 0), p, COTTON, 2, { flipped: true });
	put(r, slot("dudley", 0), 1, COAL, 2, { cubes: 1 });
	put(r, slot("tamworth", 0), 2, COAL, 2, { cubes: 1 });
	road(r, "birmingham", "oxford", 3);
	setHand(r, p, [locCard("stafford")]);
	const link = linkId("birmingham", "walsall");
	const base = { a: "link", card: locCard("stafford"), link } as const;
	road(r, "birmingham", "dudley", 1);
	road(r, "birmingham", "tamworth", 2);
	assert.ok(tryStep(structuredClone(r), { ...base, coal: [slot("dudley", 0)] }));
	assert.ok(tryStep(structuredClone(r), { ...base, coal: [slot("tamworth", 0)] }));
	assert.ok(!tryStep(structuredClone(r), { ...base, coal: [MARKET] }));
	assert.ok(!tryStep(structuredClone(r), { ...base, coal: [slot("dudley", 0), slot("tamworth", 0)] }), "one coal only");
});

test("canal round end: a shortfall is resolved before canal scoring, and the sold tile does not score", () => {
	const s = scenario();
	const p = s.order[0] as number;
	put(s, slot("birmingham", 0), p, COTTON, 1, { flipped: true }); // 5 VP if scored
	put(s, slot("dudley", 0), p, COAL, 1, { cubes: 0, flipped: true }); // 1 VP
	s.players[p]!.incomeSpace = 5; // income -5
	s.players[p]!.money = 0;
	// last canal round: deck empty, one card each
	s.firstRound = false;
	s.round = 8;
	s.deck = [];
	s.players.forEach((pl, i) => (pl.hand = [locCard("dudley", i % 2)]));
	for (let i = 0; i < 4; i++) {
		passTurn(s);
	}
	assert.equal(s.era, CANAL, "scoring waits for the shortfall");
	assert.deepEqual(s.shortfall, [p]);
	assert.equal(s.eraScores.length, 0);
	applyStep(s, { a: "shortSell", slot: slot("birmingham", 0) }); // +6 -> money 1
	assert.equal(s.era, RAIL);
	assert.equal(s.eraScores[0]!.industry[p], 1, "only the coal mine scored");
	assert.equal(s.players[p]!.vp, 1 + 0);
	assert.equal(s.players[p]!.money, 1);
});

test("a player who scouts runs out of cards early and is skipped, other players keep their two actions", () => {
	const s = scenario();
	while (s.round === 1) {
		passTurn(s);
	}
	const p = s.order[0] as number;
	const hand = s.players[p]!.hand;
	applyStep(s, { a: "scout", cards: hand.slice(0, 3) });
	assert.equal(s.players[p]!.hand.length, 7);
	assert.ok(s.players[p]!.hand.includes(WILD_LOC_CARD) && s.players[p]!.hand.includes(WILD_IND_CARD));
	// play on to the end of the canal era: every main action still uses exactly one card
	let main = 0;
	while (s.era === CANAL) {
		passTurn(s);
		main++;
	}
	assert.ok(main > 0);
});

test("legal steps never contain a step that would leave the player with negative money", () => {
	for (let seed = 0; seed < 30; seed++) {
		const s = scenario(seed);
		s.players.forEach((pl) => (pl.money = seed % 7));
		for (const st of legalSteps(s)) {
			const c = structuredClone(s);
			applyStep(c, st);
			assert.ok(c.players.every((pl) => pl.money >= 0), JSON.stringify(st));
		}
	}
});

test("14 link tiles: the 15th link is impossible, and a double rail needs two tiles left", () => {
	const s = scenario();
	const p = me(s);
	s.players[p]!.money = 100;
	setHand(s, p, [locCard("dudley")]);
	put(s, slot("birmingham", 0), p, COTTON, 1);
	// 14 canals owned by p
	const canals = [
		["birmingham", "coventry"], ["birmingham", "dudley"], ["birmingham", "oxford"], ["birmingham", "tamworth"],
		["birmingham", "walsall"], ["birmingham", "worcester"], ["burtonOnTrent", "derby"], ["burtonOnTrent", "stone"],
		["burtonOnTrent", "tamworth"], ["burtonOnTrent", "walsall"], ["cannock", "stafford"], ["cannock", "walsall"],
		["cannock", "wolverhampton"], ["dudley", "kidderminster"],
	] as const;
	for (const [a, b] of canals) {
		road(s, a, b, p);
	}
	assert.ok(!isLegal(s, (st) => st.a === "link"), "no link tile left");
	s.links[linkId("dudley", "kidderminster")] = -1;
	assert.ok(isLegal(s, (st) => st.a === "link"), "13 used: one more allowed");

	const r = railScenario();
	const q = me(r);
	r.players[q]!.money = 100;
	setHand(r, q, [locCard("stafford")]);
	put(r, slot("birmingham", 0), q, COTTON, 2, { flipped: true });
	put(r, slot("stafford", 0), q, BREWERY, 2, { cubes: 2 });
	put(r, slot("dudley", 0), (q + 1) % 4, COAL, 4, { cubes: 5 });
	const rails = canals.filter(([a, b]) => !(a === "burtonOnTrent" && b === "walsall") && !(a === "birmingham" && b === "dudley"));
	for (const [a, b] of rails) {
		road(r, a, b, q);
	}
	// 12 rails used: the first link takes the 13th tile, a second would be the 14th
	applyStep(r, { a: "link", card: locCard("stafford"), link: linkId("birmingham", "dudley") });
	assert.equal(r.pending?.k, "rail2");
	road(r, "coalbrookdale", "wolverhampton", q);
	assert.ok(!isLegal(r, (st) => st.a === "link2"), "14 used after the first link: no second");
});

test("ruling 3: in a double rail, the first link connects the second link to its coal", () => {
	const r = railScenario();
	const p = me(r);
	r.players[p]!.money = 40;
	put(r, slot("birmingham", 0), p, COTTON, 2, { flipped: true });
	put(r, slot("dudley", 0), (p + 1) % 4, COAL, 2, { cubes: 3 });
	put(r, slot("stafford", 0), p, BREWERY, 2, { cubes: 2 });
	setHand(r, p, [locCard("stafford", 1)]);
	applyStep(r, { a: "link", card: locCard("stafford", 1), link: linkId("birmingham", "dudley") });
	// Birmingham-Tamworth touches neither Dudley nor any mine: its coal comes through the first link
	applyStep(r, { a: "link2", link: linkId("birmingham", "tamworth"), coal: [slot("dudley", 0)] });
	assert.equal(r.slots[slot("dudley", 0)]!.cubes, 1);
	assert.equal(r.players[p]!.spent, 15);
});

test("ruling 3: rail coal distance counts from the far end too", () => {
	const r = railScenario();
	const p = me(r);
	put(r, slot("walsall", 1), p, MANUFACTURER, 2, { flipped: true });
	// building walsall-birmingham: the only mine is Tamworth, next to Birmingham (the far end)
	put(r, slot("tamworth", 0), (p + 1) % 4, COAL, 2, { cubes: 3 });
	road(r, "birmingham", "tamworth", (p + 1) % 4);
	setHand(r, p, [locCard("stafford")]);
	for (const [a, b] of [["walsall", "birmingham"], ["birmingham", "walsall"]] as const) {
		const c = structuredClone(r);
		assert.ok(tryStep(c, { a: "link", card: locCard("stafford"), link: linkId(a, b) }), `${a}-${b}`);
		assert.equal(c.slots[slot("tamworth", 0)]!.cubes, 2);
	}
});

test("pottery: lightbulb tiles block Develop but can still be built; the 0-cost potteries need coal", () => {
	const s = scenario();
	const p = me(s);
	s.players[p]!.money = 0;
	matTo(s, p, POTTERY, 2);
	road(s, "stafford", "cannock", (p + 1) % 4);
	put(s, slot("cannock", 1), (p + 1) % 4, COAL, 2, { cubes: 1 });
	setHand(s, p, [locCard("stafford")]);
	assert.ok(isLegal(s, (st) => st.a === "build" && st.ind === POTTERY), "pottery II costs £0 + 1 coal");
	applyStep(s, { a: "build", card: locCard("stafford"), slot: slot("stafford", 1), ind: POTTERY });
	assert.equal(s.players[p]!.money, 0);
	assert.ok(s.slots[slot("cannock", 1)]!.flipped);
});
