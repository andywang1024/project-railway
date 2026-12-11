import assert from "node:assert/strict";
import { test } from "node:test";
import { BREWERY, COAL, COTTON, IRON, MANUFACTURER, POTTERY, WILD_IND_CARD, WILD_LOC_CARD, locIndex } from "./data.ts";
import { MARKET, RAIL, applyStep, type GameState, type Step } from "./game.ts";
import { indCard, isLegal, locCard, matTo, me, put, road, scenario, setHand, slot, tryStep } from "./test-kit.ts";

function railScenario(): GameState {
	const s = scenario();
	s.era = RAIL;
	s.firstRound = false;
	return s;
}

function canBuild(s: GameState, card: number, si: number, ind: number): boolean {
	return isLegal(s, (st) => st.a === "build" && st.card === card && st.slot === si && st.ind === ind);
}

test("location card builds at its town without a network", () => {
	const s = scenario();
	const p = me(s);
	put(s, slot("coalbrookdale", 2), p, COAL, 1);
	const c = locCard("leek");
	setHand(s, p, [c]);
	assert.ok(canBuild(s, c, slot("leek", 0), COTTON));
	assert.ok(!canBuild(s, c, slot("stone", 0), COTTON));
});

test("industry card needs the location in your network, unless you have nothing on the board", () => {
	const s = scenario();
	const p = me(s);
	const c = indCard(1 << COAL);
	setHand(s, p, [c]);
	assert.ok(canBuild(s, c, slot("dudley", 0), COAL), "empty board: anywhere");
	put(s, slot("birmingham", 0), p, COTTON, 1);
	assert.ok(!canBuild(s, c, slot("dudley", 0), COAL));
	road(s, "birmingham", "dudley", p);
	assert.ok(canBuild(s, c, slot("dudley", 0), COAL), "adjacent to own link");
});

test("ruling 9: farm breweries take a brewery card or wild industry card, never a wild location card", () => {
	const s = scenario();
	const p = me(s);
	road(s, "cannock", "northern", p);
	const farm = slot("northern");
	setHand(s, p, [indCard(1 << BREWERY), WILD_LOC_CARD, WILD_IND_CARD, locCard("cannock")]);
	assert.ok(canBuild(s, indCard(1 << BREWERY), farm, BREWERY));
	assert.ok(canBuild(s, WILD_IND_CARD, farm, BREWERY));
	assert.ok(!canBuild(s, WILD_LOC_CARD, farm, BREWERY));
	assert.ok(!canBuild(s, locCard("cannock"), farm, BREWERY));
});

test("ruling 9: the Kidderminster-Worcester link also connects the southern farm", () => {
	const s = scenario();
	const p = me(s);
	put(s, slot("worcester", 0), p, COTTON, 1);
	const c = indCard(1 << BREWERY);
	setHand(s, p, [c]);
	assert.ok(!canBuild(s, c, slot("southern"), BREWERY));
	road(s, "kidderminster", "worcester", p);
	assert.ok(canBuild(s, c, slot("southern"), BREWERY));
});

test("wild location card builds in any town", () => {
	const s = scenario();
	const p = me(s);
	put(s, slot("coalbrookdale", 2), p, COAL, 1);
	setHand(s, p, [WILD_LOC_CARD]);
	assert.ok(canBuild(s, WILD_LOC_CARD, slot("belper", 0), COTTON));
});

test("canal era: one tile per player per town; rail era allows more", () => {
	const s = scenario();
	const p = me(s);
	put(s, slot("birmingham", 0), p, COTTON, 1);
	const c = locCard("birmingham");
	setHand(s, p, [c]);
	assert.ok(!canBuild(s, c, slot("birmingham", 1), MANUFACTURER));
	const r = railScenario();
	const q = me(r);
	put(r, slot("birmingham", 0), q, COTTON, 2);
	setHand(r, q, [c]);
	r.players[q]!.money = 50;
	matTo(r, q, MANUFACTURER, 2);
	assert.ok(canBuild(r, c, slot("birmingham", 1), MANUFACTURER));
});

test("a vacant space showing only that industry must be used before a mixed space", () => {
	const s = scenario();
	const p = me(s);
	const c = locCard("birmingham");
	setHand(s, p, [c]);
	road(s, "birmingham", "oxford", (p + 1) % 4);
	assert.ok(!canBuild(s, c, slot("birmingham", 0), MANUFACTURER), "mixed cotton/manufacturer space");
	assert.ok(canBuild(s, c, slot("birmingham", 1), MANUFACTURER));
	put(s, slot("birmingham", 1), (p + 1) % 4, MANUFACTURER, 1);
	put(s, slot("birmingham", 3), (p + 1) % 4, MANUFACTURER, 1);
	assert.ok(canBuild(s, c, slot("birmingham", 0), MANUFACTURER), "single spaces taken");
});

test("ruling 2: level 1 tiles are canal only; brewery IV and pottery V are rail only; pottery I in both", () => {
	const r = railScenario();
	const p = me(r);
	r.players[p]!.money = 100;
	const stoke = locCard("stokeOnTrent");
	const derby = locCard("derby");
	setHand(r, p, [stoke, derby]);
	assert.ok(!canBuild(r, stoke, slot("stokeOnTrent", 0), COTTON), "cotton I blocks the stack in rail");
	assert.ok(canBuild(r, stoke, slot("stokeOnTrent", 1), POTTERY), "pottery I builds in rail");

	const s = scenario();
	const q = me(s);
	s.players[q]!.money = 100;
	setHand(s, q, [derby, locCard("stafford")]);
	matTo(s, q, BREWERY, 4);
	put(s, slot("coalbrookdale", 1), 3 - q, IRON, 1, { cubes: 4 });
	assert.ok(!canBuild(s, derby, slot("derby", 0), BREWERY), "brewery IV not in canal");
	matTo(s, q, POTTERY, 5);
	put(s, slot("coalbrookdale", 2), 3 - q, COAL, 4, { cubes: 5 });
	road(s, "coalbrookdale", "wolverhampton", 3 - q);
	road(s, "cannock", "wolverhampton", 3 - q);
	road(s, "cannock", "stafford", 3 - q);
	assert.ok(!canBuild(s, locCard("stafford"), slot("stafford", 1), POTTERY), "pottery V not in canal");
	const r2 = railScenario();
	const q2 = me(r2);
	r2.players[q2]!.money = 100;
	setHand(r2, q2, [locCard("stafford")]);
	matTo(r2, q2, POTTERY, 5);
	put(r2, slot("cannock", 1), 3 - q2, COAL, 4, { cubes: 5 });
	road(r2, "cannock", "stafford", 3 - q2);
	assert.ok(canBuild(r2, locCard("stafford"), slot("stafford", 1), POTTERY));
});

test("overbuild: own tile with a higher level of the same industry", () => {
	const r = railScenario();
	const p = me(r);
	r.players[p]!.money = 100;
	put(r, slot("birmingham", 0), p, COTTON, 1, { flipped: true });
	matTo(r, p, COTTON, 2);
	put(r, slot("dudley", 0), 3 - p, COAL, 2, { cubes: 2 });
	road(r, "birmingham", "dudley", 3 - p);
	const c = locCard("birmingham");
	setHand(r, p, [c]);
	assert.ok(canBuild(r, c, slot("birmingham", 0), COTTON));
	assert.ok(!canBuild(r, c, slot("birmingham", 0), MANUFACTURER), "different industry");
	put(r, slot("birmingham", 0), p, COTTON, 2);
	assert.ok(!isLegal(r, (st) => st.a === "build" && st.slot === slot("birmingham", 0)), "not a higher level");
});

test("overbuild opponent: only coal/iron, and only when none of that resource is on the board or market", () => {
	const r = railScenario();
	const p = me(r);
	const o = (p + 1) % 4;
	r.players[p]!.money = 100;
	put(r, slot("dudley", 0), o, COAL, 2, { cubes: 0, flipped: true });
	put(r, slot("cannock", 1), o, COAL, 2, { cubes: 1 });
	r.coalMarket = 0;
	matTo(r, p, COAL, 3);
	const c = locCard("dudley");
	setHand(r, p, [c]);
	assert.ok(!canBuild(r, c, slot("dudley", 0), COAL), "cube left on the board");
	put(r, slot("cannock", 1), o, COAL, 2, { cubes: 0, flipped: true });
	r.coalMarket = 1;
	assert.ok(!canBuild(r, c, slot("dudley", 0), COAL), "cube left in market");
	r.coalMarket = 0;
	assert.ok(canBuild(r, c, slot("dudley", 0), COAL));
	put(r, slot("birmingham", 0), o, COTTON, 1, { flipped: true });
	matTo(r, p, COTTON, 2);
	setHand(r, p, [locCard("birmingham")]);
	assert.ok(!canBuild(r, locCard("birmingham"), slot("birmingham", 0), COTTON), "opponent cotton never");
});

test("coal comes from the nearest connected mine, any owner; ties are the player's choice", () => {
	const r = railScenario();
	const p = me(r);
	r.players[p]!.money = 100;
	matTo(r, p, COTTON, 2);
	put(r, slot("birmingham", 1), p, MANUFACTURER, 2);
	// two mines at distance 1 (Dudley, Tamworth), one at distance 2 (Wolverhampton)
	put(r, slot("dudley", 0), 1, COAL, 2, { cubes: 3 });
	put(r, slot("tamworth", 0), 2, COAL, 2, { cubes: 3 });
	put(r, slot("wolverhampton", 1), p, COAL, 2, { cubes: 3 });
	road(r, "birmingham", "dudley", 1);
	road(r, "birmingham", "tamworth", 2);
	road(r, "dudley", "wolverhampton", 1);
	const c = locCard("birmingham");
	setHand(r, p, [c]);
	const base = { a: "build", card: c, slot: slot("birmingham", 0), ind: COTTON } as const;
	assert.ok(!tryStep(structuredClone(r), { ...base, coal: [slot("wolverhampton", 1)] }), "farther own mine not allowed");
	assert.ok(!tryStep(structuredClone(r), { ...base, coal: [MARKET] }), "market not allowed while a mine is connected");
	const a = structuredClone(r);
	assert.ok(tryStep(a, { ...base, coal: [slot("tamworth", 0)] }));
	assert.equal(a.slots[slot("tamworth", 0)]!.cubes, 2);
	assert.equal(a.slots[slot("dudley", 0)]!.cubes, 3);
	const b = structuredClone(r);
	assert.ok(tryStep(b, { ...base, coal: [slot("dudley", 0)] }));
	assert.equal(b.slots[slot("dudley", 0)]!.cubes, 2);
});

test("coal: next nearest after the nearest runs out; emptied mine flips and pays its owner income", () => {
	const r = railScenario();
	const p = me(r);
	const o = (p + 1) % 4;
	r.players[p]!.money = 100;
	matTo(r, p, POTTERY, 3);
	put(r, slot("stokeOnTrent", 0), p, COTTON, 2);
	put(r, slot("stone", 1), o, COAL, 2, { cubes: 1 });
	put(r, slot("leek", 1), p, COAL, 2, { cubes: 3 });
	road(r, "stokeOnTrent", "stone", o);
	road(r, "stokeOnTrent", "leek", o);
	road(r, "stone", "stafford", o);
	put(r, slot("stafford", 1), o, COAL, 2, { cubes: 3 });
	const before = r.players[o]!.incomeSpace;
	const c = locCard("stokeOnTrent");
	setHand(r, p, [c]);
	applyStep(r, { a: "build", card: c, slot: slot("stokeOnTrent", 1), ind: POTTERY, coal: [slot("stone", 1), slot("leek", 1)] });
	assert.ok(r.slots[slot("stone", 1)]!.flipped);
	assert.equal(r.players[o]!.incomeSpace, before + 7);
	assert.equal(r.slots[slot("leek", 1)]!.cubes, 2);
});

test("market coal needs a merchant connection; empty market costs 8 each", () => {
	const s = scenario();
	const p = me(s);
	s.players[p]!.money = 40;
	put(s, slot("coalbrookdale", 1), 3 - p, IRON, 1, { cubes: 0, flipped: true });
	const c = locCard("coalbrookdale");
	setHand(s, p, [c]);
	assert.ok(!canBuild(s, c, slot("coalbrookdale", 0), IRON), "iron works needs coal; no merchant link");
	road(s, "coalbrookdale", "shrewsbury", 3 - p);
	assert.ok(canBuild(s, c, slot("coalbrookdale", 0), IRON));
	s.coalMarket = 0;
	applyStep(s, { a: "build", card: c, slot: slot("coalbrookdale", 0), ind: IRON });
	// cost 5 + coal 8; iron works then sells 4 cubes into the empty iron market? market had 8: fills £1,£1 spaces
	assert.equal(s.coalMarket, 0);
	assert.equal(s.players[p]!.spent, 13);
});

test("market prices: cheapest cube first; 13-cube coal market starts at 1, iron at 2", () => {
	const s = scenario();
	const p = me(s);
	s.players[p]!.money = 100;
	road(s, "birmingham", "oxford", 3 - p);
	matTo(s, p, MANUFACTURER, 3);
	setHand(s, p, [WILD_LOC_CARD]);
	// manufacturer III needs 2 coal from the market: £1 + £2
	applyStep(s, { a: "build", card: WILD_LOC_CARD, slot: slot("birmingham", 1), ind: MANUFACTURER });
	assert.equal(s.coalMarket, 11);
	assert.equal(s.players[p]!.spent, 12 + 1 + 2);
	const r = scenario();
	const q = me(r);
	r.players[q]!.money = 100;
	setHand(r, q, [locCard("stafford")]);
	matTo(r, q, MANUFACTURER, 2);
	applyStep(r, { a: "build", card: locCard("stafford"), slot: slot("stafford", 0), ind: MANUFACTURER });
	assert.equal(r.players[q]!.spent, 10 + 2);
	assert.equal(r.ironMarket, 7);
});

test("iron: any iron works without connection, before the market; empty market costs 6", () => {
	const s = scenario();
	const p = me(s);
	const o = (p + 2) % 4;
	s.players[p]!.money = 50;
	put(s, slot("redditch", 1), o, IRON, 1, { cubes: 1 });
	const c = locCard("stafford");
	setHand(s, p, [c]);
	matTo(s, p, MANUFACTURER, 2);
	const step: Step = { a: "build", card: c, slot: slot("stafford", 0), ind: MANUFACTURER };
	assert.ok(!tryStep(structuredClone(s), { ...step, iron: [MARKET] }), "market not allowed while iron works has cubes");
	applyStep(s, step);
	assert.ok(s.slots[slot("redditch", 1)]!.flipped);
	assert.equal(s.players[p]!.spent, 10);
	const r = scenario();
	const q = me(r);
	r.players[q]!.money = 50;
	r.ironMarket = 0;
	setHand(r, q, [c]);
	matTo(r, q, MANUFACTURER, 2);
	applyStep(r, step);
	assert.equal(r.players[q]!.spent, 16);
});

test("new coal mine sells to market only if connected to a merchant; iron works always; emptied tile flips", () => {
	const s = scenario();
	const p = me(s);
	s.coalMarket = 12;
	const c = locCard("dudley");
	setHand(s, p, [c, locCard("dudley", 1)]);
	applyStep(s, { a: "build", card: c, slot: slot("dudley", 0), ind: COAL });
	assert.equal(s.slots[slot("dudley", 0)]!.cubes, 2, "not connected: cubes stay");
	assert.equal(s.coalMarket, 12);

	const r = scenario();
	const q = me(r);
	r.coalMarket = 12;
	road(r, "coalbrookdale", "shrewsbury", 3 - q);
	setHand(r, q, [locCard("coalbrookdale")]);
	applyStep(r, { a: "build", card: locCard("coalbrookdale"), slot: slot("coalbrookdale", 2), ind: COAL });
	const t = r.slots[slot("coalbrookdale", 2)]!;
	assert.equal(t.cubes, 0);
	assert.ok(t.flipped);
	assert.equal(r.coalMarket, 14);
	// filled the two £1 spaces: 17 - 5 + 2
	assert.equal(r.players[q]!.money, 14);
	assert.equal(r.players[q]!.incomeSpace, 14);

	const w = scenario();
	const x = me(w);
	road(w, "coalbrookdale", "shrewsbury", 3 - x);
	setHand(w, x, [locCard("coalbrookdale")]);
	applyStep(w, { a: "build", card: locCard("coalbrookdale"), slot: slot("coalbrookdale", 1), ind: IRON });
	const iw = w.slots[slot("coalbrookdale", 1)]!;
	// iron market had 8 cubes: the two £1 spaces fill, 2 cubes stay on the tile
	assert.equal(w.ironMarket, 10);
	assert.equal(iw.cubes, 2);
	assert.ok(!iw.flipped);
	assert.equal(w.players[x]!.money, 17 - 5 - 1 + 2);
});

test("breweries hold 1 beer in canal, 2 in rail", () => {
	const s = scenario();
	const p = me(s);
	setHand(s, p, [locCard("stafford")]);
	applyStep(s, { a: "build", card: locCard("stafford"), slot: slot("stafford", 0), ind: BREWERY });
	assert.equal(s.slots[slot("stafford", 0)]!.cubes, 1);
	const r = railScenario();
	const q = me(r);
	matTo(r, q, BREWERY, 2);
	setHand(r, q, [locCard("stafford")]);
	applyStep(r, { a: "build", card: locCard("stafford"), slot: slot("stafford", 0), ind: BREWERY });
	assert.equal(r.slots[slot("stafford", 0)]!.cubes, 2);
});

test("build cannot exceed money and the discard goes to the discard pile; wild returns to its pile", () => {
	const s = scenario();
	const p = me(s);
	s.players[p]!.money = 11;
	setHand(s, p, [locCard("worcester"), WILD_LOC_CARD]);
	assert.ok(!canBuild(s, locCard("worcester"), slot("worcester", 0), COTTON));
	s.players[p]!.money = 12;
	s.wildLocPile = 3;
	applyStep(s, { a: "build", card: WILD_LOC_CARD, slot: slot("worcester", 0), ind: COTTON });
	assert.equal(s.wildLocPile, 4);
	assert.ok(!s.players[p]!.discard.includes(WILD_LOC_CARD));
	assert.equal(locIndex("worcester") >= 0, true);
});
