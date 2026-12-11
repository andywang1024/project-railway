import assert from "node:assert/strict";
import { test } from "node:test";
import { BREWERY, COAL, COTTON, IRON, MANUFACTURER, POTTERY, WILD_IND_CARD, WILD_LOC_CARD, highestSpaceOfLevel } from "./data.ts";
import { MARKET, RAIL, applyStep, legalSteps, type GameState } from "./game.ts";
import { isLegal, linkId, locCard, matTo, me, put, road, scenario, setHand, slot, tryStep } from "./test-kit.ts";

function railScenario(): GameState {
	const s = scenario();
	s.era = RAIL;
	s.firstRound = false;
	return s;
}

// ---------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------

test("canal link costs 3, must touch your network, uses no coal", () => {
	const s = scenario();
	const p = me(s);
	put(s, slot("worcester", 0), p, COTTON, 1);
	setHand(s, p, [locCard("dudley")]);
	const legal = legalSteps(s).filter((st) => st.a === "link").map((st) => (st as { link: number }).link);
	assert.ok(legal.includes(linkId("birmingham", "worcester")));
	assert.ok(legal.includes(linkId("kidderminster", "worcester")));
	assert.ok(!legal.includes(linkId("birmingham", "dudley")));
	applyStep(s, { a: "link", card: locCard("dudley"), link: linkId("birmingham", "worcester") });
	assert.equal(s.players[p]!.money, 14);
	assert.equal(s.coalMarket, 13);
});

test("canal-only and rail-only routes", () => {
	const s = scenario();
	const p = me(s);
	setHand(s, p, [locCard("dudley")]);
	assert.ok(isLegal(s, (st) => st.a === "link" && st.link === linkId("burtonOnTrent", "walsall")));
	assert.ok(!isLegal(s, (st) => st.a === "link" && st.link === linkId("birmingham", "nuneaton")));
	const r = railScenario();
	const q = me(r);
	setHand(r, q, [locCard("dudley")]);
	put(r, slot("tamworth", 0), q, COAL, 2, { cubes: 3 });
	assert.ok(!isLegal(r, (st) => st.a === "link" && st.link === linkId("burtonOnTrent", "walsall")));
	assert.ok(isLegal(r, (st) => st.a === "link" && st.link === linkId("birmingham", "tamworth")));
});

test("ruling 3: the rail link being built counts as connected for its own coal", () => {
	const r = railScenario();
	const p = me(r);
	put(r, slot("birmingham", 0), p, COTTON, 2, { flipped: true });
	put(r, slot("dudley", 0), (p + 1) % 4, COAL, 2, { cubes: 3 });
	setHand(r, p, [locCard("stafford")]);
	const bd = linkId("birmingham", "dudley");
	assert.ok(isLegal(r, (st) => st.a === "link" && st.link === bd));
	applyStep(r, { a: "link", card: locCard("stafford"), link: bd });
	assert.equal(r.slots[slot("dudley", 0)]!.cubes, 2);
	assert.equal(r.players[p]!.spent, 5);
});

test("ruling 3: rail coal is measured from both ends; nearest mine wins over a farther free one", () => {
	const r = railScenario();
	const p = me(r);
	const o = (p + 1) % 4;
	put(r, slot("walsall", 1), p, MANUFACTURER, 2, { flipped: true });
	// building walsall-birmingham: Tamworth mine is 1 from Birmingham; Cannock mine is 1 from Walsall;
	// Wolverhampton mine is 2 from Walsall
	put(r, slot("tamworth", 0), o, COAL, 2, { cubes: 3 });
	put(r, slot("cannock", 1), o, COAL, 2, { cubes: 3 });
	put(r, slot("wolverhampton", 1), p, COAL, 2, { cubes: 3 });
	road(r, "birmingham", "tamworth", o);
	road(r, "cannock", "walsall", o);
	road(r, "cannock", "wolverhampton", o);
	setHand(r, p, [locCard("stafford")]);
	const bw = linkId("birmingham", "walsall");
	const base = { a: "link", card: locCard("stafford"), link: bw } as const;
	assert.ok(!tryStep(structuredClone(r), { ...base, coal: [slot("wolverhampton", 1)] }));
	assert.ok(tryStep(structuredClone(r), { ...base, coal: [slot("cannock", 1)] }));
	assert.ok(tryStep(structuredClone(r), { ...base, coal: [slot("tamworth", 0)] }));
});

test("rail link coal from the market needs a merchant connection", () => {
	const r = railScenario();
	const p = me(r);
	put(r, slot("redditch", 1), p, IRON, 2, { flipped: true, cubes: 0 });
	setHand(r, p, [locCard("stafford")]);
	assert.ok(isLegal(r, (st) => st.a === "link" && st.link === linkId("redditch", "oxford")));
	assert.ok(!isLegal(r, (st) => st.a === "link" && st.link === linkId("birmingham", "redditch")));
	applyStep(r, { a: "link", card: locCard("stafford"), link: linkId("redditch", "oxford"), coal: [MARKET] });
	assert.equal(r.players[p]!.spent, 5 + 1);
});

test("ruling 4: double rail costs 15 + 2 coal + 1 brewery beer; second link can use the first for connection", () => {
	const r = railScenario();
	const p = me(r);
	r.players[p]!.money = 40;
	put(r, slot("birmingham", 0), p, COTTON, 2, { flipped: true });
	put(r, slot("dudley", 0), (p + 1) % 4, COAL, 2, { cubes: 3 });
	put(r, slot("stafford", 0), p, BREWERY, 2, { cubes: 2 });
	setHand(r, p, [locCard("stafford", 1)]);
	applyStep(r, { a: "link", card: locCard("stafford", 1), link: linkId("birmingham", "dudley") });
	assert.equal(r.pending?.k, "rail2");
	const second = linkId("dudley", "wolverhampton");
	assert.ok(isLegal(r, (st) => st.a === "link2" && st.link === second));
	applyStep(r, { a: "link2", link: second });
	assert.equal(r.players[p]!.spent, 15);
	assert.equal(r.slots[slot("dudley", 0)]!.cubes, 1);
	assert.equal(r.slots[slot("stafford", 0)]!.cubes, 1);
	assert.equal(r.pending, null);
});

test("ruling 4: no merchant beer for double rail; an opponent brewery must connect to the second link", () => {
	const r = railScenario();
	const p = me(r);
	const o = (p + 1) % 4;
	r.players[p]!.money = 40;
	put(r, slot("birmingham", 0), p, COTTON, 2, { flipped: true });
	put(r, slot("dudley", 0), o, COAL, 2, { cubes: 3 });
	put(r, slot("kidderminster", 0), o, COAL, 2, { cubes: 3 });
	put(r, slot("stafford", 0), o, BREWERY, 2, { cubes: 2 });
	road(r, "birmingham", "oxford", o);
	setHand(r, p, [locCard("stafford", 1)]);
	applyStep(r, { a: "link", card: locCard("stafford", 1), link: linkId("birmingham", "dudley") });
	// Stafford brewery is not connected, merchant beer is not allowed -> no second link
	assert.equal(r.pending, null, "auto-stopped: no legal second link");
	const r2 = railScenario();
	const q = me(r2);
	const o2 = (q + 1) % 4;
	r2.players[q]!.money = 40;
	put(r2, slot("birmingham", 0), q, COTTON, 2, { flipped: true });
	put(r2, slot("dudley", 0), o2, COAL, 2, { cubes: 3 });
	put(r2, slot("kidderminster", 0), o2, COAL, 2, { cubes: 3 });
	put(r2, slot("wolverhampton", 0), o2, BREWERY, 2, { cubes: 2 });
	setHand(r2, q, [locCard("stafford")]);
	applyStep(r2, { a: "link", card: locCard("stafford"), link: linkId("birmingham", "dudley") });
	assert.ok(isLegal(r2, (st) => st.a === "link2" && st.link === linkId("dudley", "wolverhampton")), "brewery on the second link");
	assert.ok(!isLegal(r2, (st) => st.a === "link2" && st.link === linkId("birmingham", "tamworth")), "not connected to that link");
});

test("double rail needs 2 link tiles left and money for the second link", () => {
	const r = railScenario();
	const p = me(r);
	put(r, slot("birmingham", 0), p, COTTON, 2, { flipped: true });
	put(r, slot("dudley", 0), (p + 1) % 4, COAL, 2, { cubes: 3 });
	put(r, slot("stafford", 0), p, BREWERY, 2, { cubes: 2 });
	r.players[p]!.money = 14;
	setHand(r, p, [locCard("stafford", 1)]);
	applyStep(r, { a: "link", card: locCard("stafford", 1), link: linkId("birmingham", "dudley") });
	assert.equal(r.pending, null, "9 left after the first link, second needs 10");
});

test("a player with nothing on the board may link anywhere", () => {
	const s = scenario();
	const p = me(s);
	setHand(s, p, [locCard("dudley")]);
	const n = legalSteps(s).filter((st) => st.a === "link").length;
	assert.ok(n > 30);
});

// ---------------------------------------------------------------------------
// Develop
// ---------------------------------------------------------------------------

test("develop removes the lowest tile, 1 iron each, up to two tiles", () => {
	const s = scenario();
	const p = me(s);
	setHand(s, p, [locCard("dudley")]);
	applyStep(s, { a: "develop", card: locCard("dudley"), ind: COTTON });
	assert.equal(s.players[p]!.mat[COTTON], 1);
	assert.equal(s.pending?.k, "dev2");
	applyStep(s, { a: "develop2", ind: COTTON });
	assert.equal(s.players[p]!.mat[COTTON], 2);
	// iron market 8 -> two cubes at £2
	assert.equal(s.players[p]!.spent, 4);
	assert.equal(s.ironMarket, 6);
});

test("lightbulb potteries cannot be developed, also not as the second tile", () => {
	const s = scenario();
	const p = me(s);
	setHand(s, p, [locCard("dudley")]);
	assert.ok(!isLegal(s, (st) => st.a === "develop" && st.ind === POTTERY));
	matTo(s, p, POTTERY, 2);
	applyStep(s, { a: "develop", card: locCard("dudley"), ind: POTTERY });
	assert.ok(!isLegal(s, (st) => st.a === "develop2" && st.ind === POTTERY), "pottery III is next");
});

test("develop takes iron from iron works before the market", () => {
	const s = scenario();
	const p = me(s);
	const o = (p + 1) % 4;
	put(s, slot("dudley", 1), o, IRON, 1, { cubes: 2 });
	setHand(s, p, [locCard("dudley")]);
	applyStep(s, { a: "develop", card: locCard("dudley"), ind: BREWERY });
	assert.equal(s.slots[slot("dudley", 1)]!.cubes, 1);
	assert.equal(s.players[p]!.spent, 0);
});

test("ruling 2: in rail a canal-only tile on top of the mat must be developed away first", () => {
	const r = railScenario();
	const p = me(r);
	setHand(r, p, [locCard("worcester")]);
	r.players[p]!.money = 50;
	assert.ok(!isLegal(r, (st) => st.a === "build" && st.ind === COTTON));
	assert.ok(isLegal(r, (st) => st.a === "develop" && st.ind === COTTON));
});

// ---------------------------------------------------------------------------
// Loan, scout, pass
// ---------------------------------------------------------------------------

test("loan: +30, income down 3 levels to the top space of the new level", () => {
	const s = scenario();
	const p = me(s);
	s.players[p]!.incomeSpace = 15; // level 3
	setHand(s, p, [locCard("dudley")]);
	applyStep(s, { a: "loan", card: locCard("dudley") });
	assert.equal(s.players[p]!.money, 47);
	assert.equal(s.players[p]!.incomeSpace, highestSpaceOfLevel(0));
	assert.equal(s.players[p]!.incomeSpace, 10);
	assert.equal(s.players[p]!.spent, 0, "a loan is not spending");
});

test("ruling 5: a loan may not drop income below -10, and is allowed once the rail deck is empty", () => {
	const s = scenario();
	const p = me(s);
	s.players[p]!.incomeSpace = 2; // level -8
	setHand(s, p, [locCard("dudley")]);
	assert.ok(!isLegal(s, (st) => st.a === "loan"));
	s.players[p]!.incomeSpace = 3; // level -7
	assert.ok(isLegal(s, (st) => st.a === "loan"));
	const r = railScenario();
	r.deck = [];
	setHand(r, me(r), [locCard("dudley")]);
	assert.ok(isLegal(r, (st) => st.a === "loan"));
});

test("scout: discard 3, take one wild location + one wild industry; not while holding a wild card", () => {
	const s = scenario();
	s.firstRound = false;
	const p = me(s);
	const hand = [locCard("dudley"), locCard("dudley", 1), locCard("worcester"), locCard("stafford")];
	setHand(s, p, hand);
	applyStep(s, { a: "scout", cards: hand.slice(0, 3) });
	assert.deepEqual(s.players[p]!.hand.sort((a, b) => a - b), [locCard("stafford"), WILD_LOC_CARD, WILD_IND_CARD].sort((a, b) => a - b));
	assert.equal(s.wildLocPile, 3);
	assert.equal(s.wildIndPile, 3);
	const r = scenario();
	const q = me(r);
	setHand(r, q, [WILD_LOC_CARD, ...hand]);
	assert.ok(!isLegal(r, (st) => st.a === "scout"));
	setHand(r, q, hand.slice(0, 2));
	assert.ok(!isLegal(r, (st) => st.a === "scout"), "needs 3 cards");
});

test("illegal steps throw without changing the state", () => {
	const s = scenario();
	const p = me(s);
	setHand(s, p, [locCard("dudley")]);
	const before = structuredClone(s);
	assert.ok(!tryStep(s, { a: "build", card: locCard("dudley"), slot: slot("worcester", 0), ind: COTTON }));
	assert.ok(!tryStep(s, { a: "pass", card: locCard("worcester") }));
	assert.ok(!tryStep(s, { a: "stop" }));
	assert.ok(!tryStep(s, { a: "scout", cards: [locCard("dudley")] }));
	assert.deepEqual(s, before);
});
