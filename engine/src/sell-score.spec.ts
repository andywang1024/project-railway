import assert from "node:assert/strict";
import { test } from "node:test";
import { BREWERY, COAL, COTTON, IRON, MANUFACTURER, POTTERY, SELLABLE_MASK } from "./data.ts";
import { CANAL, RAIL, applyStep, eraScore, legalSteps, type GameState } from "./game.ts";
import { isLegal, locCard, matTo, me, passTurn, put, road, scenario, setHand, slot, tryStep } from "./test-kit.ts";

// merchant spaces: 0 Shrewsbury, 1-2 Gloucester, 3-4 Oxford, 5-6 Warrington, 7-8 Nottingham
const SHREWSBURY = 0;
const GLOUCESTER = 1;
const OXFORD = 3;
const WARRINGTON = 5;
const NOTTINGHAM = 7;

function market(s: GameState, tiles: number[]): void {
	s.merchTiles = tiles.slice();
	s.merchBeer = tiles.map((t) => t > 0);
}

const ALL_ANY = new Array(9).fill(SELLABLE_MASK);

function sellScenario(): { s: GameState; p: number } {
	const s = scenario();
	s.firstRound = false;
	const p = me(s);
	market(s, ALL_ANY);
	setHand(s, p, [locCard("dudley"), locCard("dudley", 1)]);
	return { s, p };
}

test("sell needs a connected merchant that buys that good", () => {
	const { s, p } = sellScenario();
	put(s, slot("birmingham", 0), p, COTTON, 1);
	put(s, slot("stafford", 0), p, BREWERY, 1, { cubes: 1 });
	assert.ok(!isLegal(s, (st) => st.a === "sell"), "not connected");
	road(s, "birmingham", "oxford", (p + 1) % 4);
	assert.ok(isLegal(s, (st) => st.a === "sell" && st.merchant === OXFORD));
	market(s, [0, 0, 0, 1 << POTTERY, 1 << MANUFACTURER, 0, 0, 0, 0]);
	assert.ok(!isLegal(s, (st) => st.a === "sell"), "Oxford buys pottery / manufacturer only");
	market(s, [0, 0, 0, 1 << COTTON, 0, 0, 0, 0, 0]);
	assert.ok(isLegal(s, (st) => st.a === "sell" && st.merchant === OXFORD));
});

test("sell beer: own brewery anywhere, opponent brewery only if connected, flips the tile", () => {
	const { s, p } = sellScenario();
	const o = (p + 1) % 4;
	market(s, [0, 0, 0, SELLABLE_MASK, 0, 0, 0, 0, 0]);
	s.merchBeer[OXFORD] = false;
	put(s, slot("birmingham", 0), p, COTTON, 1);
	road(s, "birmingham", "oxford", o);
	put(s, slot("stafford", 0), o, BREWERY, 1, { cubes: 1 });
	assert.ok(!isLegal(s, (st) => st.a === "sell"), "opponent brewery not connected");
	road(s, "birmingham", "walsall", o);
	put(s, slot("walsall", 1), o, BREWERY, 1, { cubes: 1 });
	assert.ok(isLegal(s, (st) => st.a === "sell"));
	put(s, slot("walsall", 1), o, BREWERY, 1, { cubes: 0, flipped: true });
	put(s, slot("worcester", 0), p, BREWERY, 1, { cubes: 1 });
	const before = s.players[p]!.incomeSpace;
	applyStep(s, { a: "sell", card: locCard("dudley"), slot: slot("birmingham", 0), merchant: OXFORD, mbeer: false });
	assert.ok(s.slots[slot("birmingham", 0)]!.flipped);
	assert.ok(s.slots[slot("worcester", 0)]!.flipped, "own brewery emptied and flipped");
	assert.equal(s.players[p]!.incomeSpace, before + 5 + 4, "cotton I +5 and brewery I +4");
});

test("ruling 13/15: merchant beer only from the merchant sold to, with its bonus", () => {
	const cases: [number, string, string[], (s: GameState, p: number) => void][] = [
		[SHREWSBURY, "kidderminster", ["kidderminster", "coalbrookdale", "shrewsbury"], (s, p) => assert.equal(s.players[p]!.vp, 4)],
		[NOTTINGHAM, "derby", ["derby", "nottingham"], (s, p) => assert.equal(s.players[p]!.vp, 3)],
		[WARRINGTON, "stokeOnTrent", ["stokeOnTrent", "warrington"], (s, p) => assert.equal(s.players[p]!.money, 17 + 5)],
		[OXFORD, "birmingham", ["birmingham", "oxford"], (s, p) => assert.equal(s.players[p]!.incomeSpace, 10 + 5 + 2)],
	];
	for (const [m, town, path, check] of cases) {
		const { s, p } = sellScenario();
		const sl = town === "kidderminster" ? slot(town, 1) : slot(town, 0);
		put(s, sl, p, COTTON, 1);
		for (let i = 0; i + 1 < path.length; i++) {
			road(s, path[i]!, path[i + 1]!, (p + 1) % 4);
		}
		applyStep(s, { a: "sell", card: locCard("dudley"), slot: sl, merchant: m, mbeer: true });
		assert.equal(s.merchBeer[m], false);
		check(s, p);
	}
	const { s, p } = sellScenario();
	put(s, slot("birmingham", 0), p, COTTON, 1);
	road(s, "birmingham", "oxford", (p + 1) % 4);
	road(s, "coalbrookdale", "shrewsbury", (p + 1) % 4);
	assert.ok(!isLegal(s, (st) => st.a === "sell" && st.merchant === SHREWSBURY), "Shrewsbury not connected to Birmingham");
	s.merchBeer[OXFORD] = false;
	s.merchBeer[OXFORD + 1] = false;
	assert.ok(!isLegal(s, (st) => st.a === "sell"), "no beer: Oxford's barrels are gone and no brewery");
});

test("ruling 10: Gloucester gives a free develop without iron, never a lightbulb pottery", () => {
	const { s, p } = sellScenario();
	put(s, slot("worcester", 0), p, COTTON, 1);
	road(s, "worcester", "gloucester", (p + 1) % 4);
	s.ironMarket = 0;
	applyStep(s, { a: "sell", card: locCard("dudley"), slot: slot("worcester", 0), merchant: GLOUCESTER, mbeer: true });
	assert.equal(s.pending?.k, "freeDev");
	assert.ok(!isLegal(s, (st) => st.a === "freeDev" && st.ind === POTTERY));
	applyStep(s, { a: "freeDev", ind: IRON });
	assert.equal(s.players[p]!.mat[IRON], 1);
	assert.equal(s.players[p]!.spent, 0);
	assert.equal(s.pending, null);
});

test("two Gloucester sales in one action give two free develops, taken after selling; ruling 16: no skipping", () => {
	const { s, p } = sellScenario();
	put(s, slot("worcester", 0), p, COTTON, 1);
	put(s, slot("worcester", 1), (p + 1) % 4, COTTON, 1);
	put(s, slot("redditch", 0), p, MANUFACTURER, 1);
	road(s, "worcester", "gloucester", (p + 1) % 4);
	road(s, "redditch", "gloucester", (p + 1) % 4);
	applyStep(s, { a: "sell", card: locCard("dudley"), slot: slot("worcester", 0), merchant: GLOUCESTER, mbeer: true });
	assert.equal(s.pending?.k, "sell");
	applyStep(s, { a: "sell2", slot: slot("redditch", 0), merchant: GLOUCESTER + 1, mbeer: true });
	assert.deepEqual(s.pending, { k: "freeDev", n: 2 }, "no more tiles to sell: straight to the free develops");
	applyStep(s, { a: "freeDev", ind: COAL });
	assert.deepEqual(s.pending, { k: "freeDev", n: 1 });
	assert.ok(!isLegal(s, (st) => st.a === "stop"));
	assert.ok(!tryStep(s, { a: "stop" }));
	applyStep(s, { a: "freeDev", ind: COAL });
	assert.equal(s.pending, null);
	assert.equal(s.players[p]!.mat[COAL], 2);
});

test("ruling 16: with nothing removable the Gloucester bonus is void, but its beer may still be drunk", () => {
	const { s, p } = sellScenario();
	const pl = s.players[p]!;
	// every stack used up except pottery, whose next tile is the lightbulb pottery I
	pl.mat = pl.mat.map((_, t) => (t === POTTERY ? 0 : [11, 7, 4, 11, 5, 7][t]!));
	put(s, slot("worcester", 0), p, COTTON, 1);
	road(s, "worcester", "gloucester", (p + 1) % 4);
	const hand = pl.hand.length;
	applyStep(s, { a: "sell", card: locCard("dudley"), slot: slot("worcester", 0), merchant: GLOUCESTER, mbeer: true });
	assert.equal(s.pending, null, "action finished without a free develop");
	assert.equal(s.merchBeer[GLOUCESTER], false);
	assert.ok(s.slots[slot("worcester", 0)]!.flipped);
	assert.equal(pl.mat[POTTERY], 0);
	assert.equal(pl.hand.length, hand - 1);
});

test("two merchant spaces at one town with different tiles are separate choices when drinking their beer", () => {
	const { s, p } = sellScenario();
	// Gloucester: space 1 buys anything, space 2 only cotton; both have a barrel
	market(s, [0, SELLABLE_MASK, 1 << COTTON, 0, 0, 0, 0, 0, 0]);
	put(s, slot("worcester", 0), p, COTTON, 1);
	put(s, slot("stafford", 0), p, BREWERY, 1, { cubes: 1 });
	road(s, "worcester", "gloucester", (p + 1) % 4);
	const merchants = legalSteps(s)
		.filter((st) => st.a === "sell" && st.mbeer)
		.map((st) => (st as { merchant: number }).merchant);
	assert.deepEqual([...new Set(merchants)].sort(), [GLOUCESTER, GLOUCESTER + 1]);
	// without merchant beer the two spaces are the same choice: listed once
	const plain = legalSteps(s).filter((st) => st.a === "sell" && !st.mbeer && st.card === locCard("dudley"));
	assert.equal(plain.length, 1);
});

test("ruling 13: one sell action can sell several tiles to different merchants", () => {
	const { s, p } = sellScenario();
	const o = (p + 1) % 4;
	put(s, slot("birmingham", 0), p, COTTON, 1);
	put(s, slot("worcester", 0), p, COTTON, 1);
	road(s, "birmingham", "oxford", o);
	road(s, "worcester", "gloucester", o);
	applyStep(s, { a: "sell", card: locCard("dudley"), slot: slot("birmingham", 0), merchant: OXFORD, mbeer: true });
	assert.equal(s.pending?.k, "sell");
	applyStep(s, { a: "sell2", slot: slot("worcester", 0), merchant: GLOUCESTER, mbeer: true });
	assert.deepEqual(s.pending, { k: "freeDev", n: 1 }, "Gloucester beer: develop is now due");
	applyStep(s, { a: "freeDev", ind: COTTON });
	assert.ok(s.slots[slot("birmingham", 0)]!.flipped && s.slots[slot("worcester", 0)]!.flipped);
	assert.equal(s.pending, null);
	assert.equal(s.players[p]!.hand.length, 1, "one card for the whole sell action");
});

test("tiles that need no beer still need a merchant; 2-beer tiles may mix merchant + brewery beer", () => {
	const r = scenario();
	r.era = RAIL;
	r.firstRound = false;
	const p = me(r);
	market(r, ALL_ANY);
	setHand(r, p, [locCard("dudley")]);
	put(r, slot("birmingham", 1), p, MANUFACTURER, 3);
	assert.ok(!isLegal(r, (st) => st.a === "sell"));
	road(r, "birmingham", "oxford", (p + 1) % 4);
	assert.ok(isLegal(r, (st) => st.a === "sell" && !st.mbeer));
	assert.ok(!isLegal(r, (st) => st.a === "sell" && st.mbeer), "no beer needed, no merchant beer bonus");
	put(r, slot("birmingham", 3), p, MANUFACTURER, 5);
	put(r, slot("stafford", 0), p, BREWERY, 2, { cubes: 1 });
	assert.ok(isLegal(r, (st) => st.a === "sell" && st.slot === slot("birmingham", 3) && st.mbeer));
	assert.ok(!isLegal(r, (st) => st.a === "sell" && st.slot === slot("birmingham", 3) && !st.mbeer), "only 1 brewery beer");
});

// ---------------------------------------------------------------------------
// Income and shortfall
// ---------------------------------------------------------------------------

function endRoundWithIncome(s: GameState, p: number, space: number, money: number): void {
	s.firstRound = false;
	s.players[p]!.incomeSpace = space;
	s.players[p]!.money = money;
	for (const pl of s.players) {
		pl.hand = pl.hand.slice(0, 2);
	}
	s.deck = s.deck.slice(0, 40);
	for (let i = 0; i < 4; i++) {
		passTurn(s);
		passTurn(s);
	}
}

test("ruling 6: shortfall - the player picks tiles to sell for half cost, stopping once covered", () => {
	const s = scenario();
	const p = s.order[0] as number;
	put(s, slot("birmingham", 0), p, COTTON, 1); // cost 12 -> 6
	put(s, slot("dudley", 0), p, COAL, 1, { cubes: 0, flipped: true }); // 5 -> 2
	endRoundWithIncome(s, p, 5, 0); // income -5
	assert.deepEqual(s.shortfall, [p]);
	const steps = legalSteps(s);
	assert.equal(steps.length, 2);
	applyStep(s, { a: "shortSell", slot: slot("dudley", 0) });
	assert.equal(s.players[p]!.money, -3, "still short");
	applyStep(s, { a: "shortSell", slot: slot("birmingham", 0) });
	assert.equal(s.players[p]!.money, 3, "surplus kept");
	assert.equal(s.shortfall.length, 0);
	assert.equal(s.slots[slot("birmingham", 0)], null);
});

test("ruling 6: with no tiles left, lose 1 VP per missing pound, not below 0", () => {
	const s = scenario();
	const p = s.order[0] as number;
	s.players[p]!.vp = 3;
	endRoundWithIncome(s, p, 2, 1); // income -8, money 1 -> -7
	assert.equal(s.players[p]!.vp, 0);
	assert.equal(s.players[p]!.money, 0);
	const r = scenario();
	const q = r.order[0] as number;
	r.players[q]!.vp = 10;
	put(r, slot("dudley", 0), q, COAL, 1, { cubes: 0, flipped: true });
	endRoundWithIncome(r, q, 2, 0); // -8, tile gives 2 -> -6 -> lose 6
	applyStep(r, { a: "shortSell", slot: slot("dudley", 0) });
	assert.equal(r.players[q]!.vp, 4);
	assert.equal(r.players[q]!.money, 0);
	assert.ok(!tryStep(r, { a: "shortSell", slot: slot("dudley", 0) }));
});

// ---------------------------------------------------------------------------
// Era scoring and end of game
// ---------------------------------------------------------------------------

test("ruling 11: links score flipped tiles' link icons at both ends plus 2 per merchant; unflipped score 0", () => {
	const s = scenario();
	put(s, slot("birmingham", 0), 1, COTTON, 1, { flipped: true }); // link 1
	put(s, slot("birmingham", 1), 2, MANUFACTURER, 1, { flipped: false }); // link 2 but unflipped
	put(s, slot("dudley", 0), 3, COAL, 1, { flipped: true, cubes: 0 }); // link 2
	road(s, "birmingham", "dudley", 0);
	road(s, "birmingham", "oxford", 0);
	put(s, slot("southern"), 2, BREWERY, 1, { flipped: true, cubes: 0 }); // link 2
	road(s, "kidderminster", "worcester", 1);
	const sc = eraScore(s);
	assert.equal(sc.link[0], 1 + 2 + (1 + 2));
	assert.equal(sc.link[1], 2);
	assert.deepEqual(sc.industry, [0, 5, 4, 1]);
});

test("ruling 1: canal end removes canals and every level-1 tile on the board, keeps level 2+, refills merchant beer", () => {
	const s = scenario();
	put(s, slot("birmingham", 0), 0, COTTON, 1, { flipped: true });
	put(s, slot("stokeOnTrent", 1), 1, POTTERY, 1, { flipped: true });
	put(s, slot("dudley", 0), 2, COAL, 2, { cubes: 1 });
	put(s, slot("northern"), 3, BREWERY, 1, { cubes: 1 });
	road(s, "birmingham", "dudley", 0);
	s.merchBeer = s.merchBeer.map(() => false);
	s.players[0]!.mat[COTTON] = 1;
	while (s.era === CANAL) {
		passTurn(s);
	}
	assert.equal(s.slots[slot("birmingham", 0)], null);
	assert.equal(s.slots[slot("stokeOnTrent", 1)], null, "canal-built pottery I goes too");
	assert.equal(s.slots[slot("northern")], null);
	assert.ok(s.slots[slot("dudley", 0)]);
	assert.ok(s.links.every((o) => o === -1));
	s.merchTiles.forEach((t, i) => assert.equal(s.merchBeer[i], t > 0));
	assert.equal(s.players[0]!.mat[COTTON], 1, "player mats untouched");
	assert.equal(s.players[0]!.vp, 5 + 1, "canal scoring: cotton 5 VP + link 1");
	assert.equal(s.players[1]!.vp, 10);
});

test("ruling 1: a rail-built pottery I stays and scores at game end; no income after the last round", () => {
	const s = scenario();
	while (s.era === CANAL) {
		passTurn(s);
	}
	put(s, slot("stokeOnTrent", 1), 1, POTTERY, 1, { flipped: true });
	const moneyBefore = s.players.map((p) => p.money);
	s.players.forEach((p) => (p.incomeSpace = 30));
	let lastRoundMoney: number[] = [];
	while (!s.over) {
		if (s.deck.length === 0 && s.turnPos === 0 && s.actionsDone === 0) {
			lastRoundMoney = s.players.map((p) => p.money);
		}
		passTurn(s);
	}
	assert.equal(s.players[1]!.vp, 10);
	assert.ok(s.players[0]!.money > moneyBefore[0]!, "income collected in earlier rail rounds");
	assert.deepEqual(
		s.players.map((p) => p.money),
		lastRoundMoney,
		"no income after the final round",
	);
});

test("ruling 7: ties broken by income level, then money; full tie shares the win", () => {
	const run = (setup: (s: GameState) => void): GameState => {
		const s = scenario();
		while (s.era === CANAL) {
			passTurn(s);
		}
		setup(s);
		while (!s.over) {
			passTurn(s);
		}
		return s;
	};
	const a = run((s) => {
		s.players.forEach((p) => (p.vp = 10));
		s.players[2]!.incomeSpace = 12;
	});
	assert.deepEqual(a.result!.winners, [2]);
	const b = run((s) => {
		s.players.forEach((p) => (p.vp = 10));
		s.players[1]!.money = 30;
	});
	assert.deepEqual(b.result!.winners, [1]);
	const c = run((s) => {
		s.players[0]!.vp = 12;
		s.players[3]!.vp = 12;
		s.players[0]!.money = 5;
		s.players[3]!.money = 5;
	});
	assert.deepEqual(c.result!.winners, [0, 3]);
	assert.deepEqual(c.result!.shares, [0.5, 0, 0, 0.5]);
});

test("money and coal/iron cubes: build spending counts toward turn order, market sale income does not", () => {
	const s = scenario();
	const p = me(s);
	road(s, "coalbrookdale", "shrewsbury", (p + 1) % 4);
	setHand(s, p, [locCard("coalbrookdale")]);
	s.coalMarket = 12;
	applyStep(s, { a: "build", card: locCard("coalbrookdale"), slot: slot("coalbrookdale", 2), ind: COAL });
	assert.equal(s.players[p]!.spent, 5);
	assert.equal(s.players[p]!.money, 14);
	matTo(s, p, COAL, 2);
	assert.equal(s.coalMarket, 14);
});
