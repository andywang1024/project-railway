// Independent step auditor for the fuzzer.
//
// auditedApply() applies one step and then re-derives, from the state before the step
// and the static data tables only, what the step was allowed to do and what it must
// have changed: money spent and gained, market purchases and sales, which tiles flip,
// income, VP, mats, cards drawn, links, beer barrels, turn progression, end-of-round
// income and turn order, era scoring and the canal clean-up. It deliberately does not
// call the engine's rule helpers (only data.ts and the engine's clone/apply), so a rule
// bug has to be written twice, differently, to slip through.

import {
	BREWERY,
	CARD_IND,
	CARD_LOC,
	CARD_WILD_IND,
	CARD_WILD_LOC,
	CARDS,
	COAL,
	COTTON,
	IRON,
	LINKS,
	LOC_IDS,
	MANUFACTURER,
	MAT,
	MERCHANT_SLOTS,
	POTTERY,
	SLOTS,
	WILD_IND_CARD,
	WILD_LOC_CARD,
	deckFor,
	highestSpaceOfLevel,
	incomeLevel,
	tileOf,
} from "./data.ts";
import { type GameState, MARKET, RAIL, type Step, applyStep, cloneState, debugHooks, toMove } from "./game.ts";

// ---------------------------------------------------------------------------
// Oracle helpers (written from the rules, not from game.ts)
// ---------------------------------------------------------------------------

const COAL_P = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7];
const IRON_P = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5];
const COAL_EMPTY = 8;
const IRON_EMPTY = 6;
const SELLABLE = [COTTON, MANUFACTURER, POTTERY];
const BONUS: Record<string, [string, number]> = {
	shrewsbury: ["vp", 4],
	nottingham: ["vp", 3],
	warrington: ["money", 5],
	oxford: ["income", 2],
	gloucester: ["develop", 1],
};
const MERCHANT_NAMES = new Set(Object.keys(BONUS));
const NLOC = LOC_IDS.length;

function isMerchant(loc: number): boolean {
	return MERCHANT_NAMES.has(LOC_IDS[loc] as string);
}

function isFarm(loc: number): boolean {
	return LOC_IDS[loc] === "northern" || LOC_IDS[loc] === "southern";
}

function oDist(links: readonly number[], starts: readonly number[]): number[] {
	const dist = new Array<number>(NLOC).fill(-1);
	const queue: number[] = [];
	for (const st of starts) {
		if (dist[st] === -1) {
			dist[st] = 0;
			queue.push(st);
		}
	}
	for (let qi = 0; qi < queue.length; qi++) {
		const u = queue[qi] as number;
		LINKS.forEach((l, li) => {
			if ((links[li] as number) < 0 || !l.ends.includes(u)) {
				return;
			}
			for (const v of l.ends) {
				if (dist[v] === -1) {
					dist[v] = (dist[u] as number) + 1;
					queue.push(v);
				}
			}
		});
	}
	return dist;
}

function merchantReach(dist: number[]): boolean {
	return dist.some((d, loc) => d >= 0 && isMerchant(loc));
}

function slotsAt(loc: number): number[] {
	const out: number[] = [];
	SLOTS.forEach((sd, i) => {
		if (sd.loc === loc) {
			out.push(i);
		}
	});
	return out;
}

function oInNetwork(s: GameState, p: number, loc: number): boolean {
	if (slotsAt(loc).some((si) => s.slots[si]?.owner === p)) {
		return true;
	}
	return LINKS.some((l, li) => s.links[li] === p && l.ends.includes(loc));
}

function oPresence(s: GameState, p: number): boolean {
	return s.slots.some((t) => t?.owner === p) || s.links.includes(p);
}

function buy(count: number, n: number, prices: number[], empty: number): { cost: number; count: number } {
	let cost = 0;
	for (let i = 0; i < n; i++) {
		if (count > 0) {
			cost += prices[prices.length - count] as number;
			count--;
		} else {
			cost += empty;
		}
	}
	return { cost, count };
}

function sellIn(count: number, cubes: number, prices: number[]): { moved: number; gain: number; count: number } {
	let moved = 0;
	let gain = 0;
	while (cubes - moved > 0 && count < prices.length) {
		gain += prices[prices.length - count - 1] as number;
		count++;
		moved++;
	}
	return { moved, gain, count };
}

function oScore(s: GameState): { link: number[]; industry: number[] } {
	const link = new Array<number>(s.numPlayers).fill(0);
	const industry = new Array<number>(s.numPlayers).fill(0);
	LINKS.forEach((l, li) => {
		const o = s.links[li] as number;
		if (o < 0) {
			return;
		}
		for (const e of l.ends) {
			if (isMerchant(e)) {
				link[o] = (link[o] as number) + 2;
			} else {
				for (const si of slotsAt(e)) {
					const t = s.slots[si];
					if (t && t.flipped) {
						link[o] = (link[o] as number) + tileOf(t.type, t.level).link;
					}
				}
			}
		}
	});
	for (const t of s.slots) {
		if (t && t.flipped) {
			industry[t.owner] = (industry[t.owner] as number) + tileOf(t.type, t.level).vp;
		}
	}
	return { link, industry };
}

function sig(card: number): number {
	return (CARDS[card] as { sig: number }).sig;
}

// ---------------------------------------------------------------------------
// Action segment: state before the step -> state right before end-of-round upkeep
// (or after the step if no round ended)
// ---------------------------------------------------------------------------

function auditAction(b: GameState, x: GameState, step: Step, p: number, out: string[]): void {
	const bad = (m: string) => out.push(`${step.a}: ${m}`);
	const n = b.numPlayers;
	const bp = b.players[p]!;
	const xp = x.players[p]!;
	let spent = 0;
	let gain = 0;
	let vp = 0;
	const incomeAdd = new Array<number>(n).fill(0);
	const matAdd = new Array<number>(6).fill(0);
	const removed: number[] = [];
	const added: number[] = [];
	const newLinks: number[] = [];
	let coalMarket = b.coalMarket;
	let ironMarket = b.ironMarket;
	let incomeOverride: number | null = null;
	let merchantDrunk = -1;
	let expectBeer = 0;
	let beerUsable = (_si: number) => true;
	let expectCoal = 0;
	let expectIron = 0;
	let coalCheck: ((consumed: number[]) => void) | null = null;
	let ironCheck: ((consumed: number[]) => void) | null = null;
	const isMain = ["build", "link", "develop", "sell", "loan", "scout", "pass"].includes(step.a);

	// --- tile diff ---
	const placedSlot = step.a === "build" ? step.slot : -1;
	const removedSlot = step.a === "shortSell" ? step.slot : -1;
	const coalTaken: number[] = [];
	const ironTaken: number[] = [];
	const beerTaken: number[] = [];
	for (let si = 0; si < SLOTS.length; si++) {
		if (si === placedSlot || si === removedSlot) {
			continue;
		}
		const bt = b.slots[si];
		const xt = x.slots[si];
		if (!bt && !xt) {
			continue;
		}
		if (!bt || !xt || bt.owner !== xt.owner || bt.type !== xt.type || bt.level !== xt.level) {
			bad(`slot ${si} changed identity`);
			continue;
		}
		const dc = bt.cubes - xt.cubes;
		if (dc < 0) {
			bad(`slot ${si} gained cubes`);
		}
		for (let k = 0; k < dc; k++) {
			(bt.type === COAL ? coalTaken : bt.type === IRON ? ironTaken : beerTaken).push(si);
		}
		if (bt.flipped && !xt.flipped) {
			bad(`slot ${si} unflipped`);
		}
		if (!bt.flipped && xt.flipped) {
			const resource = bt.type === COAL || bt.type === IRON || bt.type === BREWERY;
			const sold = (step.a === "sell" || step.a === "sell2") && step.slot === si;
			if (!(resource ? xt.cubes === 0 : sold)) {
				bad(`slot ${si} flipped without reason`);
			}
			incomeAdd[bt.owner] = (incomeAdd[bt.owner] as number) + tileOf(bt.type, bt.level).income;
		}
		if (bt.type !== COAL && bt.type !== IRON && bt.type !== BREWERY && dc !== 0) {
			bad(`slot ${si} non-resource cubes changed`);
		}
	}

	const handHas = (c: number) => bp.hand.includes(c);
	const apt = b.firstRound ? 1 : 2;

	switch (step.a) {
		case "build": {
			const sd = SLOTS[step.slot];
			const mat = MAT[step.ind];
			const tile = mat?.[bp.mat[step.ind] as number];
			if (!sd || !tile || !sd.types.includes(step.ind)) {
				bad("bad slot/industry/tile");
				return;
			}
			if (!handHas(step.card)) {
				bad("card not in hand");
			}
			removed.push(step.card);
			matAdd[step.ind] = 1;
			if (b.era === RAIL ? !tile.rail : !tile.canal) {
				bad("tile not allowed in this era");
			}
			const loc = sd.loc;
			const netOk = oInNetwork(b, p, loc) || !oPresence(b, p);
			const c = CARDS[step.card]!;
			const cardOk =
				c.kind === CARD_LOC
					? c.loc === loc && !isFarm(loc)
					: c.kind === CARD_IND
						? ((c.mask >> step.ind) & 1) === 1 && netOk
						: c.kind === CARD_WILD_LOC
							? !isFarm(loc)
							: c.kind === CARD_WILD_IND && netOk;
			if (!cardOk) {
				bad("card does not allow this build");
			}
			if (b.era !== RAIL && !isFarm(loc) && slotsAt(loc).some((si) => si !== step.slot && b.slots[si]?.owner === p)) {
				bad("second tile in a town during canal era");
			}
			const old = b.slots[step.slot];
			if (old) {
				if (old.type !== step.ind || tile.level <= old.level) {
					bad("illegal overbuild");
				}
				if (old.owner !== p) {
					const anyLeft =
						(step.ind === COAL ? b.coalMarket : b.ironMarket) > 0 ||
						b.slots.some((t) => t && t.type === step.ind && t.cubes > 0);
					if ((step.ind !== COAL && step.ind !== IRON) || anyLeft) {
						bad("illegal overbuild of opponent");
					}
				}
			} else if (sd.types.length > 1) {
				const single = slotsAt(loc).some(
					(si) => si !== step.slot && !b.slots[si] && SLOTS[si]!.types.length === 1 && SLOTS[si]!.types[0] === step.ind,
				);
				if (single) {
					bad("used a mixed space while a single-icon space was free");
				}
			}
			expectCoal = tile.coal;
			expectIron = tile.iron;
			const dist = oDist(b.links, [loc]);
			coalCheck = (consumed) => {
				const fromMarket = tile.coal - consumed.length;
				let maxD = -1;
				for (const si of consumed) {
					const d = dist[SLOTS[si]!.loc] as number;
					if (d < 0) {
						bad("coal from an unconnected mine");
					}
					maxD = Math.max(maxD, d);
				}
				for (let si = 0; si < SLOTS.length; si++) {
					const t = x.slots[si];
					if (si === step.slot || !t || t.type !== COAL || t.cubes === 0) {
						continue;
					}
					const d = dist[SLOTS[si]!.loc] as number;
					if (d >= 0 && (d < maxD || fromMarket > 0)) {
						bad(`ruling 3: skipped a nearer mine (slot ${si})`);
					}
				}
				if (fromMarket > 0 && !merchantReach(dist)) {
					bad("market coal without a merchant connection");
				}
				const bc = buy(coalMarket, fromMarket, COAL_P, COAL_EMPTY);
				spent += bc.cost;
				coalMarket = bc.count;
			};
			ironCheck = (consumed) => {
				const fromMarket = tile.iron - consumed.length;
				if (fromMarket > 0 && x.slots.some((t, si) => si !== step.slot && t && t.type === IRON && t.cubes > 0)) {
					bad("market iron while an iron works had cubes");
				}
				const bi = buy(ironMarket, fromMarket, IRON_P, IRON_EMPTY);
				spent += bi.cost;
				ironMarket = bi.count;
			};
			spent += tile.cost;
			break;
		}
		case "link":
		case "link2": {
			const ld = LINKS[step.link];
			if (!ld) {
				bad("bad link");
				return;
			}
			if (step.a === "link") {
				if (!handHas(step.card)) {
					bad("card not in hand");
				}
				removed.push(step.card);
			} else if (b.pending?.k !== "rail2") {
				bad("second link without a first");
			}
			if ((b.links[step.link] as number) >= 0) {
				bad("link already built");
			}
			if (b.era === RAIL ? !ld.rail : !ld.canal) {
				bad("route not open this era");
			}
			if (step.a === "link2" && b.era !== RAIL) {
				bad("double link outside rail era");
			}
			if (b.links.filter((o) => o === p).length >= 14) {
				bad("no link tiles left");
			}
			if (oPresence(b, p) && !ld.ends.some((e) => oInNetwork(b, p, e))) {
				bad("link not adjacent to network");
			}
			newLinks.push(step.link);
			if (b.era !== RAIL) {
				spent += 3;
				break;
			}
			spent += step.a === "link" ? 5 : 10;
			expectCoal = 1;
			const withLink = b.links.slice();
			withLink[step.link] = p;
			const dist = oDist(withLink, ld.ends);
			coalCheck = (consumed) => {
				let best = 99;
				b.slots.forEach((t, si) => {
					const d = dist[SLOTS[si]!.loc] as number;
					if (t && t.type === COAL && t.cubes > 0 && d >= 0) {
						best = Math.min(best, d);
					}
				});
				if (consumed.length === 1) {
					if (dist[SLOTS[consumed[0]!]!.loc] !== best) {
						bad("ruling 3: rail coal not from the nearest mine");
					}
				} else {
					if (best < 99) {
						bad("rail coal bought while a mine was connected");
					}
					if (!merchantReach(dist)) {
						bad("market coal without a merchant connection");
					}
					const bc = buy(coalMarket, 1, COAL_P, COAL_EMPTY);
					spent += bc.cost;
					coalMarket = bc.count;
				}
			};
			if (step.a === "link2") {
				expectBeer = 1;
				const reach = oDist(withLink, [ld.ends[0] as number]);
				beerUsable = (si) => b.slots[si]!.owner === p || (reach[SLOTS[si]!.loc] as number) >= 0;
			}
			break;
		}
		case "develop":
		case "develop2":
		case "freeDev": {
			const tile = MAT[step.ind]?.[bp.mat[step.ind] as number];
			if (!tile || !tile.dev) {
				bad("not developable");
			}
			matAdd[step.ind] = 1;
			if (step.a === "develop") {
				if (!handHas(step.card)) {
					bad("card not in hand");
				}
				removed.push(step.card);
			} else if (b.pending?.k !== (step.a === "develop2" ? "dev2" : "freeDev")) {
				bad("continuation without its pending action");
			}
			if (step.a === "freeDev") {
				break;
			}
			expectIron = 1;
			ironCheck = (consumed) => {
				if (consumed.length === 0) {
					if (b.slots.some((t) => t && t.type === IRON && t.cubes > 0)) {
						bad("market iron while an iron works had cubes");
					}
					const bi = buy(ironMarket, 1, IRON_P, IRON_EMPTY);
					spent += bi.cost;
					ironMarket = bi.count;
				}
			};
			break;
		}
		case "sell":
		case "sell2": {
			const bt = b.slots[step.slot];
			const xt = x.slots[step.slot];
			if (step.a === "sell") {
				if (!handHas(step.card)) {
					bad("card not in hand");
				}
				removed.push(step.card);
			} else if (b.pending?.k !== "sell") {
				bad("sell2 without a sale in progress");
			}
			if (!bt || bt.owner !== p || bt.flipped || !SELLABLE.includes(bt.type)) {
				bad("not a sellable tile of the player");
				return;
			}
			if (!xt?.flipped) {
				bad("sold tile not flipped");
			}
			const mt = b.merchTiles[step.merchant];
			const md = MERCHANT_SLOTS[step.merchant];
			if (mt === undefined || !md || mt <= 0 || ((mt >> bt.type) & 1) === 0) {
				bad("merchant does not buy this");
				return;
			}
			const loc = SLOTS[step.slot]!.loc;
			const reach = oDist(b.links, [loc]);
			if ((reach[md.loc] as number) < 0) {
				bad("merchant not connected");
			}
			const need = tileOf(bt.type, bt.level).beer;
			if (step.mbeer) {
				if (need === 0 || !b.merchBeer[step.merchant]) {
					bad("merchant beer not available/needed");
				}
				merchantDrunk = step.merchant;
				const [kind, amount] = BONUS[LOC_IDS[md.loc] as string]!;
				if (kind === "vp") {
					vp += amount;
				} else if (kind === "money") {
					gain += amount;
				} else if (kind === "income") {
					incomeAdd[p] = (incomeAdd[p] as number) + amount;
				}
			}
			// (the sold tile's own income is counted by the flip scan above)
			expectBeer = need - (step.mbeer ? 1 : 0);
			beerUsable = (si) => b.slots[si]!.owner === p || (reach[SLOTS[si]!.loc] as number) >= 0;
			break;
		}
		case "loan": {
			if (!handHas(step.card)) {
				bad("card not in hand");
			}
			removed.push(step.card);
			const lv = incomeLevel(bp.incomeSpace) - 3;
			if (lv < -10) {
				bad("loan below -10");
			}
			incomeOverride = highestSpaceOfLevel(lv);
			gain += 30;
			break;
		}
		case "scout": {
			if (bp.hand.length < 3 || handHas(WILD_LOC_CARD) || handHas(WILD_IND_CARD) || b.wildLocPile < 1 || b.wildIndPile < 1) {
				bad("scout not allowed");
			}
			if (new Set(step.cards).size !== 3 || !step.cards.every(handHas)) {
				bad("scout cards not 3 distinct cards from hand");
			}
			removed.push(...step.cards);
			added.push(WILD_LOC_CARD, WILD_IND_CARD);
			break;
		}
		case "pass": {
			if (!handHas(step.card)) {
				bad("card not in hand");
			}
			removed.push(step.card);
			break;
		}
		case "stop": {
			if (!b.pending || b.pending.k === "freeDev") {
				bad("stop not allowed here");
			}
			break;
		}
		case "shortSell": {
			if (b.shortfall[0] !== p) {
				bad("not the player who owes money");
			}
			const bt = b.slots[step.slot];
			if (!bt || bt.owner !== p) {
				bad("selling a tile that is not theirs");
				return;
			}
			if (x.slots[step.slot]) {
				bad("tile not removed");
			}
			// ruling 6: half the printed cost, rounded down; stop once covered;
			// with no tiles left, 1 VP per missing pound (not below 0)
			const refund = Math.floor(tileOf(bt.type, bt.level).cost / 2);
			const money = bp.money + refund;
			const othersLeft = b.slots.some((t, si) => si !== step.slot && t?.owner === p);
			if (money >= 0 || !othersLeft) {
				if (x.shortfall.join() !== b.shortfall.slice(1).join()) {
					bad("shortfall queue not advanced");
				}
				const expMoney = money >= 0 ? money : 0;
				const expVp = money >= 0 ? bp.vp : Math.max(0, bp.vp + money);
				if (xp.money !== expMoney) {
					bad(`shortfall money ${xp.money}, expected ${expMoney}`);
				}
				if (xp.vp !== expVp) {
					bad(`shortfall vp ${xp.vp}, expected ${expVp}`);
				}
				if (x.shortfall.length === 0 && !x.eraScores.length && x.round !== b.round + 1 && x.era === b.era) {
					bad("round not finished after the last shortfall");
				}
			} else if (xp.money !== money || x.shortfall.join() !== b.shortfall.join()) {
				bad("partial shortfall wrong");
			}
			for (let q = 0; q < n; q++) {
				if (q !== p && (x.players[q]!.money !== b.players[q]!.money || x.players[q]!.vp !== b.players[q]!.vp)) {
					bad(`other player p${q} changed during shortfall`);
				}
			}
			return;
		}
	}

	// --- resources ---
	if (coalTaken.length > expectCoal) {
		bad(`took ${coalTaken.length} coal from mines, needed ${expectCoal}`);
	}
	if (coalCheck) {
		coalCheck(coalTaken);
	} else if (coalTaken.length > 0) {
		bad("coal taken by a step that needs none");
	}
	if (ironTaken.length > expectIron) {
		bad(`took ${ironTaken.length} iron from works, needed ${expectIron}`);
	}
	if (ironCheck) {
		ironCheck(ironTaken);
	} else if (ironTaken.length > 0) {
		bad("iron taken by a step that needs none");
	}
	if (beerTaken.length !== expectBeer) {
		bad(`took ${beerTaken.length} brewery beer, expected ${expectBeer}`);
	}
	for (const si of beerTaken) {
		if (!beerUsable(si)) {
			bad(`beer from an unconnected opponent brewery (slot ${si})`);
		}
	}
	x.merchBeer.forEach((v, m) => {
		const expected = m === merchantDrunk ? false : b.merchBeer[m];
		if (v !== expected) {
			bad(`merchant ${m} beer ${v}, expected ${expected}`);
		}
	});

	// --- placed tile and market sale ---
	if (step.a === "build") {
		const tile = MAT[step.ind]![bp.mat[step.ind] as number]!;
		const xt = x.slots[step.slot];
		let cubes = step.ind === BREWERY ? (b.era === RAIL ? 2 : 1) : tile.cubes;
		if (step.ind === IRON) {
			const sale = sellIn(ironMarket, cubes, IRON_P);
			cubes -= sale.moved;
			gain += sale.gain;
			ironMarket = sale.count;
		} else if (step.ind === COAL && merchantReach(oDist(b.links, [SLOTS[step.slot]!.loc]))) {
			const sale = sellIn(coalMarket, cubes, COAL_P);
			cubes -= sale.moved;
			gain += sale.gain;
			coalMarket = sale.count;
		}
		const shouldFlip = (step.ind === COAL || step.ind === IRON) && cubes === 0;
		if (!xt || xt.owner !== p || xt.type !== step.ind || xt.level !== tile.level || xt.cubes !== cubes || xt.flipped !== shouldFlip) {
			bad(`placed tile ${JSON.stringify(xt)} expected cubes ${cubes} flipped ${shouldFlip}`);
		}
		if (shouldFlip) {
			incomeAdd[p] = (incomeAdd[p] as number) + tile.income;
		}
	}
	if (x.coalMarket !== coalMarket) {
		bad(`coal market ${x.coalMarket}, expected ${coalMarket}`);
	}
	if (x.ironMarket !== ironMarket) {
		bad(`iron market ${x.ironMarket}, expected ${ironMarket}`);
	}

	// --- players ---
	for (let q = 0; q < n; q++) {
		const bq = b.players[q]!;
		const xq = x.players[q]!;
		const expIncome = q === p && incomeOverride !== null ? incomeOverride : Math.min(99, bq.incomeSpace + (incomeAdd[q] as number));
		if (xq.incomeSpace !== expIncome) {
			bad(`p${q} income space ${xq.incomeSpace}, expected ${expIncome}`);
		}
		if (q === p) {
			continue;
		}
		if (xq.money !== bq.money || xq.spent !== bq.spent || xq.vp !== bq.vp || xq.mat.join() !== bq.mat.join() || xq.hand.join() !== bq.hand.join()) {
			bad(`other player p${q} changed`);
		}
	}
	if (xp.spent - bp.spent !== spent) {
		bad(`spent ${xp.spent - bp.spent}, expected ${spent}`);
	}
	if (xp.money - bp.money !== gain - spent) {
		bad(`money change ${xp.money - bp.money}, expected ${gain - spent}`);
	}
	if (xp.vp - bp.vp !== vp) {
		bad(`vp change ${xp.vp - bp.vp}, expected ${vp}`);
	}
	for (let t = 0; t < 6; t++) {
		if ((xp.mat[t] as number) - (bp.mat[t] as number) !== matAdd[t]) {
			bad(`mat ${t} change ${(xp.mat[t] as number) - (bp.mat[t] as number)}, expected ${matAdd[t]}`);
		}
	}
	x.links.forEach((o, li) => {
		const expected = newLinks.includes(li) ? p : b.links[li];
		if (o !== expected) {
			bad(`link ${li} owner ${o}, expected ${expected}`);
		}
	});

	// --- cards, discards, drawing, turn order ---
	const hand = bp.hand.filter((c) => !removed.includes(c));
	hand.push(...added);
	// the action is complete once nothing is pending; the turn then ends after the
	// last action of the turn or when the hand is empty
	const actionDone = !x.pending;
	const turnEnds = actionDone && (b.actionsDone + 1 >= apt || hand.length === 0);
	if (isMain && b.pending) {
		bad("main action while a continuation is pending");
	}
	if (xp.hand.slice(0, hand.length).join() !== hand.join()) {
		bad(`hand ${xp.hand.join()} does not start with ${hand.join()}`);
	}
	const drawn = xp.hand.slice(hand.length);
	if (drawn.length > 0) {
		if (!turnEnds) {
			bad("drew cards mid-turn");
		}
		const expected = b.deck.slice(b.deck.length - drawn.length).reverse();
		if (drawn.join() !== expected.join()) {
			bad("drawn cards are not the top of the deck");
		}
	}
	if (turnEnds && xp.hand.length !== Math.min(8, hand.length + b.deck.length)) {
		bad(`hand not refilled: ${xp.hand.length}`);
	}
	if (x.deck.join() !== b.deck.slice(0, b.deck.length - drawn.length).join()) {
		bad("deck changed beyond the draw");
	}
	const discarded = removed.filter((c) => c !== WILD_LOC_CARD && c !== WILD_IND_CARD);
	if (xp.discard.join() !== [...bp.discard, ...discarded].join()) {
		bad("discard pile wrong");
	}
	const wildBack = (c: number) => removed.filter((r) => r === c).length - added.filter((a) => a === c).length;
	if (x.wildLocPile !== b.wildLocPile + wildBack(WILD_LOC_CARD) || x.wildIndPile !== b.wildIndPile + wildBack(WILD_IND_CARD)) {
		bad("wild piles wrong");
	}
	if (!actionDone) {
		if (x.turnPos !== b.turnPos || x.actionsDone !== b.actionsDone) {
			bad("turn moved during a continuation");
		}
	} else if (!turnEnds) {
		if (x.turnPos !== b.turnPos || x.actionsDone !== b.actionsDone + 1) {
			bad("second action of the turn not offered");
		}
	} else {
		let next = b.turnPos + 1;
		while (next < n && x.players[x.order[next] as number]!.hand.length === 0) {
			next++;
		}
		if (x.turnPos !== next || x.actionsDone !== 0) {
			bad(`turn passed to position ${x.turnPos}, expected ${next}`);
		}
	}
}

// ---------------------------------------------------------------------------
// Upkeep segments
// ---------------------------------------------------------------------------

function auditIncome(r: GameState, y: GameState, hasEraEnd: boolean, out: string[]): void {
	const bad = (m: string) => out.push(`income: ${m}`);
	const eraEnding = r.deck.length === 0 && r.players.every((pl) => pl.hand.length === 0);
	const final = eraEnding && r.era === RAIL;
	const order = r.order.slice().sort((a, b) => r.players[a]!.spent - r.players[b]!.spent);
	if (y.order.join() !== order.join()) {
		bad(`turn order ${y.order.join()}, expected ${order.join()}`);
	}
	const short: number[] = [];
	for (const q of order) {
		const rq = r.players[q]!;
		const yq = y.players[q]!;
		const money = rq.money + (final ? 0 : incomeLevel(rq.incomeSpace));
		const tiles = r.slots.some((t) => t?.owner === q);
		if (yq.spent !== 0) {
			bad(`p${q} spent not reset`);
		}
		if (money < 0 && tiles) {
			short.push(q);
			if (yq.money !== money) {
				bad(`p${q} owes ${money} but has ${yq.money}`);
			}
		} else if (money < 0) {
			// no tiles to sell: lose 1 VP per missing pound, not below 0 (y is before scoring)
			if (yq.money !== 0 || yq.vp !== Math.max(0, rq.vp + money)) {
				bad(`p${q} shortfall without tiles: money ${yq.money} vp ${yq.vp}`);
			}
		} else if (yq.money !== money) {
			bad(`p${q} money ${yq.money}, expected ${money}`);
		}
	}
	if (y.shortfall.join() !== short.join()) {
		bad(`shortfall queue ${y.shortfall.join()}, expected ${short.join()}`);
	}
	if (short.length === 0) {
		if (hasEraEnd !== eraEnding) {
			bad(`era end ${hasEraEnd}, expected ${eraEnding}`);
		}
		if (!eraEnding && (y.round !== r.round + 1 || y.firstRound)) {
			bad("round counter not advanced");
		}
	}
}

function auditEra(e: GameState, a: GameState, out: string[]): void {
	const bad = (m: string) => out.push(`era: ${m}`);
	const sc = oScore(e);
	e.players.forEach((pl, q) => {
		const expected = pl.vp + (sc.link[q] as number) + (sc.industry[q] as number);
		if (a.players[q]!.vp !== expected) {
			bad(`p${q} vp ${a.players[q]!.vp}, expected ${expected}`);
		}
	});
	const rec = a.eraScores[a.eraScores.length - 1];
	if (!rec || rec.link.join() !== sc.link.join() || rec.industry.join() !== sc.industry.join()) {
		bad("recorded era score differs from oracle");
	}
	if (e.era !== RAIL) {
		if (a.links.some((o) => o >= 0)) {
			bad("canals left on the board");
		}
		e.slots.forEach((t, si) => {
			const expected = t && t.level !== 1 ? t : null;
			if (JSON.stringify(a.slots[si]) !== JSON.stringify(expected)) {
				bad(`slot ${si} after canal clean-up`);
			}
		});
		a.merchTiles.forEach((t, m) => {
			if (a.merchBeer[m] !== t > 0) {
				bad("merchant beer not refilled");
			}
		});
		const all = [...a.deck, ...a.players.flatMap((pl) => pl.hand)].sort((x, y) => x - y);
		if (all.join() !== deckFor(a.numPlayers).join() || a.players.some((pl) => pl.hand.length !== 8 || pl.discard.length !== 0)) {
			bad("rail era deal wrong");
		}
		if (a.era !== RAIL || a.round !== 1 || a.wildLocPile !== 4 || a.wildIndPile !== 4) {
			bad("rail era not set up");
		}
	} else {
		if (!a.over || !a.result) {
			bad("game not over after rail scoring");
			return;
		}
		const key = (q: number) => [a.players[q]!.vp, incomeLevel(a.players[q]!.incomeSpace), a.players[q]!.money];
		const better = (x: number, y: number) => {
			const kx = key(x);
			const ky = key(y);
			for (let i = 0; i < 3; i++) {
				if (kx[i] !== ky[i]) {
					return (kx[i] as number) > (ky[i] as number) ? 1 : -1;
				}
			}
			return 0;
		};
		const seats = a.players.map((_, q) => q);
		const winners = seats.filter((q) => seats.every((o) => better(q, o) >= 0));
		if (a.result.winners.join() !== winners.join()) {
			bad(`winners ${a.result.winners.join()}, expected ${winners.join()}`);
		}
		seats.forEach((q) => {
			const share = winners.includes(q) ? 1 / winners.length : 0;
			if (Math.abs((a.result!.shares[q] as number) - share) > 1e-12) {
				bad("shares wrong");
			}
		});
	}
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

export function auditedApply(s: GameState, step: Step): string[] {
	const b = cloneState(s);
	const p = toMove(b);
	const snaps: { kind: "round" | "era"; st: GameState }[] = [];
	debugHooks.roundEnd = (st) => snaps.push({ kind: "round", st: cloneState(st) });
	debugHooks.eraEnd = (st) => snaps.push({ kind: "era", st: cloneState(st) });
	try {
		applyStep(s, step);
	} finally {
		debugHooks.roundEnd = null;
		debugHooks.eraEnd = null;
	}
	const out: string[] = [];
	const round = snaps.find((x) => x.kind === "round")?.st;
	const era = snaps.find((x) => x.kind === "era")?.st;
	if (snaps.filter((x) => x.kind === "round").length > 1) {
		out.push("two round ends in one step");
	}
	const actionEnd = round ?? era ?? s;
	if (step.a === "shortSell") {
		auditAction(b, era ?? s, step, p, out);
	} else {
		auditAction(b, actionEnd, step, p, out);
	}
	if (round) {
		auditIncome(round, era ?? s, era !== undefined, out);
	}
	if (era) {
		auditEra(era, s, out);
	}
	return out;
}

// Explicit resource-source variants of a step (some valid, some not), for fuzzing the
// validation of player-chosen sources.
export function sourceVariants(s: GameState, step: Step, pick: (n: number) => number): Step[] {
	const coalSlots: number[] = [];
	const ironSlots: number[] = [];
	const beerSlots: number[] = [];
	s.slots.forEach((t, si) => {
		if (t && t.cubes > 0) {
			(t.type === COAL ? coalSlots : t.type === IRON ? ironSlots : t.type === BREWERY ? beerSlots : []).push(si);
		}
	});
	const choose = (pool: number[], n: number) => Array.from({ length: n }, () => (pool.length && pick(4) > 0 ? (pool[pick(pool.length)] as number) : MARKET));
	const out: Step[] = [];
	for (let i = 0; i < 6; i++) {
		switch (step.a) {
			case "build": {
				const tile = MAT[step.ind]?.[s.players[toMove(s)]!.mat[step.ind] as number];
				if (!tile) {
					return out;
				}
				out.push({ ...step, coal: choose(coalSlots, tile.coal), iron: choose(ironSlots, tile.iron) });
				break;
			}
			case "link":
				out.push({ ...step, coal: choose(coalSlots, s.era === RAIL ? 1 : 0) });
				break;
			case "link2":
				out.push({ ...step, coal: choose(coalSlots, 1), beer: choose(beerSlots, 1).filter((x) => x !== MARKET) });
				break;
			case "develop":
			case "develop2":
				out.push({ ...step, iron: choose(ironSlots, 1) });
				break;
			case "sell":
			case "sell2": {
				const t = s.slots[step.slot];
				if (!t) {
					return out;
				}
				const need = tileOf(t.type, t.level).beer - (step.mbeer ? 1 : 0);
				out.push({ ...step, beer: choose(beerSlots, Math.max(0, need)).filter((x) => x !== MARKET) });
				break;
			}
			default:
				return out;
		}
	}
	return out;
}


