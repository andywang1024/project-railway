// Observation encoding and hidden-information resampling.
//
// encodeObservation(s, me) is a fixed-length vector of what player `me` can see, with
// seats rotated so that `me` is always seat 0 (one network for every seat). Hidden
// information is never read: opponents' hands (only their sizes), the deck order, the
// face-down setup discards, and the random-number state.
//
// determinize(s, me, rng) returns a copy in which everything `me` cannot see has been
// redrawn consistently with what `me` can see, including a fresh random-number state, so
// search never plays out the real future deck.
//
// encodeObservation(s, me, true) appends the extended features (encodeExt) after the base
// layout. A network's weights name their layout (obsHash), so networks of both layouts can
// play together; the base layout is unchanged.

import {
	BREWERY,
	COAL,
	IRON,
	LINKS,
	MAT,
	MERCHANT_SLOTS,
	NUM_INDUSTRIES,
	NUM_LOCS,
	POTTERY,
	SELLABLE_MASK,
	SLOTS,
	WILD_IND_CARD,
	WILD_LOC_CARD,
	deckFor,
	incomeLevel,
	tileOf,
} from "./data.ts";
import { CARD_CLASS_SIGS, cardClass } from "./encoding.ts";
import {
	CANAL,
	type GameState,
	RAIL,
	cloneState,
	coalPrice,
	components,
	distances,
	eraScore,
	inNetwork,
	ironPrice,
	linksLeft,
	sellOptions,
	toMove,
} from "./game.ts";
import { type RngState, nextU32, shuffleInPlace } from "./rng.ts";

export const OBS_VERSION = 1;
const SEATS = 4;
const NCLASS = CARD_CLASS_SIGS.length;

// Cards that are public: discards except, in the Canal Era, the face-down setup card that
// starts each pile (ruling 12).
export function publicDiscards(s: GameState, p: number): number[] {
	const d = (s.players[p] as { discard: number[] }).discard;
	return s.era === CANAL ? d.slice(1) : d.slice();
}

function hiddenDiscards(s: GameState, p: number): number[] {
	const d = (s.players[p] as { discard: number[] }).discard;
	return s.era === CANAL ? d.slice(0, 1) : [];
}

class Out {
	v: number[] = [];
	names: string[] | null;
	constructor(withNames: boolean) {
		this.names = withNames ? [] : null;
	}
	push(name: string, x: number): void {
		this.v.push(x);
		this.names?.push(name);
	}
	onehot(name: string, k: number, n: number): void {
		for (let i = 0; i < n; i++) {
			this.push(`${name}=${i}`, i === k ? 1 : 0);
		}
	}
}

function encode(s: GameState, me: number, out: Out): void {
	const n = s.numPlayers;
	const rel = (q: number) => (q - me + n) % n;
	const mover = toMove(s);

	// --- global ---
	out.push("era.rail", s.era === RAIL ? 1 : 0);
	out.push("round/10", s.round / 10);
	out.push("firstRound", s.firstRound ? 1 : 0);
	out.push("actionsDone", s.actionsDone);
	out.push("myDecision", mover === me ? 1 : 0);
	out.push("deck/64", s.deck.length / 64);
	const cardsLeft = s.deck.length + s.players.reduce((a, pl) => a + pl.hand.length, 0);
	out.push("cardsLeftInEra/64", cardsLeft / 64);
	out.push("wildLocPile/4", s.wildLocPile / 4);
	out.push("wildIndPile/4", s.wildIndPile / 4);
	const pk = s.shortfall.length > 0 ? 5 : s.pending ? ["rail2", "dev2", "sell", "freeDev"].indexOf(s.pending.k) + 1 : 0;
	out.onehot("pending", pk, 6);
	out.push("pendingFreeDev/2", s.pending?.k === "sell" ? s.pending.freeDev / 2 : s.pending?.k === "freeDev" ? s.pending.n / 2 : 0);
	out.push("coalMarket/14", s.coalMarket / 14);
	out.push("ironMarket/10", s.ironMarket / 10);
	out.push("coalPrice/8", coalPrice(s.coalMarket) / 8);
	out.push("ironPrice/6", ironPrice(s.ironMarket) / 6);

	// --- industry spaces ---
	SLOTS.forEach((_, si) => {
		const t = s.slots[si];
		const name = `slot${si}`;
		out.onehot(`${name}.owner`, t ? rel(t.owner) : -1, SEATS);
		out.onehot(`${name}.type`, t ? t.type : -1, NUM_INDUSTRIES);
		const lv = t ? tileOf(t.type, t.level) : null;
		out.push(`${name}.level/8`, t ? t.level / 8 : 0);
		out.push(`${name}.flipped`, t?.flipped ? 1 : 0);
		out.push(`${name}.cubes/6`, t ? t.cubes / 6 : 0);
		out.push(`${name}.vp/20`, lv ? lv.vp / 20 : 0);
		out.push(`${name}.linkIcons/2`, lv ? lv.link / 2 : 0);
		out.push(`${name}.income/7`, lv ? lv.income / 7 : 0);
	});

	// --- links ---
	LINKS.forEach((_, li) => {
		const o = s.links[li] as number;
		out.onehot(`link${li}.owner`, o >= 0 ? rel(o) : -1, SEATS);
	});

	// --- locations (derived connectivity the network would struggle to compute) ---
	const comp = components(s);
	const merchantComp = new Set(MERCHANT_SLOTS.map((m) => comp[m.loc]));
	const coalMines = SLOTS.map((sd, si) => ({ sd, t: s.slots[si] })).filter((x) => x.t && x.t.type === COAL && x.t.cubes > 0);
	for (let loc = 0; loc < NUM_LOCS; loc++) {
		for (let k = 0; k < SEATS; k++) {
			const q = (me + k) % n;
			out.push(`loc${loc}.inNetwork.seat${k}`, k < n && inNetwork(s, q, loc) ? 1 : 0);
		}
		out.push(`loc${loc}.merchantConnected`, merchantComp.has(comp[loc]) ? 1 : 0);
		const dist = distances(s, [loc]);
		let best = 99;
		for (const m of coalMines) {
			const d = dist[m.sd.loc] as number;
			if (d >= 0) {
				best = Math.min(best, d);
			}
		}
		out.push(`loc${loc}.coalDistance`, best === 99 ? 0 : 1 / (1 + best));
	}

	// --- merchants ---
	MERCHANT_SLOTS.forEach((_, m) => {
		const mt = s.merchTiles[m] as number;
		out.push(`merchant${m}.active`, mt >= 0 ? 1 : 0);
		out.push(`merchant${m}.blank`, mt === 0 ? 1 : 0);
		out.push(`merchant${m}.any`, mt === SELLABLE_MASK ? 1 : 0);
		for (const ind of [0, 3, POTTERY]) {
			out.push(`merchant${m}.buys${ind}`, mt > 0 && ((mt >> ind) & 1) === 1 && mt !== SELLABLE_MASK ? 1 : 0);
		}
		out.push(`merchant${m}.beer`, s.merchBeer[m] ? 1 : 0);
	});

	// --- players, from me around the table ---
	for (let k = 0; k < SEATS; k++) {
		const name = `seat${k}`;
		if (k >= n) {
			for (let i = 0; i < 15 + 5 * NUM_INDUSTRIES; i++) {
				out.push(`${name}.unused${i}`, 0);
			}
			continue;
		}
		const q = (me + k) % n;
		const pl = s.players[q] as GameState["players"][number];
		out.push(`${name}.present`, 1);
		out.push(`${name}.money/50`, pl.money / 50);
		out.push(`${name}.incomeLevel/10`, incomeLevel(pl.incomeSpace) / 10);
		out.push(`${name}.incomeSpace/99`, pl.incomeSpace / 99);
		out.push(`${name}.vp/100`, pl.vp / 100);
		out.push(`${name}.spent/50`, pl.spent / 50);
		out.push(`${name}.linksLeft/14`, linksLeft(s, q) / 14);
		out.push(`${name}.hand/8`, pl.hand.length / 8);
		out.push(`${name}.wildLoc`, pl.hand.includes(WILD_LOC_CARD) ? 1 : 0);
		out.push(`${name}.wildInd`, pl.hand.includes(WILD_IND_CARD) ? 1 : 0);
		out.onehot(`${name}.orderPos`, s.order.indexOf(q), SEATS);
		out.push(`${name}.owesMoney`, s.shortfall.includes(q) ? 1 : 0);
		for (let ind = 0; ind < NUM_INDUSTRIES; ind++) {
			const stack = MAT[ind] as readonly { level: number; canal: boolean; rail: boolean; dev: boolean; cost: number }[];
			const used = pl.mat[ind] as number;
			const next = stack[used];
			out.push(`${name}.mat${ind}.left/11`, (stack.length - used) / 11);
			out.push(`${name}.mat${ind}.nextLevel/8`, next ? next.level / 8 : 0);
			out.push(`${name}.mat${ind}.nextBlockedThisEra`, next && (s.era === RAIL ? !next.rail : !next.canal) ? 1 : 0);
			out.push(`${name}.mat${ind}.nextLightbulb`, next && !next.dev ? 1 : 0);
			out.push(`${name}.mat${ind}.nextCost/24`, next ? next.cost / 24 : 0);
		}
	}

	// --- cards: my hand, public discards, and the unknown pool ---
	const bump = (arr: number[], c: number) => {
		const k = cardClass(c);
		arr[k] = (arr[k] as number) + 1;
	};
	const mine = new Array<number>(NCLASS).fill(0);
	for (const c of (s.players[me] as { hand: number[] }).hand) {
		bump(mine, c);
	}
	const discards = new Array<number>(NCLASS).fill(0);
	for (let q = 0; q < n; q++) {
		for (const c of publicDiscards(s, q)) {
			bump(discards, c);
		}
	}
	const unknown = new Array<number>(NCLASS).fill(0);
	for (const c of deckFor(n)) {
		bump(unknown, c);
	}
	for (let i = 0; i < NCLASS; i++) {
		unknown[i] = Math.max(0, (unknown[i] as number) - (mine[i] as number) - (discards[i] as number));
	}
	// wild cards are not in the deck; the two wild classes stay 0 in `unknown`
	for (let i = 0; i < NCLASS; i++) {
		out.push(`hand.class${i}/3`, (mine[i] as number) / 3);
	}
	for (let i = 0; i < NCLASS; i++) {
		out.push(`discards.class${i}/4`, (discards[i] as number) / 4);
	}
	for (let i = 0; i < NCLASS; i++) {
		out.push(`unknown.class${i}/4`, (unknown[i] as number) / 4);
	}
}

// Extended features: what the board would score if the era ended now, unflipped tiles,
// actions left, resources within reach and a late-game money hint; all computable from the
// base layout, but sums over many inputs that the network did not learn to add up (it
// misjudges the final scoring, see ai/docs/训练改进计划.md).
const EXT_PER_SEAT = 12;

function encodeExt(s: GameState, me: number, out: Out): void {
	const n = s.numPlayers;
	const sc = eraScore(s);
	const comp = components(s);
	// cards still to be played this era: own hand plus a fair share of the deck
	const actionsLeft = (q: number) => (s.players[q] as { hand: number[] }).hand.length + s.deck.length / n;
	const projected = Array.from({ length: n }, (_, q) => (s.players[q] as { vp: number }).vp + (sc.link[q] as number) + (sc.industry[q] as number));
	const unflipped = new Array<number>(n).fill(0);
	const unflippedVp = new Array<number>(n).fill(0);
	const unflippedLink = new Array<number>(n).fill(0);
	const ownBeer = new Array<number>(n).fill(0);
	let coalOnBoard = 0;
	let ironOnBoard = 0;
	let beerOnBoard = 0;
	for (const t of s.slots) {
		if (!t) {
			continue;
		}
		if (!t.flipped) {
			const lv = tileOf(t.type, t.level);
			unflipped[t.owner] = (unflipped[t.owner] as number) + 1;
			unflippedVp[t.owner] = (unflippedVp[t.owner] as number) + lv.vp;
			unflippedLink[t.owner] = (unflippedLink[t.owner] as number) + lv.link;
		}
		if (t.type === COAL) {
			coalOnBoard += t.cubes;
		} else if (t.type === IRON) {
			ironOnBoard += t.cubes;
		} else if (t.type === BREWERY) {
			beerOnBoard += t.cubes;
			ownBeer[t.owner] = (ownBeer[t.owner] as number) + t.cubes;
		}
	}
	for (let k = 0; k < SEATS; k++) {
		const name = `ext.seat${k}`;
		if (k >= n) {
			for (let i = 0; i < EXT_PER_SEAT; i++) {
				out.push(`${name}.unused${i}`, 0);
			}
			continue;
		}
		const q = (me + k) % n;
		const pl = s.players[q] as GameState["players"][number];
		let bestOther = -1e9;
		for (let j = 0; j < n; j++) {
			if (j !== q) {
				bestOther = Math.max(bestOther, projected[j] as number);
			}
		}
		// components the seat's network touches: coal there can be moved to its builds, and
		// other players' beer there can be used
		const reach = new Set<number>();
		for (let loc = 0; loc < NUM_LOCS; loc++) {
			if (inNetwork(s, q, loc)) {
				reach.add(comp[loc] as number);
			}
		}
		let coalInReach = 0;
		let otherBeerInReach = 0;
		SLOTS.forEach((sd, si) => {
			const t = s.slots[si];
			if (t && t.cubes > 0 && reach.has(comp[sd.loc] as number)) {
				if (t.type === COAL) {
					coalInReach += t.cubes;
				} else if (t.type === BREWERY && t.owner !== q) {
					otherBeerInReach += t.cubes;
				}
			}
		});
		const left = actionsLeft(q);
		out.push(`${name}.scoreNow.link/50`, (sc.link[q] as number) / 50);
		out.push(`${name}.scoreNow.industry/50`, (sc.industry[q] as number) / 50);
		out.push(`${name}.projectedVp/150`, (projected[q] as number) / 150);
		out.push(`${name}.projectedLead/30`, ((projected[q] as number) - bestOther) / 30);
		out.push(`${name}.unflipped/8`, (unflipped[q] as number) / 8);
		out.push(`${name}.unflippedVp/30`, (unflippedVp[q] as number) / 30);
		out.push(`${name}.unflippedLinkIcons/10`, (unflippedLink[q] as number) / 10);
		out.push(`${name}.actionsLeftInEra/16`, left / 16);
		// money is worth nothing at the end of the game: large when much is left late
		out.push(`${name}.lateMoney/50`, s.era === RAIL ? (pl.money / 50) * Math.max(0, 1 - left / 8) : 0);
		out.push(`${name}.ownBeer/10`, (ownBeer[q] as number) / 10);
		out.push(`${name}.coalInReach/10`, coalInReach / 10);
		out.push(`${name}.otherBeerInReach/10`, otherBeerInReach / 10);
	}
	out.push("ext.coalOnBoard/20", coalOnBoard / 20);
	out.push("ext.ironOnBoard/20", ironOnBoard / 20);
	out.push("ext.beerOnBoard/10", beerOnBoard / 10);
}

// Beer-economy features (v6, layout level 2, after the extended layout): whether each seat's
// unsold goods can be sold now, how much beer they still need, how much other seats' unsold
// goods compete for its breweries, how exposed its beer is to other networks, and whether a
// double rail is possible. Planning around future barrels needs these sums over the board.
const BEER_PER_SEAT = 6;
const SELLABLE = (1 << 0) | (1 << 3) | (1 << POTTERY);

function encodeBeer(s: GameState, me: number, out: Out): void {
	const n = s.numPlayers;
	const comp = components(s);
	const isSellable = (t: number) => ((SELLABLE >> t) & 1) === 1;
	let totalNeed = 0;
	for (const t of s.slots) {
		if (t && !t.flipped && isSellable(t.type)) {
			totalNeed += tileOf(t.type, t.level).beer;
		}
	}
	for (let k = 0; k < SEATS; k++) {
		const name = `beer.seat${k}`;
		if (k >= n) {
			for (let i = 0; i < BEER_PER_SEAT; i++) {
				out.push(`${name}.unused${i}`, 0);
			}
			continue;
		}
		const q = (me + k) % n;
		let unsold = 0;
		let need = 0;
		let sellableNow = 0;
		SLOTS.forEach((_, si) => {
			const t = s.slots[si];
			if (t && t.owner === q && !t.flipped && isSellable(t.type)) {
				unsold++;
				need += tileOf(t.type, t.level).beer;
				if (sellOptions(s, q, si).length > 0) {
					sellableNow++;
				}
			}
		});
		// components holding this seat's breweries with beer
		const myBeerComp = new Set<number>();
		let myBeer = 0;
		let exposed = 0;
		SLOTS.forEach((sd, si) => {
			const t = s.slots[si];
			if (t && t.owner === q && t.type === BREWERY && t.cubes > 0) {
				myBeerComp.add(comp[sd.loc] as number);
				myBeer += t.cubes;
				let touched = false;
				for (let r = 0; r < n && !touched; r++) {
					if (r === q) {
						continue;
					}
					for (let loc = 0; loc < NUM_LOCS; loc++) {
						if (comp[loc] === comp[sd.loc] && inNetwork(s, r, loc)) {
							touched = true;
							break;
						}
					}
				}
				if (touched) {
					exposed += t.cubes;
				}
			}
		});
		// other seats' unsold goods that could drink this seat's beer
		let competing = 0;
		SLOTS.forEach((sd, si) => {
			const t = s.slots[si];
			if (t && t.owner !== q && !t.flipped && isSellable(t.type) && myBeerComp.has(comp[sd.loc] as number)) {
				competing += tileOf(t.type, t.level).beer;
			}
		});
		// beer a second rail link could use: own anywhere, or another seat's in a component of this seat's network
		let reachBeer = myBeer;
		SLOTS.forEach((sd, si) => {
			const t = s.slots[si];
			if (t && t.owner !== q && t.type === BREWERY && t.cubes > 0) {
				for (let loc = 0; loc < NUM_LOCS; loc++) {
					if (comp[loc] === comp[sd.loc] && inNetwork(s, q, loc)) {
						reachBeer += t.cubes;
						break;
					}
				}
			}
		});
		const pl = s.players[q] as GameState["players"][number];
		out.push(`${name}.unsoldGoods/4`, unsold / 4);
		out.push(`${name}.beerNeeded/6`, need / 6);
		out.push(`${name}.sellableNow/4`, sellableNow / 4);
		out.push(`${name}.competingNeed/6`, competing / 6);
		out.push(`${name}.exposedBeer/10`, exposed / 10);
		out.push(`${name}.doubleRailPossible`, s.era === RAIL && pl.money >= 15 && reachBeer > 0 ? 1 : 0);
	}
	out.push("beer.totalNeed/20", totalNeed / 20);
	out.push("beer.merchantBarrels/9", s.merchBeer.filter(Boolean).length / 9);
}

export const OBS_NAMES: readonly string[] = (() => {
	const o = new Out(true);
	encode(newDummy(), 0, o);
	return o.names as string[];
})();
export const OBS_SIZE = OBS_NAMES.length;
// the extended layout: the base layout followed by encodeExt
export const OBS_EXT_NAMES: readonly string[] = (() => {
	const o = new Out(true);
	encode(newDummy(), 0, o);
	encodeExt(newDummy(), 0, o);
	return o.names as string[];
})();
export const OBS_EXT_SIZE = OBS_EXT_NAMES.length;
// level 2: the extended layout followed by encodeBeer
export const OBS_BEER_NAMES: readonly string[] = (() => {
	const o = new Out(true);
	encode(newDummy(), 0, o);
	encodeExt(newDummy(), 0, o);
	encodeBeer(newDummy(), 0, o);
	return o.names as string[];
})();
export const OBS_BEER_SIZE = OBS_BEER_NAMES.length;

// Observation layout level: 0 base, 1 extended (true), 2 extended + beer.
export type ObsLevel = boolean | number;
export function obsLevel(ext: ObsLevel): number {
	return ext === true ? 1 : ext === false ? 0 : ext;
}
export function obsSize(ext: ObsLevel): number {
	return [OBS_SIZE, OBS_EXT_SIZE, OBS_BEER_SIZE][obsLevel(ext)] as number;
}

function newDummy(): GameState {
	// a minimal 4p state, only used to list the feature names
	return {
		v: 1,
		numPlayers: 4,
		rng: [1, 2, 3, 4],
		era: CANAL,
		round: 1,
		firstRound: true,
		order: [0, 1, 2, 3],
		turnPos: 0,
		actionsDone: 0,
		players: [0, 1, 2, 3].map(() => ({ money: 17, incomeSpace: 10, vp: 0, hand: [], discard: [], mat: [0, 0, 0, 0, 0, 0], spent: 0 })),
		slots: new Array(SLOTS.length).fill(null),
		links: new Array(LINKS.length).fill(-1),
		coalMarket: 13,
		ironMarket: 8,
		merchTiles: new Array(MERCHANT_SLOTS.length).fill(0),
		merchBeer: new Array(MERCHANT_SLOTS.length).fill(false),
		deck: [],
		wildLocPile: 4,
		wildIndPile: 4,
		pending: null,
		shortfall: [],
		eraEnding: false,
		eraScores: [],
		over: false,
		result: null,
	};
}

export function encodeObservation(s: GameState, me: number, ext: ObsLevel = false): Float32Array {
	const level = obsLevel(ext);
	const o = new Out(false);
	encode(s, me, o);
	if (level >= 1) {
		encodeExt(s, me, o);
	}
	if (level >= 2) {
		encodeBeer(s, me, o);
	}
	const size = obsSize(level);
	if (o.v.length !== size) {
		throw new Error(`observation size ${o.v.length} != ${size}`);
	}
	return Float32Array.from(o.v);
}

// Short fingerprint of the layout, stored with data and weights and checked on load.
export function obsLayoutHash(ext: ObsLevel = false): string {
	const names = [OBS_NAMES, OBS_EXT_NAMES, OBS_BEER_NAMES][obsLevel(ext)] as readonly string[];
	let h = 2166136261;
	for (const ch of `${OBS_VERSION}|${names.join(",")}`) {
		h ^= ch.charCodeAt(0);
		h = Math.imul(h, 16777619) >>> 0;
	}
	return `obs${OBS_VERSION}-${names.length}-${h.toString(16)}`;
}

// ---------------------------------------------------------------------------
// Hidden-information resampling
// ---------------------------------------------------------------------------

export function determinize(s: GameState, me: number, rng: RngState): GameState {
	const d = cloneState(s);
	const pool: number[] = [...d.deck];
	const opponents: number[] = [];
	for (let q = 0; q < d.numPlayers; q++) {
		const pl = d.players[q] as { hand: number[]; discard: number[] };
		pool.push(...hiddenDiscards(d, q));
		if (q !== me) {
			opponents.push(q);
			// wild cards came from a public scout action, so they stay where they are
			pool.push(...pl.hand.filter((c) => c !== WILD_LOC_CARD && c !== WILD_IND_CARD));
		}
	}
	// sorted first, so the redraw depends only on what `me` can see (and on rng), not on
	// where the hidden cards really are
	pool.sort((a, b) => a - b);
	shuffleInPlace(pool, rng);
	for (const q of opponents) {
		const pl = d.players[q] as { hand: number[] };
		pl.hand = pl.hand.map((c) => (c === WILD_LOC_CARD || c === WILD_IND_CARD ? c : (pool.pop() as number)));
	}
	if (d.era === CANAL) {
		for (const pl of d.players) {
			if (pl.discard.length > 0) {
				pl.discard[0] = pool.pop() as number;
			}
		}
	}
	d.deck = pool;
	d.rng = [nextU32(rng), nextU32(rng), nextU32(rng), nextU32(rng) | 1];
	return d;
}

