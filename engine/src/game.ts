// Brass: Birmingham rules engine.
//
// The state is plain JSON (numbers, arrays, small objects) so it can be cloned, logged
// and replayed. Play advances by "steps": a main action is one step, and compound
// actions continue with follow-up steps while `pending` is set (second rail link,
// second develop, further sales, the Gloucester free develop). End-of-round income
// shortfalls are also resolved as steps by the player who owes money.
//
// applyStep validates first and throws before mutating anything if the step is illegal.
// Rule references ("ruling N") point to ai/docs/规则裁定.md.

import {
	BONUS_DEVELOP,
	BONUS_INCOME,
	BONUS_MONEY,
	BONUS_VP,
	BREWERY,
	CANAL_COST,
	CARD_IND,
	CARD_LOC,
	CARD_WILD_IND,
	CARD_WILD_LOC,
	CARDS,
	COAL,
	COAL_EMPTY_PRICE,
	COAL_MARKET_START,
	COAL_PRICES,
	DOUBLE_RAIL_COST,
	HAND_SIZE,
	IRON,
	IRON_EMPTY_PRICE,
	IRON_MARKET_START,
	IRON_PRICES,
	LINK_TILES,
	LINKS,
	LOAN_AMOUNT,
	LOAN_LEVELS,
	LOC_LINKS,
	LOC_SLOTS,
	MAT,
	MAX_INCOME_SPACE,
	MERCHANT_SLOTS,
	MERCHANT_TILE_MIX,
	MIN_INCOME_LEVEL,
	NUM_INDUSTRIES,
	NUM_LINKS,
	NUM_LOCS,
	NUM_MERCHANT_SLOTS,
	NUM_SLOTS,
	RAIL_COST,
	SLOTS,
	START_INCOME_SPACE,
	START_MONEY,
	WILD_IND_CARD,
	WILD_LOC_CARD,
	WILD_PILE_SIZE,
	deckFor,
	highestSpaceOfLevel,
	incomeLevel,
	isCityLoc,
	isMerchantLoc,
	isSellable,
	tileOf,
	type TileLevel,
} from "./data.ts";
import { type RngState, seedRng, shuffleInPlace } from "./rng.ts";

export const STATE_VERSION = 1;
export const CANAL = 0;
export const RAIL = 1;

export interface Tile {
	owner: number;
	type: number;
	level: number;
	flipped: boolean;
	cubes: number;
}

export interface Player {
	money: number;
	incomeSpace: number;
	vp: number;
	hand: number[];
	discard: number[];
	// tiles already taken from each industry stack (index of the next tile in MAT[type])
	mat: number[];
	spent: number;
}

// Gloucester free develops earned while selling are queued and taken once the player
// stops selling (selling never depends on the mat, so the order does not matter).
// They are mandatory (ruling 16); with nothing removable left, the rest are void.
export type Pending = { k: "rail2" } | { k: "dev2" } | { k: "sell"; freeDev: number } | { k: "freeDev"; n: number };

export interface EraScore {
	era: number;
	link: number[];
	industry: number[];
}

export interface Result {
	vp: number[];
	incomeLevel: number[];
	money: number[];
	// best first; players tied on VP, income level and money share a place
	ranking: number[];
	winners: number[];
	// win share per seat: 1/k for each of k tied winners, else 0
	shares: number[];
}

export interface GameState {
	v: number;
	numPlayers: number;
	rng: RngState;
	era: number;
	round: number;
	firstRound: boolean;
	order: number[];
	turnPos: number;
	actionsDone: number;
	players: Player[];
	slots: (Tile | null)[];
	// owner per link, -1 = empty
	links: number[];
	coalMarket: number;
	ironMarket: number;
	// per merchant space: -1 = not in play at this player count, 0 = blank, else mask of goods bought
	merchTiles: number[];
	merchBeer: boolean[];
	deck: number[];
	wildLocPile: number;
	wildIndPile: number;
	pending: Pending | null;
	// players who still owe money after income (resolve in order)
	shortfall: number[];
	eraEnding: boolean;
	eraScores: EraScore[];
	over: boolean;
	result: Result | null;
}

// Resource sources in explicit choices: a slot index, or -1 for the market.
export const MARKET = -1;

export type Step =
	| { a: "build"; card: number; slot: number; ind: number; coal?: number[]; iron?: number[] }
	| { a: "link"; card: number; link: number; coal?: number[] }
	| { a: "link2"; link: number; coal?: number[]; beer?: number[] }
	| { a: "develop"; card: number; ind: number; iron?: number[] }
	| { a: "develop2"; ind: number; iron?: number[] }
	| { a: "sell"; card: number; slot: number; merchant: number; mbeer: boolean; beer?: number[] }
	| { a: "sell2"; slot: number; merchant: number; mbeer: boolean; beer?: number[] }
	| { a: "freeDev"; ind: number }
	| { a: "loan"; card: number }
	| { a: "scout"; cards: number[] }
	| { a: "pass"; card: number }
	| { a: "stop" }
	| { a: "shortSell"; slot: number };

export class IllegalStep extends Error {}

// Test-only observation points: called with the live state at the start of end-of-round
// upkeep and just before era scoring. Never set during normal play.
export const debugHooks: {
	roundEnd: ((s: GameState) => void) | null;
	eraEnd: ((s: GameState) => void) | null;
} = { roundEnd: null, eraEnd: null };

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

export function newGame(numPlayers: number, seed: number): GameState {
	if (numPlayers < 2 || numPlayers > 4) {
		throw new Error("2-4 players");
	}
	const rng = seedRng(seed);
	const order = Array.from({ length: numPlayers }, (_, i) => i);
	shuffleInPlace(order, rng);

	const mix = [...(MERCHANT_TILE_MIX[numPlayers] as number[])];
	shuffleInPlace(mix, rng);
	const merchTiles: number[] = [];
	const merchBeer: boolean[] = [];
	for (const m of MERCHANT_SLOTS) {
		if (m.minPlayers > numPlayers) {
			merchTiles.push(-1);
			merchBeer.push(false);
		} else {
			const tile = mix.pop() as number;
			merchTiles.push(tile);
			merchBeer.push(tile > 0);
		}
	}

	const players: Player[] = [];
	for (let i = 0; i < numPlayers; i++) {
		players.push({
			money: START_MONEY,
			incomeSpace: START_INCOME_SPACE,
			vp: 0,
			hand: [],
			discard: [],
			mat: new Array(NUM_INDUSTRIES).fill(0),
			spent: 0,
		});
	}

	const deck = deckFor(numPlayers);
	shuffleInPlace(deck, rng);

	const s: GameState = {
		v: STATE_VERSION,
		numPlayers,
		rng,
		era: CANAL,
		round: 1,
		firstRound: true,
		order,
		turnPos: 0,
		actionsDone: 0,
		players,
		slots: new Array(NUM_SLOTS).fill(null),
		links: new Array(NUM_LINKS).fill(-1),
		coalMarket: COAL_MARKET_START,
		ironMarket: IRON_MARKET_START,
		merchTiles,
		merchBeer,
		deck,
		wildLocPile: WILD_PILE_SIZE,
		wildIndPile: WILD_PILE_SIZE,
		pending: null,
		shortfall: [],
		eraEnding: false,
		eraScores: [],
		over: false,
		result: null,
	};
	// ruling 12: deal 8, then one face-down card into each discard pile
	for (const p of players) {
		drawUpTo(s, p);
	}
	for (const p of players) {
		const c = s.deck.pop();
		if (c !== undefined) {
			p.discard.push(c);
		}
	}
	return s;
}

export function cloneState(s: GameState): GameState {
	return {
		...s,
		rng: [s.rng[0], s.rng[1], s.rng[2], s.rng[3]],
		order: s.order.slice(),
		players: s.players.map((p) => ({
			...p,
			hand: p.hand.slice(),
			discard: p.discard.slice(),
			mat: p.mat.slice(),
		})),
		slots: s.slots.map((t) => (t ? { ...t } : null)),
		links: s.links.slice(),
		merchTiles: s.merchTiles.slice(),
		merchBeer: s.merchBeer.slice(),
		deck: s.deck.slice(),
		pending: s.pending ? { ...s.pending } : null,
		shortfall: s.shortfall.slice(),
		eraScores: s.eraScores.map((e) => ({ era: e.era, link: e.link.slice(), industry: e.industry.slice() })),
		result: s.result
			? {
					vp: s.result.vp.slice(),
					incomeLevel: s.result.incomeLevel.slice(),
					money: s.result.money.slice(),
					ranking: s.result.ranking.slice(),
					winners: s.result.winners.slice(),
					shares: s.result.shares.slice(),
				}
			: null,
	};
}

// ---------------------------------------------------------------------------
// Queries
// ---------------------------------------------------------------------------

export function toMove(s: GameState): number {
	if (s.shortfall.length > 0) {
		return s.shortfall[0] as number;
	}
	return s.order[s.turnPos] as number;
}

export function actionsPerTurn(s: GameState): number {
	return s.firstRound ? 1 : 2;
}

export function playerIncomeLevel(s: GameState, p: number): number {
	return incomeLevel((s.players[p] as Player).incomeSpace);
}

export function nextTile(s: GameState, p: number, type: number): TileLevel | undefined {
	return MAT[type]?.[(s.players[p] as Player).mat[type] as number];
}

export function linksLeft(s: GameState, p: number): number {
	let used = 0;
	for (const o of s.links) {
		if (o === p) {
			used++;
		}
	}
	return LINK_TILES - used;
}

function tileLevel(t: Tile): TileLevel {
	return tileOf(t.type, t.level);
}

export function inNetwork(s: GameState, p: number, loc: number): boolean {
	for (const si of LOC_SLOTS[loc] as number[]) {
		if (s.slots[si]?.owner === p) {
			return true;
		}
	}
	for (const li of LOC_LINKS[loc] as number[]) {
		if (s.links[li] === p) {
			return true;
		}
	}
	return false;
}

export function hasPresence(s: GameState, p: number): boolean {
	for (const t of s.slots) {
		if (t && t.owner === p) {
			return true;
		}
	}
	return s.links.includes(p);
}

function hasIndustry(s: GameState, p: number): boolean {
	for (const t of s.slots) {
		if (t && t.owner === p) {
			return true;
		}
	}
	return false;
}

// Connected components of the built-link graph (links of any player connect).
export function components(s: GameState): Int8Array {
	const comp = new Int8Array(NUM_LOCS).fill(-1);
	const stack: number[] = [];
	let c = 0;
	for (let start = 0; start < NUM_LOCS; start++) {
		if (comp[start] !== -1) {
			continue;
		}
		comp[start] = c;
		stack.push(start);
		while (stack.length > 0) {
			const u = stack.pop() as number;
			for (const li of LOC_LINKS[u] as number[]) {
				if ((s.links[li] as number) < 0) {
					continue;
				}
				for (const v of (LINKS[li] as { ends: readonly number[] }).ends) {
					if (comp[v] === -1) {
						comp[v] = c;
						stack.push(v);
					}
				}
			}
		}
		c++;
	}
	return comp;
}

// Link-count distance from the nearest of `starts` over built links; -1 = not connected.
export function distances(s: GameState, starts: readonly number[]): Int8Array {
	const dist = new Int8Array(NUM_LOCS).fill(-1);
	const queue: number[] = [];
	for (const st of starts) {
		if (dist[st] === -1) {
			dist[st] = 0;
			queue.push(st);
		}
	}
	for (let qi = 0; qi < queue.length; qi++) {
		const u = queue[qi] as number;
		const du = dist[u] as number;
		for (const li of LOC_LINKS[u] as number[]) {
			if ((s.links[li] as number) < 0) {
				continue;
			}
			for (const v of (LINKS[li] as { ends: readonly number[] }).ends) {
				if (dist[v] === -1) {
					dist[v] = du + 1;
					queue.push(v);
				}
			}
		}
	}
	return dist;
}

function merchantReachable(dist: Int8Array): boolean {
	for (const m of MERCHANT_SLOTS) {
		if ((dist[m.loc] as number) >= 0) {
			return true;
		}
	}
	return false;
}

export function coalPrice(marketCount: number): number {
	return marketCount > 0 ? (COAL_PRICES[COAL_PRICES.length - marketCount] as number) : COAL_EMPTY_PRICE;
}

export function ironPrice(marketCount: number): number {
	return marketCount > 0 ? (IRON_PRICES[IRON_PRICES.length - marketCount] as number) : IRON_EMPTY_PRICE;
}

export function resourceDepleted(s: GameState, type: number): boolean {
	if ((type === COAL ? s.coalMarket : s.ironMarket) > 0) {
		return false;
	}
	for (const t of s.slots) {
		if (t && t.type === type && t.cubes > 0) {
			return false;
		}
	}
	return true;
}

// ---------------------------------------------------------------------------
// Resource planning. Each plan lists the sources in consumption order plus the money
// paid to the market. `taken` counts cubes already claimed earlier in the same step.
// ---------------------------------------------------------------------------

interface ResourcePlan {
	src: number[];
	cost: number;
}

// Pick the canonical source among equally valid tiles: own tile first, then lowest slot.
function canonical(s: GameState, p: number, candidates: number[]): number {
	let best = -1;
	for (const si of candidates) {
		if (best < 0) {
			best = si;
			continue;
		}
		const ownBest = (s.slots[best] as Tile).owner === p;
		const ownSi = (s.slots[si] as Tile).owner === p;
		if (ownSi && !ownBest) {
			best = si;
		}
	}
	return best;
}

function remaining(s: GameState, si: number, taken: Map<number, number>): number {
	return ((s.slots[si] as Tile).cubes as number) - (taken.get(si) ?? 0);
}

// Ruling 3: nearest connected unflipped mine (any owner), ties chosen by the player, then
// the next nearest; only if no mine is connected, the market via a connected merchant.
function planCoal(
	s: GameState,
	p: number,
	starts: readonly number[],
	n: number,
	choice: readonly number[] | undefined,
	taken: Map<number, number>,
): ResourcePlan | null {
	const plan: ResourcePlan = { src: [], cost: 0 };
	if (n === 0) {
		return choice && choice.length > 0 ? null : plan;
	}
	if (choice && choice.length !== n) {
		return null;
	}
	const dist = distances(s, starts);
	let market = s.coalMarket;
	for (let i = 0; i < n; i++) {
		let best = 127;
		for (let si = 0; si < NUM_SLOTS; si++) {
			const t = s.slots[si];
			if (t && t.type === COAL && remaining(s, si, taken) > 0) {
				const d = dist[(SLOTS[si] as { loc: number }).loc] as number;
				if (d >= 0 && d < best) {
					best = d;
				}
			}
		}
		if (best < 127) {
			const tied: number[] = [];
			for (let si = 0; si < NUM_SLOTS; si++) {
				const t = s.slots[si];
				if (t && t.type === COAL && remaining(s, si, taken) > 0) {
					if (dist[(SLOTS[si] as { loc: number }).loc] === best) {
						tied.push(si);
					}
				}
			}
			const pick = choice ? (choice[i] as number) : canonical(s, p, tied);
			if (!tied.includes(pick)) {
				return null;
			}
			taken.set(pick, (taken.get(pick) ?? 0) + 1);
			plan.src.push(pick);
		} else {
			if (!merchantReachable(dist)) {
				return null;
			}
			if (choice && choice[i] !== MARKET) {
				return null;
			}
			plan.cost += coalPrice(market);
			if (market > 0) {
				market--;
			}
			plan.src.push(MARKET);
		}
	}
	return plan;
}

// Iron: any unflipped iron works, no connection needed; market only when none has cubes.
function planIron(
	s: GameState,
	p: number,
	n: number,
	choice: readonly number[] | undefined,
	taken: Map<number, number>,
): ResourcePlan | null {
	const plan: ResourcePlan = { src: [], cost: 0 };
	if (n === 0) {
		return choice && choice.length > 0 ? null : plan;
	}
	if (choice && choice.length !== n) {
		return null;
	}
	let market = s.ironMarket;
	for (let i = 0; i < n; i++) {
		const works: number[] = [];
		for (let si = 0; si < NUM_SLOTS; si++) {
			const t = s.slots[si];
			if (t && t.type === IRON && remaining(s, si, taken) > 0) {
				works.push(si);
			}
		}
		if (works.length > 0) {
			const pick = choice ? (choice[i] as number) : canonical(s, p, works);
			if (!works.includes(pick)) {
				return null;
			}
			taken.set(pick, (taken.get(pick) ?? 0) + 1);
			plan.src.push(pick);
		} else {
			if (choice && choice[i] !== MARKET) {
				return null;
			}
			plan.cost += ironPrice(market);
			if (market > 0) {
				market--;
			}
			plan.src.push(MARKET);
		}
	}
	return plan;
}

// Beer from breweries: own anywhere; an opponent's only if connected to `loc` (comp).
function planBeer(
	s: GameState,
	p: number,
	loc: number,
	comp: Int8Array,
	n: number,
	choice: readonly number[] | undefined,
	taken: Map<number, number>,
): number[] | null {
	if (choice && choice.length !== n) {
		return null;
	}
	const out: number[] = [];
	for (let i = 0; i < n; i++) {
		const usable: number[] = [];
		for (let si = 0; si < NUM_SLOTS; si++) {
			const t = s.slots[si];
			if (!t || t.type !== BREWERY || remaining(s, si, taken) <= 0) {
				continue;
			}
			if (t.owner === p || comp[(SLOTS[si] as { loc: number }).loc] === comp[loc]) {
				usable.push(si);
			}
		}
		if (usable.length === 0) {
			return null;
		}
		const pick = choice ? (choice[i] as number) : canonical(s, p, usable);
		if (!usable.includes(pick)) {
			return null;
		}
		taken.set(pick, (taken.get(pick) ?? 0) + 1);
		out.push(pick);
	}
	return out;
}

// ---------------------------------------------------------------------------
// Per-action checks. Each returns the full plan, or null if illegal.
// ---------------------------------------------------------------------------

interface BuildPlan {
	tile: TileLevel;
	coal: ResourcePlan;
	iron: ResourcePlan;
	total: number;
}

function cardAllowsBuild(card: number, loc: number, ind: number, netOk: boolean): boolean {
	const c = CARDS[card];
	if (!c) {
		return false;
	}
	switch (c.kind) {
		case CARD_LOC:
			return isCityLoc(loc) && c.loc === loc;
		case CARD_IND:
			return ((c.mask >> ind) & 1) === 1 && netOk;
		case CARD_WILD_LOC:
			// ruling 9: never a farm brewery
			return isCityLoc(loc);
		case CARD_WILD_IND:
			return netOk;
		default:
			return false;
	}
}

// Everything about a build except the card.
function buildCore(
	s: GameState,
	p: number,
	slot: number,
	ind: number,
	coalChoice?: readonly number[],
	ironChoice?: readonly number[],
): BuildPlan | null {
	const sd = SLOTS[slot];
	if (!sd || ((sd.mask >> ind) & 1) === 0) {
		return null;
	}
	const tile = nextTile(s, p, ind);
	if (!tile) {
		return null;
	}
	if (s.era === CANAL ? !tile.canal : !tile.rail) {
		return null;
	}
	if (s.era === CANAL) {
		for (const other of LOC_SLOTS[sd.loc] as number[]) {
			if (other !== slot && s.slots[other]?.owner === p) {
				return null;
			}
		}
	}
	const existing = s.slots[slot];
	if (existing) {
		if (existing.type !== ind || tile.level <= existing.level) {
			return null;
		}
		if (existing.owner !== p) {
			if (ind !== COAL && ind !== IRON) {
				return null;
			}
			if (!resourceDepleted(s, ind)) {
				return null;
			}
		}
	} else if (sd.types.length > 1) {
		for (const other of LOC_SLOTS[sd.loc] as number[]) {
			const od = SLOTS[other] as { types: readonly number[] };
			if (other !== slot && !s.slots[other] && od.types.length === 1 && od.types[0] === ind) {
				return null;
			}
		}
	}
	const taken = new Map<number, number>();
	const coal = planCoal(s, p, [sd.loc], tile.coal, coalChoice, taken);
	if (!coal) {
		return null;
	}
	const iron = planIron(s, p, tile.iron, ironChoice, taken);
	if (!iron) {
		return null;
	}
	const total = tile.cost + coal.cost + iron.cost;
	if (total > (s.players[p] as Player).money) {
		return null;
	}
	return { tile, coal, iron, total };
}

function checkBuild(s: GameState, p: number, step: Extract<Step, { a: "build" }>): BuildPlan | null {
	if (!(s.players[p] as Player).hand.includes(step.card)) {
		return null;
	}
	const sd = SLOTS[step.slot];
	if (!sd) {
		return null;
	}
	const netOk = inNetwork(s, p, sd.loc) || !hasPresence(s, p);
	if (!cardAllowsBuild(step.card, sd.loc, step.ind, netOk)) {
		return null;
	}
	return buildCore(s, p, step.slot, step.ind, step.coal, step.iron);
}

interface LinkPlan {
	coal: ResourcePlan;
	beer: number[];
	total: number;
}

function linkAdjacent(s: GameState, p: number, link: number): boolean {
	for (const e of (LINKS[link] as { ends: readonly number[] }).ends) {
		if (inNetwork(s, p, e)) {
			return true;
		}
	}
	return false;
}

function linkCore(s: GameState, p: number, link: number, coalChoice?: readonly number[]): LinkPlan | null {
	const ld = LINKS[link];
	if (!ld || (s.links[link] as number) >= 0) {
		return null;
	}
	if (s.era === CANAL ? !ld.canal : !ld.rail) {
		return null;
	}
	if (linksLeft(s, p) < 1) {
		return null;
	}
	if (!linkAdjacent(s, p, link) && hasPresence(s, p)) {
		return null;
	}
	const money = (s.players[p] as Player).money;
	if (s.era === CANAL) {
		if (coalChoice && coalChoice.length > 0) {
			return null;
		}
		return CANAL_COST <= money ? { coal: { src: [], cost: 0 }, beer: [], total: CANAL_COST } : null;
	}
	// ruling 3: the link counts as connected for its own coal
	s.links[link] = p;
	const coal = planCoal(s, p, ld.ends, 1, coalChoice, new Map());
	s.links[link] = -1;
	if (!coal) {
		return null;
	}
	const total = RAIL_COST + coal.cost;
	return total <= money ? { coal, beer: [], total } : null;
}

function link2Core(
	s: GameState,
	p: number,
	link: number,
	coalChoice?: readonly number[],
	beerChoice?: readonly number[],
): LinkPlan | null {
	const ld = LINKS[link];
	if (!ld || (s.links[link] as number) >= 0 || !ld.rail || linksLeft(s, p) < 1) {
		return null;
	}
	if (!linkAdjacent(s, p, link)) {
		return null;
	}
	s.links[link] = p;
	const taken = new Map<number, number>();
	const coal = planCoal(s, p, ld.ends, 1, coalChoice, taken);
	// ruling 4: brewery beer only; an opponent's must connect to this second link
	const beer = coal ? planBeer(s, p, ld.ends[0] as number, components(s), 1, beerChoice, taken) : null;
	s.links[link] = -1;
	if (!coal || !beer) {
		return null;
	}
	const total = DOUBLE_RAIL_COST - RAIL_COST + coal.cost;
	return total <= (s.players[p] as Player).money ? { coal, beer, total } : null;
}

function developCore(s: GameState, p: number, ind: number, ironChoice?: readonly number[]): ResourcePlan | null {
	const tile = nextTile(s, p, ind);
	if (!tile || !tile.dev) {
		return null;
	}
	const iron = planIron(s, p, 1, ironChoice, new Map());
	if (!iron || iron.cost > (s.players[p] as Player).money) {
		return null;
	}
	return iron;
}

interface SellPlan {
	beer: number[];
}

function sellCore(
	s: GameState,
	p: number,
	slot: number,
	merchant: number,
	mbeer: boolean,
	comp: Int8Array,
	beerChoice?: readonly number[],
): SellPlan | null {
	const t = s.slots[slot];
	if (!t || t.owner !== p || t.flipped || !isSellable(t.type)) {
		return null;
	}
	const mt = s.merchTiles[merchant];
	if (mt === undefined || mt <= 0 || ((mt >> t.type) & 1) === 0) {
		return null;
	}
	const loc = (SLOTS[slot] as { loc: number }).loc;
	if (comp[(MERCHANT_SLOTS[merchant] as { loc: number }).loc] !== comp[loc]) {
		return null;
	}
	const need = tileLevel(t).beer;
	if (mbeer && (need === 0 || !s.merchBeer[merchant])) {
		return null;
	}
	const beer = planBeer(s, p, loc, comp, need - (mbeer ? 1 : 0), beerChoice, new Map());
	return beer ? { beer } : null;
}

function canScout(s: GameState, p: number): boolean {
	const hand = (s.players[p] as Player).hand;
	return (
		hand.length >= 3 &&
		!hand.includes(WILD_LOC_CARD) &&
		!hand.includes(WILD_IND_CARD) &&
		s.wildLocPile > 0 &&
		s.wildIndPile > 0
	);
}

function canLoan(s: GameState, p: number): boolean {
	return playerIncomeLevel(s, p) - LOAN_LEVELS >= MIN_INCOME_LEVEL;
}

// ---------------------------------------------------------------------------
// Legal steps (resource sources left to the canonical choice)
// ---------------------------------------------------------------------------

// One representative card id per group of interchangeable cards.
function distinctCards(hand: readonly number[]): number[] {
	const seen = new Set<number>();
	const out: number[] = [];
	for (const c of hand) {
		const sig = (CARDS[c] as { sig: number }).sig;
		if (!seen.has(sig)) {
			seen.add(sig);
			out.push(c);
		}
	}
	return out;
}

function developableTypes(s: GameState, p: number): number[] {
	const out: number[] = [];
	for (let ind = 0; ind < NUM_INDUSTRIES; ind++) {
		if (nextTile(s, p, ind)?.dev) {
			out.push(ind);
		}
	}
	return out;
}

// Two merchant spaces are the same choice when the outcome is identical: without
// merchant beer, any space at the location; with merchant beer, only spaces with the
// same tile (drinking one barrel or the other leaves different barrels for later).
export function merchantChoiceKey(s: GameState, merchant: number, mbeer: boolean): string {
	const loc = (MERCHANT_SLOTS[merchant] as { loc: number }).loc;
	return mbeer ? `${loc}|${s.merchTiles[merchant]}|beer` : `${loc}`;
}

function sellTargets(s: GameState, p: number, comp: Int8Array, out: { slot: number; merchant: number; mbeer: boolean }[]): void {
	for (let slot = 0; slot < NUM_SLOTS; slot++) {
		const t = s.slots[slot];
		if (!t || t.owner !== p || t.flipped || !isSellable(t.type)) {
			continue;
		}
		const seen = new Set<string>();
		for (let m = 0; m < NUM_MERCHANT_SLOTS; m++) {
			for (const mbeer of [true, false]) {
				const key = merchantChoiceKey(s, m, mbeer);
				if (seen.has(key)) {
					continue;
				}
				if (sellCore(s, p, slot, m, mbeer, comp)) {
					seen.add(key);
					out.push({ slot, merchant: m, mbeer });
				}
			}
		}
	}
}

export function legalSteps(s: GameState): Step[] {
	if (s.over) {
		return [];
	}
	const p = toMove(s);
	const player = s.players[p] as Player;
	const out: Step[] = [];

	if (s.shortfall.length > 0) {
		for (let slot = 0; slot < NUM_SLOTS; slot++) {
			if (s.slots[slot]?.owner === p) {
				out.push({ a: "shortSell", slot });
			}
		}
		return out;
	}

	if (s.pending) {
		switch (s.pending.k) {
			case "rail2":
				for (let link = 0; link < NUM_LINKS; link++) {
					if (link2Core(s, p, link)) {
						out.push({ a: "link2", link });
					}
				}
				break;
			case "dev2":
				for (const ind of developableTypes(s, p)) {
					if (developCore(s, p, ind)) {
						out.push({ a: "develop2", ind });
					}
				}
				break;
			case "sell": {
				const targets: { slot: number; merchant: number; mbeer: boolean }[] = [];
				sellTargets(s, p, components(s), targets);
				for (const tg of targets) {
					out.push({ a: "sell2", ...tg });
				}
				break;
			}
			case "freeDev":
				// ruling 16: no "stop" here; entered only while a removable tile exists
				for (const ind of developableTypes(s, p)) {
					out.push({ a: "freeDev", ind });
				}
				return out;
		}
		out.push({ a: "stop" });
		return out;
	}

	const cards = distinctCards(player.hand);
	const presence = hasPresence(s, p);
	const net = new Array<boolean>(NUM_LOCS);
	for (let loc = 0; loc < NUM_LOCS; loc++) {
		net[loc] = inNetwork(s, p, loc) || !presence;
	}

	for (let slot = 0; slot < NUM_SLOTS; slot++) {
		const sd = SLOTS[slot] as { loc: number; types: readonly number[] };
		for (const ind of sd.types) {
			let anyCard = false;
			for (const c of cards) {
				if (cardAllowsBuild(c, sd.loc, ind, net[sd.loc] as boolean)) {
					anyCard = true;
					break;
				}
			}
			if (!anyCard || !buildCore(s, p, slot, ind)) {
				continue;
			}
			for (const c of cards) {
				if (cardAllowsBuild(c, sd.loc, ind, net[sd.loc] as boolean)) {
					out.push({ a: "build", card: c, slot, ind });
				}
			}
		}
	}

	for (let link = 0; link < NUM_LINKS; link++) {
		if (linkCore(s, p, link)) {
			for (const c of cards) {
				out.push({ a: "link", card: c, link });
			}
		}
	}

	for (const ind of developableTypes(s, p)) {
		if (developCore(s, p, ind)) {
			for (const c of cards) {
				out.push({ a: "develop", card: c, ind });
			}
		}
	}

	const targets: { slot: number; merchant: number; mbeer: boolean }[] = [];
	sellTargets(s, p, components(s), targets);
	for (const tg of targets) {
		for (const c of cards) {
			out.push({ a: "sell", card: c, ...tg });
		}
	}

	if (canLoan(s, p)) {
		for (const c of cards) {
			out.push({ a: "loan", card: c });
		}
	}

	if (canScout(s, p)) {
		const hand = player.hand;
		const seen = new Set<string>();
		for (let i = 0; i < hand.length; i++) {
			for (let j = i + 1; j < hand.length; j++) {
				for (let k = j + 1; k < hand.length; k++) {
					const trio = [hand[i] as number, hand[j] as number, hand[k] as number];
					const key = trio
						.map((c) => (CARDS[c] as { sig: number }).sig)
						.sort((x, y) => x - y)
						.join(",");
					if (!seen.has(key)) {
						seen.add(key);
						out.push({ a: "scout", cards: trio });
					}
				}
			}
		}
	}

	for (const c of cards) {
		out.push({ a: "pass", card: c });
	}
	return out;
}

// ---------------------------------------------------------------------------
// Applying steps
// ---------------------------------------------------------------------------

function fail(step: Step): never {
	throw new IllegalStep(`illegal step ${JSON.stringify(step)}`);
}

function discardCard(s: GameState, p: number, card: number): void {
	const player = s.players[p] as Player;
	const i = player.hand.indexOf(card);
	player.hand.splice(i, 1);
	if (card === WILD_LOC_CARD) {
		s.wildLocPile++;
	} else if (card === WILD_IND_CARD) {
		s.wildIndPile++;
	} else {
		player.discard.push(card);
	}
}

function spend(s: GameState, p: number, amount: number): void {
	const player = s.players[p] as Player;
	player.money -= amount;
	player.spent += amount;
}

function flip(s: GameState, t: Tile): void {
	if (t.flipped) {
		return;
	}
	t.flipped = true;
	const player = s.players[t.owner] as Player;
	player.incomeSpace = Math.min(MAX_INCOME_SPACE, player.incomeSpace + tileLevel(t).income);
}

function takeCube(s: GameState, si: number): void {
	const t = s.slots[si] as Tile;
	t.cubes--;
	if (t.cubes === 0) {
		flip(s, t);
	}
}

function consumeCoal(s: GameState, src: readonly number[]): void {
	for (const si of src) {
		if (si === MARKET) {
			if (s.coalMarket > 0) {
				s.coalMarket--;
			}
		} else {
			takeCube(s, si);
		}
	}
}

function consumeIron(s: GameState, src: readonly number[]): void {
	for (const si of src) {
		if (si === MARKET) {
			if (s.ironMarket > 0) {
				s.ironMarket--;
			}
		} else {
			takeCube(s, si);
		}
	}
}

// A new mine/works moves cubes to the most expensive empty market spaces; the owner is
// paid for each (income from a sale, not spending). An emptied tile flips at once.
function sellToMarket(s: GameState, p: number, t: Tile): void {
	const prices = t.type === COAL ? COAL_PRICES : IRON_PRICES;
	let gained = 0;
	while (t.cubes > 0) {
		const count = t.type === COAL ? s.coalMarket : s.ironMarket;
		if (count >= prices.length) {
			break;
		}
		gained += prices[prices.length - count - 1] as number;
		if (t.type === COAL) {
			s.coalMarket++;
		} else {
			s.ironMarket++;
		}
		t.cubes--;
	}
	(s.players[p] as Player).money += gained;
	if (t.cubes === 0) {
		flip(s, t);
	}
}

function applySell(
	s: GameState,
	p: number,
	slot: number,
	merchant: number,
	mbeer: boolean,
	plan: SellPlan,
): void {
	const player = s.players[p] as Player;
	if (mbeer) {
		s.merchBeer[merchant] = false;
		const m = MERCHANT_SLOTS[merchant] as { bonus: number; amount: number };
		switch (m.bonus) {
			case BONUS_VP:
				player.vp += m.amount;
				break;
			case BONUS_MONEY:
				player.money += m.amount;
				break;
			case BONUS_INCOME:
				player.incomeSpace = Math.min(MAX_INCOME_SPACE, player.incomeSpace + m.amount);
				break;
			case BONUS_DEVELOP:
				break;
		}
	}
	for (const si of plan.beer) {
		takeCube(s, si);
	}
	flip(s, s.slots[slot] as Tile);
	const gloucester = mbeer && (MERCHANT_SLOTS[merchant] as { bonus: number }).bonus === BONUS_DEVELOP;
	const earned = s.pending?.k === "sell" ? s.pending.freeDev : 0;
	s.pending = { k: "sell", freeDev: earned + (gloucester ? 1 : 0) };
}

export function applyStep(s: GameState, step: Step): void {
	if (s.over) {
		fail(step);
	}
	const p = toMove(s);
	const player = s.players[p] as Player;

	if (s.shortfall.length > 0) {
		if (step.a !== "shortSell") {
			fail(step);
		}
		const t = s.slots[step.slot];
		if (!t || t.owner !== p) {
			fail(step);
		}
		// ruling 6: half the printed cost, rounded down; stop as soon as covered
		player.money += Math.floor(tileLevel(t).cost / 2);
		s.slots[step.slot] = null;
		if (player.money >= 0 || !hasIndustry(s, p)) {
			if (player.money < 0) {
				player.vp = Math.max(0, player.vp + player.money);
				player.money = 0;
			}
			s.shortfall.shift();
			if (s.shortfall.length === 0) {
				finishRound(s);
			}
		}
		return;
	}

	if (s.pending) {
		applyContinuation(s, p, step);
		autoStop(s);
		return;
	}

	switch (step.a) {
		case "build": {
			const plan = checkBuild(s, p, step);
			if (!plan) {
				fail(step);
			}
			discardCard(s, p, step.card);
			spend(s, p, plan.total);
			consumeCoal(s, plan.coal.src);
			consumeIron(s, plan.iron.src);
			player.mat[step.ind] = (player.mat[step.ind] as number) + 1;
			const t: Tile = {
				owner: p,
				type: step.ind,
				level: plan.tile.level,
				flipped: false,
				cubes: step.ind === BREWERY ? (s.era === RAIL ? 2 : 1) : plan.tile.cubes,
			};
			s.slots[step.slot] = t;
			if (step.ind === IRON) {
				sellToMarket(s, p, t);
			} else if (step.ind === COAL) {
				if (merchantReachable(distances(s, [(SLOTS[step.slot] as { loc: number }).loc]))) {
					sellToMarket(s, p, t);
				}
			}
			finishAction(s);
			return;
		}
		case "link": {
			if (!player.hand.includes(step.card)) {
				fail(step);
			}
			const plan = linkCore(s, p, step.link, step.coal);
			if (!plan) {
				fail(step);
			}
			discardCard(s, p, step.card);
			s.links[step.link] = p;
			spend(s, p, plan.total);
			consumeCoal(s, plan.coal.src);
			if (s.era === RAIL) {
				s.pending = { k: "rail2" };
				autoStop(s);
			} else {
				finishAction(s);
			}
			return;
		}
		case "develop": {
			if (!player.hand.includes(step.card)) {
				fail(step);
			}
			const iron = developCore(s, p, step.ind, step.iron);
			if (!iron) {
				fail(step);
			}
			discardCard(s, p, step.card);
			spend(s, p, iron.cost);
			consumeIron(s, iron.src);
			player.mat[step.ind] = (player.mat[step.ind] as number) + 1;
			s.pending = { k: "dev2" };
			autoStop(s);
			return;
		}
		case "sell": {
			if (!player.hand.includes(step.card)) {
				fail(step);
			}
			const plan = sellCore(s, p, step.slot, step.merchant, step.mbeer, components(s), step.beer);
			if (!plan) {
				fail(step);
			}
			discardCard(s, p, step.card);
			applySell(s, p, step.slot, step.merchant, step.mbeer, plan);
			autoStop(s);
			return;
		}
		case "loan": {
			if (!player.hand.includes(step.card) || !canLoan(s, p)) {
				fail(step);
			}
			discardCard(s, p, step.card);
			player.money += LOAN_AMOUNT;
			player.incomeSpace = highestSpaceOfLevel(playerIncomeLevel(s, p) - LOAN_LEVELS);
			finishAction(s);
			return;
		}
		case "scout": {
			const cards = step.cards;
			if (
				!canScout(s, p) ||
				cards.length !== 3 ||
				new Set(cards).size !== 3 ||
				!cards.every((c) => player.hand.includes(c))
			) {
				fail(step);
			}
			for (const c of cards) {
				discardCard(s, p, c);
			}
			player.hand.push(WILD_LOC_CARD, WILD_IND_CARD);
			s.wildLocPile--;
			s.wildIndPile--;
			finishAction(s);
			return;
		}
		case "pass": {
			if (!player.hand.includes(step.card)) {
				fail(step);
			}
			discardCard(s, p, step.card);
			finishAction(s);
			return;
		}
		default:
			fail(step);
	}
}

function applyContinuation(s: GameState, p: number, step: Step): void {
	const pending = s.pending as Pending;
	const player = s.players[p] as Player;
	if (step.a === "stop") {
		// ruling 16: the Gloucester develop is mandatory once its beer is drunk
		if (pending.k === "freeDev") {
			fail(step);
		}
		if (pending.k === "sell" && pending.freeDev > 0 && developableTypes(s, p).length > 0) {
			s.pending = { k: "freeDev", n: pending.freeDev };
		} else {
			s.pending = null;
			finishAction(s);
		}
		return;
	}
	switch (pending.k) {
		case "rail2": {
			if (step.a !== "link2") {
				fail(step);
			}
			const plan = link2Core(s, p, step.link, step.coal, step.beer);
			if (!plan) {
				fail(step);
			}
			s.links[step.link] = p;
			spend(s, p, plan.total);
			consumeCoal(s, plan.coal.src);
			for (const si of plan.beer) {
				takeCube(s, si);
			}
			s.pending = null;
			finishAction(s);
			return;
		}
		case "dev2": {
			if (step.a !== "develop2") {
				fail(step);
			}
			const iron = developCore(s, p, step.ind, step.iron);
			if (!iron) {
				fail(step);
			}
			spend(s, p, iron.cost);
			consumeIron(s, iron.src);
			player.mat[step.ind] = (player.mat[step.ind] as number) + 1;
			s.pending = null;
			finishAction(s);
			return;
		}
		case "sell": {
			if (step.a !== "sell2") {
				fail(step);
			}
			const plan = sellCore(s, p, step.slot, step.merchant, step.mbeer, components(s), step.beer);
			if (!plan) {
				fail(step);
			}
			applySell(s, p, step.slot, step.merchant, step.mbeer, plan);
			return;
		}
		case "freeDev": {
			// ruling 10: Gloucester removes the lowest tile of any type, no iron, not a lightbulb
			if (step.a !== "freeDev" || !nextTile(s, p, step.ind)?.dev) {
				fail(step);
			}
			player.mat[step.ind] = (player.mat[step.ind] as number) + 1;
			if (pending.n > 1 && developableTypes(s, p).length > 0) {
				s.pending = { k: "freeDev", n: pending.n - 1 };
			} else {
				s.pending = null;
				finishAction(s);
			}
			return;
		}
	}
}

// A continuation whose only option is "stop" resolves by itself.
function autoStop(s: GameState): void {
	while (s.pending && !s.over) {
		const steps = legalSteps(s);
		if (steps.length !== 1 || (steps[0] as Step).a !== "stop") {
			return;
		}
		applyContinuation(s, toMove(s), steps[0] as Step);
	}
}

function drawUpTo(s: GameState, player: Player): void {
	while (player.hand.length < HAND_SIZE && s.deck.length > 0) {
		player.hand.push(s.deck.pop() as number);
	}
}

function finishAction(s: GameState): void {
	s.actionsDone++;
	const p = s.order[s.turnPos] as number;
	const player = s.players[p] as Player;
	if (s.actionsDone < actionsPerTurn(s) && player.hand.length > 0) {
		return;
	}
	drawUpTo(s, player);
	s.actionsDone = 0;
	s.turnPos++;
	advanceToPlayerWithCards(s);
}

function advanceToPlayerWithCards(s: GameState): void {
	while (s.turnPos < s.numPlayers && (s.players[s.order[s.turnPos] as number] as Player).hand.length === 0) {
		s.turnPos++;
	}
	if (s.turnPos >= s.numPlayers) {
		endRound(s);
	}
}

function endRound(s: GameState): void {
	debugHooks.roundEnd?.(s);
	const eraEnding = s.deck.length === 0 && s.players.every((pl) => pl.hand.length === 0);
	const finalRound = eraEnding && s.era === RAIL;
	// stable sort: ties keep their relative order
	s.order.sort((a, b) => (s.players[a] as Player).spent - (s.players[b] as Player).spent);
	for (const pl of s.players) {
		pl.spent = 0;
	}
	s.eraEnding = eraEnding;
	if (!finalRound) {
		for (const p of s.order) {
			const pl = s.players[p] as Player;
			pl.money += incomeLevel(pl.incomeSpace);
			if (pl.money < 0) {
				if (hasIndustry(s, p)) {
					s.shortfall.push(p);
				} else {
					pl.vp = Math.max(0, pl.vp + pl.money);
					pl.money = 0;
				}
			}
		}
	}
	if (s.shortfall.length === 0) {
		finishRound(s);
	}
}

function finishRound(s: GameState): void {
	s.firstRound = false;
	s.round++;
	s.turnPos = 0;
	s.actionsDone = 0;
	if (!s.eraEnding) {
		advanceToPlayerWithCards(s);
		return;
	}
	s.eraEnding = false;
	debugHooks.eraEnd?.(s);
	scoreEra(s);
	if (s.era === RAIL) {
		endGame(s);
		return;
	}
	// ruling 1: canals and every level-1 tile on the board leave; level 2+ stay
	s.links.fill(-1);
	for (let si = 0; si < NUM_SLOTS; si++) {
		if (s.slots[si]?.level === 1) {
			s.slots[si] = null;
		}
	}
	for (let m = 0; m < NUM_MERCHANT_SLOTS; m++) {
		s.merchBeer[m] = (s.merchTiles[m] as number) > 0;
	}
	// ruling 12: every card (including the face-down discards) is reshuffled; no seeding
	s.deck = deckFor(s.numPlayers);
	shuffleInPlace(s.deck, s.rng);
	for (const pl of s.players) {
		pl.hand = [];
		pl.discard = [];
	}
	s.wildLocPile = WILD_PILE_SIZE;
	s.wildIndPile = WILD_PILE_SIZE;
	for (const pl of s.players) {
		drawUpTo(s, pl);
	}
	s.era = RAIL;
	s.round = 1;
}

// Ruling 11: each link scores the link icons of flipped tiles at the locations it touches,
// plus 2 per merchant location; then every flipped tile scores its VP.
export function eraScore(s: GameState): EraScore {
	const link = new Array<number>(s.numPlayers).fill(0);
	const industry = new Array<number>(s.numPlayers).fill(0);
	const locLink = new Array<number>(NUM_LOCS).fill(0);
	for (let loc = 0; loc < NUM_LOCS; loc++) {
		if (isMerchantLoc(loc)) {
			locLink[loc] = 2;
			continue;
		}
		for (const si of LOC_SLOTS[loc] as number[]) {
			const t = s.slots[si];
			if (t && t.flipped) {
				locLink[loc] = (locLink[loc] as number) + tileLevel(t).link;
			}
		}
	}
	for (let li = 0; li < NUM_LINKS; li++) {
		const o = s.links[li] as number;
		if (o < 0) {
			continue;
		}
		for (const e of (LINKS[li] as { ends: readonly number[] }).ends) {
			link[o] = (link[o] as number) + (locLink[e] as number);
		}
	}
	for (const t of s.slots) {
		if (t && t.flipped) {
			industry[t.owner] = (industry[t.owner] as number) + tileLevel(t).vp;
		}
	}
	return { era: s.era, link, industry };
}

function scoreEra(s: GameState): void {
	const sc = eraScore(s);
	s.players.forEach((pl, i) => {
		pl.vp += (sc.link[i] as number) + (sc.industry[i] as number);
	});
	s.eraScores.push(sc);
}

// Ruling 7: VP, then income level, then money; still equal = shared win.
function endGame(s: GameState): void {
	const n = s.numPlayers;
	const vp = s.players.map((pl) => pl.vp);
	const inc = s.players.map((pl) => incomeLevel(pl.incomeSpace));
	const money = s.players.map((pl) => pl.money);
	const key = (p: number): [number, number, number] => [vp[p] as number, inc[p] as number, money[p] as number];
	const cmp = (a: number, b: number): number => {
		const ka = key(a);
		const kb = key(b);
		return kb[0] - ka[0] || kb[1] - ka[1] || kb[2] - ka[2];
	};
	const ranking = Array.from({ length: n }, (_, i) => i).sort((a, b) => cmp(a, b) || a - b);
	const top = ranking[0] as number;
	const winners = ranking.filter((p) => cmp(p, top) === 0);
	const shares = new Array<number>(n).fill(0);
	for (const w of winners) {
		shares[w] = 1 / winners.length;
	}
	s.over = true;
	s.result = { vp, incomeLevel: inc, money, ranking, winners, shares };
}

// ---------------------------------------------------------------------------
// Read-only planning helpers for user interfaces (canonical resource sources)
// ---------------------------------------------------------------------------

export interface BuildCost {
	total: number;
	tileCost: number;
	coal: number;
	coalCost: number;
	iron: number;
	ironCost: number;
	level: number;
}

export function buildCost(s: GameState, p: number, slot: number, ind: number): BuildCost | null {
	const plan = buildCore(s, p, slot, ind);
	if (!plan) {
		return null;
	}
	return {
		total: plan.total,
		tileCost: plan.tile.cost,
		coal: plan.coal.src.length,
		coalCost: plan.coal.cost,
		iron: plan.iron.src.length,
		ironCost: plan.iron.cost,
		level: plan.tile.level,
	};
}

export function buildCardOk(s: GameState, p: number, card: number, slot: number, ind: number): boolean {
	const loc = (SLOTS[slot] as { loc: number }).loc;
	return cardAllowsBuild(card, loc, ind, inNetwork(s, p, loc) || !hasPresence(s, p));
}

export function linkCost(s: GameState, p: number, link: number): number | null {
	return linkCore(s, p, link)?.total ?? null;
}

// Cost of a second rail link, assuming the first one is already on the board.
export function link2Cost(s: GameState, p: number, link: number): { total: number; coalCost: number } | null {
	const plan = link2Core(s, p, link);
	return plan ? { total: plan.total, coalCost: plan.coal.cost } : null;
}

export function sellOptions(s: GameState, p: number, slot: number): { merchant: number; mbeer: boolean }[] {
	const comp = components(s);
	const out: { merchant: number; mbeer: boolean }[] = [];
	for (let m = 0; m < NUM_MERCHANT_SLOTS; m++) {
		for (const mbeer of [true, false]) {
			if (sellCore(s, p, slot, m, mbeer, comp)) {
				out.push({ merchant: m, mbeer });
			}
		}
	}
	return out;
}

export function developableNow(s: GameState, p: number): number[] {
	return developableTypes(s, p).filter((ind) => developCore(s, p, ind) !== null);
}

export function freeDevelopable(s: GameState, p: number): number[] {
	return developableTypes(s, p);
}

export function scoutAllowed(s: GameState, p: number): boolean {
	return canScout(s, p);
}

export function loanAllowed(s: GameState, p: number): boolean {
	return canLoan(s, p);
}

// ---------------------------------------------------------------------------
// Logs and replay
// ---------------------------------------------------------------------------

export interface GameLog {
	v: number;
	numPlayers: number;
	seed: number;
	steps: Step[];
}

export function replay(log: GameLog, upTo = log.steps.length): GameState {
	if (log.v !== STATE_VERSION) {
		throw new Error(`log version ${log.v}, engine ${STATE_VERSION}`);
	}
	const s = newGame(log.numPlayers, log.seed);
	for (let i = 0; i < upTo; i++) {
		applyStep(s, log.steps[i] as Step);
	}
	return s;
}
