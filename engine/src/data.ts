// Static board and component data. Everything is index-based so the game state can be
// plain number arrays; string ids are kept for the web UI and for readable logs.
// Tile, city, link and deck data were checked against the published rulebook, player mat and
// board, and against the rulings in ai/docs/规则裁定.md.

export const COTTON = 0;
export const COAL = 1;
export const IRON = 2;
export const MANUFACTURER = 3;
export const POTTERY = 4;
export const BREWERY = 5;
export const NUM_INDUSTRIES = 6;

export const INDUSTRY_IDS = ["cottonMill", "coalMine", "ironWorks", "manufacturer", "pottery", "brewery"] as const;

export const SELLABLE_MASK = (1 << COTTON) | (1 << MANUFACTURER) | (1 << POTTERY);

export function isSellable(type: number): boolean {
	return ((SELLABLE_MASK >> type) & 1) === 1;
}

export interface TileLevel {
	level: number;
	count: number;
	canal: boolean;
	rail: boolean;
	cost: number;
	coal: number;
	iron: number;
	beer: number;
	vp: number;
	income: number;
	link: number;
	// false = lightbulb icon: cannot be removed by Develop
	dev: boolean;
	cubes: number;
}

function t(
	level: number,
	count: number,
	canal: boolean,
	rail: boolean,
	cost: number,
	coal: number,
	iron: number,
	beer: number,
	vp: number,
	income: number,
	link: number,
	dev: boolean,
	cubes: number,
): TileLevel {
	return { level, count, canal, rail, cost, coal, iron, beer, vp, income, link, dev, cubes };
}

const T = true;
const F = false;

// Brewery cubes are era-dependent (1 in Canal, 2 in Rail); the value here is unused.
export const TILE_LEVELS: readonly (readonly TileLevel[])[] = [
	// cotton mill
	[
		t(1, 3, T, F, 12, 0, 0, 1, 5, 5, 1, T, 0),
		t(2, 2, T, T, 14, 1, 0, 1, 5, 4, 2, T, 0),
		t(3, 3, T, T, 16, 1, 1, 1, 9, 3, 1, T, 0),
		t(4, 3, T, T, 18, 1, 1, 1, 12, 2, 1, T, 0),
	],
	// coal mine
	[
		t(1, 1, T, F, 5, 0, 0, 0, 1, 4, 2, T, 2),
		t(2, 2, T, T, 7, 0, 0, 0, 2, 7, 1, T, 3),
		t(3, 2, T, T, 8, 0, 1, 0, 3, 6, 1, T, 4),
		t(4, 2, T, T, 10, 0, 1, 0, 4, 5, 1, T, 5),
	],
	// iron works
	[
		t(1, 1, T, F, 5, 1, 0, 0, 3, 3, 1, T, 4),
		t(2, 1, T, T, 7, 1, 0, 0, 5, 3, 1, T, 4),
		t(3, 1, T, T, 9, 1, 0, 0, 7, 2, 1, T, 5),
		t(4, 1, T, T, 12, 1, 0, 0, 9, 1, 1, T, 6),
	],
	// manufacturer
	[
		t(1, 1, T, F, 8, 1, 0, 1, 3, 5, 2, T, 0),
		t(2, 2, T, T, 10, 0, 1, 1, 5, 1, 1, T, 0),
		t(3, 1, T, T, 12, 2, 0, 0, 4, 4, 0, T, 0),
		t(4, 1, T, T, 8, 0, 1, 1, 3, 6, 1, T, 0),
		t(5, 2, T, T, 16, 1, 0, 2, 8, 2, 2, T, 0),
		t(6, 1, T, T, 20, 0, 0, 1, 7, 6, 1, T, 0),
		t(7, 1, T, T, 16, 1, 1, 0, 9, 4, 0, T, 0),
		t(8, 2, T, T, 20, 0, 2, 1, 11, 1, 1, T, 0),
	],
	// pottery
	[
		t(1, 1, T, T, 17, 0, 1, 1, 10, 5, 1, F, 0),
		t(2, 1, T, T, 0, 1, 0, 1, 1, 1, 1, T, 0),
		t(3, 1, T, T, 22, 2, 0, 2, 11, 5, 1, F, 0),
		t(4, 1, T, T, 0, 1, 0, 1, 1, 1, 1, T, 0),
		t(5, 1, F, T, 24, 2, 0, 2, 20, 5, 1, T, 0),
	],
	// brewery
	[
		t(1, 2, T, F, 5, 0, 1, 0, 4, 4, 2, T, 1),
		t(2, 2, T, T, 7, 0, 1, 0, 5, 5, 2, T, 1),
		t(3, 2, T, T, 9, 0, 1, 0, 7, 5, 2, T, 1),
		t(4, 1, F, T, 9, 0, 1, 0, 10, 5, 2, T, 2),
	],
];

// Player mat stacks, lowest level first: MAT[type][i] = the i-th tile of that type.
export const MAT: readonly (readonly TileLevel[])[] = TILE_LEVELS.map((levels) => {
	const stack: TileLevel[] = [];
	for (const lv of levels) {
		for (let i = 0; i < lv.count; i++) {
			stack.push(lv);
		}
	}
	return stack;
});

export function tileOf(type: number, level: number): TileLevel {
	const lv = TILE_LEVELS[type]?.find((x) => x.level === level);
	if (!lv) {
		throw new Error(`no tile ${type} level ${level}`);
	}
	return lv;
}

// ---------------------------------------------------------------------------
// Locations: 20 towns, 2 farm breweries, 5 merchants.
// ---------------------------------------------------------------------------

interface CityDef {
	id: string;
	slots: number[][];
}

const CITY_DEFS: CityDef[] = [
	{ id: "belper", slots: [[COTTON, MANUFACTURER], [COAL], [POTTERY]] },
	{ id: "derby", slots: [[COTTON, BREWERY], [COTTON, MANUFACTURER], [IRON]] },
	{ id: "leek", slots: [[COTTON, MANUFACTURER], [COTTON, COAL]] },
	{ id: "stokeOnTrent", slots: [[COTTON, MANUFACTURER], [POTTERY, IRON], [MANUFACTURER]] },
	{ id: "stone", slots: [[COTTON, BREWERY], [MANUFACTURER, COAL]] },
	{ id: "uttoxeter", slots: [[MANUFACTURER, BREWERY], [COTTON, BREWERY]] },
	{ id: "stafford", slots: [[MANUFACTURER, BREWERY], [POTTERY]] },
	{ id: "burtonOnTrent", slots: [[MANUFACTURER, COAL], [BREWERY]] },
	{ id: "cannock", slots: [[MANUFACTURER, COAL], [COAL]] },
	{ id: "tamworth", slots: [[COTTON, COAL], [COTTON, COAL]] },
	{ id: "walsall", slots: [[IRON, MANUFACTURER], [MANUFACTURER, BREWERY]] },
	{ id: "wolverhampton", slots: [[MANUFACTURER], [MANUFACTURER, COAL]] },
	{ id: "coalbrookdale", slots: [[IRON, BREWERY], [IRON], [COAL]] },
	{ id: "dudley", slots: [[COAL], [IRON]] },
	{ id: "kidderminster", slots: [[COTTON, COAL], [COTTON]] },
	{ id: "worcester", slots: [[COTTON], [COTTON]] },
	{ id: "birmingham", slots: [[COTTON, MANUFACTURER], [MANUFACTURER], [IRON], [MANUFACTURER]] },
	{ id: "coventry", slots: [[POTTERY], [MANUFACTURER, COAL], [IRON, MANUFACTURER]] },
	{ id: "nuneaton", slots: [[MANUFACTURER, BREWERY], [COTTON, COAL]] },
	{ id: "redditch", slots: [[MANUFACTURER, COAL], [IRON]] },
];

export const NUM_CITIES = CITY_DEFS.length;
export const FARM_IDS = ["northern", "southern"] as const;

export const MERCHANT_IDS = ["shrewsbury", "gloucester", "oxford", "warrington", "nottingham"] as const;

export const BONUS_VP = 0;
export const BONUS_DEVELOP = 1;
export const BONUS_INCOME = 2;
export const BONUS_MONEY = 3;

interface MerchantDef {
	slots: number;
	minPlayers: number;
	bonus: number;
	amount: number;
}

const MERCHANT_DEFS: MerchantDef[] = [
	{ slots: 1, minPlayers: 2, bonus: BONUS_VP, amount: 4 },
	{ slots: 2, minPlayers: 2, bonus: BONUS_DEVELOP, amount: 1 },
	{ slots: 2, minPlayers: 2, bonus: BONUS_INCOME, amount: 2 },
	{ slots: 2, minPlayers: 3, bonus: BONUS_MONEY, amount: 5 },
	{ slots: 2, minPlayers: 4, bonus: BONUS_VP, amount: 3 },
];

export const LOC_IDS: readonly string[] = [...CITY_DEFS.map((c) => c.id), ...FARM_IDS, ...MERCHANT_IDS];
export const NUM_LOCS = LOC_IDS.length;
export const FIRST_FARM = NUM_CITIES;
export const FIRST_MERCHANT = NUM_CITIES + FARM_IDS.length;

export function locIndex(id: string): number {
	const i = LOC_IDS.indexOf(id);
	if (i < 0) {
		throw new Error(`unknown location ${id}`);
	}
	return i;
}

export function isCityLoc(loc: number): boolean {
	return loc < NUM_CITIES;
}

export function isFarmLoc(loc: number): boolean {
	return loc >= FIRST_FARM && loc < FIRST_MERCHANT;
}

export function isMerchantLoc(loc: number): boolean {
	return loc >= FIRST_MERCHANT;
}

// Industry slots: every town space plus one brewery space per farm.
export interface SlotDef {
	loc: number;
	// index within its location (matches the web UI's `${city}_${i}` keys)
	idx: number;
	mask: number;
	types: readonly number[];
}

export const SLOTS: readonly SlotDef[] = (() => {
	const out: SlotDef[] = [];
	CITY_DEFS.forEach((c, loc) => {
		c.slots.forEach((types, idx) => {
			out.push({ loc, idx, types, mask: types.reduce((m, x) => m | (1 << x), 0) });
		});
	});
	for (let f = 0; f < FARM_IDS.length; f++) {
		out.push({ loc: FIRST_FARM + f, idx: 0, types: [BREWERY], mask: 1 << BREWERY });
	}
	return out;
})();
export const NUM_SLOTS = SLOTS.length;

export const LOC_SLOTS: readonly (readonly number[])[] = LOC_IDS.map((_, loc) =>
	SLOTS.map((s, i) => (s.loc === loc ? i : -1)).filter((i) => i >= 0),
);

// ---------------------------------------------------------------------------
// Links. `ends` lists every location the link touches: the Kidderminster-Worcester
// link also touches the southern farm brewery (ruling 9).
// ---------------------------------------------------------------------------

export interface LinkDef {
	id: string;
	ends: readonly number[];
	canal: boolean;
	rail: boolean;
}

const RAW_LINKS: [string, string, boolean, boolean, string?][] = [
	["belper", "derby", T, T],
	["belper", "leek", F, T],
	["birmingham", "coventry", T, T],
	["birmingham", "dudley", T, T],
	["birmingham", "nuneaton", F, T],
	["birmingham", "oxford", T, T],
	["birmingham", "redditch", F, T],
	["birmingham", "tamworth", T, T],
	["birmingham", "walsall", T, T],
	["birmingham", "worcester", T, T],
	["burtonOnTrent", "cannock", F, T],
	["burtonOnTrent", "derby", T, T],
	["burtonOnTrent", "stone", T, T],
	["burtonOnTrent", "tamworth", T, T],
	["burtonOnTrent", "walsall", T, F],
	["cannock", "stafford", T, T],
	["cannock", "northern", T, T],
	["cannock", "walsall", T, T],
	["cannock", "wolverhampton", T, T],
	["coalbrookdale", "kidderminster", T, T],
	["coalbrookdale", "shrewsbury", T, T],
	["coalbrookdale", "wolverhampton", T, T],
	["coventry", "nuneaton", F, T],
	["derby", "nottingham", T, T],
	["derby", "uttoxeter", F, T],
	["dudley", "kidderminster", T, T],
	["dudley", "wolverhampton", T, T],
	["gloucester", "redditch", T, T],
	["gloucester", "worcester", T, T],
	["kidderminster", "worcester", T, T, "southern"],
	["leek", "stokeOnTrent", T, T],
	["nuneaton", "tamworth", T, T],
	["redditch", "oxford", T, T],
	["stafford", "stone", T, T],
	["stokeOnTrent", "stone", T, T],
	["stokeOnTrent", "warrington", T, T],
	["stone", "uttoxeter", F, T],
	["tamworth", "walsall", F, T],
	["walsall", "wolverhampton", T, T],
];

export const LINKS: readonly LinkDef[] = RAW_LINKS.map(([a, b, canal, rail, via]) => ({
	id: `${a}-${b}`,
	ends: via ? [locIndex(a), locIndex(b), locIndex(via)] : [locIndex(a), locIndex(b)],
	canal,
	rail,
}));
export const NUM_LINKS = LINKS.length;

export const LOC_LINKS: readonly (readonly number[])[] = LOC_IDS.map((_, loc) =>
	LINKS.map((l, i) => (l.ends.includes(loc) ? i : -1)).filter((i) => i >= 0),
);

// ---------------------------------------------------------------------------
// Merchants: one entry per merchant tile space.
// ---------------------------------------------------------------------------

export interface MerchantSlotDef {
	loc: number;
	minPlayers: number;
	bonus: number;
	amount: number;
}

export const MERCHANT_SLOTS: readonly MerchantSlotDef[] = (() => {
	const out: MerchantSlotDef[] = [];
	MERCHANT_DEFS.forEach((m, i) => {
		for (let s = 0; s < m.slots; s++) {
			out.push({ loc: FIRST_MERCHANT + i, minPlayers: m.minPlayers, bonus: m.bonus, amount: m.amount });
		}
	});
	return out;
})();
export const NUM_MERCHANT_SLOTS = MERCHANT_SLOTS.length;

// Merchant tile = bitmask of the industries it buys; 0 = blank tile (no beer).
const ANY = SELLABLE_MASK;
const MT_COTTON = 1 << COTTON;
const MT_MANU = 1 << MANUFACTURER;
const MT_POTTERY = 1 << POTTERY;
const TILES_2P = [0, 0, ANY, MT_COTTON, MT_MANU];
const TILES_3P = [...TILES_2P, MT_POTTERY, MT_MANU];
const TILES_4P = [...TILES_3P, 0, MT_COTTON];
export const MERCHANT_TILE_MIX: Readonly<Record<number, readonly number[]>> = { 2: TILES_2P, 3: TILES_3P, 4: TILES_4P };

// ---------------------------------------------------------------------------
// Cards. One global table of the 64 four-player cards; each card knows the smallest
// player count it is used at. Wild cards have fixed ids outside the deck.
// ---------------------------------------------------------------------------

export const CARD_LOC = 0;
export const CARD_IND = 1;
export const CARD_WILD_LOC = 2;
export const CARD_WILD_IND = 3;

export interface CardDef {
	kind: number;
	// location index for CARD_LOC, else -1
	loc: number;
	// industry mask for CARD_IND, else 0
	mask: number;
	minPlayers: number;
	// cards with the same sig are interchangeable
	sig: number;
}

// counts at [2p, 3p, 4p]
const LOC_CARD_COUNTS: [string, number, number, number][] = [
	["belper", 0, 0, 2],
	["derby", 0, 0, 3],
	["leek", 0, 2, 2],
	["stokeOnTrent", 0, 3, 3],
	["stone", 0, 2, 2],
	["uttoxeter", 0, 1, 2],
	["stafford", 2, 2, 2],
	["burtonOnTrent", 2, 2, 2],
	["cannock", 2, 2, 2],
	["tamworth", 1, 1, 1],
	["walsall", 1, 1, 1],
	["coalbrookdale", 3, 3, 3],
	["dudley", 2, 2, 2],
	["kidderminster", 2, 2, 2],
	["wolverhampton", 2, 2, 2],
	["worcester", 2, 2, 2],
	["birmingham", 3, 3, 3],
	["coventry", 3, 3, 3],
	["nuneaton", 1, 1, 1],
	["redditch", 1, 1, 1],
];

const IND_CARD_COUNTS: [number, number, number, number][] = [
	[1 << IRON, 4, 4, 4],
	[1 << COAL, 2, 2, 3],
	[1 << POTTERY, 2, 2, 3],
	[1 << BREWERY, 5, 5, 5],
	[(1 << COTTON) | (1 << MANUFACTURER), 0, 6, 8],
];

function minPlayersFor(copy: number, c2: number, c3: number): number {
	if (copy < c2) {
		return 2;
	}
	if (copy < c3) {
		return 3;
	}
	return 4;
}

export const WILD_LOC_CARD = 64;
export const WILD_IND_CARD = 65;
export const WILD_PILE_SIZE = 4;

export const CARDS: readonly CardDef[] = (() => {
	const out: CardDef[] = [];
	for (const [id, c2, c3, c4] of LOC_CARD_COUNTS) {
		const loc = locIndex(id);
		for (let i = 0; i < c4; i++) {
			out.push({ kind: CARD_LOC, loc, mask: 0, minPlayers: minPlayersFor(i, c2, c3), sig: loc });
		}
	}
	for (const [mask, c2, c3, c4] of IND_CARD_COUNTS) {
		for (let i = 0; i < c4; i++) {
			out.push({ kind: CARD_IND, loc: -1, mask, minPlayers: minPlayersFor(i, c2, c3), sig: 100 + mask });
		}
	}
	if (out.length !== WILD_LOC_CARD) {
		throw new Error(`expected 64 cards, got ${out.length}`);
	}
	out.push({ kind: CARD_WILD_LOC, loc: -1, mask: 0, minPlayers: 2, sig: 200 });
	out.push({ kind: CARD_WILD_IND, loc: -1, mask: 0, minPlayers: 2, sig: 201 });
	return out;
})();

export function deckFor(numPlayers: number): number[] {
	const ids: number[] = [];
	for (let i = 0; i < WILD_LOC_CARD; i++) {
		if ((CARDS[i] as CardDef).minPlayers <= numPlayers) {
			ids.push(i);
		}
	}
	return ids;
}

// ---------------------------------------------------------------------------
// Markets, income track, constants.
// ---------------------------------------------------------------------------

// ascending price per space; the filled cubes always occupy the most expensive spaces
export const COAL_PRICES = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7];
export const COAL_MARKET_START = 13;
export const COAL_EMPTY_PRICE = 8;
export const IRON_PRICES = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5];
export const IRON_MARKET_START = 8;
export const IRON_EMPTY_PRICE = 6;

export function incomeLevel(space: number): number {
	if (space <= 10) {
		return space - 10;
	}
	if (space <= 30) {
		return Math.ceil((space - 10) / 2);
	}
	if (space <= 60) {
		return 10 + Math.ceil((space - 30) / 3);
	}
	if (space <= 96) {
		return 20 + Math.ceil((space - 60) / 4);
	}
	return 30;
}

export function highestSpaceOfLevel(level: number): number {
	if (level <= 0) {
		return level + 10;
	}
	if (level <= 10) {
		return 10 + 2 * level;
	}
	if (level <= 20) {
		return 30 + 3 * (level - 10);
	}
	if (level <= 29) {
		return 60 + 4 * (level - 20);
	}
	return 99;
}

export const START_MONEY = 17;
export const START_INCOME_SPACE = 10;
export const MAX_INCOME_SPACE = 99;
export const LOAN_AMOUNT = 30;
export const LOAN_LEVELS = 3;
export const MIN_INCOME_LEVEL = -10;
export const CANAL_COST = 3;
export const RAIL_COST = 5;
export const DOUBLE_RAIL_COST = 15;
export const LINK_TILES = 14;
export const HAND_SIZE = 8;
