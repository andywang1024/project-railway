// Structural invariants checked after every step by the fuzzer. Returns a list of
// violations (empty when the state is consistent).

import {
	BREWERY,
	COAL,
	COAL_PRICES,
	IRON,
	IRON_PRICES,
	LINK_TILES,
	LINKS,
	LOC_SLOTS,
	MAT,
	MAX_INCOME_SPACE,
	NUM_CITIES,
	NUM_INDUSTRIES,
	POTTERY,
	SLOTS,
	WILD_IND_CARD,
	WILD_LOC_CARD,
	WILD_PILE_SIZE,
	deckFor,
	incomeLevel,
	isSellable,
	tileOf,
} from "./data.ts";
import { CANAL, type GameState, RAIL } from "./game.ts";

export function checkInvariants(s: GameState): string[] {
	const bad: string[] = [];
	const n = s.numPlayers;

	s.players.forEach((p, i) => {
		if (p.money < 0 && !s.shortfall.includes(i)) {
			bad.push(`p${i} money ${p.money}`);
		}
		if (p.vp < 0) {
			bad.push(`p${i} vp ${p.vp}`);
		}
		if (p.incomeSpace < 0 || p.incomeSpace > MAX_INCOME_SPACE) {
			bad.push(`p${i} income space ${p.incomeSpace}`);
		}
		const lv = incomeLevel(p.incomeSpace);
		if (lv < -10 || lv > 30) {
			bad.push(`p${i} income level ${lv}`);
		}
		if (p.hand.length > 8) {
			bad.push(`p${i} hand ${p.hand.length}`);
		}
		if (p.spent < 0) {
			bad.push(`p${i} spent ${p.spent}`);
		}
		for (let t = 0; t < NUM_INDUSTRIES; t++) {
			const used = p.mat[t] as number;
			if (used < 0 || used > (MAT[t] as unknown[]).length) {
				bad.push(`p${i} mat ${t} = ${used}`);
			}
			const onBoard = s.slots.filter((x) => x && x.owner === i && x.type === t).length;
			if (onBoard > used) {
				bad.push(`p${i} has ${onBoard} type-${t} tiles on board but used ${used}`);
			}
		}
		const links = s.links.filter((o) => o === i).length;
		if (links > LINK_TILES) {
			bad.push(`p${i} links ${links}`);
		}
	});

	// every card exactly once across deck, hands and discards; wild cards conserved
	const seen = new Map<number, number>();
	const all = [...s.deck, ...s.players.flatMap((p) => [...p.hand, ...p.discard])];
	let wildLoc = s.wildLocPile;
	let wildInd = s.wildIndPile;
	for (const c of all) {
		if (c === WILD_LOC_CARD) {
			wildLoc++;
		} else if (c === WILD_IND_CARD) {
			wildInd++;
		} else {
			seen.set(c, (seen.get(c) ?? 0) + 1);
		}
	}
	const expected = deckFor(n);
	if (seen.size !== expected.length || expected.some((c) => seen.get(c) !== 1)) {
		bad.push(`card multiset broken (${seen.size} distinct of ${expected.length})`);
	}
	if (wildLoc !== WILD_PILE_SIZE || wildInd !== WILD_PILE_SIZE) {
		bad.push(`wild cards ${wildLoc}/${wildInd}`);
	}
	for (const [i, p] of s.players.entries()) {
		if (p.discard.includes(WILD_LOC_CARD) || p.discard.includes(WILD_IND_CARD)) {
			bad.push(`p${i} wild card in discard`);
		}
	}

	if (s.coalMarket < 0 || s.coalMarket > COAL_PRICES.length) {
		bad.push(`coal market ${s.coalMarket}`);
	}
	if (s.ironMarket < 0 || s.ironMarket > IRON_PRICES.length) {
		bad.push(`iron market ${s.ironMarket}`);
	}

	s.slots.forEach((t, si) => {
		if (!t) {
			return;
		}
		const sd = SLOTS[si] as { loc: number; mask: number };
		if (((sd.mask >> t.type) & 1) === 0) {
			bad.push(`slot ${si} holds disallowed type ${t.type}`);
		}
		if (t.owner < 0 || t.owner >= n) {
			bad.push(`slot ${si} owner ${t.owner}`);
		}
		const lv = tileOf(t.type, t.level);
		if (t.type === COAL || t.type === IRON || t.type === BREWERY) {
			const cap = t.type === BREWERY ? 2 : lv.cubes;
			if (t.cubes < 0 || t.cubes > cap) {
				bad.push(`slot ${si} cubes ${t.cubes}`);
			}
			if ((t.cubes === 0) !== t.flipped) {
				bad.push(`slot ${si} resource tile cubes ${t.cubes} flipped ${t.flipped}`);
			}
		} else if (t.cubes !== 0 || !isSellable(t.type)) {
			bad.push(`slot ${si} sellable tile has cubes`);
		}
		if (s.era === RAIL && t.level === 1 && t.type !== POTTERY) {
			bad.push(`slot ${si} level-1 tile in rail era`);
		}
	});

	if (s.era === CANAL) {
		for (let loc = 0; loc < NUM_CITIES; loc++) {
			for (let p = 0; p < n; p++) {
				const own = (LOC_SLOTS[loc] as number[]).filter((si) => s.slots[si]?.owner === p).length;
				if (own > 1) {
					bad.push(`p${p} has ${own} tiles in town ${loc} during canal era`);
				}
			}
		}
	}
	s.links.forEach((o, li) => {
		if (o < 0) {
			return;
		}
		const ld = LINKS[li] as { canal: boolean; rail: boolean };
		if (s.era === CANAL ? !ld.canal : !ld.rail) {
			bad.push(`link ${li} not buildable in era ${s.era}`);
		}
	});
	return bad;
}
