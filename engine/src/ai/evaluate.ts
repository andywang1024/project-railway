// Hand-written position evaluations for the baseline opponents. Both estimate each
// player's final VP from public information only (no hands, no deck order).

import {
	BREWERY,
	COAL,
	IRON,
	LINKS,
	MERCHANT_SLOTS,
	MAT,
	NUM_INDUSTRIES,
	SLOTS,
	deckFor,
	incomeLevel,
	isMerchantLoc,
	isSellable,
	tileOf,
} from "../data.ts";
import { CANAL, type GameState, components } from "../game.ts";

// How many more times a tile built now will be scored.
function scorings(s: GameState, level: number): number {
	return s.era === CANAL ? (level === 1 ? 1 : 2) : 1;
}

export function roundsLeft(s: GameState): { era: number; total: number } {
	const cards = s.deck.length + s.players.reduce((a, p) => a + p.hand.length, 0);
	const era = cards / (2 * s.numPlayers);
	// the Rail Era deals the whole deck: 8 / 9 / 10 rounds at 4 / 3 / 2 players
	const railRounds = deckFor(s.numPlayers).length / (2 * s.numPlayers);
	return { era, total: era + (s.era === CANAL ? railRounds : 0) };
}

// Simple: points already certain plus a little for money and income.
export function naiveEval(s: GameState): number[] {
	const est = s.players.map((p) => p.vp + 0.1 * p.money + 0.5 * incomeLevel(p.incomeSpace));
	for (const t of s.slots) {
		if (t && t.flipped) {
			est[t.owner] = (est[t.owner] as number) + tileOf(t.type, t.level).vp * scorings(s, t.level);
		}
	}
	return est;
}

export interface EvalWeights {
	moneyEarly: number;
	moneyLate: number;
	sellConnected: number;
	sellUnconnected: number;
	resourceFlip: number;
	breweryFlip: number;
	sellActionCost: number;
	shortfallRisk: number;
	incomeWeight: number;
	blockedType: number;
}

export const DEFAULT_WEIGHTS: EvalWeights = {
	moneyEarly: 0.2,
	moneyLate: 0.02,
	sellConnected: 0.85,
	sellUnconnected: 0.35,
	resourceFlip: 0.35,
	breweryFlip: 0.8,
	sellActionCost: 4,
	shortfallRisk: 2.5,
	incomeWeight: 1.25,
	blockedType: 2.5,
};

// Cash only matters if it will be spent soon: up to about what the next few actions can
// use; anything beyond that is worth a tenth (borrowing to sit on money is no gain).
function usefulMoney(money: number, actionsLeft: number): number {
	const cap = 20 + 10 * Math.min(actionsLeft, 4);
	return Math.min(money, cap) + 0.1 * Math.max(0, money - cap);
}

// Richer: expected value of unflipped tiles (by merchant connection, beer access and time
// left), link points including tiles likely to flip, and the value of money and income
// shrinking towards the end of the game.
export function richEval(s: GameState, w: EvalWeights = DEFAULT_WEIGHTS): number[] {
	if (s.over && s.result) {
		return s.result.vp.slice();
	}
	const n = s.numPlayers;
	const rl = roundsLeft(s);
	const moneyValue = w.moneyLate + (w.moneyEarly - w.moneyLate) * Math.min(1, rl.total / 8);
	const comp = components(s);
	const merchantFor = (loc: number, type: number) =>
		MERCHANT_SLOTS.some((m, i) => {
			const mt = s.merchTiles[i] as number;
			return mt > 0 && ((mt >> type) & 1) === 1 && comp[m.loc] === comp[loc];
		});
	const beerOwn = new Array<number>(n).fill(0);
	const beerAt = new Map<number, number>();
	s.slots.forEach((t, si) => {
		if (t && t.type === BREWERY && t.cubes > 0) {
			beerOwn[t.owner] = (beerOwn[t.owner] as number) + t.cubes;
			const c = comp[(SLOTS[si] as { loc: number }).loc] as number;
			beerAt.set(c, (beerAt.get(c) ?? 0) + t.cubes);
		}
	});
	const merchantBeer = (loc: number) => MERCHANT_SLOTS.some((m, i) => s.merchBeer[i] && comp[m.loc] === comp[loc]);
	// beer demand: unsold goods' beer needs, by owner (own beer is usable anywhere) and by
	// network component (where an opponent's brewery can be drunk from)
	const thirstOwn = new Array<number>(n).fill(0);
	const thirstAt = new Map<number, number>();
	s.slots.forEach((t, si) => {
		if (t && !t.flipped && isSellable(t.type)) {
			const need = tileOf(t.type, t.level).beer;
			thirstOwn[t.owner] = (thirstOwn[t.owner] as number) + need;
			const c = comp[(SLOTS[si] as { loc: number }).loc] as number;
			thirstAt.set(c, (thirstAt.get(c) ?? 0) + need);
		}
	});

	const actionsLeft = 2 * rl.total;
	const est = s.players.map((p) => {
		const income = incomeLevel(p.incomeSpace) * Math.max(0, rl.total - 1);
		// a negative income that the cash cannot cover ends in selling tiles and losing VP
		// (ruling 6): count the uncovered part at a full VP per pound
		const shortfall = Math.max(0, -(p.money + income));
		// income is steadier than cash: weight it a little higher
		const value = p.vp + moneyValue * usefulMoney(p.money, actionsLeft) + w.incomeWeight * moneyValue * income - w.shortfallRisk * shortfall;
		// an industry whose next tile cannot be built this era needs a Develop first; in the
		// Canal Era, level-1 tiles left on the mat will block the Rail Era (ruling 2)
		let blocked = 0;
		for (let ind = 0; ind < NUM_INDUSTRIES; ind++) {
			const next = MAT[ind]?.[p.mat[ind] as number];
			if (!next) {
				continue;
			}
			if (s.era !== CANAL && !next.rail) {
				blocked += 1;
			} else if (s.era === CANAL && !next.rail) {
				blocked += Math.max(0, 1 - rl.era / 4);
			}
		}
		return value - w.blockedType * blocked;
	});
	const flipChance = new Array<number>(SLOTS.length).fill(0);
	s.slots.forEach((t, si) => {
		if (!t) {
			return;
		}
		const lv = tileOf(t.type, t.level);
		const loc = (SLOTS[si] as { loc: number }).loc;
		// tiles built late in the Canal Era but kept into the Rail Era still have time
		const time = s.era === CANAL && t.level > 1 ? Math.min(1, rl.total / 2) : Math.min(1, rl.era / 1.5);
		let p = 1;
		if (!t.flipped) {
			if (isSellable(t.type)) {
				const connected = merchantFor(loc, t.type);
				const beer = lv.beer === 0 || (beerOwn[t.owner] as number) > 0 || (beerAt.get(comp[loc] as number) ?? 0) > 0 || merchantBeer(loc);
				p = (connected ? w.sellConnected : w.sellUnconnected) * (beer ? 1 : 0.6) * time;
			} else if (t.type === COAL || t.type === IRON) {
				p = w.resourceFlip * time * (t.cubes <= 2 ? 1.2 : 1);
			} else {
				// a brewery only flips if someone drinks its beer
				const demand = (thirstOwn[t.owner] as number) + 0.5 * (thirstAt.get(comp[loc] as number) ?? 0);
				p = Math.min(1, 0.1 + w.breweryFlip * Math.min(1, demand / Math.max(1, t.cubes))) * time;
			}
			p = Math.min(1, p);
		}
		flipChance[si] = p;
		// a flip moves the income marker by spaces; what pays is the change in income level
		const space = (s.players[t.owner] as { incomeSpace: number }).incomeSpace;
		const levelGain = t.flipped ? 0 : incomeLevel(Math.min(99, space + lv.income)) - incomeLevel(space);
		est[t.owner] = (est[t.owner] as number) + p * (lv.vp * scorings(s, t.level) + levelGain * Math.max(0, rl.total - 1) * moneyValue);
		// an unsold good still costs a future action (and its beer) to cash in; without
		// this, selling looks almost worthless next to "it will probably sell anyway"
		if (!t.flipped && isSellable(t.type)) {
			est[t.owner] = (est[t.owner] as number) - p * w.sellActionCost;
		}
	});
	// link points (each link scores once, at the end of its era)
	const linkValueAt = (loc: number) => {
		if (isMerchantLoc(loc)) {
			return 2;
		}
		let v = 0;
		SLOTS.forEach((sd, si) => {
			const t = s.slots[si];
			if (sd.loc === loc && t) {
				v += tileOf(t.type, t.level).link * (flipChance[si] as number);
			}
		});
		return v;
	};
	LINKS.forEach((l, li) => {
		const o = s.links[li] as number;
		if (o >= 0) {
			let v = 0;
			for (const e of l.ends) {
				v += linkValueAt(e);
			}
			est[o] = (est[o] as number) + v;
		}
	});
	return est;
}

// One number for "how good is this for me": my estimate minus the best opponent's.
export function lead(est: number[], me: number): number {
	let best = -Infinity;
	est.forEach((v, q) => {
		if (q !== me && v > best) {
			best = v;
		}
	});
	return (est[me] as number) - best;
}

// Estimated scores to win shares, for search leaves.
export function sharesFromEstimate(est: number[], temperature = 6): number[] {
	const m = Math.max(...est);
	const e = est.map((v) => Math.exp((v - m) / temperature));
	const z = e.reduce((a, b) => a + b, 0);
	return e.map((v) => v / z);
}
