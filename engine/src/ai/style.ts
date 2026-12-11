// Style bonus for opponent networks (v6 league): a network trained with a bonus plays a variant
// of the game in which, at the end, every flipped tile of the bonus industries on the board
// scores its VP again times `w` (for every seat, so the network also expects its opponents to
// value them). The real game is unchanged; only searches and training targets of an agent with
// a bonus see the variant result. The main network never gets a bonus: it only meets these
// agents as opponents.
// Counted on the final board, i.e. the rail era's tiles (canal tiles above level 1 included).

import { tileOf } from "../data.ts";
import type { GameState } from "../game.ts";

// industry names in spec strings ("bonus=brewery.cotton"), by industry index
export const INDUSTRY_SPEC_NAMES = ["cotton", "coal", "iron", "goods", "pottery", "brewery"];

export interface StyleBonus {
	// bit i set: industry i counts
	types: number;
	w: number;
}

export function parseBonusTypes(names: string): number {
	let mask = 0;
	for (const name of names.split(".").filter(Boolean)) {
		const i = INDUSTRY_SPEC_NAMES.indexOf(name);
		if (i < 0) {
			throw new Error(`unknown bonus industry ${name} (${INDUSTRY_SPEC_NAMES.join(", ")})`);
		}
		mask |= 1 << i;
	}
	return mask;
}

// Per seat: VP of its flipped tiles of the bonus industries.
export function bonusVp(s: GameState, types: number): number[] {
	const out = new Array<number>(s.numPlayers).fill(0);
	for (const t of s.slots) {
		if (t && t.flipped && (types >> t.type) & 1) {
			out[t.owner] = (out[t.owner] as number) + tileOf(t.type, t.level).vp;
		}
	}
	return out;
}

// The finished game's result under the bonus: VP plus w times the bonus VP, winners by the
// same order as the real game (VP, then income level, then money; still equal = shared win).
export function styledResult(s: GameState, bonus: StyleBonus): { vp: number[]; shares: number[] } {
	const r = s.result;
	if (!r) {
		throw new Error("game not over");
	}
	const extra = bonusVp(s, bonus.types);
	const vp = r.vp.map((v, i) => v + bonus.w * (extra[i] as number));
	const n = vp.length;
	const better = (a: number, b: number): number =>
		(vp[b] as number) - (vp[a] as number) || (r.incomeLevel[b] as number) - (r.incomeLevel[a] as number) || (r.money[b] as number) - (r.money[a] as number);
	let top = 0;
	for (let p = 1; p < n; p++) {
		if (better(p, top) < 0) {
			top = p;
		}
	}
	const winners = Array.from({ length: n }, (_, p) => p).filter((p) => better(p, top) === 0);
	const shares = new Array<number>(n).fill(0);
	for (const p of winners) {
		shares[p] = 1 / winners.length;
	}
	return { vp, shares };
}
