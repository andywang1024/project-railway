// Helpers for building rule scenarios in tests.

import {
	CARD_IND,
	CARD_LOC,
	CARDS,
	LINKS,
	LOC_SLOTS,
	MAT,
	SLOTS,
	locIndex,
	tileOf,
} from "./data.ts";
import { type GameState, type Step, type Tile, applyStep, legalSteps, newGame, toMove } from "./game.ts";

export function slot(city: string, idx = 0): number {
	const si = (LOC_SLOTS[locIndex(city)] as number[])[idx];
	if (si === undefined) {
		throw new Error(`no slot ${city}#${idx}`);
	}
	return si;
}

export function linkId(a: string, b: string): number {
	const i = LINKS.findIndex((l) => l.id === `${a}-${b}` || l.id === `${b}-${a}`);
	if (i < 0) {
		throw new Error(`no link ${a}-${b}`);
	}
	return i;
}

// Fresh 4p game with an empty board; the player to move gets the given hand.
export function scenario(seed = 1): GameState {
	return newGame(4, seed);
}

export function me(s: GameState): number {
	return toMove(s);
}

export function locCard(city: string, nth = 0): number {
	const loc = locIndex(city);
	const ids = CARDS.map((c, i) => (c.kind === CARD_LOC && c.loc === loc ? i : -1)).filter((i) => i >= 0);
	const id = ids[nth];
	if (id === undefined) {
		throw new Error(`no card ${city}`);
	}
	return id;
}

export function indCard(mask: number, nth = 0): number {
	const ids = CARDS.map((c, i) => (c.kind === CARD_IND && c.mask === mask ? i : -1)).filter((i) => i >= 0);
	const id = ids[nth];
	if (id === undefined) {
		throw new Error(`no industry card ${mask}`);
	}
	return id;
}

export function setHand(s: GameState, p: number, cards: number[]): void {
	(s.players[p] as { hand: number[] }).hand = cards.slice();
}

export function put(
	s: GameState,
	si: number,
	owner: number,
	type: number,
	level: number,
	opts: { flipped?: boolean; cubes?: number } = {},
): Tile {
	const lv = tileOf(type, level);
	const t: Tile = { owner, type, level, flipped: opts.flipped ?? false, cubes: opts.cubes ?? lv.cubes };
	s.slots[si] = t;
	return t;
}

export function road(s: GameState, a: string, b: string, owner: number): void {
	s.links[linkId(a, b)] = owner;
}

// Move a player's mat so the next tile of `type` is the given level.
export function matTo(s: GameState, p: number, type: number, level: number): void {
	const idx = (MAT[type] ?? []).findIndex((x) => x.level === level);
	(s.players[p] as { mat: number[] }).mat[type] = idx;
}

export function isLegal(s: GameState, pred: (st: Step) => boolean): boolean {
	return legalSteps(s).some(pred);
}

export function tryStep(s: GameState, step: Step): boolean {
	try {
		applyStep(s, step);
		return true;
	} catch {
		return false;
	}
}

export function slotLoc(si: number): number {
	return (SLOTS[si] as { loc: number }).loc;
}

// Give every player only the cards needed to pass through the rest of the era quickly.
export function passTurn(s: GameState): void {
	const p = toMove(s);
	const card = (s.players[p] as { hand: number[] }).hand[0];
	if (card === undefined) {
		throw new Error("no card to pass with");
	}
	applyStep(s, { a: "pass", card });
}
