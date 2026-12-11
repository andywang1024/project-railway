import assert from "node:assert/strict";
import { test } from "node:test";
import { tileOf } from "../data.ts";
import { type GameState, applyStep, legalSteps, newGame } from "../game.ts";
import { pickByPolicy, seedPolicy } from "../random-play.ts";
import { seedRng } from "../rng.ts";
import { AZ_DEFAULTS, azSearch, netEvaluator } from "./az.ts";
import { randomNet } from "./net.ts";
import { INDUSTRY_SPEC_NAMES, bonusVp, parseBonusTypes, styledResult } from "./style.ts";

function finished(g: number): GameState {
	const s = newGame(4, 61000 + g);
	const rng = seedRng(g);
	while (!s.over) {
		applyStep(s, pickByPolicy(s, legalSteps(s), rng, seedPolicy(g)));
	}
	return s;
}

const games = Array.from({ length: 6 }, (_, g) => finished(g));

test("bonus industries parse to a bit mask", () => {
	assert.equal(parseBonusTypes("cotton"), 1);
	assert.equal(parseBonusTypes("brewery.cotton"), (1 << 5) | 1);
	assert.equal(parseBonusTypes(INDUSTRY_SPEC_NAMES.join(".")), 63);
	assert.throws(() => parseBonusTypes("beer"));
});

test("bonus VP counts flipped tiles of the bonus industries on the final board", () => {
	for (const s of games) {
		const all = bonusVp(s, 63);
		const want = new Array<number>(4).fill(0);
		for (const t of s.slots) {
			if (t && t.flipped) {
				want[t.owner] = (want[t.owner] as number) + tileOf(t.type, t.level).vp;
			}
		}
		assert.deepEqual(all, want);
		// the parts add up
		const parts = INDUSTRY_SPEC_NAMES.map((_, i) => bonusVp(s, 1 << i));
		assert.deepEqual(parts.reduce((a, p) => a.map((x, q) => x + (p[q] as number))), all);
	}
});

test("without weight the styled result is the real one", () => {
	for (const s of games) {
		const r = styledResult(s, { types: 63, w: 0 });
		assert.deepEqual(r.vp, s.result?.vp);
		assert.deepEqual(r.shares, s.result?.shares);
	}
});

test("a large weight makes the seat with the most bonus VP win", () => {
	for (const s of games) {
		const extra = bonusVp(s, 63);
		const best = Math.max(...extra);
		if (extra.filter((x) => x === best).length > 1) {
			continue;
		}
		const r = styledResult(s, { types: 63, w: 1000 });
		assert.equal(r.shares[extra.indexOf(best)], 1);
		assert.equal(r.vp[0], (s.result?.vp[0] as number) + 1000 * (extra[0] as number));
	}
});

test("a search without bonus is unchanged by the option's absence; with one it values terminals by the variant", () => {
	const ev = netEvaluator(randomNet(32, 1, 7));
	// a position a few steps before the end, so the search reaches terminal states
	const s = newGame(4, 61999);
	const rng = seedRng(5);
	const trail: GameState[] = [];
	while (!s.over) {
		trail.push(structuredClone(s));
		applyStep(s, pickByPolicy(s, legalSteps(s), rng, seedPolicy(5)));
	}
	const late = trail[trail.length - 3] as GameState;
	const plain = azSearch(structuredClone(late), ev, { ...AZ_DEFAULTS, sims: 40 }, seedRng(9));
	const plain2 = azSearch(structuredClone(late), ev, { ...AZ_DEFAULTS, sims: 40, bonus: undefined }, seedRng(9));
	assert.deepEqual(plain, plain2);
	const zero = azSearch(structuredClone(late), ev, { ...AZ_DEFAULTS, sims: 40, bonus: { types: 63, w: 0 } }, seedRng(9));
	assert.deepEqual(zero, plain);
	// the last decision: every step ends the game, so the root value is the visit-weighted
	// mean of the children's (styled) results
	const last = [...trail].reverse().find((t: GameState) => legalSteps(t).length > 1 && legalSteps(t).every((st) => {
		const c = structuredClone(t);
		applyStep(c, st);
		return c.over;
	}));
	assert.ok(last, "no final decision with every step terminal");
	const bonus = { types: 63, w: 3 };
	const info = azSearch(structuredClone(last as GameState), ev, { ...AZ_DEFAULTS, sims: 60, bonus }, seedRng(4));
	const want = [0, 0, 0, 0];
	const total = info.visits.reduce((a, b) => a + b, 0);
	info.steps.forEach((st, i) => {
		const c = structuredClone(last as GameState);
		applyStep(c, st);
		styledResult(c, bonus).shares.forEach((v, q) => {
			want[q] = (want[q] as number) + (v * (info.visits[i] as number)) / total;
		});
	});
	assert.ok(info.rootValue, "search returned no root value");
	info.rootValue.forEach((v, q) => assert.ok(Math.abs(v - (want[q] as number)) < 1e-9, `seat ${q}: ${v} vs ${want[q]}`));
});
