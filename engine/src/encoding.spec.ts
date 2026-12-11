import assert from "node:assert/strict";
import { test } from "node:test";
import { CARDS } from "./data.ts";
import {
	BUILD_TARGETS,
	CARD_CLASS_SIGS,
	LAYER_SIZES,
	STEP_TYPES,
	cardClass,
	decisionTree,
	decodeTokens,
	nodeMask,
	stepTokens,
} from "./encoding.ts";
import { type GameState, applyStep, legalSteps, newGame } from "./game.ts";
import { pickByPolicy, seedPolicy } from "./random-play.ts";
import { seedRng } from "./rng.ts";

function positions(games: number, every: number): GameState[] {
	const out: GameState[] = [];
	for (let g = 0; g < games; g++) {
		const s = newGame(2 + (g % 3), 40000 + g);
		const rng = seedRng(g);
		let i = 0;
		while (!s.over) {
			if (i++ % every === 0) {
				out.push(structuredClone(s));
			}
			applyStep(s, pickByPolicy(s, legalSteps(s), rng, seedPolicy(g)));
		}
	}
	return out;
}

test("fixed layer sizes", () => {
	assert.equal(STEP_TYPES.length, 13);
	assert.equal(CARD_CLASS_SIGS.length, 27, "20 towns + 5 industry cards + 2 wilds");
	assert.equal(BUILD_TARGETS.length, 76);
	assert.deepEqual(LAYER_SIZES, [13, 27, 76, 39, 6, 49, 18]);
	// interchangeable cards share a class, different cards do not
	CARDS.forEach((a, i) => {
		CARDS.forEach((b, j) => {
			assert.equal(cardClass(i) === cardClass(j), a.sig === b.sig);
		});
	});
});

test("encode/decode round trip on every legal step of many positions; no two steps share tokens", () => {
	const seen = new Set<string>();
	let steps = 0;
	for (const s of positions(60, 3)) {
		const legal = legalSteps(s);
		const root = decisionTree(legal); // throws if two legal steps collide
		for (const st of legal) {
			const tokens = stepTokens(st);
			for (const tk of tokens) {
				assert.ok(tk.index >= 0 && tk.index < (LAYER_SIZES[tk.layer] as number), JSON.stringify(st));
			}
			assert.equal(decodeTokens(root, tokens), st);
			seen.add(st.a);
			steps++;
		}
		// masks: the root offers exactly the legal step types
		const types = new Set(legal.map((st) => STEP_TYPES.indexOf(st.a)));
		nodeMask(root).forEach((m, i) => assert.equal(m, types.has(i)));
	}
	assert.ok(steps > 100000, `${steps} steps checked`);
	for (const a of STEP_TYPES) {
		assert.ok(seen.has(a), `step type ${a} never seen`);
	}
});

test("illegal or incomplete token sequences are rejected", () => {
	const s = newGame(4, 1);
	const root = decisionTree(legalSteps(s));
	assert.throws(() => decodeTokens(root, [{ layer: 0, index: STEP_TYPES.indexOf("stop") }]));
	assert.throws(() => decodeTokens(root, [{ layer: 0, index: 0 }]), "build without card and target");
	assert.throws(() => decodeTokens(root, [{ layer: 1, index: 0 }]), "wrong layer");
});
