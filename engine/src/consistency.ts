// Generator/validator consistency and purity checks for the fuzzer.
//
// checkConsistency(s) enumerates a broad universe of candidate steps, tries each on a
// copy, and requires that the steps the validator accepts are exactly the steps
// legalSteps lists (up to interchangeable cards). It also checks that legalSteps does
// not mutate the state, that copies are independent, that rejected steps throw
// IllegalStep without touching the state, and that the state is plain integer JSON.

import { CARDS, LINKS, NUM_INDUSTRIES, NUM_MERCHANT_SLOTS, SLOTS } from "./data.ts";
import { type GameState, IllegalStep, type Step, applyStep, cloneState, legalSteps, merchantChoiceKey, toMove } from "./game.ts";

function sigOf(card: number): number {
	return (CARDS[card] as { sig: number }).sig;
}

// Steps that differ only by an interchangeable card, or by an equivalent merchant
// space, are the same choice.
export function stepKey(s: GameState, st: Step): string {
	const o: Record<string, unknown> = { ...st };
	if ("card" in st) {
		o.card = sigOf(st.card);
	}
	if (st.a === "sell" || st.a === "sell2") {
		o.merchant = merchantChoiceKey(s, st.merchant, st.mbeer);
	}
	if (st.a === "scout") {
		o.cards = st.cards.map(sigOf).sort((x, y) => x - y);
	}
	return JSON.stringify(o, Object.keys(o).sort());
}

function universe(s: GameState): Step[] {
	const p = toMove(s);
	const hand = s.players[p]!.hand;
	const out: Step[] = [];
	if (s.shortfall.length > 0) {
		for (let slot = 0; slot < SLOTS.length; slot++) {
			out.push({ a: "shortSell", slot });
		}
		out.push({ a: "stop" }, { a: "pass", card: hand[0] ?? 0 });
		return out;
	}
	if (s.pending) {
		out.push({ a: "stop" });
		for (let link = 0; link < LINKS.length; link++) {
			out.push({ a: "link2", link });
		}
		for (let ind = 0; ind < NUM_INDUSTRIES; ind++) {
			out.push({ a: "develop2", ind }, { a: "freeDev", ind });
		}
		for (let slot = 0; slot < SLOTS.length; slot++) {
			if (s.slots[slot]) {
				for (let m = 0; m < NUM_MERCHANT_SLOTS; m++) {
					out.push({ a: "sell2", slot, merchant: m, mbeer: true }, { a: "sell2", slot, merchant: m, mbeer: false });
				}
			}
		}
		if (hand[0] !== undefined) {
			out.push({ a: "pass", card: hand[0] }, { a: "loan", card: hand[0] });
		}
		return out;
	}
	const seen = new Set<number>();
	const cards = hand.filter((c) => {
		const k = sigOf(c);
		if (seen.has(k)) {
			return false;
		}
		seen.add(k);
		return true;
	});
	for (const card of cards) {
		SLOTS.forEach((sd, slot) => {
			for (let ind = 0; ind < NUM_INDUSTRIES; ind++) {
				// industries the space does not show are cheap rejections; keep a few
				if (sd.types.includes(ind) || (slot + ind) % 7 === 0) {
					out.push({ a: "build", card, slot, ind });
				}
			}
		});
		out.push({ a: "loan", card }, { a: "pass", card });
	}
	// targets of the other actions do not depend on which card is discarded:
	// check them with one card, and check separately that every card is offered
	const c0 = cards[0];
	if (c0 !== undefined) {
		for (let link = 0; link < LINKS.length; link++) {
			out.push({ a: "link", card: c0, link });
		}
		for (let ind = 0; ind < NUM_INDUSTRIES; ind++) {
			out.push({ a: "develop", card: c0, ind });
		}
		for (let slot = 0; slot < SLOTS.length; slot++) {
			if (s.slots[slot]) {
				for (let m = 0; m < NUM_MERCHANT_SLOTS; m++) {
					out.push({ a: "sell", card: c0, slot, merchant: m, mbeer: true }, { a: "sell", card: c0, slot, merchant: m, mbeer: false });
				}
			}
		}
	}
	for (let i = 0; i < hand.length; i++) {
		for (let j = i + 1; j < hand.length; j++) {
			for (let k = j + 1; k < hand.length; k++) {
				out.push({ a: "scout", cards: [hand[i]!, hand[j]!, hand[k]!] });
			}
		}
	}
	return out;
}

function isPlainIntegerJson(v: unknown, path: string, out: string[]): void {
	if (typeof v === "number") {
		if (!Number.isInteger(v)) {
			// result shares are the only fractions in the state
			if (!path.includes("shares")) {
				out.push(`non-integer ${path} = ${v}`);
			}
		}
	} else if (Array.isArray(v)) {
		v.forEach((x, i) => isPlainIntegerJson(x, `${path}[${i}]`, out));
	} else if (v && typeof v === "object") {
		if (Object.getPrototypeOf(v) !== Object.prototype) {
			out.push(`non-plain object at ${path}`);
		}
		for (const [k, x] of Object.entries(v)) {
			if (x === undefined) {
				out.push(`undefined at ${path}.${k}`);
			}
			isPlainIntegerJson(x, `${path}.${k}`, out);
		}
	} else if (v !== null && typeof v !== "boolean" && typeof v !== "string") {
		out.push(`unexpected ${typeof v} at ${path}`);
	}
}

export function checkConsistency(s: GameState): string[] {
	const out: string[] = [];
	const before = JSON.stringify(s);
	isPlainIntegerJson(s, "state", out);
	if (JSON.stringify(JSON.parse(before)) !== before) {
		out.push("state does not survive a JSON round trip");
	}

	const legal = legalSteps(s);
	if (JSON.stringify(s) !== before) {
		out.push("legalSteps mutated the state");
	}
	const legalKeys = new Set<string>();
	for (const st of legal) {
		const k = stepKey(s, st);
		if (legalKeys.has(k)) {
			out.push(`duplicate legal step ${k}`);
		}
		legalKeys.add(k);
	}
	if (!s.over && legal.length === 0) {
		out.push("no legal steps in a live game");
	}

	// every listed step applies, and changes the state
	for (const st of legal) {
		const c = cloneState(s);
		try {
			applyStep(c, st);
		} catch (e) {
			out.push(`listed step rejected: ${stepKey(s, st)} (${(e as Error).message})`);
			continue;
		}
		if (JSON.stringify(c) === before) {
			out.push(`listed step had no effect: ${stepKey(s, st)}`);
		}
	}

	// every accepted candidate is listed; rejected ones throw IllegalStep cleanly
	let atomicityChecks = 0;
	const acceptedTargets = new Set<string>();
	for (const st of universe(s)) {
		const c = cloneState(s);
		let ok = true;
		try {
			applyStep(c, st);
		} catch (e) {
			ok = false;
			if (!(e instanceof IllegalStep)) {
				out.push(`non-IllegalStep error for ${stepKey(s, st)}: ${(e as Error).message}`);
			} else if (atomicityChecks < 8) {
				atomicityChecks++;
				if (JSON.stringify(c) !== before) {
					out.push(`rejected step mutated the state: ${stepKey(s, st)}`);
				}
			}
		}
		const k = stepKey(s, st);
		if (ok) {
			acceptedTargets.add(k);
			if (!legalKeys.has(k)) {
				out.push(`accepted but not listed: ${k}`);
			}
		}
	}
	// the universe tries one card for link/develop/sell and only some scout trios:
	// every listed step of those kinds must match an accepted target modulo the card
	const targetOf = (st: Step) => {
		const o: Record<string, unknown> = { ...st };
		delete o.card;
		delete o.cards;
		return JSON.stringify(o, Object.keys(o).sort());
	};
	const acceptedNoCard = new Set([...acceptedTargets].map((k) => targetOf(JSON.parse(k) as Step)));
	for (const st of legal) {
		if (st.a !== "scout" && !acceptedNoCard.has(targetOf(JSON.parse(stepKey(s, st)) as Step))) {
			out.push(`listed but its target was never accepted: ${stepKey(s, st)}`);
		}
	}

	// copies are independent
	const c = cloneState(s);
	const first = legal[0];
	if (first) {
		applyStep(c, first);
	}
	if (JSON.stringify(s) !== before) {
		out.push("applying a step to a clone changed the original");
	}
	return out;
}
