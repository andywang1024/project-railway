// Where a simulation's time goes besides the network, and how sparse observations are.
import { applyStep, legalSteps, newGame, toMove } from "../src/game.ts";
import { determinize, encodeObservation } from "../src/observation.ts";
import { seedRng } from "../src/rng.ts";

const rng = seedRng(1);
let nnz = 0, cnt = 0, tDet = 0, tLeg = 0, tApp = 0, tEnc = 0;
for (let g = 0; g < 5; g++) {
	const s = newGame(4, 100 + g);
	while (!s.over) {
		const me = toMove(s);
		let t = performance.now();
		const d = determinize(s, me, rng);
		tDet += performance.now() - t;
		t = performance.now();
		const l = legalSteps(d);
		tLeg += performance.now() - t;
		t = performance.now();
		applyStep(d, l[0]!);
		tApp += performance.now() - t;
		if (!d.over) {
			t = performance.now();
			const x = encodeObservation(d, toMove(d));
			tEnc += performance.now() - t;
			for (const v of x) if (v !== 0) nnz++;
		}
		cnt++;
		const l2 = legalSteps(s);
		applyStep(s, l2[Math.floor(Math.random() * l2.length)]!);
	}
}
const f = (v: number) => (v / cnt).toFixed(4);
console.log({ samples: cnt, nnz: (nnz / cnt).toFixed(1), msDeterminize: f(tDet), msLegal: f(tLeg), msApply: f(tApp), msEncode: f(tEnc) });
