import { netFor } from "./agents.ts";
import { forward } from "../src/ai/net.ts";
import { azSearch, AZ_DEFAULTS } from "../src/ai/az.ts";
import { applyStep, legalSteps, newGame, toMove, type GameState } from "../src/game.ts";
import { encodeObservation } from "../src/observation.ts";
import { seedRng } from "../src/rng.ts";
const net = netFor("../ai/runs/_random.json");
let calls = 0, ms = 0;
const ev = (s: GameState) => { const t = performance.now(); const o = encodeObservation(s, toMove(s)); const out = forward(net, o); ms += performance.now() - t; calls++; return { policy: out.policy, value: [0.25, 0.25, 0.25, 0.25] }; };
const s = newGame(4, 7); const rng = seedRng(3);
let dec = 0; const t = performance.now();
while (!s.over && dec < 30) { const l = legalSteps(s); applyStep(s, l.length === 1 ? l[0]! : azSearch(s, ev, { ...AZ_DEFAULTS, sims: 200 }, rng).step); dec++; }
const tot = performance.now() - t;
console.log({ msPerDecision: (tot / dec).toFixed(1), evalsPerDecision: (calls / dec).toFixed(1), msPerEval: (ms / calls).toFixed(3), otherMsPerDecision: ((tot - ms) / dec).toFixed(1) });
