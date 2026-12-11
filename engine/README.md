# brass-engine

Headless rules engine for Brass: Birmingham (2-4 players). Plain-JSON state, seeded
randomness, every step validated before it changes anything. Unofficial fan project, not
affiliated with the game's publisher.

```
npm install
npm test                         # unit tests (node --test, no build step)
npm run tsc                      # type check
npm run build                    # compile src/ to dist/ (browser ES modules)
node tools/fuzz.ts --quick       # 10k random games, every step audited (resumable)
node tools/fuzz.ts --deep 50     # 100k games + generator/validator consistency every 50 steps
node tools/fuzz.ts --players 2   # 2- or 3-player games
node tools/mutate.ts             # break rules on purpose; check the tests notice
node tools/bench.ts              # single-thread speed
```

Checks used by the fuzzer: `src/invariants.ts` (structure), `src/audit.ts` (an
independent re-derivation of what every step must have changed), `src/consistency.ts`
(legal steps == steps the validator accepts; purity; atomicity). See
`../ai/docs/测试计划.md`.

Rules decisions are in `../ai/docs/规则裁定.md`; the M1 report is `../ai/docs/M1报告.md`.

## AI baselines (M2)

```
node tools/arena.ts --candidate heuristic --opponents random --games 400   # share ± 95% CI
node tools/arena.ts --candidate heuristic-mcts --opponents heuristic
node tools/profile-agent.ts heuristic 10                                    # what it does in self-play
node tools/gen-encoding-doc.ts                                              # rewrite ../ai/docs/动作编码.md
```

Agents: `random`, `greedy`, `heuristic[:beam=6]`, `heuristic-mcts[:sims=200,depth=12,c=0.7]`.
