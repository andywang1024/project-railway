// Mutation testing: break one rule at a time in a copy of the engine and check that
// the unit tests, the audited fuzz run and the consistency check notice.
// Usage: node tools/mutate.ts [--only name] [--parallel 12]
// Copies live in ../engine-mut-<n>/ (siblings, so relative data paths still work)
// and are removed afterwards. Results: out/mutation.json

import { spawn } from "node:child_process";
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

interface Mutation {
	name: string;
	file: string;
	find: string;
	replace: string;
}

const G = "src/game.ts";
const D = "src/data.ts";

const MUTATIONS: Mutation[] = [
	// resources
	{ name: "coal: any connected mine counts as nearest", file: G, find: "if (dist[(SLOTS[si] as { loc: number }).loc] === best) {", replace: "if ((dist[(SLOTS[si] as { loc: number }).loc] as number) >= 0) {" },
	{ name: "coal: market without merchant connection", file: G, find: "\t\t\tif (!merchantReachable(dist)) {\n\t\t\t\treturn null;\n\t\t\t}", replace: "" },
	{ name: "coal: empty market price 7", file: D, find: "export const COAL_EMPTY_PRICE = 8;", replace: "export const COAL_EMPTY_PRICE = 7;" },
	{ name: "coal: market price off by one", file: G, find: "(COAL_PRICES[COAL_PRICES.length - marketCount] as number)", replace: "(COAL_PRICES[Math.min(13, COAL_PRICES.length - marketCount + 1)] as number)" },
	{ name: "iron: market before iron works", file: G, find: "\t\tif (works.length > 0) {", replace: "\t\tif (false && works.length > 0) {" },
	{ name: "iron: empty market price 5", file: D, find: "export const IRON_EMPTY_PRICE = 6;", replace: "export const IRON_EMPTY_PRICE = 5;" },
	{ name: "beer: opponent brewery without connection", file: G, find: "if (t.owner === p || comp[(SLOTS[si] as { loc: number }).loc] === comp[loc]) {", replace: "if (true) {" },
	{ name: "beer: own brewery needs connection", file: G, find: "if (t.owner === p || comp[(SLOTS[si] as { loc: number }).loc] === comp[loc]) {", replace: "if (comp[(SLOTS[si] as { loc: number }).loc] === comp[loc]) {" },
	{ name: "market: new mine sells without merchant", file: G, find: "\t\t\t\tif (merchantReachable(distances(s, [(SLOTS[step.slot] as { loc: number }).loc]))) {", replace: "\t\t\t\tif (true) {" },
	{ name: "market: sale price off by one", file: G, find: "gained += prices[prices.length - count - 1] as number;", replace: "gained += prices[Math.min(prices.length - 1, prices.length - count)] as number;" },
	{ name: "market: emptied tile does not flip", file: G, find: "\t(s.players[p] as Player).money += gained;\n\tif (t.cubes === 0) {\n\t\tflip(s, t);\n\t}", replace: "\t(s.players[p] as Player).money += gained;" },
	{ name: "brewery: canal/rail beer swapped", file: G, find: "(s.era === RAIL ? 2 : 1)", replace: "(s.era === RAIL ? 1 : 2)" },
	// links
	// (dropping "the new link counts as connected" is an equivalent mutant: the distance is
	// already measured from both ends, so the new link itself never changes the result)
	{ name: "rail: coal distance from one end only", file: G, find: "const coal = planCoal(s, p, ld.ends, 1, coalChoice, new Map());", replace: "const coal = planCoal(s, p, [ld.ends[0] as number], 1, coalChoice, new Map());" },
	{ name: "rail: double link needs no beer", file: G, find: "const beer = coal ? planBeer(s, p, ld.ends[0] as number, components(s), 1, beerChoice, taken) : null;", replace: "const beer = coal ? [] : null;" },
	{ name: "rail: double link £1 cheaper", file: G, find: "const total = DOUBLE_RAIL_COST - RAIL_COST + coal.cost;", replace: "const total = DOUBLE_RAIL_COST - RAIL_COST - 1 + coal.cost;" },
	{ name: "canal: costs 2", file: D, find: "export const CANAL_COST = 3;", replace: "export const CANAL_COST = 2;" },
	{ name: "link: no adjacency needed", file: G, find: "\tif (!linkAdjacent(s, p, link) && hasPresence(s, p)) {\n\t\treturn null;\n\t}", replace: "" },
	{ name: "link: second rail no adjacency", file: G, find: "\tif (!linkAdjacent(s, p, link)) {\n\t\treturn null;\n\t}\n\ts.links[link] = p;\n\tconst taken", replace: "\ts.links[link] = p;\n\tconst taken" },
	{ name: "link: tiles never run out", file: D, find: "export const LINK_TILES = 14;", replace: "export const LINK_TILES = 99;" },
	// build
	{ name: "build: canal allows two tiles per town", file: G, find: "\t\t\tif (other !== slot && s.slots[other]?.owner === p) {\n\t\t\t\treturn null;\n\t\t\t}", replace: "" },
	{ name: "build: no single-icon preference", file: G, find: "if (other !== slot && !s.slots[other] && od.types.length === 1 && od.types[0] === ind) {", replace: "if (false) {" },
	{ name: "build: overbuild opponent's any industry", file: G, find: "\t\t\tif (ind !== COAL && ind !== IRON) {\n\t\t\t\treturn null;\n\t\t\t}", replace: "" },
	{ name: "build: overbuild opponent without depletion", file: G, find: "\t\t\tif (!resourceDepleted(s, ind)) {", replace: "\t\t\tif (false) {" },
	{ name: "build: overbuild with the same level", file: G, find: "tile.level <= existing.level", replace: "tile.level < existing.level" },
	{ name: "build: no era restriction", file: G, find: "\tif (s.era === CANAL ? !tile.canal : !tile.rail) {\n\t\treturn null;\n\t}", replace: "" },
	{ name: "build: industry card ignores network", file: G, find: "\t\t\treturn ((c.mask >> ind) & 1) === 1 && netOk;", replace: "\t\t\treturn ((c.mask >> ind) & 1) === 1;" },
	{ name: "build: wild location on a farm", file: G, find: "\t\t\t// ruling 9: never a farm brewery\n\t\t\treturn isCityLoc(loc);", replace: "\t\t\treturn true;" },
	{ name: "build: cost ignores money", file: G, find: "\tif (total > (s.players[p] as Player).money) {\n\t\treturn null;\n\t}\n\treturn { tile, coal, iron, total };", replace: "\treturn { tile, coal, iron, total };" },
	// develop
	{ name: "develop: lightbulb developable", file: G, find: "\tif (!tile || !tile.dev) {\n\t\treturn null;\n\t}\n\tconst iron = planIron(s, p, 1, ironChoice, new Map());", replace: "\tif (!tile) {\n\t\treturn null;\n\t}\n\tconst iron = planIron(s, p, 1, ironChoice, new Map());" },
	{ name: "develop: market iron free", file: G, find: "\t\t\tspend(s, p, iron.cost);\n\t\t\tconsumeIron(s, iron.src);\n\t\t\tplayer.mat[step.ind] = (player.mat[step.ind] as number) + 1;\n\t\t\ts.pending = { k: \"dev2\" };", replace: "\t\t\tconsumeIron(s, iron.src);\n\t\t\tplayer.mat[step.ind] = (player.mat[step.ind] as number) + 1;\n\t\t\ts.pending = { k: \"dev2\" };" },
	// sell
	{ name: "sell: merchant type not checked", file: G, find: "if (mt === undefined || mt <= 0 || ((mt >> t.type) & 1) === 0) {", replace: "if (mt === undefined || mt <= 0) {" },
	{ name: "sell: merchant connection not checked", file: G, find: "\tif (comp[(MERCHANT_SLOTS[merchant] as { loc: number }).loc] !== comp[loc]) {\n\t\treturn null;\n\t}", replace: "" },
	{ name: "sell: beer requirement ignored", file: G, find: "\tconst need = tileLevel(t).beer;\n\tif (mbeer", replace: "\tconst need = 0;\n\tif (mbeer" },
	{ name: "sell: merchant barrel not used up", file: G, find: "\t\ts.merchBeer[merchant] = false;\n", replace: "" },
	{ name: "bonus: Nottingham 4", file: D, find: "{ slots: 2, minPlayers: 4, bonus: BONUS_VP, amount: 3 },", replace: "{ slots: 2, minPlayers: 4, bonus: BONUS_VP, amount: 4 }," },
	{ name: "bonus: Oxford in levels", file: G, find: "player.incomeSpace = Math.min(MAX_INCOME_SPACE, player.incomeSpace + m.amount);", replace: "player.incomeSpace = Math.min(MAX_INCOME_SPACE, player.incomeSpace + m.amount * 2);" },
	{ name: "bonus: Gloucester may be skipped", file: G, find: "\t\tif (pending.k === \"freeDev\") {\n\t\t\tfail(step);\n\t\t}", replace: "" },
	// income, loans, rounds
	{ name: "flip: income +1", file: G, find: "player.incomeSpace = Math.min(MAX_INCOME_SPACE, player.incomeSpace + tileLevel(t).income);", replace: "player.incomeSpace = Math.min(MAX_INCOME_SPACE, player.incomeSpace + tileLevel(t).income + 1);" },
	{ name: "loan: drops 2 levels", file: D, find: "export const LOAN_LEVELS = 3;", replace: "export const LOAN_LEVELS = 2;" },
	{ name: "loan: cannot reach exactly -10", file: G, find: "return playerIncomeLevel(s, p) - LOAN_LEVELS >= MIN_INCOME_LEVEL;", replace: "return playerIncomeLevel(s, p) - LOAN_LEVELS > MIN_INCOME_LEVEL;" },
	{ name: "turn order: most spent first", file: G, find: "s.order.sort((a, b) => (s.players[a] as Player).spent - (s.players[b] as Player).spent);", replace: "s.order.sort((a, b) => (s.players[b] as Player).spent - (s.players[a] as Player).spent);" },
	{ name: "round 1: two actions", file: G, find: "return s.firstRound ? 1 : 2;", replace: "return 2;" },
	{ name: "income: also after the last round", file: G, find: "\tif (!finalRound) {\n\t\tfor (const p of s.order) {", replace: "\tif (true) {\n\t\tfor (const p of s.order) {" },
	{ name: "shortfall: half cost rounded up", file: G, find: "player.money += Math.floor(tileLevel(t).cost / 2);", replace: "player.money += Math.ceil(tileLevel(t).cost / 2);" },
	{ name: "shortfall: VP may go negative", file: G, find: "\t\t\t\tplayer.vp = Math.max(0, player.vp + player.money);", replace: "\t\t\t\tplayer.vp = player.vp + player.money;" },
	{ name: "hand: refill to 7", file: D, find: "export const HAND_SIZE = 8;", replace: "export const HAND_SIZE = 7;" },
	{ name: "setup: no face-down discard", file: G, find: "\t\tconst c = s.deck.pop();\n\t\tif (c !== undefined) {\n\t\t\tp.discard.push(c);\n\t\t}", replace: "" },
	{ name: "scout: allowed while holding a wild", file: G, find: "\t\t!hand.includes(WILD_LOC_CARD) &&\n", replace: "" },
	// era end
	{ name: "canal end: level-1 tiles stay", file: G, find: "\t\tif (s.slots[si]?.level === 1) {", replace: "\t\tif (s.slots[si]?.level === 0) {" },
	{ name: "canal end: merchant beer not refilled", file: G, find: "\t\ts.merchBeer[m] = (s.merchTiles[m] as number) > 0;", replace: "" },
	{ name: "scoring: unflipped tiles count for links", file: G, find: "\t\t\tif (t && t.flipped) {\n\t\t\t\tlocLink[loc]", replace: "\t\t\tif (t) {\n\t\t\t\tlocLink[loc]" },
	{ name: "scoring: merchant end worth 1", file: G, find: "\t\t\tlocLink[loc] = 2;", replace: "\t\t\tlocLink[loc] = 1;" },
	{ name: "tie-break: income ignored", file: G, find: "return kb[0] - ka[0] || kb[1] - ka[1] || kb[2] - ka[2];", replace: "return kb[0] - ka[0] || kb[2] - ka[2];" },
	// engine plumbing
	{ name: "legalSteps: pottery develop never listed", file: G, find: "\tfor (const ind of developableTypes(s, p)) {\n\t\tif (developCore(s, p, ind)) {\n\t\t\tfor (const c of cards) {", replace: "\tfor (const ind of developableTypes(s, p).filter((i) => i !== 4)) {\n\t\tif (developCore(s, p, ind)) {\n\t\t\tfor (const c of cards) {" },
	{ name: "legalSteps: sell targets merged too eagerly", file: G, find: "\treturn mbeer ? `${loc}|${s.merchTiles[merchant]}|beer` : `${loc}`;", replace: "\treturn mbeer ? `${loc}|beer` : `${loc}`;" },
	{ name: "clone: mat shared with the original", file: G, find: "\t\t\tmat: p.mat.slice(),", replace: "\t\t\tmat: p.mat," },
	{ name: "apply: card discarded before the check", file: G, find: "\t\tcase \"pass\": {\n\t\t\tif (!player.hand.includes(step.card)) {\n\t\t\t\tfail(step);\n\t\t\t}\n\t\t\tdiscardCard(s, p, step.card);", replace: "\t\tcase \"pass\": {\n\t\t\tdiscardCard(s, p, step.card);\n\t\t\tif (!player.hand.includes(step.card) && step.card > 999) {\n\t\t\t\tfail(step);\n\t\t\t}" },
];

function run(cmd: string, args: string[], cwd: string): Promise<{ code: number; out: string }> {
	return new Promise((resolve) => {
		const child = spawn(cmd, args, { cwd, shell: false });
		let out = "";
		child.stdout.on("data", (d) => (out += d));
		child.stderr.on("data", (d) => (out += d));
		const timer = setTimeout(() => child.kill(), 240_000);
		child.on("close", (code) => {
			clearTimeout(timer);
			resolve({ code: code ?? 1, out });
		});
	});
}

interface Result {
	name: string;
	unit: boolean;
	audit: boolean;
	consistency: boolean;
	detail: string;
}

async function test(i: number, m: Mutation): Promise<Result> {
	const dir = new URL(`../../engine-mut-${i}/`, import.meta.url);
	rmSync(dir, { recursive: true, force: true });
	mkdirSync(dir, { recursive: true });
	cpSync(new URL("../src/", import.meta.url), new URL("src/", dir), { recursive: true });
	cpSync(new URL("../tools/", import.meta.url), new URL("tools/", dir), { recursive: true });
	const file = new URL(m.file, dir);
	const text = readFileSync(file, "utf8");
	const count = text.split(m.find).length - 1;
	if (count !== 1) {
		rmSync(dir, { recursive: true, force: true });
		return { name: m.name, unit: false, audit: false, consistency: false, detail: `pattern found ${count} times` };
	}
	writeFileSync(file, text.replace(m.find, m.replace));
	const cwd = fileURLToPath(dir);
	const unit = await run(process.execPath, ["--test", "src/*.spec.ts"], cwd);
	const audit = await run(process.execPath, ["tools/audit-run.ts", "120", "7000", "4"], cwd);
	const cons = await run(process.execPath, ["tools/consistency-run.ts", "12", "8000", "4", "9"], cwd);
	rmSync(dir, { recursive: true, force: true });
	const problems = (out: string) => {
		const mt = /distinct problems (\d+)/.exec(out);
		return mt ? Number(mt[1]) > 0 : true;
	};
	const failLine = /✖ ([^\n(]+)/.exec(unit.out)?.[1]?.trim() ?? "";
	const auditLine = audit.out.split("\n")[1]?.slice(0, 140) ?? "";
	return {
		name: m.name,
		unit: unit.code !== 0,
		audit: audit.code !== 0 || problems(audit.out),
		consistency: cons.code !== 0 || problems(cons.out),
		detail: failLine ? `unit: ${failLine}` : auditLine,
	};
}

const { values } = parseArgs({ options: { only: { type: "string" }, parallel: { type: "string", default: "12" } } });
const list = values.only ? MUTATIONS.filter((m) => m.name.includes(values.only as string)) : MUTATIONS;
const results: Result[] = new Array(list.length);
let next = 0;
await Promise.all(
	Array.from({ length: Number(values.parallel) }, async () => {
		while (next < list.length) {
			const i = next++;
			results[i] = await test(i, list[i] as Mutation);
			const r = results[i] as Result;
			const caught = r.unit || r.audit || r.consistency;
			console.log(`${caught ? "caught " : "SURVIVED"}  unit:${r.unit ? "x" : "-"} audit:${r.audit ? "x" : "-"} cons:${r.consistency ? "x" : "-"}  ${r.name}${caught ? "" : `  (${r.detail})`}`);
		}
	}),
);
mkdirSync(new URL("../out/", import.meta.url), { recursive: true });
writeFileSync(new URL("../out/mutation.json", import.meta.url), JSON.stringify(results, null, 1));
const caught = results.filter((r) => r.unit || r.audit || r.consistency).length;
console.log(`\n${caught} / ${results.length} mutations caught; unit ${results.filter((r) => r.unit).length}, audit ${results.filter((r) => r.audit).length}, consistency ${results.filter((r) => r.consistency).length}`);
