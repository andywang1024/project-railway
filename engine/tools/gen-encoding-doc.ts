// Writes ai/docs/动作编码.md from the live encoding tables: node tools/gen-encoding-doc.ts
import { writeFileSync } from "node:fs";
import { CARDS, INDUSTRY_IDS, LINKS, LOC_IDS, MERCHANT_SLOTS, SLOTS } from "../src/data.ts";
import { ACTION_VERSION, BUILD_TARGETS, CARD_CLASS_SIGS, LAYER_NAMES, LAYER_SIZES, STEP_TYPES } from "../src/encoding.ts";
import { OBS_NAMES, OBS_SIZE, OBS_VERSION, obsLayoutHash } from "../src/observation.ts";

const IND_ZH = ["棉纺", "煤矿", "铁厂", "制造业", "陶瓷", "酒厂"];
const slotName = (si: number) => {
	const sd = SLOTS[si]!;
	return `${LOC_IDS[sd.loc]}#${sd.idx + 1}`;
};
const classLabel = (sig: number) => {
	const c = CARDS.find((x) => x.sig === sig)!;
	if (c.kind === 0) return `地点卡 ${LOC_IDS[c.loc]}`;
	if (c.kind === 1) return `产业卡 ${INDUSTRY_IDS.filter((_, t) => (c.mask >> t) & 1).map((x) => IND_ZH[INDUSTRY_IDS.indexOf(x)]).join("/")}`;
	return c.kind === 2 ? "万能地点卡" : "万能产业卡";
};
const lines: string[] = [];
const table = (head: string[], rows: (string | number)[][]) => {
	lines.push(`| ${head.join(" | ")} |`, `|${head.map(() => "---").join("|")}|`);
	for (const r of rows) lines.push(`| ${r.join(" | ")} |`);
	lines.push("");
};

lines.push(
	"# 动作编码与观测编码",
	"",
	`本文件由 \`engine/tools/gen-encoding-doc.ts\` 根据代码生成，请勿手改。动作编码版本 ACTION_VERSION = ${ACTION_VERSION}；观测编码版本 OBS_VERSION = ${OBS_VERSION}，布局指纹 \`${obsLayoutHash()}\`（写进训练数据和权重文件，加载时必须一致）。`,
	"",
	"## 1. 分层动作",
	"",
	"引擎里的一步（`Step`）拆成几个依次做出的选择（token），每个选择属于一层，每层的选项数固定。策略网络每层一个固定长度的输出头，搜索树每个选择一个节点，不合法的选项用掩码去掉。",
	"",
	"| 动作 | 依次选择的层 |",
	"|---|---|",
	"| build 建造 | 类型 → 牌 → 建造目标 |",
	"| link 建连线（铁路时代建完第一段后可选第二段） | 类型 → 牌 → 连线 |",
	"| develop 开发 | 类型 → 牌 → 产业 |",
	"| sell 出售 | 类型 → 牌 → 槽位 → 商人 |",
	"| loan 贷款 / pass 跳过 | 类型 → 牌 |",
	"| scout 侦察 | 类型 → 牌 → 牌 → 牌（三张牌的类别按编号从小到大，避免同一组合出现多种顺序） |",
	"| link2 第二段铁路 | 类型 → 连线 |",
	"| develop2 第二块开发 | 类型 → 产业 |",
	"| sell2 继续出售 | 类型 → 槽位 → 商人 |",
	"| freeDev 格洛斯特免费开发 | 类型 → 产业 |",
	"| shortSell 付不起收入时卖板子 | 类型 → 槽位 |",
	"| stop 结束当前复合动作 | 类型 |",
	"",
	"**资源来源**（煤、铁、啤酒从哪块板子取）不编码，一律用引擎的默认选择：按裁定 3 的最近煤矿，距离相同或铁厂、酒厂可选时，先用自己的板子，再按槽位编号从小到大。引擎已经支持显式指定来源（测试计划 T4 验证过），如果以后发现这类选择对胜负有影响，可以再加一层。",
	"",
	"**等价合并**：同一类的牌（例如两张伯明翰地点卡）只出现一次；卖货时不喝商人啤酒，同一城市的几个商人格算一个选项；喝商人啤酒时，按\"城市 + 商人板块\"区分。",
	"",
	"### 层的大小",
	"",
);
table(["层编号", "名称", "选项数"], LAYER_NAMES.map((n, i) => [i, n, LAYER_SIZES[i]!]));
lines.push("### 层 0：动作类型", "");
table(["编号", "类型"], STEP_TYPES.map((t, i) => [i, t]));
lines.push("### 层 1：牌的类别", "");
table(["编号", "类别"], CARD_CLASS_SIGS.map((sig, i) => [i, classLabel(sig)]));
lines.push("### 层 2：建造目标（槽位 × 产业）", "");
table(["编号", "槽位", "产业"], BUILD_TARGETS.map((b, i) => [i, slotName(b.slot), IND_ZH[b.ind]!]));
lines.push("### 层 3：连线", "");
table(["编号", "连线", "运河", "铁路"], LINKS.map((l, i) => [i, l.ends.map((e) => LOC_IDS[e]).join(" – "), l.canal ? "✓" : "", l.rail ? "✓" : ""]));
lines.push("### 层 4：产业", "");
table(["编号", "产业"], IND_ZH.map((n, i) => [i, n]));
lines.push("### 层 5：槽位", "");
table(["编号", "槽位", "可建产业"], SLOTS.map((sd, i) => [i, slotName(i), sd.types.map((t) => IND_ZH[t]).join("/")]));
lines.push("### 层 6：商人（商人格 × 是否喝商人啤酒）", "");
table(
	["编号", "商人格", "喝商人啤酒"],
	MERCHANT_SLOTS.flatMap((m, i) => [
		[i * 2, `${LOC_IDS[m.loc]} 第 ${MERCHANT_SLOTS.slice(0, i).filter((x) => x.loc === m.loc).length + 1} 格`, "否"],
		[i * 2 + 1, `${LOC_IDS[m.loc]} 第 ${MERCHANT_SLOTS.slice(0, i).filter((x) => x.loc === m.loc).length + 1} 格`, "是"],
	]),
);

lines.push(
	"## 2. 观测编码",
	"",
	`定长 ${OBS_SIZE} 维向量，只包含该玩家看得到的信息。座位以\"自己\"为 0 号，按座位顺序轮换（seat1 是自己的下家），所以一份网络适用所有座位；不足 4 人时空座位全填 0。`,
	"",
	"不包含：对手手牌（只给张数）、牌堆顺序、开局面朝下放进弃牌堆的牌、随机数状态。牌的信息只给：自己的手牌、所有公开弃牌、以及\"未知牌池\"（整副牌减去自己手牌和公开弃牌）各类别的张数。",
	"",
	"测试（`engine/src/observation.spec.ts`）保证：把对手手牌、牌堆、面朝下弃牌、随机数状态全部重新抽取后，观测向量逐位相同，合法动作也完全相同。",
	"",
	"### 分组",
	"",
);
const groups = new Map<string, number>();
for (const n of OBS_NAMES) {
	const g = n.replace(/\d+/g, "#").replace(/[.=].*$/, "");
	groups.set(g, (groups.get(g) ?? 0) + 1);
}
table(["分组", "维数"], [...groups].map(([g, k]) => [g, k]));
lines.push("### 全部特征（按顺序）", "", "```");
OBS_NAMES.forEach((n, i) => lines.push(`${String(i).padStart(4)} ${n}`));
lines.push("```", "");

writeFileSync(new URL("../../ai/docs/动作编码.md", import.meta.url), lines.join("\n"));
console.log(`wrote ${lines.length} lines`);
