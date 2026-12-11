# Project Railway

从零训练的 4 人局《工业革命：伯明翰》（Brass: Birmingham）AI：自己写的规则引擎（TypeScript + Rust）、AlphaZero 式自对弈训练（PyTorch），以及一路上做过的几十个实验和复盘。

An AlphaZero-style AI for the 4-player board game Brass: Birmingham, trained from scratch by self-play on a home PC: rules engines in TypeScript and Rust, training in PyTorch, plus the write-ups of every experiment (in Chinese).

> **非官方项目。** 本项目与 Roxley Games 及该游戏的设计者、各地发行商没有任何关联，也未获其认可。「Brass: Birmingham」「工业革命：伯明翰」等名称和商标归各自所有者。仓库里只有代码和文档，**不包含**任何官方美术、规则书或其他游戏素材。想玩这个游戏，请支持正版。
>
> **Unofficial fan project**, not affiliated with or endorsed by Roxley Games or the game's designers and publishers. All names and trademarks belong to their owners. This repository contains code and documentation only: no official artwork, rulebook text or other game materials.

## 先看这个

- [`ai/docs/训练方法总结-分享版.md`](ai/docs/训练方法总结-分享版.md)：整个项目的方法、踩过的坑和复盘，适合第一次来的读者。
- [`ai/docs/全部实验清单-2026-11-13.md`](ai/docs/全部实验清单-2026-11-13.md)、[`ai/docs/训练改进计划.md`](ai/docs/训练改进计划.md)：每个实验的设置、结果和结论（包括失败的）。
- 失败的实验代码没有留在主线里，而是存成补丁放在 `ai/docs/*.patch`，需要时 `git apply`。

## 目录

| 目录 | 内容 |
|------|------|
| `engine/` | TypeScript 规则引擎（2–4 人），纯 JSON 状态、带种子的随机数、每一步先校验再修改；单元测试、模糊测试、对战场 `arena`、自对弈工具 |
| `engine-rs/` | Rust 版规则引擎和自对弈，与 TS 引擎逐字节一致（`parity.sh`），快约 6 倍 |
| `ai/` | PyTorch 网络（MLP 与实体 Transformer）、训练循环 `loop.py`、GPU 批量推理服务、启动脚本 |
| `ai/diag/` | 诊断与评测脚本（价值校准、配对检验、测试集打分等） |
| `ai/docs/` | 规则裁定、动作编码、测试计划、各阶段报告、实验记录和补丁 |
| `engine/wasm-net/` | 实体 Transformer 编码层的 WebAssembly 版（Rust + SIMD），浏览器里推理用，配合 `engine/src/ai/entity.ts` |
| `weights/` | 训练好的网络（见下文） |

## 快速开始

需要 Node.js 24+、Rust（stable）、Python 3.13 + PyTorch（CUDA 版）+ NumPy。

```bash
# 规则引擎
cd engine
npm install
npm test                       # 单元测试
node tools/fuzz.ts --quick     # 1 万局随机对局，每一步都审计

# Rust 引擎和对照测试
cd ../engine-rs
cargo build --release
bash parity.sh                 # 每行都应为 SAME / IDENTICAL

# 训练（详见 ai/loop.py 开头的说明和 ai/start-*.ps1）
cd ../ai
python loop.py --help
```

训练产物（`ai/runs/`）不放在仓库里。

## 训练好的网络

| 文件 | 结构 | 说明 |
|------|------|------|
| `weights/main-E-it250.json` | 实体 Transformer（d128 × 4 层） | 最强的一版：它的起点 E4 对打 it1266 已显著占优，之后又逐段变强 |
| `weights/main-EFD-it1266.json` | 残差 MLP（512 × 4） | MLP 主线的最后一版 |

两个都是 4 人局网络，完全由自对弈训练得到，训练时的搜索设置是 PUCT c = 0.5、分差系数 score = 0.3。

```bash
# MLP 网络可以直接在 TS 对战场里用，例如对阵启发式 AI：
cd engine
node tools/arena.ts --candidate "az:w=../weights/main-EFD-it1266.json,sims=200,c=0.5,score=0.3" --opponents heuristic --games 100
```

实体 Transformer 在 Python 端用 `ai/net.py` 的 `load()` 加载（自动识别格式），自对弈和对战走 `ai/infer_server.py` 的 GPU 推理；浏览器端用 `engine/src/ai/entity.ts` + `engine/wasm-net`。

## 许可证

代码和文档以 [MIT](LICENSE) 许可证发布。许可证只覆盖本仓库的原创内容，不授予任何关于游戏本身名称、商标或美术的权利。
