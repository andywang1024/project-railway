"""AlphaZero-style training loop for 4-player Brass: Birmingham.

    iteration 0:  supervised warm-up on heuristic-mcts games (--warmup DIR)
    iteration k:  self-play with the latest network -> train on the last --window data sets
                  -> engine/PyTorch parity check -> promotion arena against the champion
                  (1 seat vs 3; promoted only if share - 95% CI > 25%), with --gate only
    every 5:      arena against heuristic-mcts (3 seats); without --gate also against the
                  fixed --anchors, which is the progress curve (self-play always uses the
                  latest network either way, so the gate only cost time)

Resumable: every step leaves its output on disk (data/itNNN/meta.json, weights/itNNN.json,
evals.jsonl, champions.jsonl) and is skipped on restart. Seeds are fixed per iteration.
Usage: python loop.py [--run runs/main] [--iters 40] [--quick]
"""

import argparse
import atexit
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import parity

AI = Path(__file__).resolve().parent
ENGINE = AI.parent / "engine"
NODE = shutil.which("node")
# Rust self-play (engine-rs, `cargo build --release`): same arguments and output as tools/selfplay.ts
RUST_SELFPLAY = AI.parent / "engine-rs" / "target" / "release" / ("selfplay.exe" if os.name == "nt" else "selfplay")


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_jsonl(path, item):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


class Runner:
    def __init__(self, run):
        self.log = run / "log.txt"
        self.full_speed = False

    def note(self, text):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
        print(line, flush=True)
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def sh(self, cmd, cwd):
        cmd = [str(c) for c in cmd]
        self.note("$ " + " ".join(cmd))
        t0 = time.time()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                errors="replace", env=env)
        if self.full_speed:
            # (a venv python.exe only launches the real interpreter, which this does not reach: only the
            # engine executables are direct children; the inference server sets itself)
            import full_speed
            full_speed.set_full_speed(proc.pid)
        stdout, stderr = proc.communicate()
        out = (stdout + stderr).replace("\r", "\n")
        tail = "\n".join(l for l in out.splitlines()[-40:] if l.strip())
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(tail + f"\n({time.time() - t0:.0f}s)\n")
        if proc.returncode != 0:
            print(tail)
            raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}")
        return out


def pfsp_probs(ps, floors, caps):
    """(1 - p)^2 over the opponents (p: the network's strength against each, 0.5 = even), then
    each probability clipped to [floor, cap] and renormalised (a few rounds, so the clips hold)."""
    raw = [(1 - p) ** 2 + 1e-9 for p in ps]
    probs = [x / sum(raw) for x in raw]
    for _ in range(20):
        probs = [min(max(x, lo), hi) for x, lo, hi in zip(probs, floors, caps)]
        total = sum(probs)
        probs = [x / total for x in probs]
    return probs


def pool_league(pool, it, run, w, data, az, r):
    """v6 opponent pool. Config (JSON):
        {"opponents": [{"name": "it133", "spec": "az:w={runs}\\v5\\weights\\it133.json,sims=200,c=0.5",
                        "minProb": 0.05, "maxProb": 1.0}, ...],
         "snapshotEvery": 10,   # this run's own iteration k*n joins the pool (0: fixed pool)
         "snapshotSims": 200, "maxSnapshots": 0,  # 0: all snapshots
         "pfsp": true, "pfspIters": 3, "pfspPrior": 20, "minProb": 0.05}
    {runs} is the folder that holds this run. With pfsp, an opponent's probability is (1 - p)^2
    normalised, p = the network's per-seat win share / (that + the opponent's per-seat share) in
    league games against it over the last pfspIters iterations (shrunk towards 0.5 by pfspPrior
    pseudo-games; 0.5 without data), clipped to
    [minProb, maxProb]; without pfsp, uniform within the same clips. Returns (specs, weights)."""
    entries = [{**o, "spec": o["spec"].replace("{runs}", str(run.parent))} for o in pool["opponents"]]
    every = pool.get("snapshotEvery", 0)
    if every:
        snaps = [i for i in range(every, it - 1) if i % every == 0]
        if pool.get("maxSnapshots"):
            snaps = snaps[-pool["maxSnapshots"] :]
        entries += [{"name": f"{run.name}-it{i:03d}", "spec": az(w(i), pool.get("snapshotSims", 200))} for i in snaps]
    # league statistics of the last iterations, per spec
    acc = {}
    for i in range(max(1, it - pool.get("pfspIters", 3)), it):
        meta = data(i) / "meta.json"
        if not meta.exists():
            continue
        for spec, s in json.loads(meta.read_text(encoding="utf-8")).get("leagueStats", {}).items():
            a = acc.setdefault(spec, [0.0, 0, 0.0, 0])
            a[0] += s["seatShare"] * s["seats"]
            a[1] += s["seats"]
            if s.get("netSeatShare") is not None:
                a[2] += s["netSeatShare"] * s["games"]
                a[3] += s["games"]
    ps = []
    for e in entries:
        a = acc.get(e["spec"])
        if not a or not a[1] or not a[3]:
            ps.append(0.5)
            continue
        opp, net = a[0] / a[1], a[2] / a[3]
        p = net / (net + opp) if net + opp > 0 else 0.5
        # shrunk towards 0.5 by pfspPrior pseudo-games, so a handful of games cannot push p to 0 or 1
        k = pool.get("pfspPrior", 20)
        ps.append((p * a[3] + 0.5 * k) / (a[3] + k))
    lo = pool.get("minProb", 0.05)
    floors = [e.get("minProb", lo) for e in entries]
    caps = [e.get("maxProb", 1.0) for e in entries]
    probs = pfsp_probs(ps if pool.get("pfsp", True) else [0.5] * len(entries), floors, caps)
    append_jsonl(run / "pool.jsonl", {"iter": it, "opponents": [{"name": e["name"], "p": round(p, 4), "prob": round(q, 4)}
                                                                 for e, p, q in zip(entries, ps, probs)]})
    r.note("pool it%d: %s" % (it, ", ".join(f"{e['name']} p={p:.2f} -> {q:.2f}" for e, p, q in zip(entries, ps, probs))))
    return [e["spec"] for e in entries], probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(AI / "runs" / "main"))
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--warmup", default=str(AI / "runs" / "warmup" / "data"))
    ap.add_argument("--warmup-epochs", type=float, default=4)
    ap.add_argument("--init-weights", help="start from these weights as iteration 0 instead of the warm-up "
                    "(e.g. after a rules change: the old self-play data is not reused)")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--full-sims", type=int, default=200)
    ap.add_argument("--fast-sims", type=int, default=50)
    ap.add_argument("--full-prob", type=float, default=0.25)
    ap.add_argument("--noise", type=float, default=10)
    ap.add_argument("--c", type=float, help="PUCT exploration constant of every network agent (engine default 1.25)")
    ap.add_argument("--score", type=float, help="score utility weight of every network agent (engine default 0)")
    ap.add_argument("--source-pick", action="store_true",
                    help="rust engine: every network agent picks iron/coal/beer sources by its value head (agent option src=1)")
    ap.add_argument("--temp-moves", type=int, default=20)
    ap.add_argument("--fast-record", type=float, default=0, help="selfplay: share of fast decisions recorded as value-only samples")
    ap.add_argument("--value-only", action="store_true", help="train.py: train value/aux on the value-only samples too")
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--prior-data", nargs="*", default=[],
                    help="older self-play data sets (same rules) that fill the window until there is enough own data")
    ap.add_argument("--league-prob", type=float, default=0.3,
                    help="share of self-play games where 1-2 seats are past champions or heuristic-mcts")
    ap.add_argument("--league-sims", type=int, default=100)
    ap.add_argument("--league-size", type=int, default=3, help="past champions in the league (besides it0)")
    ap.add_argument("--league-baseline", default="mcts:sims=100")
    ap.add_argument("--pool", help="v6: opponent pool config (JSON, see pool_league) replacing the champions + baseline league")
    ap.add_argument("--league-seats", type=int, default=0, help="selfplay: league seats per league game (0: one or two)")
    ap.add_argument("--agent-extra", default="", help="appended to the network's own self-play specs (e.g. ',bonus=brewery,bonusW=1')")
    ap.add_argument("--obs-beer", action="store_true",
                    help="v6: extended observation plus beer-economy features (layout level 2); it0 gets zero input weights")
    ap.add_argument("--obs-ext", action="store_true",
                    help="with --init-weights: give it the extended observation layout first (extend_net.py, same outputs)")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-regress", type=float, help="train.py: keep the final weights unless validation is worse by more")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--arch", choices=["mlp", "entity"], default="mlp",
                    help="train.py network: entity = entity Transformer (entity_net.py; needs --engine rust, skips the "
                         "node parity check because the inference server runs PyTorch itself)")
    ap.add_argument("--d-model", type=int, default=128, help="with --arch entity")
    ap.add_argument("--layers", type=int, default=4, help="with --arch entity")
    ap.add_argument("--heads", type=int, default=4, help="with --arch entity")
    ap.add_argument("--entity-tokens", choices=["full", "compact"], default="compact", help="with --arch entity")
    ap.add_argument("--entity-policy", choices=["pooled", "entity"], default="entity", help="with --arch entity")
    ap.add_argument("--eval-games", type=int, default=300)
    ap.add_argument("--eval-sims", type=int, default=200)
    ap.add_argument("--baseline", default="mcts:sims=200")
    ap.add_argument("--baseline-every", type=int,
                    help="without --gate: play the baseline arena only every n-th iteration (default: with every eval)")
    ap.add_argument("--gate", action="store_true", help="promotion arena against the champion every iteration")
    ap.add_argument("--anchors", nargs="*", default=[], help="fixed opponents (agent specs) for the progress curve")
    ap.add_argument("--eval-every", type=int, default=5, help="0: no arenas at all (short comparison runs)")
    ap.add_argument("--league-every", type=int, default=5, help="without --gate: every n-th iteration joins the league")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--gpu", action="store_true", help="self-play evaluates the networks in batches on the GPU (infer_server.py)")
    ap.add_argument("--parallel", type=int, default=64, help="with --gpu: games played side by side per thread")
    ap.add_argument("--evict-nets", action="store_true",
                    help="with --gpu: the inference server drops networks of past iterations (infer_server.py --evict-after 5)")
    ap.add_argument("--full-speed", action="store_true",
                    help="opt the loop, the inference server and the engine processes out of Windows power throttling "
                         "(full_speed.py; without it Windows may run the hidden training tree at efficiency QoS, ~20%% slower)")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="stop before starting an iteration once this many minutes have passed since the run first started (0: no limit)")
    ap.add_argument("--engine", choices=["node", "rust"], default="node",
                    help="self-play engine: node (tools/selfplay.ts) or rust (engine-rs, ~3.6x faster; needs --gpu, "
                         "league agents must be networks: use --league-baseline '' to drop the mcts baseline)")
    ap.add_argument("--quick", action="store_true", help="tiny settings to check the whole loop end to end")
    args = ap.parse_args()
    if args.quick:
        args.run = str(AI / "runs" / "quick") if args.run == str(AI / "runs" / "main") else args.run
        args.iters, args.games, args.eval_games = min(args.iters, 2), 20, 20
        args.full_sims, args.fast_sims, args.eval_sims, args.warmup_epochs = 24, 8, 24, 0.5
        args.baseline = "mcts:sims=20,depth=4"

    if args.engine == "rust":
        if not args.gpu:
            raise SystemExit("--engine rust needs --gpu (the Rust self-play has no CPU network)")
        if not RUST_SELFPLAY.exists():
            raise SystemExit(f"{RUST_SELFPLAY} not found: run `cargo build --release` in engine-rs")
        if args.league_prob > 0 and args.league_baseline and not args.league_baseline.startswith("az:"):
            raise SystemExit(f"--engine rust: league baseline {args.league_baseline!r} is not a network; use --league-baseline ''")
    if args.source_pick and args.engine != "rust":
        sys.exit("--source-pick needs --engine rust")
    if args.arch == "entity" and args.engine != "rust":
        raise SystemExit("--arch entity needs --engine rust (the node engine only runs the MLP)")
    selfplay_cmd = [str(RUST_SELFPLAY)] if args.engine == "rust" else [NODE, "tools/selfplay.ts"]

    run = Path(args.run).resolve()
    (run / "weights").mkdir(parents=True, exist_ok=True)
    (run / "data").mkdir(exist_ok=True)
    r = Runner(run)
    if args.full_speed:
        import full_speed
        r.full_speed = True
        r.note(f"full speed (no Windows power throttling): loop {full_speed.set_full_speed()}, children too")
    evals_file, champ_file = run / "evals.jsonl", run / "champions.jsonl"
    (run / "config.json").write_text(json.dumps(vars(args), indent=1))
    py = sys.executable
    w = lambda it: run / "weights" / f"it{it:03d}.json"
    data = lambda it: run / "data" / f"it{it:03d}"
    az = lambda weights, sims, extra="": (f"az:w={weights},sims={sims}{extra}" + (f",c={args.c}" if args.c is not None else "")
                                          + (f",score={args.score}" if args.score is not None else "")
                                          + (",src=1" if args.source_pick else ""))

    def arena(cand, opp, games, seed, tag):
        out = r.sh(
            [NODE, "tools/arena.ts", "--candidate", cand, "--opponents", opp, "--games", games,
             "--threads", args.threads, "--seed", seed, "--tag", f"{run.name}-{tag}", *gpu],
            ENGINE,
        )
        return json.loads(out[out.index("{") :])

    gpu = []
    if args.gpu:
        server = subprocess.Popen([py, AI / "infer_server.py", *(["--evict-after", "5"] if args.evict_nets else []),
                                   *(["--full-speed"] if args.full_speed else [])],
                                  cwd=AI, stdout=subprocess.PIPE, text=True)
        atexit.register(server.kill)
        ready = server.stdout.readline().split()
        if not ready or ready[0] != "ready":
            raise SystemExit("inference server did not start")
        gpu = ["--gpu", ready[1], "--parallel", args.parallel]
        r.note(f"inference server: {' '.join(ready)}")

    pool = None
    if args.pool:
        pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
        (run / "pool-config.json").write_text(json.dumps(pool, indent=1, ensure_ascii=False), encoding="utf-8")
        r.note(f"opponent pool {args.pool}: {[o['name'] for o in pool['opponents']]}, snapshots every {pool.get('snapshotEvery', 0)}")

    champions = read_jsonl(champ_file)
    promoted = [c["iter"] for c in champions if c["promoted"]]
    if not args.gate:
        promoted = [c["iter"] for c in champions if c["iter"] % args.league_every == 0 or c["iter"] == 0]
    champion = promoted[-1] if promoted else None
    r.note(f"start: run {run}, champion {champion}")

    # wall-clock budget, counted from the run's first start (kept in the run folder, so a resumed run keeps its clock)
    started_file = run / "started.txt"
    if not started_file.exists():
        started_file.write_text(str(time.time()))
    started = float(started_file.read_text())
    for it in range(args.iters):
        if args.max_minutes and it > 0 and not w(it).exists() and (time.time() - started) / 60 > args.max_minutes:
            r.note(f"time budget of {args.max_minutes:.0f} minutes used: stopping before iteration {it}")
            break
        # 1. data
        if it > 0 and not (data(it) / "meta.json").exists():
            full = az(w(it - 1), args.full_sims, f",noise={args.noise}") + args.agent_extra
            fast = az(w(it - 1), args.fast_sims) + args.agent_extra
            weights = []
            if pool:
                league, weights = pool_league(pool, it, run, w, data, az, r)
            else:
                # league: iteration 0, recent past champions and the baseline, so the network keeps
                # beating other styles and not only itself
                past = [i for i in promoted if i < it - 1][-args.league_size :]
                league = [az(w(i), args.league_sims) for i in sorted({0, *past})] + [args.league_baseline]
            extra = (["--league-weights", ";".join(f"{x:.6f}" for x in weights)] if weights else []) + (
                ["--league-seats", args.league_seats] if args.league_seats else [])
            r.sh(
                [*selfplay_cmd, "--agent", full, "--fast-agent", fast, "--full-prob", args.full_prob,
                 "--league", ";".join(league), "--league-prob", args.league_prob, *extra,
                 "--temp-moves", args.temp_moves, "--fast-record", args.fast_record, "--games", args.games, "--seed", 1000 + it,
                 "--threads", args.threads, "--out", data(it), *gpu],
                ENGINE,
            )
        # 2. train
        if not w(it).exists():
            if it == 0 and args.init_weights:
                if args.obs_ext or args.obs_beer:
                    flags = (["--obs-ext"] if args.obs_ext else []) + (["--obs-beer"] if args.obs_beer else [])
                    r.sh([py, AI / "extend_net.py", args.init_weights, w(it), *flags], AI)
                else:
                    shutil.copy(args.init_weights, w(it))
                shutil.copy(w(it), run / "weights" / "latest.json")
                r.note(f"it0 = {args.init_weights}" + (" (beer-economy observation)" if args.obs_beer else " (extended observation)" if args.obs_ext else ""))
                cmd = None
            elif it == 0:
                cmd = [py, AI / "train.py", "--data", args.warmup, "--epochs", args.warmup_epochs]
            else:
                own = [str(data(i)) for i in range(1, it + 1)][-args.window :]
                mix_warmup = not args.init_weights and it < args.window // 2
                window = ([args.warmup] if mix_warmup else []) + args.prior_data[max(0, len(args.prior_data) - args.window + len(own)) :] + own
                cmd = [py, AI / "train.py", "--data", *window, "--epochs", args.epochs, "--init", w(it - 1)]
                if args.max_regress is not None:
                    cmd += ["--max-regress", args.max_regress]
                if args.value_only:
                    cmd += ["--value-only"]
            if cmd:
                cmd += ["--out", w(it), "--hidden", args.hidden, "--blocks", args.blocks, "--seed", it,
                        *(["--arch", "entity", "--d-model", args.d_model, "--layers", args.layers, "--heads", args.heads,
                           "--entity-tokens", args.entity_tokens, "--entity-policy", args.entity_policy] if args.arch == "entity" else []),
                        "--metrics", run / "weights" / f"it{it:03d}.metrics.json"]
                r.sh(cmd, AI)
                shutil.copy(w(it), run / "weights" / "latest.json")
        if any(c["iter"] == it for c in read_jsonl(champ_file)):
            continue
        # 3. parity between the engine's inference and PyTorch
        # (entity nets have no engine-side inference: the Rust self-play asks infer_server.py, which is PyTorch)
        if args.arch != "entity":
            p = parity.check(w(it), 200)
            r.note(f"parity it{it}: max diff {p['maxDiff']:.2e}, perturbed {p['perturbedDiff']:.2e}")
            if not p["ok"]:
                raise SystemExit(f"parity check failed: {p}")
        # 4. baseline arena (every 5 iterations and at the end)
        if args.eval_every and (it % args.eval_every == 0 or it == args.iters - 1):
            for k, opp in enumerate([args.baseline] + ([] if args.gate else args.anchors)):
                if k == 0 and not args.gate and args.baseline_every and it % args.baseline_every and it != args.iters - 1:
                    continue  # skipped, but the anchors keep their seeds (9000 + k), so the curve stays on the same deals
                res = arena(az(w(it), args.eval_sims), opp, args.eval_games, 9000 + k, f"it{it:03d}-vs-{'baseline' if k == 0 else f'anchor{k}'}")
                append_jsonl(evals_file, {"iter": it, "opponent": opp, "share": res["share"], "ci95": res["ci95"],
                                          "vp": res["candidateVp"], "oppVp": res["opponentVp"], "margin": res["margin"],
                                          "marginCi95": res["marginCi95"], "msPerDecision": res["msPerDecision"]})
                r.note(f"it{it} vs {opp}: {res['share']:.3f} ± {res['ci95']:.3f}, margin {res['margin']:+.1f} ± {res['marginCi95']:.1f} VP")
        if not args.gate:
            append_jsonl(champ_file, {"iter": it, "promoted": True, "previous": champion, "share": None, "ci95": None})
            champion = it
            if it % args.league_every == 0:
                promoted.append(it)
            shutil.copy(w(it), run / "weights" / "champion.json")
            continue
        # 5. promotion arena against the champion
        if champion is None:
            ok, res = True, None
        else:
            res = arena(az(w(it), args.eval_sims), az(w(champion), args.eval_sims), args.eval_games, 7000 + it, f"it{it:03d}-vs-champion")
            ok = res["share"] - res["ci95"] > 0.25
            append_jsonl(evals_file, {"iter": it, "opponent": f"champion it{champion}", "share": res["share"], "ci95": res["ci95"],
                                      "vp": res["candidateVp"], "oppVp": res["opponentVp"], "margin": res["margin"],
                                      "marginCi95": res["marginCi95"], "msPerDecision": res["msPerDecision"]})
            r.note(f"it{it} vs champion it{champion}: {res['share']:.3f} ± {res['ci95']:.3f} -> {'promoted' if ok else 'kept'}")
        append_jsonl(champ_file, {"iter": it, "promoted": ok, "previous": champion, "share": res and res["share"], "ci95": res and res["ci95"]})
        if ok:
            champion = it
            promoted.append(it)
            shutil.copy(w(it), run / "weights" / "champion.json")
    r.note("done")


if __name__ == "__main__":
    main()
