"""Entity Transformer over the Brass observation (layout level 2, 1523 inputs; the user approved
trying it 2026-11-20 after the value-head lab). Same inputs and outputs as net.Net (policy token
logits, value logits for 4 seats from the mover, aux margins), so it trains with train.py
--arch entity and is scored by ai/diag/value_testset.py; nothing else in the system knows it yet.

The flat observation is cut into entity tokens, each kind with its own input projection and a
learned embedding per entity (so attention can learn the board's relations):
  1 class token, 1 global token (era, round, pending, markets + extended/beer globals),
  49 industry spaces x 16, 39 links x 4, 27 locations x 6, 9 merchant slots x 7,
  4 players x 63 (base 45 + extended 12 + beer 6, from the mover around the table),
  27 card classes x 3 (in my hand, public discards, unknown) = 157 tokens.
tokens="compact" (train.py --entity-tokens compact; 2026-11-20, for self-play speed) folds each
location's industry spaces and merchant slots into its location token and the card counts into the
global token: 72 tokens, ~2.3x the evaluations per second of the full layout.
A pre-norm Transformer encoder, then [class token, mean of tokens] -> MLP -> the three heads.
f32 weights run under bf16 autocast on CUDA; half weights (infer_server --half) run in plain fp16."""

import base64
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

FORMAT = "brass-entity-1"
SEATS = 4
OBS = 1523
# (name, start, count, features) of the per-entity blocks, see engine-rs/src/observation.rs
BLOCKS = {
    "slots": (20, 49, 16),
    "links": (804, 39, 4),
    "locs": (960, 27, 6),
    "merch": (1122, 9, 7),
}
GLOBAL = [(0, 20), (1494, 1497), (1521, 1523)]
PLAYERS = [(1185, 45), (1446, 12), (1497, 6)]  # per-seat blocks: start, features (4 seats each)
CARDS = (1365, 27)  # 3 groups of 27 card classes
# board structure, from engine-rs/src/data.rs (LOC_SLOTS, MERCHANT_SLOTS[..].loc)
LOC_SLOTS = [[0, 1, 2], [3, 4, 5], [6, 7], [8, 9, 10], [11, 12], [13, 14], [15, 16], [17, 18], [19, 20], [21, 22], [23, 24], [25, 26],
             [27, 28, 29], [30, 31], [32, 33], [34, 35], [36, 37, 38, 39], [40, 41, 42], [43, 44], [45, 46], [47], [48], [], [], [], [], []]
MERCHANT_LOC = [22, 23, 23, 24, 24, 25, 25, 26, 26]
# policy layout (engine-rs/src/data.rs LAYER_OFFSETS / encoding.rs): type 13, card class 27, build
# target 76, link 39, industry 6, sell space 49, merchant slot x beer 18
POLICY = 228
BUILD_OFF, LINK_OFF, SLOT_OFF, MERCH_OFF = 40, 116, 161, 210
# build target -> (industry space, industry), from data.rs BUILD_INDEX
BUILD_TARGETS = [(0, 0), (0, 3), (1, 1), (2, 4), (3, 0), (3, 5), (4, 0), (4, 3), (5, 2), (6, 0), (6, 3), (7, 0), (7, 1), (8, 0), (8, 3), (9, 4),
                 (9, 2), (10, 3), (11, 0), (11, 5), (12, 3), (12, 1), (13, 3), (13, 5), (14, 0), (14, 5), (15, 3), (15, 5), (16, 4), (17, 3),
                 (17, 1), (18, 5), (19, 3), (19, 1), (20, 1), (21, 0), (21, 1), (22, 0), (22, 1), (23, 2), (23, 3), (24, 3), (24, 5), (25, 3),
                 (26, 3), (26, 1), (27, 2), (27, 5), (28, 2), (29, 1), (30, 1), (31, 2), (32, 0), (32, 1), (33, 0), (34, 0), (35, 0), (36, 0),
                 (36, 3), (37, 3), (38, 2), (39, 3), (40, 4), (41, 3), (41, 1), (42, 2), (42, 3), (43, 3), (43, 5), (44, 0), (44, 1), (45, 3),
                 (45, 1), (46, 2), (47, 5), (48, 5)]
LOC_POLICY = 32  # per location token: 4 spaces x 6 industries (build), 4 spaces (sell), 2 merchant slots x 2 (beer or not)


def policy_index():
    """--entity-policy entity: for each of the 228 policy entries, its column in the entity logits
    [27 locations x 32, 39 links] (location tokens score build targets, sell spaces and merchant
    slots at that location, link tokens score their link), or 27 * 32 + 39 (a zero column) for the
    entries only the pooled head scores (type, card class, industry)."""
    zero = 27 * LOC_POLICY + 39
    idx = [zero] * POLICY
    where = {s: (loc, j) for loc, ss in enumerate(LOC_SLOTS) for j, s in enumerate(ss)}
    for k, (s, ind) in enumerate(BUILD_TARGETS):
        loc, j = where[s]
        idx[BUILD_OFF + k] = loc * LOC_POLICY + j * 6 + ind
    for li in range(39):
        idx[LINK_OFF + li] = 27 * LOC_POLICY + li
    for s, (loc, j) in where.items():
        idx[SLOT_OFF + s] = loc * LOC_POLICY + 24 + j
    for m, loc in enumerate(MERCHANT_LOC):
        jm = [x for x, l in enumerate(MERCHANT_LOC) if l == loc].index(m)
        for beer in (0, 1):
            idx[MERCH_OFF + m * 2 + beer] = loc * LOC_POLICY + 28 + jm * 2 + beer
    return torch.tensor(idx)


def compact_index():
    """--tokens compact: one token per location holding its own features, its industry spaces
    (up to 4 x 16) and its merchant slots (up to 2 x 7); unused positions point at index OBS,
    a zero column appended to the input. Returns a (27, 84) index into the padded input."""
    ls, _, lf = BLOCKS["locs"]
    ss, _, sf = BLOCKS["slots"]
    ms, _, mf = BLOCKS["merch"]
    rows = []
    for loc in range(27):
        r = list(range(ls + loc * lf, ls + (loc + 1) * lf))
        sl = LOC_SLOTS[loc] + [None] * (4 - len(LOC_SLOTS[loc]))
        for s in sl:
            r += list(range(ss + s * sf, ss + (s + 1) * sf)) if s is not None else [OBS] * sf
        ml = [m for m, l in enumerate(MERCHANT_LOC) if l == loc]
        for m in ml + [None] * (2 - len(ml)):
            r += list(range(ms + m * mf, ms + (m + 1) * mf)) if m is not None else [OBS] * mf
        rows.append(r)
    return torch.tensor(rows)


class EntityNet(nn.Module):
    def __init__(self, obs_size, policy_size, d=128, layers=4, heads=4, hidden=512, tokens="full", policy="pooled"):
        super().__init__()
        if obs_size != OBS:
            raise ValueError(f"entity net needs the {OBS}-input observation (layout level 2), not {obs_size}")
        self.obs_size, self.policy_size = obs_size, policy_size
        self.config = {"d": d, "layers": layers, "heads": heads, "hidden": hidden, "tokens": tokens, "policy": policy}
        self.compact = tokens == "compact"
        # policy="entity" (train.py --entity-policy entity, 2026-11-20): the pooled policy logits plus,
        # for build targets / sell spaces / merchant slots / links, a score from that entity's own token
        self.entity_policy = policy == "entity"
        if self.entity_policy:
            if not self.compact or policy_size != POLICY:
                raise ValueError("--entity-policy entity needs --entity-tokens compact and the 228-entry policy")
            self.register_buffer("pol_index", policy_index(), persistent=False)
            self.loc_pol = nn.Linear(d, LOC_POLICY)
            self.link_pol = nn.Linear(d, 1)
        n_glob = sum(b - a for a, b in GLOBAL)
        if self.compact:
            # 72 tokens: class, global (+ the 81 card counts), 27 locations (+ their spaces and
            # merchant slots), 39 links, 4 players
            self.register_buffer("loc_index", compact_index(), persistent=False)
            self.proj = nn.ModuleDict({"global": nn.Linear(n_glob + 3 * CARDS[1], d), "locs": nn.Linear(self.loc_index.shape[1], d),
                                       "links": nn.Linear(BLOCKS["links"][2], d)})
            self.n_tokens = 1 + 1 + 27 + BLOCKS["links"][1] + SEATS
        else:
            self.proj = nn.ModuleDict({k: nn.Linear(f, d) for k, (_, _, f) in BLOCKS.items()})
            self.proj["global"] = nn.Linear(n_glob, d)
            self.proj["cards"] = nn.Linear(3, d)
            self.n_tokens = 1 + 1 + sum(n for _, n, _ in BLOCKS.values()) + SEATS + CARDS[1]
        self.proj["players"] = nn.Linear(sum(f for _, f in PLAYERS), d)
        self.embed = nn.Parameter(torch.randn(self.n_tokens, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.trunk = nn.Linear(2 * d, hidden)
        self.policy = nn.Linear(hidden, policy_size)
        self.value = nn.Linear(hidden, SEATS)
        self.aux = nn.Linear(hidden, SEATS)

    def tokens(self, x):
        B = x.shape[0]
        g = torch.cat([x[:, a:b] for a, b in GLOBAL], 1)
        zero = torch.zeros(B, 1, self.embed.shape[1], device=x.device, dtype=self.proj["global"].weight.dtype)
        pl = torch.cat([x[:, s : s + SEATS * f].reshape(B, SEATS, f) for s, f in PLAYERS], 2)
        if self.compact:
            cs, nc = CARDS
            g = torch.cat([g, x[:, cs : cs + 3 * nc]], 1)
            locs = torch.cat([x, x.new_zeros(B, 1)], 1)[:, self.loc_index]
            s, n, f = BLOCKS["links"]
            parts = [zero, self.proj["global"](g)[:, None], self.proj["locs"](locs), self.proj["links"](x[:, s : s + n * f].reshape(B, n, f)),
                     self.proj["players"](pl)]
            return torch.cat(parts, 1) + self.embed
        parts = [zero, self.proj["global"](g)[:, None]]
        for k, (s, n, f) in BLOCKS.items():
            parts.append(self.proj[k](x[:, s : s + n * f].reshape(B, n, f)))
        parts.append(self.proj["players"](pl))
        cs, nc = CARDS
        parts.append(self.proj["cards"](x[:, cs : cs + 3 * nc].reshape(B, 3, nc).transpose(1, 2)))
        return torch.cat(parts, 1) + self.embed

    chunk = 1024  # rows per encoder pass (GPU memory peak; 8 GB cards spill to host memory above it)

    def encode(self, h):
        for layer in self.encoder.layers:
            # training: recompute each layer in the backward pass instead of keeping its
            # activations (a batch of 4100 x 157 tokens does not fit in 8 GB otherwise)
            h = checkpoint(layer, h, use_reentrant=False) if torch.is_grad_enabled() else layer(h)
        return h

    def forward(self, x):
        # f32 weights (training, scoring): bf16 autocast. Half weights (infer_server calls .half()):
        # run in plain fp16, which lets the encoder layers take PyTorch's fused inference path;
        # autocast on top of fp16 weights converted every tensor to bf16 and back, half the speed.
        amp = x.is_cuda and self.embed.dtype == torch.float32
        if not amp:
            x = x.to(self.embed.dtype)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            t = self.tokens(x)
            h = torch.cat([self.encode(t[i : i + self.chunk]) for i in range(0, len(t), self.chunk)]) if len(t) > self.chunk else self.encode(t)
            h = self.norm(h)
            pooled = F.relu(self.trunk(torch.cat([h[:, 0], h.mean(1)], 1)))
            p = self.policy(pooled)
            if self.entity_policy:
                # compact token order: class, global, 27 locations, 39 links, 4 players
                e = torch.cat([self.loc_pol(h[:, 2:29]).flatten(1), self.link_pol(h[:, 29:68]).flatten(1), h.new_zeros(len(h), 1)], 1)
                p = p + e[:, self.pol_index]
            out = p, self.value(pooled), self.aux(pooled)
        return tuple(o.float() for o in out)


def save(model, path, obs_hash, action_version, meta=None):
    sd = model.state_dict()
    payload = {
        "format": FORMAT,
        "obsHash": obs_hash,
        "actionVersion": action_version,
        "inputSize": model.obs_size,
        "policySize": model.policy_size,
        "config": model.config,
        "dtype": "f32",
        "shapes": {k: list(v.shape) for k, v in sd.items()},
        "tensors": {k: base64.b64encode(v.detach().cpu().float().contiguous().numpy().astype("<f4").tobytes()).decode() for k, v in sd.items()},
        "meta": meta or {},
    }
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def load_payload(payload, device="cpu"):
    model = EntityNet(payload["inputSize"], payload["policySize"], **payload["config"])
    sd = {k: torch.from_numpy(np.frombuffer(base64.b64decode(v), dtype="<f4").copy()).reshape(payload["shapes"][k]) for k, v in payload["tensors"].items()}
    model.load_state_dict(sd)
    return model.to(device), payload
