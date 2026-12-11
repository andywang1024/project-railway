"""The residual MLP (same architecture as engine/src/ai/net.ts) and its weights file."""

import base64
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FORMAT = "brass-resmlp-1"
SEATS = 4


class Block(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.fc1 = nn.Linear(h, h)
        self.fc2 = nn.Linear(h, h)
        # start each block close to the identity
        nn.init.normal_(self.fc2.weight, std=0.1 / h**0.5)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h):
        return F.relu(h + self.fc2(F.relu(self.fc1(h))))


class Net(nn.Module):
    def __init__(self, obs_size, policy_size, hidden=256, blocks=3):
        super().__init__()
        self.obs_size, self.policy_size, self.hidden, self.n_blocks = obs_size, policy_size, hidden, blocks
        self.inp = nn.Linear(obs_size, hidden)
        self.blocks = nn.ModuleList(Block(hidden) for _ in range(blocks))
        self.policy = nn.Linear(hidden, policy_size)
        self.value = nn.Linear(hidden, SEATS)
        self.aux = nn.Linear(hidden, SEATS)

    def forward(self, x):
        h = F.relu(self.inp(x))
        for b in self.blocks:
            h = b(h)
        return self.policy(h), self.value(h), self.aux(h)

    def named_layers(self):
        yield "in", self.inp
        for i, b in enumerate(self.blocks):
            yield f"b{i}.1", b.fc1
            yield f"b{i}.2", b.fc2
        yield "policy", self.policy
        yield "value", self.value
        yield "aux", self.aux


def _enc(t, dtype):
    return base64.b64encode(t.detach().cpu().float().contiguous().numpy().astype(dtype).tobytes()).decode()


def save(model, path, obs_hash, action_version, meta=None, dtype="f32"):
    np_dtype = "<f4" if dtype == "f32" else "<f2"
    tensors = {}
    for name, layer in model.named_layers():
        tensors[f"{name}.w"] = _enc(layer.weight.T, np_dtype)  # input-major
        tensors[f"{name}.b"] = _enc(layer.bias, np_dtype)
    payload = {
        "format": FORMAT,
        "obsHash": obs_hash,
        "actionVersion": action_version,
        "inputSize": model.obs_size,
        "policySize": model.policy_size,
        "hidden": model.hidden,
        "blocks": model.n_blocks,
        "dtype": dtype,
        "tensors": tensors,
        "meta": meta or {},
    }
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def load(path, device="cpu"):
    payload = json.loads(Path(path).read_text())
    if payload["format"] == "brass-entity-1":  # entity Transformer (entity_net.py, train.py --arch entity)
        import entity_net

        return entity_net.load_payload(payload, device)
    if payload["format"] != FORMAT:
        raise ValueError(f"{path}: unknown format {payload['format']}")
    model = Net(payload["inputSize"], payload["policySize"], payload["hidden"], payload["blocks"])
    np_dtype = "<f4" if payload["dtype"] == "f32" else "<f2"

    def dec(s, shape):
        return torch.from_numpy(np.frombuffer(base64.b64decode(s), dtype=np_dtype).astype(np.float32).copy()).reshape(shape)

    with torch.no_grad():
        for name, layer in model.named_layers():
            out_f, in_f = layer.weight.shape
            layer.weight.copy_(dec(payload["tensors"][f"{name}.w"], (in_f, out_f)).T)
            layer.bias.copy_(dec(payload["tensors"][f"{name}.b"], (out_f,)))
    return model.to(device), payload
