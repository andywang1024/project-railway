"""Network inference on the GPU for the engine's self-play workers (engine/tools/gpu.ts).

Each worker thread keeps one TCP connection. Frames are a little-endian u32 byte length
followed by the payload:
    hello     client: JSON {"nets": [weights.json, ...]}      server: JSON {"ok": true, ...}
    evaluate  client: u32 net index, u32 count, f16 obs [count * obsSize]
              server: u32 count, f32 policy logits [count * policySize], f32 value logits [count * 4],
                      f32 aux [count * 4]
Requests of all connections that wait at the same time are evaluated in one batch per
network; each connection's answers come back in the order of its requests.
Prints "ready <port>" once it listens. Usage: python infer_server.py [--port 0] [--half]
"""

import argparse
import json
import queue
import socket
import struct
import sys
import threading

import numpy as np
import torch

import net as netlib


def recv_exact(conn, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = conn.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("closed")
        got += k
    return buf


def recv_frame(conn):
    (n,) = struct.unpack("<I", recv_exact(conn, 4))
    return recv_exact(conn, n)


def send_frame(conn, *parts):
    conn.sendall(struct.pack("<I", sum(len(p) for p in parts)) + b"".join(parts))


class Graphed:
    """The network as one CUDA graph per batch-size bucket: an f16 input buffer, the forward
    pass and the outputs concatenated into one [n, policy + 2 * seats] float32 tensor, so a
    batch costs one graph launch and one copy back instead of dozens of kernel launches (the
    fixed cost per batch drops from ~0.7 ms to ~0.2 ms). Rows are independent, so the padded
    rows of a bucket do not affect the others (results agree with eager to ~1e-6, the same
    noise as a different batch composition). Captured on the GPU thread on first use."""

    BUCKETS = (16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048)

    def __init__(self, m, size, half):
        self.m, self.size, self.half = m, size, half
        self.graphs = {}

    def _forward(self, hin):
        x = hin if self.half else hin.float()
        return torch.cat([o.float() for o in self.m(x)], 1)

    def _capture(self, b):
        hin = torch.zeros((b, self.size), dtype=torch.float16, device="cuda")
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                self._forward(hin)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, capture_error_mode="thread_local"), torch.inference_mode():
            out = self._forward(hin)
        self.graphs[b] = (g, hin, out)

    def __call__(self, obs):
        """obs: f16 numpy [n, size] -> float32 numpy [n, P + 8]"""
        n = len(obs)
        b = next((x for x in self.BUCKETS if x >= n), None)
        with torch.inference_mode():
            if b is None:
                return self._forward(torch.from_numpy(obs).to("cuda")).cpu().numpy()
            if b not in self.graphs:
                self._capture(b)
            g, hin, out = self.graphs[b]
            hin[:n].copy_(torch.from_numpy(obs))
            g.replay()
            return out[:n].cpu().numpy()


class Server:
    def __init__(self, half, graphs=True, evict_after=0.0):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.half = half and self.device == "cuda"
        self.use_graphs = graphs and self.device == "cuda"
        self.graphed = {}
        self.models = {}
        self.lock = threading.Lock()
        self.jobs = queue.Queue()
        # --evict-after: a network no connection has used for that many seconds is dropped with its
        # CUDA graphs (a long training run loads new networks every iteration; without this they
        # pile up until the 8 GB card spills into system memory and self-play slows down ~3x)
        self.evict_after = evict_after
        self.refs = {}
        self.idle_since = {}

    def model(self, path):
        with self.lock:
            if path not in self.models:
                m, payload = netlib.load(path, self.device)
                m.eval()
                # entity Transformers always run in fp16 on the GPU: in f32 they go through bf16
                # autocast at half the speed (entity_net.py); MLPs keep --half's choice
                if self.half or (payload.get("format") == "brass-entity-1" and self.device == "cuda"):
                    m.half()
                self.models[path] = (m, payload["inputSize"])
            self.refs[path] = self.refs.get(path, 0) + 1
            self.idle_since.pop(path, None)
            return self.models[path]

    def release(self, paths):
        import time
        with self.lock:
            for p in paths:
                self.refs[p] -= 1
                if self.refs[p] == 0:
                    self.idle_since[p] = time.monotonic()

    def evict_idle(self):
        """On the GPU thread (the only user of the graphs): drop networks idle for evict_after seconds."""
        import gc, time
        if not self.evict_after:
            return
        dropped = []
        with self.lock:
            now = time.monotonic()
            for p, t in list(self.idle_since.items()):
                if self.refs.get(p, 0) == 0 and now - t > self.evict_after:
                    dropped.append((p, self.models.pop(p)[0]))
                    del self.idle_since[p], self.refs[p]
        if not dropped:
            return
        for _, m in dropped:
            g = self.graphed.get(id(m))
            if g is not None and g.m is m:
                del self.graphed[id(m)]
        del dropped, m, g
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
            print(f"[infer] evicted idle networks: {len(self.models)} loaded, "
                  f"{torch.cuda.memory_allocated() / 2**20:.0f} MiB allocated, {torch.cuda.memory_reserved() / 2**20:.0f} MiB reserved",
                  file=sys.stderr, flush=True)

    def serve(self, conn):
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        paths, models = [], []
        try:
            hello = json.loads(recv_frame(conn))
            for p in hello["nets"]:
                models.append(self.model(p))
                paths.append(p)
            send_frame(conn, json.dumps({"ok": True, "device": self.device, "half": self.half,
                                         "inputSizes": [size for _, size in models]}).encode())
            while True:
                frame = recv_frame(conn)
                net, count = struct.unpack_from("<II", frame)
                m, size = models[net]
                obs = np.frombuffer(frame, dtype="<f2", count=count * size, offset=8).reshape(count, size)
                self.jobs.put((conn, m, obs))
        except ConnectionError:
            pass
        except Exception as e:  # report and drop this connection only
            print(f"connection error: {e!r}", file=sys.stderr, flush=True)
        finally:
            conn.close()
            self.release(paths)

    def gpu_loop(self):
        import os, time
        prof = os.environ.get("INFER_PROF")
        acc = {"wait": 0.0, "prep": 0.0, "gpu": 0.0, "send": 0.0, "batches": 0, "jobs": 0, "states": 0}
        last = time.perf_counter()
        while True:
            t0 = time.perf_counter()
            jobs = [self.jobs.get()]
            self.evict_idle()
            while True:
                try:
                    jobs.append(self.jobs.get_nowait())
                except queue.Empty:
                    break
            t1 = time.perf_counter()
            groups = {}
            for j in jobs:
                groups.setdefault(id(j[1]), []).append(j)
            answers = {}
            tp = tg = 0.0
            with torch.inference_mode():
                for group in groups.values():
                    ta = time.perf_counter()
                    m = group[0][1]
                    obs = np.concatenate([j[2] for j in group]) if len(group) > 1 else group[0][2]
                    tb = time.perf_counter()
                    if self.use_graphs:
                        gm = self.graphed.get(id(m))
                        if gm is None or gm.m is not m:  # (an evicted network's id can be reused)
                            gm = self.graphed[id(m)] = Graphed(m, obs.shape[1], self.half)
                        y = gm(obs)
                        p_size = y.shape[1] - 8
                        outs = [y[:, :p_size], y[:, p_size : p_size + 4], y[:, p_size + 4 :]]
                    else:
                        x = torch.from_numpy(obs).to(self.device, non_blocking=True)
                        x = x if self.half else x.float()
                        outs = [o.float().cpu().numpy().astype("<f4") for o in m(x)]
                    tc = time.perf_counter()
                    tp += tb - ta
                    tg += tc - tb
                    at = 0
                    for j in group:
                        n = len(j[2])
                        answers[id(j)] = [o[at : at + n] for o in outs]
                        at += n
            t2 = time.perf_counter()
            # in queue order, so each connection gets its answers in request order
            for j in jobs:
                p, v, a = answers[id(j)]
                try:
                    send_frame(j[0], struct.pack("<I", len(p)), p.tobytes(), v.tobytes(), a.tobytes())
                except OSError:
                    pass
            t3 = time.perf_counter()
            if prof:
                acc["wait"] += t1 - t0
                acc["prep"] += tp
                acc["gpu"] += tg
                acc["send"] += t3 - t2
                acc["batches"] += 1
                acc["jobs"] += len(jobs)
                acc["states"] += sum(len(j[2]) for j in jobs)
                if t3 - last > 20:
                    span = t3 - last
                    b = max(1, acc["batches"])
                    print(f"[infer] {span:.0f}s: wait {acc['wait'] / span:.0%} prep {acc['prep'] / span:.0%} gpu+copy {acc['gpu'] / span:.0%} "
                          f"send {acc['send'] / span:.0%} | {b / span:.0f} batches/s, {acc['jobs'] / b:.1f} requests and "
                          f"{acc['states'] / b:.0f} states per batch, {acc['states'] / span:.0f} states/s", file=sys.stderr, flush=True)
                    acc = {k: 0 for k in acc}
                    last = t3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--half", action="store_true", help="fp16 weights and activations")
    ap.add_argument("--no-graphs", action="store_true", help="eager PyTorch instead of CUDA graphs (the old server)")
    ap.add_argument("--evict-after", type=float, default=0,
                    help="drop a network (and its CUDA graphs) no connection has used for this many seconds (0: keep all)")
    ap.add_argument("--full-speed", action="store_true",
                    help="opt this process out of Windows power throttling (see full_speed.py)")
    args = ap.parse_args()
    if args.full_speed:
        import full_speed
        print(f"[infer] full speed: {full_speed.set_full_speed()}", file=sys.stderr, flush=True)
    server = Server(args.half, graphs=not args.no_graphs, evict_after=args.evict_after)
    threading.Thread(target=server.gpu_loop, daemon=True).start()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", args.port))
    sock.listen(64)
    print(f"ready {sock.getsockname()[1]} on {server.device}", flush=True)
    while True:
        conn, _ = sock.accept()
        threading.Thread(target=server.serve, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    main()
