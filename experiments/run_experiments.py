#!/usr/bin/env python3
"""Planted-skill streaming benchmark.

A trajectory is one motif in one (task, context). Ground truth is the
store-everything oracle: the top-K motifs by exact count among those
whose distinct-context cardinality is at least MIN_CONTEXTS. Traps are
frequent but occupy only two contexts, so a count-only rule promotes
them and a diversity gate should not.

Writes experiments/results/results.json, generated/stats.tex,
generated/table_*.tex, and figures/*.pdf.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict, deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sketches import CountMinSketch, HyperLogLog, SketchStack, mix64

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT.parent / "figures"
GEN = ROOT.parent / "generated"
for p in (RES, FIG, GEN):
    p.mkdir(parents=True, exist_ok=True)

SEED = 20261217
N_TRAJ = 1_000_000
N_TASKS = 48
N_CONTEXTS = 20_000
N_GOLD = 20
N_TRAPS = 20
N_NOISE = 1500
K_PROMOTE = 20
MIN_CONTEXTS = 50.0
VEC_DIM = 32
VEC_K = 16

plt.rcParams.update({
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "pdf.fonttype": 42,
})


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def zipf_weights(n, s=1.15):
    ranks = np.arange(1, n + 1, dtype=np.float64)
    w = ranks ** (-s)
    return w / w.sum()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# World: motif ids 0..N_GOLD-1 gold, then traps, then noise
# ---------------------------------------------------------------------------
GOLD = np.arange(N_GOLD, dtype=np.int32)
TRAPS = np.arange(N_GOLD, N_GOLD + N_TRAPS, dtype=np.int32)
NOISE = np.arange(N_GOLD + N_TRAPS, N_GOLD + N_TRAPS + N_NOISE, dtype=np.int32)
N_MOTIFS = N_GOLD + N_TRAPS + N_NOISE

rng = np.random.default_rng(SEED)

# Gold skills live on a handful of tasks so a library can be routed by task.
gold_tasks = {
    int(g): tuple(int(t) for t in rng.choice(N_TASKS, size=3, replace=False))
    for g in GOLD
}
trap_ctx = {
    int(t): tuple(int(c) for c in rng.choice(N_CONTEXTS, size=2, replace=False))
    for t in TRAPS
}
trap_task = {int(t): int(rng.integers(0, N_TASKS)) for t in TRAPS}


def generate_stream(n: int, seed: int):
    r = np.random.default_rng(seed)
    kind = r.random(n)
    motifs = np.empty(n, dtype=np.int32)
    tasks = np.empty(n, dtype=np.int16)
    contexts = np.empty(n, dtype=np.int32)

    # Traps are *more* frequent than gold, but live in two contexts.
    # A count-only rule therefore prefers traps; a diversity gate prefers gold.
    gold_mass, trap_mass = 0.28, 0.36
    gold_ix = kind < gold_mass
    trap_ix = (kind >= gold_mass) & (kind < gold_mass + trap_mass)
    noise_ix = ~gold_ix & ~trap_ix

    motifs[gold_ix] = r.choice(GOLD, size=int(gold_ix.sum()))
    motifs[trap_ix] = r.choice(TRAPS, size=int(trap_ix.sum()))
    motifs[noise_ix] = r.choice(NOISE, size=int(noise_ix.sum()))

    # Default task/context, then overwrite gold/trap structure.
    tasks[:] = r.integers(0, N_TASKS, size=n)
    contexts[:] = r.integers(0, N_CONTEXTS, size=n)
    for g, tset in gold_tasks.items():
        m = motifs == g
        tasks[m] = r.choice(np.array(tset, dtype=np.int16), size=int(m.sum()))
        contexts[m] = r.integers(0, N_CONTEXTS, size=int(m.sum()))
    for t, ctxs in trap_ctx.items():
        m = motifs == t
        tasks[m] = trap_task[t]
        contexts[m] = r.choice(np.array(ctxs, dtype=np.int32), size=int(m.sum()))
    return motifs, tasks, contexts


print("generating stream", flush=True)
motifs, tasks, contexts = generate_stream(N_TRAJ, SEED + 2)
print(
    f"gold={int(np.isin(motifs, GOLD).sum())} "
    f"trap={int(np.isin(motifs, TRAPS).sum())} "
    f"noise={int(np.isin(motifs, NOISE).sum())}",
    flush=True,
)


# ---------------------------------------------------------------------------
# Memories
# ---------------------------------------------------------------------------
class ExactLog:
    def __init__(self):
        self.counts: dict[int, int] = defaultdict(int)
        self.contexts: dict[int, set[int]] = defaultdict(set)
        self.task_hist: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    def observe(self, key: int, context: int, task: int) -> None:
        self.counts[key] += 1
        self.contexts[key].add(int(context))
        self.task_hist[key][int(task)] += 1

    def ranked(self, min_contexts: float, k: int, diversity: bool) -> list[int]:
        items = []
        for key, c in self.counts.items():
            card = len(self.contexts[key])
            if diversity and card < min_contexts:
                continue
            items.append((c, key))
        items.sort(reverse=True)
        return [key for _, key in items[:k]]

    def nbytes(self) -> int:
        ctx = sum(8 * len(s) for s in self.contexts.values())
        hist = sum(8 * len(h) for h in self.task_hist.values())
        return 16 * len(self.counts) + ctx + hist


class WindowLog:
    def __init__(self, cap: int):
        self.cap = int(cap)
        self.buf: deque[tuple[int, int, int]] = deque()
        self.counts: dict[int, int] = defaultdict(int)
        self.ctx_mult: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.task_hist: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    def observe(self, key: int, context: int, task: int) -> None:
        context, task = int(context), int(task)
        self.buf.append((key, context, task))
        self.counts[key] += 1
        self.ctx_mult[key][context] += 1
        self.task_hist[key][task] += 1
        if len(self.buf) > self.cap:
            ok, oc, ot = self.buf.popleft()
            self.counts[ok] -= 1
            cm = self.ctx_mult[ok]
            cm[oc] -= 1
            if cm[oc] <= 0:
                del cm[oc]
            th = self.task_hist[ok]
            th[ot] -= 1
            if th[ot] <= 0:
                del th[ot]
            if self.counts[ok] <= 0:
                del self.counts[ok]
                self.ctx_mult.pop(ok, None)
                self.task_hist.pop(ok, None)

    def ranked(self, min_contexts: float, k: int, diversity: bool) -> list[int]:
        items = []
        for key, c in self.counts.items():
            card = len(self.ctx_mult.get(key, ()))
            if diversity and card < min_contexts:
                continue
            items.append((c, key))
        items.sort(reverse=True)
        return [key for _, key in items[:k]]

    def nbytes(self) -> int:
        fifo = 24 * len(self.buf)
        ctx = sum(16 * len(d) for d in self.ctx_mult.values())
        return fifo + 16 * len(self.counts) + ctx


class VectorMem:
    """FIFO of (task, context-bucket) embeddings; payload is the motif id."""

    def __init__(self, cap: int, dim: int = VEC_DIM):
        self.cap = int(cap)
        self.dim = int(dim)
        self.X = np.zeros((self.cap, self.dim), dtype=np.float32)
        self.keys = np.zeros(self.cap, dtype=np.int32)
        self.n = 0
        self.filled = 0

    def embed(self, task: int, context: int) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        v[mix64(int(task) * 0x9E3779B97F4A7C15 + 1) % self.dim] += 3.0
        v[mix64(int(context) // 25 + 17) % self.dim] += 1.0
        nrm = float(np.linalg.norm(v))
        if nrm > 0:
            v /= nrm
        return v

    def observe(self, task: int, context: int, key: int) -> None:
        i = self.n % self.cap
        self.X[i] = self.embed(task, context)
        self.keys[i] = key
        self.n += 1
        self.filled = min(self.filled + 1, self.cap)

    def query(self, task: int, context: int, k: int = VEC_K) -> int:
        if self.filled == 0:
            return -1
        q = self.embed(task, context)
        sl = self.X[: self.filled]
        scores = sl @ q
        kk = min(k, self.filled)
        idx = np.argpartition(scores, -kk)[-kk:]
        vals, cnts = np.unique(self.keys[idx], return_counts=True)
        return int(vals[int(np.argmax(cnts))])

    def nbytes(self) -> int:
        return int(self.X.nbytes + self.keys.nbytes)


def sketch_ranked(stack: SketchStack, min_contexts: float, k: int, diversity: bool) -> list[int]:
    items = []
    for slot in stack.slots.values():
        est = stack.cms.query(slot.key)
        slot.count = est
        card = slot.hll.cardinality()
        if diversity and card < min_contexts:
            continue
        items.append((est, slot.key))
    items.sort(reverse=True)
    return [key for _, key in items[:k]]


def score_vs_oracle(pred: list[int], oracle: list[int], traps: np.ndarray) -> dict:
    s, o = set(pred), set(oracle)
    tp = len(s & o)
    prec = tp / max(len(s), 1)
    rec = tp / max(len(o), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    trap_set = set(int(x) for x in traps)
    return {
        "n_promoted": len(s),
        "tp": tp,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "trap_rate": len(s & trap_set) / max(len(trap_set), 1),
        "n_traps": len(s & trap_set),
        "n_gold_recovered": len(s & set(int(x) for x in GOLD)),
    }


def library_downstream(keys: list[int], task_hist, n_query=2000, seed=7) -> float:
    """Hit rate on gold-skill queries: does the library contain that gold motif
    under the query's task?"""
    r = np.random.default_rng(seed)
    idx = np.flatnonzero(np.isin(motifs, GOLD))
    idx = r.choice(idx, size=min(n_query, len(idx)), replace=False)
    by_task: dict[int, set[int]] = defaultdict(set)
    for k in keys:
        hist = task_hist.get(k, {})
        if not hist:
            continue
        top = max(hist.values())
        for t, c in hist.items():
            if c >= 0.25 * top:
                by_task[int(t)].add(int(k))
    hits = 0
    for i in idx:
        if int(motifs[i]) in by_task.get(int(tasks[i]), ()):
            hits += 1
    return hits / max(len(idx), 1)


def vector_downstream(vec: VectorMem, n_query=1200, seed=8) -> float:
    r = np.random.default_rng(seed)
    idx = np.flatnonzero(np.isin(motifs, GOLD))
    idx = r.choice(idx, size=min(n_query, len(idx)), replace=False)
    hits = 0
    for i in idx:
        if vec.query(int(tasks[i]), int(contexts[i]), k=VEC_K) == int(motifs[i]):
            hits += 1
    return hits / max(len(idx), 1)


def sketch_sanity():
    r = np.random.default_rng(SEED + 1)
    out = {}
    for true_n in (200, 2000, 20000):
        h = HyperLogLog(p=10)
        for x in r.integers(0, 2**62, size=true_n, dtype=np.uint64):
            h.add(int(x))
        est = h.cardinality()
        out[true_n] = {"true": true_n, "est": est, "rel": abs(est - true_n) / true_n}
    cms = CountMinSketch(depth=4, width=2048)
    keys = list(range(80))
    counts = {k: int(10 + (80 - k) * 40) for k in keys}
    for k, c in counts.items():
        cms.add(k + 10_000, c)
    rel = [abs(cms.query(k + 10_000) - counts[k]) / counts[k] for k in keys]
    out["cms"] = {"mean_rel": float(np.mean(rel)), "max_rel": float(np.max(rel))}
    out["hll_p10_theory"] = 1.04 / math.sqrt(1024)
    return out


WINDOW_CAPS = [5_000, 20_000, 80_000, 320_000]
VEC_CAPS = [512, 2048, 8192, 32768]
SKETCH_CFGS = [
    dict(name="tiny", depth=3, width=512, n_slots=48, hll_p=8),
    dict(name="small", depth=4, width=1024, n_slots=96, hll_p=10),
    dict(name="medium", depth=4, width=2048, n_slots=192, hll_p=10),
    dict(name="large", depth=5, width=4096, n_slots=384, hll_p=12),
]
CHECKPOINTS = [10_000, 30_000, 100_000, 300_000, 1_000_000]

exact = ExactLog()
windows = {cap: WindowLog(cap) for cap in WINDOW_CAPS}
vectors = {cap: VectorMem(cap) for cap in VEC_CAPS}
sketches = {
    cfg["name"]: SketchStack(depth=cfg["depth"], width=cfg["width"], n_slots=cfg["n_slots"], hll_p=cfg["hll_p"])
    for cfg in SKETCH_CFGS
}


def snapshot(n_done: int) -> dict:
    oracle = exact.ranked(MIN_CONTEXTS, K_PROMOTE, diversity=True)
    count_only = exact.ranked(MIN_CONTEXTS, K_PROMOTE, diversity=False)
    row = {"n": n_done, "oracle": oracle, "count_only": count_only}
    row["exact"] = {
        **score_vs_oracle(oracle, oracle, TRAPS),
        "bytes": exact.nbytes(),
        "raw_bytes": n_done * 24,
        "n_keys": len(exact.counts),
        "down": library_downstream(oracle, exact.task_hist, n_query=1500, seed=11),
    }
    row["count_only"] = {
        **score_vs_oracle(count_only, oracle, TRAPS),
        "down": library_downstream(count_only, exact.task_hist, n_query=1500, seed=11),
    }
    row["window"] = {}
    for cap, w in windows.items():
        pk = w.ranked(MIN_CONTEXTS, K_PROMOTE, diversity=True)
        row["window"][str(cap)] = {
            **score_vs_oracle(pk, oracle, TRAPS),
            "bytes": w.nbytes(),
            "cap": cap,
            "down": library_downstream(pk, w.task_hist, n_query=1500, seed=11),
        }
    row["sketch"] = {}
    for name, st in sketches.items():
        pk = sketch_ranked(st, MIN_CONTEXTS, K_PROMOTE, diversity=True)
        th = {s.key: dict(s.task_hist) for s in st.slots.values()}
        row["sketch"][name] = {
            **score_vs_oracle(pk, oracle, TRAPS),
            "bytes": st.nbytes(),
            "n_slots_used": len(st.slots),
            "cfg": st.config(),
            "down": library_downstream(pk, th, n_query=1500, seed=11),
        }
    # Sketch without the diversity gate (CMS heavy hitters only).
    med = sketches["medium"]
    pk_n = sketch_ranked(med, MIN_CONTEXTS, K_PROMOTE, diversity=False)
    row["sketch_nodiv"] = score_vs_oracle(pk_n, oracle, TRAPS)
    row["vector"] = {}
    nq = 600 if n_done >= 300_000 else 400
    for cap, v in vectors.items():
        row["vector"][str(cap)] = {
            "bytes": v.nbytes(),
            "cap": cap,
            "filled": v.filled,
            "down": vector_downstream(v, n_query=nq, seed=12),
        }
    return row


print("streaming", flush=True)
scale_rows = []
for i in range(N_TRAJ):
    key, ctx, tsk = int(motifs[i]), int(contexts[i]), int(tasks[i])
    exact.observe(key, ctx, tsk)
    for w in windows.values():
        w.observe(key, ctx, tsk)
    for st in sketches.values():
        st.observe(key, ctx, tsk)
    for v in vectors.values():
        v.observe(tsk, ctx, key)
    n_done = i + 1
    if n_done % 200_000 == 0:
        print(f"streamed {n_done}", flush=True)
    if n_done in CHECKPOINTS:
        print(f"checkpoint {n_done}", flush=True)
        scale_rows.append(snapshot(n_done))

final = scale_rows[-1]
sanity = sketch_sanity()
print("sanity", sanity, flush=True)

hll_curve = []
r = np.random.default_rng(SEED + 3)
for true_n in [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]:
    errs = []
    for _ in range(8):
        h = HyperLogLog(p=10)
        for x in r.integers(0, 2**62, size=true_n, dtype=np.uint64):
            h.add(int(x))
        errs.append(abs(h.cardinality() - true_n) / true_n)
    hll_curve.append({"n": true_n, "mean_rel": float(np.mean(errs)), "p90": float(np.quantile(errs, 0.9))})

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
ns = [row["n"] for row in scale_rows]

fig, ax = plt.subplots(figsize=(3.35, 2.55))
ax.loglog(ns, [row["exact"]["raw_bytes"] / 1e6 for row in scale_rows], "o-", color="#1f4e79", label="store-all log")
ax.loglog(ns, [row["exact"]["bytes"] / 1e6 for row in scale_rows], "o--", color="#5b8cbe", label="exact index")
ax.loglog(ns, [row["window"]["80000"]["bytes"] / 1e6 for row in scale_rows], "s--", color="#7a7a7a", label="window 80k")
ax.loglog(ns, [row["sketch"]["medium"]["bytes"] / 1e6 for row in scale_rows], "D-", color="#c45c26", label="sketch (medium)")
ax.loglog(ns, [row["vector"]["8192"]["bytes"] / 1e6 for row in scale_rows], "^:", color="#2e7d32", label="vector 8k")
ax.set_xlabel("trajectories $n$")
ax.set_ylabel("memory (MB)")
ax.set_title("Memory vs stream length")
ax.legend(fontsize=7, loc="upper left")
save(fig, "fig_memory")

fig, ax = plt.subplots(figsize=(3.35, 2.55))
ax.plot(ns, [row["exact"]["f1"] for row in scale_rows], "o-", color="#1f4e79", label="store-all (oracle)")
ax.plot(ns, [row["window"]["80000"]["f1"] for row in scale_rows], "s--", color="#7a7a7a", label="window 80k")
ax.plot(ns, [row["sketch"]["medium"]["f1"] for row in scale_rows], "D-", color="#c45c26", label="sketch (medium)")
ax.set_xlabel("trajectories $n$")
ax.set_ylabel("F1 vs oracle library")
ax.set_title("Recovering the skill library")
ax.set_ylim(-0.05, 1.05)
ax.legend(fontsize=7)
save(fig, "fig_f1")

fig, ax = plt.subplots(figsize=(3.35, 2.55))
ax.plot(ns, [row["count_only"]["trap_rate"] for row in scale_rows], "o--", color="#1f4e79", label="count-only (exact)")
ax.plot(ns, [row["exact"]["trap_rate"] for row in scale_rows], "o-", color="#2e7d32", label="exact + HLL gate")
ax.plot(ns, [row["sketch"]["medium"]["trap_rate"] for row in scale_rows], "D-", color="#c45c26", label="sketch + HLL gate")
ax.plot(ns, [row["sketch_nodiv"]["trap_rate"] for row in scale_rows], "D--", color="#c45c26", alpha=0.7, label="sketch, no gate")
ax.set_xlabel("trajectories $n$")
ax.set_ylabel("fraction of traps promoted")
ax.set_title("Frequent-but-narrow patterns")
ax.set_ylim(-0.05, 1.05)
ax.legend(fontsize=6.5)
save(fig, "fig_traps")

fig, ax = plt.subplots(figsize=(3.35, 2.55))
ax.scatter(final["exact"]["raw_bytes"] / 1e6, final["exact"]["down"], marker="o", color="#1f4e79", s=42, zorder=5, label="store-all log")
for cap in WINDOW_CAPS:
    d = final["window"][str(cap)]
    ax.scatter(d["bytes"] / 1e6, d["down"], marker="s", color="#7a7a7a", zorder=3)
ax.scatter([], [], marker="s", color="#7a7a7a", label="window")
for cfg in SKETCH_CFGS:
    d = final["sketch"][cfg["name"]]
    ax.scatter(d["bytes"] / 1e6, d["down"], marker="D", color="#c45c26", zorder=4)
ax.scatter([], [], marker="D", color="#c45c26", label="sketch")
for cap in VEC_CAPS:
    d = final["vector"][str(cap)]
    ax.scatter(d["bytes"] / 1e6, d["down"], marker="^", color="#2e7d32", zorder=3)
ax.scatter([], [], marker="^", color="#2e7d32", label="vector")
ax.set_xscale("log")
ax.set_xlabel("memory (MB)")
ax.set_ylabel("downstream hit rate")
ax.set_title("Skill use vs memory at $n{=}10^6$")
ax.set_ylim(-0.05, 1.05)
ax.legend(fontsize=7, loc="lower right")
save(fig, "fig_pareto")

fig, ax = plt.subplots(figsize=(3.35, 2.55))
ax.semilogx([h["n"] for h in hll_curve], [100 * h["mean_rel"] for h in hll_curve], "o-", color="#1f4e79", label="empirical mean")
ax.axhline(100 * sanity["hll_p10_theory"], color="#c45c26", ls="--", label=r"theory $1.04/\sqrt{m}$")
ax.set_xlabel("true cardinality")
ax.set_ylabel("relative error (%)")
ax.set_title("HyperLogLog ($p{=}10$, $m{=}1024$)")
ax.legend(fontsize=7)
save(fig, "fig_hll")

fig, ax = plt.subplots(figsize=(3.35, 2.55))
ax.scatter(final["exact"]["raw_bytes"] / 1e6, final["exact"]["f1"], marker="o", color="#1f4e79", label="store-all log")
for cap in WINDOW_CAPS:
    d = final["window"][str(cap)]
    ax.scatter(d["bytes"] / 1e6, d["f1"], marker="s", color="#7a7a7a")
ax.scatter([], [], marker="s", color="#7a7a7a", label="window")
for cfg in SKETCH_CFGS:
    d = final["sketch"][cfg["name"]]
    ax.scatter(d["bytes"] / 1e6, d["f1"], marker="D", color="#c45c26")
ax.scatter([], [], marker="D", color="#c45c26", label="sketch")
ax.set_xscale("log")
ax.set_xlabel("memory (MB)")
ax.set_ylabel("F1 vs oracle library")
ax.set_title("Library quality at $n{=}10^6$")
ax.set_ylim(-0.05, 1.05)
ax.legend(fontsize=7)
save(fig, "fig_f1_mem")

# ---------------------------------------------------------------------------
# Macros and tables
# ---------------------------------------------------------------------------
med = final["sketch"]["medium"]
ex = final["exact"]
co = final["count_only"]
win80 = final["window"]["80000"]
win5 = final["window"]["5000"]
win20 = final["window"]["20000"]
win320 = final["window"]["320000"]
vec8 = final["vector"]["8192"]
vec512 = final["vector"]["512"]
vec32 = final["vector"]["32768"]
tiny = final["sketch"]["tiny"]
large = final["sketch"]["large"]
small = final["sketch"]["small"]
nodiv = final["sketch_nodiv"]
early = scale_rows[0]
mid = next(row for row in scale_rows if row["n"] == 100_000)

macros = {
    "NTraj": "1{,}000{,}000",
    "NGold": str(N_GOLD),
    "NTraps": str(N_TRAPS),
    "NNoise": f"{N_NOISE:,}".replace(",", "{,}"),
    "NTasks": str(N_TASKS),
    "NContexts": f"{N_CONTEXTS:,}".replace(",", "{,}"),
    "KPromote": str(K_PROMOTE),
    "MinContexts": f"{MIN_CONTEXTS:.0f}",
    "HllP": "10",
    "HllM": "1024",
    "HllTheoryPct": f"{100 * sanity['hll_p10_theory']:.1f}",
    "HllEmpTwentyK": f"{100 * sanity[20000]['rel']:.1f}",
    "CmsMeanRelPct": f"{100 * sanity['cms']['mean_rel']:.2f}",
    "GoldHits": f"{int(np.isin(motifs, GOLD).sum()):,}".replace(",", "{,}"),
    "TrapHits": f"{int(np.isin(motifs, TRAPS).sum()):,}".replace(",", "{,}"),
    "ExactBytesMB": f"{ex['bytes'] / 1e6:.2f}",
    "ExactKeys": f"{ex['n_keys']:,}".replace(",", "{,}"),
    "ExactFOne": f"{ex['f1']:.2f}",
    "ExactDown": pct(ex["down"], 1),
    "ExactTrap": pct(ex["trap_rate"], 0),
    "CountOnlyFOne": f"{co['f1']:.2f}",
    "CountOnlyTrap": pct(co["trap_rate"], 0),
    "CountOnlyDown": pct(co["down"], 1),
    "MedBytesKB": f"{med['bytes'] / 1e3:.1f}",
    "MedBytesMB": f"{med['bytes'] / 1e6:.2f}",
    "MedFOne": f"{med['f1']:.2f}",
    "MedPrec": pct(med["precision"], 0),
    "MedRec": pct(med["recall"], 0),
    "MedTrap": pct(med["trap_rate"], 0),
    "MedDown": pct(med["down"], 1),
    "MedTP": str(med["tp"]),
    "MedSlots": str(med["n_slots_used"]),
    "MemRatio": f"{ex['bytes'] / max(med['bytes'], 1):.0f}",
    "NodivTrap": pct(nodiv["trap_rate"], 0),
    "NodivFOne": f"{nodiv['f1']:.2f}",
    "WinEightyFOne": f"{win80['f1']:.2f}",
    "WinEightyDown": pct(win80["down"], 1),
    "WinEightyBytesMB": f"{win80['bytes'] / 1e6:.2f}",
    "WinEightyTrap": pct(win80["trap_rate"], 0),
    "WinFiveFOne": f"{win5['f1']:.2f}",
    "WinFiveDown": pct(win5["down"], 1),
    "WinFiveBytesKB": f"{win5['bytes'] / 1e3:.1f}",
    "WinTwentyFOne": f"{win20['f1']:.2f}",
    "WinThreeTwentyFOne": f"{win320['f1']:.2f}",
    "WinThreeTwentyBytesMB": f"{win320['bytes'] / 1e6:.2f}",
    "VecEightDown": pct(vec8["down"], 1),
    "VecEightBytesMB": f"{vec8['bytes'] / 1e6:.2f}",
    "VecFiveTwelveDown": pct(vec512["down"], 1),
    "VecFiveTwelveBytesKB": f"{vec512['bytes'] / 1e3:.1f}",
    "VecThirtyTwoDown": pct(vec32["down"], 1),
    "VecThirtyTwoBytesMB": f"{vec32['bytes'] / 1e6:.2f}",
    "TinyFOne": f"{tiny['f1']:.2f}",
    "TinyDown": pct(tiny["down"], 1),
    "TinyBytesKB": f"{tiny['bytes'] / 1e3:.1f}",
    "TinyTrap": pct(tiny["trap_rate"], 0),
    "LargeFOne": f"{large['f1']:.2f}",
    "LargeDown": pct(large["down"], 1),
    "LargeBytesKB": f"{large['bytes'] / 1e3:.1f}",
    "SmallFOne": f"{small['f1']:.2f}",
    "SmallDown": pct(small["down"], 1),
    "SmallBytesKB": f"{small['bytes'] / 1e3:.1f}",
    "VecK": str(VEC_K),
    "VecDim": str(VEC_DIM),
    "EarlyExactFOne": f"{early['exact']['f1']:.2f}",
    "EarlyMedFOne": f"{early['sketch']['medium']['f1']:.2f}",
    "MidExactFOne": f"{mid['exact']['f1']:.2f}",
    "MidMedFOne": f"{mid['sketch']['medium']['f1']:.2f}",
    "MidExactBytesMB": f"{mid['exact']['bytes'] / 1e6:.2f}",
    "MidMedBytesKB": f"{mid['sketch']['medium']['bytes'] / 1e3:.1f}",
    "GoldMass": "28",
    "TrapMass": "36",
    "RawBytesMB": f"{ex['raw_bytes'] / 1e6:.1f}",
    "RawMemRatio": f"{ex['raw_bytes'] / max(med['bytes'], 1):.0f}",
}

with open(GEN / "table_library.tex", "w") as fh:
    fh.write("% auto-generated\n")
    fh.write("\\begin{tabular}{lrrrrr}\n\\toprule\n")
    fh.write("Memory & MB & F1 & Prec. & Rec. & Traps \\\\\n\\midrule\n")
    fh.write(
        f"Store-all (oracle) & {ex['raw_bytes']/1e6:.2f} & {ex['f1']:.2f} & "
        f"{ex['precision']:.2f} & {ex['recall']:.2f} & {ex['trap_rate']:.2f} \\\\\n"
    )
    fh.write(
        f"Count-only (exact) & {ex['raw_bytes']/1e6:.2f} & {co['f1']:.2f} & "
        f"{co['precision']:.2f} & {co['recall']:.2f} & {co['trap_rate']:.2f} \\\\\n"
    )
    for cap in WINDOW_CAPS:
        d = final["window"][str(cap)]
        fh.write(
            f"Window {cap//1000}k & {d['bytes']/1e6:.2f} & {d['f1']:.2f} & "
            f"{d['precision']:.2f} & {d['recall']:.2f} & {d['trap_rate']:.2f} \\\\\n"
        )
    for cfg in SKETCH_CFGS:
        d = final["sketch"][cfg["name"]]
        fh.write(
            f"Sketch ({cfg['name']}) & {d['bytes']/1e6:.2f} & {d['f1']:.2f} & "
            f"{d['precision']:.2f} & {d['recall']:.2f} & {d['trap_rate']:.2f} \\\\\n"
        )
    fh.write("\\bottomrule\n\\end{tabular}\n")

with open(GEN / "table_downstream.tex", "w") as fh:
    fh.write("% auto-generated\n")
    fh.write("\\begin{tabular}{lrr}\n\\toprule\n")
    fh.write("Memory & MB & Hit rate \\\\\n\\midrule\n")
    fh.write(f"Store-all library & {ex['raw_bytes']/1e6:.2f} & {ex['down']:.2f} \\\\\n")
    fh.write(f"Count-only library & {ex['raw_bytes']/1e6:.2f} & {co['down']:.2f} \\\\\n")
    for cap in WINDOW_CAPS:
        d = final["window"][str(cap)]
        fh.write(f"Window {cap//1000}k & {d['bytes']/1e6:.2f} & {d['down']:.2f} \\\\\n")
    for cfg in SKETCH_CFGS:
        d = final["sketch"][cfg["name"]]
        fh.write(f"Sketch ({cfg['name']}) & {d['bytes']/1e6:.2f} & {d['down']:.2f} \\\\\n")
    for cap in VEC_CAPS:
        d = final["vector"][str(cap)]
        fh.write(f"Vector FIFO {cap} & {d['bytes']/1e6:.2f} & {d['down']:.2f} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

out = {
    "seed": SEED,
    "n_traj": N_TRAJ,
    "sanity": {str(k): v for k, v in sanity.items()},
    "hll_curve": hll_curve,
    "scale": scale_rows,
    "macros": macros,
}
(RES / "results.json").write_text(json.dumps(out, indent=1, default=str))

with open(GEN / "stats.tex", "w") as fh:
    fh.write("% auto-generated by experiments/run_experiments.py\n")
    fh.write("\\newcommand{\\ExpGenerated}{1}\n")
    for k, v in macros.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

print(json.dumps(macros, indent=1))
print("done", flush=True)
