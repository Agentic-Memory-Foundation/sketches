"""Streaming sketches used by the paper: HyperLogLog, Count-Min, SketchStack."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB


def mix64(x) -> int:
    z = (int(x) + GOLDEN) & MASK64
    z = ((z ^ (z >> 30)) * SPLITMIX_M1) & MASK64
    z = ((z ^ (z >> 27)) * SPLITMIX_M2) & MASK64
    return z ^ (z >> 31)


def rho_leading(w: int, leftover_bits: int) -> int:
    """Position of the first 1-bit in the leftover hash bits, 1-indexed."""
    if leftover_bits <= 0:
        return 1
    mask = (1 << leftover_bits) - 1
    v = int(w) & mask
    if v == 0:
        return leftover_bits + 1
    return leftover_bits - v.bit_length() + 1


class HyperLogLog:
    """Flajolet et al. HyperLogLog with the 2007 alpha_m correction."""

    def __init__(self, p: int = 10):
        if not (4 <= p <= 16):
            raise ValueError("p out of range")
        self.p = int(p)
        self.m = 1 << self.p
        self.M = np.zeros(self.m, dtype=np.uint8)
        if self.m == 16:
            self.alpha = 0.673
        elif self.m == 32:
            self.alpha = 0.697
        elif self.m == 64:
            self.alpha = 0.709
        else:
            self.alpha = 0.7213 / (1.0 + 1.079 / self.m)

    def add(self, x: int) -> None:
        h = mix64(x)
        idx = h >> (64 - self.p)
        r = rho_leading(h, 64 - self.p)
        if r > self.M[idx]:
            self.M[idx] = r

    def cardinality(self) -> float:
        inv = np.sum(2.0 ** (-self.M.astype(np.float64)))
        e = self.alpha * self.m * self.m / inv
        if e <= 2.5 * self.m:
            v = int(np.count_nonzero(self.M == 0))
            if v > 0:
                return self.m * math.log(self.m / v)
        return float(e)

    def merge_from(self, other: "HyperLogLog") -> None:
        if other.m != self.m:
            raise ValueError("register count mismatch")
        np.maximum(self.M, other.M, out=self.M)

    def nbytes(self) -> int:
        return int(self.M.nbytes)


class CountMinSketch:
    """Cormode–Muthukrishnan count-min sketch over 64-bit keys."""

    def __init__(self, depth: int = 4, width: int = 2048):
        self.depth = int(depth)
        self.width = int(width)
        self.table = np.zeros((self.depth, self.width), dtype=np.int64)
        # Independent odd multipliers for pairwise-independent hashing.
        rng = np.random.default_rng(0xC0FFEE)
        # Independent 64-bit seeds per row; buckets use high bits of mix64.
        self.seed = [int(x) | 1 for x in rng.integers(1, 2**63 - 1, size=self.depth, dtype=np.uint64)]

    def _buckets(self, x: int):
        w = self.width
        return [(mix64((int(x) << 8) ^ self.seed[i] ^ (i * GOLDEN)) >> 32) % w for i in range(self.depth)]

    def add(self, x: int, count: int = 1) -> None:
        cols = self._buckets(x)
        for i, c in enumerate(cols):
            self.table[i, c] += count

    def query(self, x: int) -> int:
        cols = self._buckets(x)
        return int(min(self.table[i, c] for i, c in enumerate(cols)))

    def nbytes(self) -> int:
        return int(self.table.nbytes + 8 * self.depth)


@dataclass
class Slot:
    key: int
    count: int
    hll: HyperLogLog
    task_hist: dict[int, int] = field(default_factory=dict)


class SketchStack:
    """Fixed-memory frequency + diversity tracker for skill candidates.

    Count-min holds approximate occurrence counts for every n-gram.
    At most `n_slots` heavy keys additionally keep a HyperLogLog of the
    contexts they appeared in, plus a tiny histogram of task ids so a
    promoted skill can be routed at query time.
    """

    def __init__(self, depth: int = 4, width: int = 2048, n_slots: int = 256, hll_p: int = 10):
        self.cms = CountMinSketch(depth=depth, width=width)
        self.n_slots = int(n_slots)
        self.hll_p = int(hll_p)
        self.slots: dict[int, Slot] = {}
        self.updates = 0
        self._light_key: int | None = None

    def _admit(self, key: int, context: int, task: int, est: int) -> None:
        hll = HyperLogLog(self.hll_p)
        hll.add(context)
        self.slots[key] = Slot(key=key, count=est, hll=hll, task_hist={task: 1})
        self._refresh_lightest()

    def _refresh_lightest(self) -> None:
        if not self.slots:
            self._light_key = None
            return
        self._light_key = min(self.slots, key=lambda k: self.slots[k].count)

    def observe(self, key: int, context: int, task: int) -> None:
        self.cms.add(key, 1)
        self.updates += 1
        slot = self.slots.get(key)
        if slot is not None:
            slot.count = self.cms.query(key)
            slot.hll.add(context)
            slot.task_hist[task] = slot.task_hist.get(task, 0) + 1
            if key == self._light_key:
                self._refresh_lightest()
            return
        est = self.cms.query(key)
        if len(self.slots) < self.n_slots:
            self._admit(key, context, task, est)
            return
        light = self._light_key
        if light is None:
            self._refresh_lightest()
            light = self._light_key
        if est > self.slots[light].count:
            del self.slots[light]
            self._admit(key, context, task, est)

    def promote(self, min_count: int, min_contexts: float) -> list[Slot]:
        out = []
        for slot in self.slots.values():
            slot.count = self.cms.query(slot.key)
            if slot.count >= min_count and slot.hll.cardinality() >= min_contexts:
                out.append(slot)
        return out

    def nbytes(self) -> int:
        hll_bytes = sum(s.hll.nbytes() for s in self.slots.values())
        # keys, counts, and compact task histograms (task id + count).
        hist_bytes = sum(16 + 8 * len(s.task_hist) for s in self.slots.values())
        return self.cms.nbytes() + hll_bytes + hist_bytes

    def config(self) -> dict:
        return {
            "depth": self.cms.depth,
            "width": self.cms.width,
            "n_slots": self.n_slots,
            "hll_p": self.hll_p,
            "hll_m": 1 << self.hll_p,
        }
