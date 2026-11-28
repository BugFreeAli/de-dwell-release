from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterator, List, Sequence, Tuple

DEAD = -1
NO_TARGET = -1
EPS = 1e-12

State = Tuple[int, int, Tuple[int, ...]]


@dataclass(frozen=True)
class Instance:
    D: Tuple[int, ...]
    s: int
    values: Tuple[float, ...]
    deadlines: Tuple[int, ...]
    prior: Tuple[Tuple[float, ...], ...]

    @property
    def n(self) -> int:
        return len(self.values)

    def validate(self) -> None:
        assert all(self.D[k] < self.D[k + 1] for k in range(len(self.D) - 1)), "D must be strictly ascending"
        assert all(d >= 1 for d in self.D), "dwell requirements must be >= 1"
        assert self.s >= 0, "slew must be >= 0"
        assert len(self.deadlines) == self.n == len(self.prior), "length mismatch"
        for row in self.prior:
            assert len(row) == len(self.D), "prior row length must equal number of classes"
            assert abs(sum(row) - 1.0) < 1e-9 and all(p >= 0 for p in row), "prior row must be a distribution"


class Model:

    def __init__(self, inst: Instance):
        inst.validate()
        self.inst = inst
        self.n, self.D, self.s = inst.n, inst.D, inst.s
        self.v, self.d, self.prior = inst.values, inst.deadlines, inst.prior
        self.K = len(self.D)
        xmax = self.D[-1]
        self.post: List[List[List[Tuple[float, int]]]] = []
        self.qkill: List[List[float]] = []
        self.rmin: List[List[float]] = []
        for i in range(self.n):
            post_i, q_i, r_i = [], [], []
            for x in range(xmax + 1):
                mass = [(self.prior[i][k], self.D[k] - x) for k in range(self.K)
                        if self.prior[i][k] > EPS and self.D[k] > x]
                z = sum(p for p, _ in mass)
                if z <= EPS:
                    post_i.append([]); q_i.append(0.0); r_i.append(float("inf"))
                    continue
                post = [(p / z, r) for p, r in mass]
                q = sum(p for p, r in post if r == 1)
                q = 1.0 if q > 1 - EPS else (0.0 if q < EPS else q)
                post_i.append(post); q_i.append(q); r_i.append(min(r for _, r in post))
            self.post.append(post_i); self.qkill.append(q_i); self.rmin.append(r_i)

    def canon(self, t: int, prog: Sequence[int]) -> Tuple[int, ...]:
        return tuple(DEAD if (x != DEAD and t + self.rmin[i][x] > self.d[i]) else x
                     for i, x in enumerate(prog))

    def initial_state(self) -> State:
        return (0, NO_TARGET, self.canon(0, (0,) * self.n))

    def slew(self, cur: int, j: int) -> int:
        return self.s if (cur != NO_TARGET and cur != j) else 0

    def actions(self, state: State) -> List[int]:
        t, cur, prog = state
        acts = []
        for j, x in enumerate(prog):
            if x != DEAD and t + self.slew(cur, j) + self.rmin[j][x] <= self.d[j]:
                acts.append(j)
        if cur in acts:
            acts.remove(cur)
            acts.insert(0, cur)
        return acts

    def outcomes(self, state: State, j: int) -> List[Tuple[float, float, State]]:
        t, cur, prog = state
        t2 = t + self.slew(cur, j) + 1
        x = prog[j]
        q = self.qkill[j][x]
        out = []
        if q > 0.0:
            p2 = list(prog); p2[j] = DEAD
            out.append((q, self.v[j], (t2, j, self.canon(t2, p2))))
        if q < 1.0:
            p2 = list(prog); p2[j] = x + 1
            out.append((1.0 - q, 0.0, (t2, j, self.canon(t2, p2))))
        return out

    def worlds(self) -> Iterator[Tuple[Tuple[int, ...], float]]:
        ranges = [[k for k in range(self.K) if self.prior[i][k] > EPS] for i in range(self.n)]
        for c in itertools.product(*ranges):
            w = 1.0
            for i, k in enumerate(c):
                w *= self.prior[i][k]
            yield c, w


def evaluate_policy(model: Model, policy) -> float:
    cache: dict = {}
    total = 0.0
    for c, w in model.worlds():
        state = model.initial_state()
        val = 0.0
        while True:
            if state in cache:
                j = cache[state]
            else:
                j = policy(state)
                cache[state] = j
            if j is None:
                break
            t, cur, prog = state
            t2 = t + model.slew(cur, j) + 1
            p2 = list(prog)
            if prog[j] + 1 == model.D[c[j]]:
                val += model.v[j]
                p2[j] = DEAD
            else:
                p2[j] = prog[j] + 1
            state = (t2, j, model.canon(t2, p2))
        total += w * val
    return total
