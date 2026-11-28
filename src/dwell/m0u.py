import math
import time

import numpy as np

from .dp import solve
from .instances import make_instance_k
from .m0 import DEAD, EPS, Model
from .rules import make_rule

TOL = 1e-9
EV_RULES = ("FAIR", "EDF", "LLF", "SE", "GMR", "BI", "CEP", "LA1", "ROLL_CEP", "ROLL_GMR", "ROLL_EDF")
EV_BASED = EV_RULES + ("DPEV",)
AWARE = ("CEPS", "RU_CEP", "RU_GMR", "RU_EDF", "RU_DPEV")
METHODS = EV_BASED + AWARE
BASE_OF_RU = {"RU_CEP": "CEP", "RU_GMR": "GMR", "RU_EDF": "EDF", "RU_DPEV": "DPEV"}


def need_of(values, lam):
    return math.ceil((1.0 - lam) * float(sum(values)) - 1e-9)


class GoalDP:

    def __init__(self, model, need):
        self.m, self.need = model, need
        self.memo = {}
        self.value = self.V(model.initial_state(), 0.0)

    def V(self, state, acc):
        if acc >= self.need - 1e-9:
            return 1.0
        key = (state, acc)
        hit = self.memo.get(key)
        if hit is not None:
            return hit[0]
        potential = sum(self.m.v[j] for j, x in enumerate(state[2]) if x != DEAD)
        if acc + potential < self.need - 1e-9:
            self.memo[key] = (0.0, None)
            return 0.0
        best, best_j = 0.0, None
        for j in self.m.actions(state):
            val = 0.0
            for p, r, nxt in self.m.outcomes(state, j):
                val += p * self.V(nxt, acc + r)
            if val > best + EPS:
                best, best_j = val, j
        self.memo[key] = (best, best_j)
        return best

    @property
    def n_states(self):
        return len(self.memo)

    def policy(self):
        def pol(state, acc):
            if acc >= self.need - 1e-9:
                return None
            self.V(state, acc)
            return self.memo[(state, acc)][1]
        return pol


def prob_goal(model, policy, need):
    cache, total = {}, 0.0
    for c, w in model.worlds():
        state, acc = model.initial_state(), 0.0
        while acc < need - 1e-9:
            key = (state, acc)
            if key in cache:
                j = cache[key]
            else:
                j = policy(state, acc)
                cache[key] = j
            if j is None:
                break
            t, cur, prog = state
            t2 = t + model.slew(cur, j) + 1
            p2 = list(prog)
            if prog[j] + 1 == model.D[c[j]]:
                acc += model.v[j]
                p2[j] = DEAD
            else:
                p2[j] = prog[j] + 1
            state = (t2, j, model.canon(t2, p2))
        total += w * (1.0 if acc >= need - 1e-9 else 0.0)
    return total


def ceps_policy(model, need):
    fallback = make_rule(model, "GMR")

    def policy(state, acc):
        if acc >= need - 1e-9:
            return None
        acts = model.actions(state)
        if not acts:
            return None
        t, cur, prog = state
        dur = {j: sum(p * r for p, r in model.post[j][prog[j]]) for j in acts}
        need_left = need - acc
        reach, best = [None], [None]

        def extend(time_, last, used, value, minslack, first):
            if first is not None:
                if value >= need_left - 1e-9:
                    key = (minslack, -time_, value)
                    if reach[0] is None or key > reach[0][0]:
                        reach[0] = (key, first)
                key2 = (value, -time_)
                if best[0] is None or key2 > best[0][0]:
                    best[0] = (key2, first)
            for j in acts:
                if j in used:
                    continue
                end = time_ + model.slew(last, j) + dur[j]
                if end <= model.d[j] + 1e-9:
                    extend(end, j, used | {j}, value + model.v[j], min(minslack, model.d[j] - end),
                           j if first is None else first)

        extend(float(t), cur, frozenset(), 0.0, float("inf"), None)
        if reach[0] is not None:
            return reach[0][1]
        if best[0] is not None:
            return best[0][1]
        return fallback(state)

    return policy


def ru_policy(model, base, need):
    vmemo = {}

    def bval(state, acc):
        if acc >= need - 1e-9:
            return 1.0
        key = (state, acc)
        if key in vmemo:
            return vmemo[key]
        j = base(state, acc)
        v = 0.0 if j is None else sum(p * bval(nxt, acc + r) for p, r, nxt in model.outcomes(state, j))
        vmemo[key] = v
        return v

    def policy(state, acc):
        if acc >= need - 1e-9:
            return None
        best_j, best_v = None, -1.0
        for j in model.actions(state):
            q = sum(p * bval(nxt, acc + r) for p, r, nxt in model.outcomes(state, j))
            if q > best_v + EPS:
                best_j, best_v = j, q
        return best_j

    return policy


def build_policies(model, need):
    pols = {}
    for m in EV_RULES:
        pols[m] = (lambda b: (lambda st, ac: b(st)))(make_rule(model, m))
    ev_pol = solve(model).policy()
    pols["DPEV"] = lambda st, ac: ev_pol(st)
    pols["CEPS"] = ceps_policy(model, need)
    for ru, b in BASE_OF_RU.items():
        pols[ru] = ru_policy(model, pols[b], need)
    return pols


def a14_instance(cfg, n, rho, s, a, lam, idx):
    inst, real = make_instance_k(cfg["master_seed"], idx, n, rho, s, a, D=tuple(cfg["D0"]),
                                 value_set=tuple(cfg["value_set"]), u_low=cfg["u_low"])
    return inst, need_of(inst.values, lam), real


def run_instance(cfg, n, rho, s, a, lam, idx, audit=False):
    t0 = time.perf_counter()
    inst, need, real = a14_instance(cfg, n, rho, s, a, lam, idx)
    model = Model(inst)
    gdp = GoalDP(model, need)
    row = dict(n=n, rho=rho, s=s, a=a, lam=lam, idx=idx, W=float(sum(inst.values)), need=need, U_opt=gdp.value,
               n_states=gdp.n_states, **real)
    viol = []
    pols = build_policies(model, need)
    s0 = model.initial_state()
    for m in METHODS:
        u = prob_goal(model, pols[m], need)
        row["U_" + m] = u
        if not (-TOL <= u <= gdp.value + TOL):
            viol.append(f"range:{m}")
    for ru, b in BASE_OF_RU.items():
        if row["U_" + ru] < row["U_" + b] - TOL:
            viol.append(f"rollout_below_base:{ru}")
    if need <= 0 and abs(gdp.value - 1.0) > TOL:
        viol.append("trivial_goal")
    row["first_goal"], row["first_ev"] = gdp.policy()(s0, 0.0), pols["DPEV"](s0, 0.0)
    row["first_differs"] = int(row["first_goal"] != row["first_ev"])
    if audit and abs(prob_goal(model, gdp.policy(), need) - gdp.value) > TOL:
        viol.append("policy_value")
    row["violations"] = ";".join(viol)
    row["sec"] = time.perf_counter() - t0
    return row
