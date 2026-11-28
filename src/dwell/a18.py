import dataclasses
import time

from .dp import solve
from .instances import make_instance_k
from .m0 import DEAD, Model
from .m0u import GoalDP, ceps_policy, need_of, prob_goal, ru_policy
from .rules import make_rule

TOL = 1e-9


def scaled_dwell(D0, scale):
    D = tuple(int(round(scale * d)) for d in D0)
    assert all(abs(scale * d - x) < 1e-9 for d, x in zip(D0, D)), "scale must give integer dwell"
    return D


def prob_goal_true(model_b, D_true, policy, need):
    cache, total, late = {}, 0.0, 0
    for c, w in model_b.worlds():
        t, cur = 0, -1
        x = [0] * model_b.n
        prog = list(model_b.initial_state()[2])
        acc = 0.0
        while acc < need - 1e-9:
            state = (t, cur, tuple(prog))
            key = (state, acc)
            if key in cache:
                j = cache[key]
            else:
                j = policy(state, acc)
                cache[key] = j
            if j is None:
                break
            t2 = t + model_b.slew(cur, j) + 1
            x[j] += 1
            p2 = list(prog)
            if x[j] == D_true[c[j]]:
                if t2 <= model_b.d[j]:
                    acc += model_b.v[j]
                else:
                    late += 1
                p2[j] = DEAD
            else:
                p2[j] = min(x[j], model_b.D[-1])
            prog = list(model_b.canon(t2, p2))
            t, cur = t2, j
        total += w * (1.0 if acc >= need - 1e-9 else 0.0)
    return total, late


def eval_row(cfg, n, rho, s, a, lam, scale, idx, level):
    t0 = time.perf_counter()
    D0 = tuple(cfg["D0"])
    inst, real = make_instance_k(cfg["eval_seed"], idx, n, rho, s, a, D=D0, value_set=tuple(cfg["value_set"]), u_low=cfg["u_low"])
    Dt = scaled_dwell(D0, scale)
    mb = Model(inst)
    mt = Model(dataclasses.replace(inst, D=Dt))
    need = need_of(inst.values, lam)
    row = dict(n=n, rho=rho, s=s, a=a, lam=lam, scale=scale, idx=idx, need=need, W=float(sum(inst.values)), **real)
    cep = make_rule(mb, "CEP")
    pc = lambda st, ac: cep(st)
    pols = {"CEP": pc, "CEPS": ceps_policy(mb, need)}
    pols["RU_CEP"] = ru_policy(mb, pc, need)
    if level == "exact":
        evp = solve(mb).policy()
        pd_ = lambda st, ac: evp(st)
        pols["DPEV"] = pd_
        pols["RU_DPEV"] = ru_policy(mb, pd_, need)
    viol, late = [], 0
    for m, p in pols.items():
        u, lt = prob_goal_true(mb, Dt, p, need)
        row["U_" + m] = u
        late += lt
    cept = make_rule(mt, "CEP")
    row["U_CEP_T"] = prob_goal(mt, lambda st, ac: cept(st), need)
    row["U_CEPS_T"] = prob_goal(mt, ceps_policy(mt, need), need)
    if level == "exact":
        row["U_opt_T"] = GoalDP(mt, need).value
        if any(row["U_" + m] > row["U_opt_T"] + TOL for m in pols) or any(row[k] > row["U_opt_T"] + TOL for k in ("U_CEP_T", "U_CEPS_T")):
            viol.append("above_optimum")
    if scale == 1.0 and (abs(row["U_CEP"] - row["U_CEP_T"]) > TOL or abs(row["U_CEPS"] - row["U_CEPS_T"]) > TOL):
        viol.append("scale1_differs")
    if late:
        viol.append("late_kill")
    us = [v for k, v in row.items() if k.startswith("U_")]
    if any(not (-TOL <= u <= 1 + TOL) for u in us):
        viol.append("range")
    row["violations"] = ";".join(viol)
    row["sec"] = time.perf_counter() - t0
    return row
