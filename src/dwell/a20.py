import dataclasses
import time

from .a18 import TOL
from .a19 import Learner, SUPPORT, prob_goal_obs
from .instances import make_instance_k
from .m0 import DEAD, Model
from .m0u import GoalDP, ceps_policy, need_of, prob_goal, ru_policy


class Learner20(Learner):
    def __init__(self, inst, need, support=SUPPORT):
        super().__init__(inst, need, support)
        self.ru_nom = ru_policy(self.mb, self.ceps_nom, need)

    def state_in(self, s, obs):
        t, cur, x, killed = obs
        Dmax = self.mod[s].D[-1]
        prog = tuple(DEAD if killed[j] else min(x[j], Dmax - 1) for j in range(len(x)))
        return (t, cur, self.mod[s].canon(t, prog))

    def ru_clamp(self, obs, acc):
        t, cur, x, killed = obs
        prog = tuple(DEAD if killed[j] else min(x[j], self.mb.D[-1] - 1) for j in range(len(x)))
        return self.ru_nom((t, cur, self.mb.canon(t, prog)), acc)


class Timed:
    def __init__(self, f):
        self.f, self.t, self.n = f, 0.0, 0

    def __call__(self, obs, acc):
        t0 = time.perf_counter()
        j = self.f(obs, acc)
        self.t += time.perf_counter() - t0
        self.n += 1
        return j


METHODS = ("NOM", "CLAMP", "RU_CLAMP", "ADAPT", "ADAPT_V")


def eval_row(cfg, n, rho, s, a, lam, cond, idx, level):
    t0 = time.perf_counter()
    D0 = tuple(cfg["D0"])
    inst, real = make_instance_k(cfg["eval_seed"], idx, n, rho, s, a, D=D0, value_set=tuple(cfg["value_set"]), u_low=cfg["u_low"])
    Dt = tuple(cfg["conditions"][cond])
    mt = Model(dataclasses.replace(inst, D=Dt))
    need = need_of(inst.values, lam)
    row = dict(n=n, rho=rho, s=s, a=a, lam=lam, cond=cond, D_true=str(Dt), idx=idx, need=need, W=float(sum(inst.values)), **real)
    L = Learner20(inst, need, cfg.get("support", SUPPORT))
    late, viol = 0, []
    pols = dict(NOM=L.nom, CLAMP=L.clamp, RU_CLAMP=L.ru_clamp, ADAPT=L.adapt, ADAPT_V=L.adapt_v)
    for name in METHODS:
        tp = Timed(pols[name])
        u, lt = prob_goal_obs(inst, Dt, tp, need)
        row["U_" + name] = u
        row["ms_" + name] = 1000.0 * tp.t / tp.n if tp.n else 0.0
        row["calls_" + name] = tp.n
        late += lt
    ceps_t = ceps_policy(mt, need)
    row["U_CEPS_T"] = prob_goal(mt, ceps_t, need)
    row["U_RU_CEP_T"] = prob_goal(mt, ru_policy(mt, ceps_t, need), need)
    if level == "exact":
        row["U_opt_T"] = GoalDP(mt, need).value
        if any(row["U_" + m] > row["U_opt_T"] + TOL for m in METHODS + ("CEPS_T", "RU_CEP_T")):
            viol.append("above_optimum")
    if cond == "1.0" and (abs(row["U_NOM"] - row["U_CEPS_T"]) > TOL or abs(row["U_RU_CLAMP"] - row["U_RU_CEP_T"]) > TOL):
        viol.append("cond1_differs")
    if late:
        viol.append("late_kill")
    if any(not (-TOL <= v <= 1 + TOL) for k, v in row.items() if k.startswith("U_")):
        viol.append("range")
    row["violations"] = ";".join(viol)
    row["sec"] = time.perf_counter() - t0
    return row
