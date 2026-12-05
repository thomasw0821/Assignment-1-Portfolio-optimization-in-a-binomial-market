import argparse, math, os, pickle, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

SEED = 2026
N_EPISODES = 30000
CHECKPOINTS = [100, 300, 1000, 3000, 10000, 30000]
MENU_L = list(c.MENU)
FORCED = [0]                     # counts forced exits (diagnostic; expected 0)
EPSILONS = (0.05, 0.20)
N_TEST = 5000                    # fresh test episodes per policy in Table 2
BATCH = 4096


class Sampler:
    """Draws weekly return vectors Z (independent Bernoulli up/down per stock)."""
    def __init__(self, rng):
        self.rng = rng; self.buf = None; self.i = BATCH
    def z(self):
        if self.i >= BATCH:
            u = self.rng.random((BATCH, c.D_STOCKS))
            self.buf = np.where(u < c.P_UP, c.R_UP, c.R_DN); self.i = 0
        self.i += 1
        return self.buf[self.i - 1]


def step(x_idx, a_idx, smp):
    """One week: returns (reward U(Y), next state index).  Uses Y (pre-projection) for reward/exit."""
    z = smp.z()
    down = bool(z.max() < 0)                                    # all stocks fell this week
    y = c.GRID[x_idx] + MENU_L[a_idx].dot(z)
    if y + c.EPS_PROJ < c.L: nxt = c.LOW                       # scalar fast path of Phi_G
    elif y >= c.H - c.EPS_PROJ: nxt = c.HIGH                   # (whole-dollar grid: floor)
    else: nxt = int(y + c.EPS_PROJ) - c.L
    return 1.0 - math.exp(-c.ALPHA * y), nxt, down


def episode(pi_fn, x0_idx, a0, smp):
    """Simulate to exit.  pi_fn(x) -> action.  a0 optional first action.  Returns trajectory,
    final-exit info.  Exit is automatic: m consecutive all-down weeks lower wealth m times."""
    traj, x, first, t, run_down = [], x0_idx, a0, 0, 0
    while True:
        a = first if first is not None else pi_fn(x); first = None
        r, xn, down = step(x, a, smp); t += 1
        run_down = run_down + 1 if down else 0
        if run_down >= c.M and xn < c.M:       # m consecutive all-down weeks force exit
            xn = c.LOW; FORCED[0] += 1         # (never triggers: each all-down week already
        traj.append((x, a, r))                 #  lowers the grid wealth, so exit happens by itself)
        if xn >= c.M:
            return traj, xn, t
        x = xn


def first_visit_update(traj, q, n):
    """Discounted return from first visit of each (x,a); update sample means."""
    G, rets = 0.0, [0.0] * len(traj)
    for k in range(len(traj) - 1, -1, -1):
        G = traj[k][2] + c.GAMMA * G; rets[k] = G
    seen = set()
    for k, (x, a, _) in enumerate(traj):
        if (x, a) in seen: continue
        seen.add((x, a))
        n[x, a] += 1; q[x, a] += (rets[k] - q[x, a]) / n[x, a]
    return seen


def improve(q, g, visited_states):
    for x in visited_states:                       # tie rule: lowest menu index among maxima
        qs = np.where(c.FEAS[:, x], q[x], -np.inf)
        g[x] = int(np.argmax(qs))


def policy_matrix(g, eps):
    pi = np.zeros((c.M, c.NA))
    for x in range(c.M):
        feas = np.flatnonzero(c.FEAS[:, x])
        pi[x, feas] = eps / len(feas); pi[x, g[x]] += 1 - eps
    return pi


def run(kind, eps, seed, T, R, v_star, init_pol, n_episodes, checkpoints):
    rng = np.random.default_rng(seed); smp = Sampler(rng)
    q = np.zeros((c.M, c.NA)); cnt = np.zeros((c.M, c.NA)); g = init_pol.copy()   # q0 = 0
    feas_lists = [np.flatnonzero(c.FEAS[:, x]) for x in range(c.M)]
    pairs = [(x, a) for x in range(c.M) for a in feas_lists[x]]
    gaps, g0, lens = {}, {}, []
    t0 = time.time()
    for n in range(1, n_episodes + 1):
        if kind == "ES":      # exploring starts: uniform over all feasible (x,a) pairs
            x0, a0 = pairs[rng.integers(len(pairs))]
            traj, _, t = episode(lambda x: g[x], x0, a0, smp)
        else:                 # on-policy eps-greedy from x0, first action included
            def pi_fn(x):
                if rng.random() < eps: return feas_lists[x][rng.integers(len(feas_lists[x]))]
                return g[x]
            traj, _, t = episode(pi_fn, c.X0_IDX, None, smp)
        lens.append(t)
        seen = first_visit_update(traj, q, cnt)
        improve(q, g, {x for x, _ in seen})
        if n in checkpoints:
            pi = policy_matrix(g, 0.0 if kind == "ES" else eps)          # frozen pi_n, known law
            gaps[n] = v_star[c.X0_IDX] - c.evaluate_policy(pi, T, R)[c.X0_IDX]
            g0[n] = int(g[c.X0_IDX])
    return dict(gaps=gaps, g0=g0, g=g.copy(), mean_len=float(np.mean(lens)), max_len=int(max(lens)),
                secs=time.time() - t0)


def test_policy(pi_fn, n_test, seed):
    smp = Sampler(np.random.default_rng(seed))
    low = high = 0; weeks = []
    for _ in range(n_test):
        traj, xn, t = episode(pi_fn, c.X0_IDX, None, smp)
        low += xn == c.LOW; high += xn == c.HIGH; weeks.append(t)
    return low / n_test, high / n_test, float(np.mean(weeks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--only", default=None, help="train only this run (ES, eps0.05, eps0.2) and cache it")
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    T, R = c.build_mdp()
    v_star = np.load("results/task2.npz")["v"]          # converged policy-iteration benchmark
    cost_masked = np.where(c.FEAS, c.COST[:, None], np.inf)
    init_pol = cost_masked.argmin(axis=0)                # same initial policy as Task 2 (cheapest)
    N = 300 if args.pilot else N_EPISODES
    cps = {100, 300} if args.pilot else set(CHECKPOINTS)

    runs = {"ES": ("ES", 0.0, SEED)}
    for k, e in enumerate(EPSILONS): runs[f"eps{e}"] = ("EPS", e, SEED + 1 + k)
    res = {}
    for name, (kind, e, s) in runs.items():
        cache = f"results/run_{name}.pkl"
        if args.only and name != args.only and not os.path.exists(cache): continue
        if args.only == name or not os.path.exists(cache) or args.pilot:
            res[name] = run(kind, e, s, T, R, v_star, init_pol, N, cps)
            if not args.pilot: pickle.dump(res[name], open(cache, "wb"))
        else:
            res[name] = pickle.load(open(cache, "rb"))      # reuse a finished run
        r = res[name]
        print(f"{name}: mean episode length {r['mean_len']:.1f}, max {r['max_len']}, {r['secs']:.0f}s")
        for n in sorted(r["gaps"]):
            print(f"   n={n:6d} gap={r['gaps'][n]:.4f} g(x0)={c.label(r['g0'][n])}")
    if args.pilot or args.only or len(res) < len(runs): raise SystemExit

    print("forced exits by the m-consecutive-all-down rule (should be 0):", FORCED[0])
    # Figure 3
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    names = {"ES": "exploring starts (greedy)", f"eps{EPSILONS[0]}": rf"$\varepsilon={EPSILONS[0]}$",
             f"eps{EPSILONS[1]}": rf"$\varepsilon={EPSILONS[1]}$"}
    for name, r in res.items():
        ns = sorted(r["gaps"]); ax.plot(ns, [r["gaps"][n] for n in ns], "o-", lw=1.5, label=names[name])
    ax.set_xscale("log"); ax.set_xlabel("training episodes $n$")
    ax.set_ylabel(r"$v^*(x_0)-v_{\pi_n}(x_0)$"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig("exploration_sensitivity.pdf")
    print("saved exploration_sensitivity.pdf")
    for name, r in res.items():
        n1, n2 = min(r["gaps"]), max(r["gaps"])
        print(f"caption {name}: g(x0) first ckpt n={n1}: {c.label(r['g0'][n1])}; last n={n2}: {c.label(r['g0'][n2])}")

    # Table 2: fresh episodes, same N for both policies (different seeds from training)
    eps_t = EPSILONS[0]
    g_es, g_eps = res["ES"]["g"], res[f"eps{eps_t}"]["g"]
    feas_lists = [np.flatnonzero(c.FEAS[:, x]) for x in range(c.M)]
    rng_t = np.random.default_rng(SEED + 100)
    def es_fn(x): return g_es[x]
    def eps_fn(x):
        if rng_t.random() < eps_t: return feas_lists[x][rng_t.integers(len(feas_lists[x]))]
        return g_eps[x]
    t_es = test_policy(es_fn, N_TEST, SEED + 200)
    t_eps = test_policy(eps_fn, N_TEST, SEED + 201)
    print("Table2 ES  (low, high, mean weeks):", t_es)
    print(f"Table2 eps={eps_t}:", t_eps)
    with open("results/table2.tex", "w") as f:
        f.write(f"Greedy after exploring starts & {t_es[0]:.3f} & {t_es[1]:.3f} & {t_es[2]:.1f}\\\\\n")
        f.write(f"$\\varepsilon$-greedy ($\\varepsilon={eps_t}$) & {t_eps[0]:.3f} & {t_eps[1]:.3f} & {t_eps[2]:.1f}\\\\\n")
