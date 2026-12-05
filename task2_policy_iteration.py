import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

TIE_TOL = 1e-10
SHOW_WEALTH = [20, 35, 50, 65, 79]


def det_to_stoch(pol):
    pi = np.zeros((c.M, c.NA)); pi[np.arange(c.M), pol] = 1.0
    return pi


def policy_iteration(T, R, pol0):
    pol, pols, vals = pol0.copy(), [pol0.copy()], []
    while True:
        v = c.evaluate_policy(det_to_stoch(pol), T, R)
        vals.append(v)
        q = c.q_from_v(v, T, R)
        best = q.argmax(axis=0)
        cur_q = q[pol, np.arange(c.M)]
        new = np.where(q[best, np.arange(c.M)] > cur_q + TIE_TOL, best, pol)
        if np.array_equal(new, pol):
            return pol, v, pols, vals
        pol = new; pols.append(pol.copy())


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    T, R = c.build_mdp()
    # initial policy: cheapest feasible portfolio
    cost_masked = np.where(c.FEAS, c.COST[:, None], np.inf)
    pol0 = cost_masked.argmin(axis=0)
    pol, v, pols, vals = policy_iteration(T, R, pol0)
    J = len(vals) - 1
    print(f"policy iteration converged: {J} improvement rounds (stable at round {J}); initial policy = cheapest portfolio ({c.label(pol0[0])})")
    print(f"v_pi(x0) per round:", [round(x[c.X0_IDX], 6) for x in vals])

    t1 = np.load("results/task1.npz")
    diff = np.max(np.abs(v - t1["v"]))
    print(f"max_x |v_PI - v_VI| = {diff:.3e}")
    q = c.q_from_v(v, T, R)
    differ = [x for x in range(c.M) if pol[x] != t1["greedy"][x]]
    print(f"states where PI policy != VI greedy: {len(differ)}")
    for x in differ[:10]:
        a1, a2 = pol[x], t1["greedy"][x]
        print(f"  x={c.GRID[x]:.0f}: PI {c.label(a1)} (q={q[a1,x]:.10f}) vs VI {c.label(a2)} (q={q[a2,x]:.10f}); |dq|={abs(q[a1,x]-q[a2,x]):.2e}")
    if differ:
        print("max |dq| over differing states:", max(abs(q[pol[x], x] - q[t1['greedy'][x], x]) for x in differ))

    rows = []
    for w in SHOW_WEALTH:
        i = int(np.where(c.GRID == w)[0][0])
        rows.append((w, c.label(pols[0][i]), c.label(pols[min(1, len(pols) - 1)][i]), c.label(pol[i])))
        print("Table1", rows[-1])
    with open("results/table1.tex", "w") as f:
        for r in rows:
            f.write(f"{r[0]} & {r[1]} & {r[2]} & {r[3]}\\\\\n")
    np.savez("results/task2.npz", v=v, pol=pol)

    fig, ax = plt.subplots(figsize=(5.2, 2.3))
    ax.plot(range(len(vals)), [x[c.X0_IDX] for x in vals], "o-", lw=1.6)
    ax.set_xlabel("policy round $j$"); ax.set_ylabel(r"$v_{\pi_j}(x_0)$")
    ax.grid(alpha=.3); fig.tight_layout(); fig.savefig("policy_iteration.pdf")
    print("saved policy_iteration.pdf")
