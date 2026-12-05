import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

ETA = 1e-8


def value_iteration(T, R, eta=ETA):
    v = np.zeros(c.M)
    hist = [v[c.X0_IDX]]
    while True:
        q = c.q_from_v(v, T, R)
        v_new = q.max(axis=0)
        delta = np.max(np.abs(v_new - v))
        v = v_new
        hist.append(v[c.X0_IDX])
        if delta <= eta:
            break
    q = c.q_from_v(v, T, R)
    return v, q.argmax(axis=0), np.array(hist), len(hist) - 1


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    T, R = c.build_mdp()
    v, greedy, hist, K = value_iteration(T, R)
    print(f"converged after {K} sweeps (eta={ETA:g})")
    print(f"v(x0={c.X0}) = {v[c.X0_IDX]:.6f}; greedy portfolio at x0 = {c.label(greedy[c.X0_IDX])}")
    np.savez("results/task1.npz", v=v, greedy=greedy, hist=hist)

    fig, ax = plt.subplots(figsize=(5.2, 2.3))
    ax.plot(np.arange(len(hist)), hist, lw=1.6)
    ax.set_xlabel("sweep $k$"); ax.set_ylabel(r"$v_k(x_0)$")
    ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig("value_iteration.pdf")
    print("saved value_iteration.pdf")
