import itertools
import numpy as np

# ----------------------------------------------------------------- market
D_STOCKS = 10
R_UP = np.array([0.050 + 0.030 * i for i in range(D_STOCKS)])    # r_i^+ > 0
R_DN = -np.array([0.0375 + 0.025 * i for i in range(D_STOCKS)])   # r_i^- in (-1,0)
P_UP = np.array([0.52 + 0.010 * i for i in range(D_STOCKS)])     # pairwise distinct

# ------------------------------------------------- grid / utility / discount
L, X0, H = 20, 50, 80
GRID = np.arange(L, H, dtype=float)       # whole-dollar grid {20,...,79}, x0 in G
M = len(GRID)                             # m = 60 grid points
LOW, HIGH = M, M + 1                      # terminal state indices
ALPHA = 0.03                              # CARA coefficient
GAMMA = 0.90                              # weekly discount factor
EPS_PROJ = 1e-9                           # float guard in the floor projection
X0_IDX = int(np.where(GRID == X0)[0][0])


def utility(y):
    return 1.0 - np.exp(-ALPHA * y)


# --------------------------------------------------------- portfolio menu
def build_menu():
    """Finite menu D of dollar-amount vectors (a subset of [0,inf)^d minus {0})."""
    menu = []
    for i in range(D_STOCKS):                              # single-stock positions
        for s in (20, 30, 40, 50, 60, 70):
            a = np.zeros(D_STOCKS); a[i] = s; menu.append(a)
    groups = {"EW": range(10), "LoRisk": range(0, 5), "HiRisk": range(5, 10)}
    for name, idx in groups.items():                       # equal-weight baskets
        for tot in (20, 30, 40, 50, 60, 70):
            a = np.zeros(D_STOCKS); a[list(idx)] = tot / len(idx); menu.append(a)
    return np.array(menu)


MENU = build_menu()
NA = len(MENU)
COST = MENU.sum(axis=1)                                    # b(a)
FEAS = COST[:, None] <= GRID[None, :]                      # FEAS[a, x] : a in A(x)


def label(a_idx):
    """Short readable name of a menu entry: 'S10:40' = $40 in stock 10 (1-indexed); 'EW:60' = $60 spread
    equally over all 10 stocks; 'Lo:/Hi:' = equal spread over stocks 1-5 / 6-10."""
    a = MENU[a_idx]; nz = np.flatnonzero(a)
    if len(nz) == 1:
        return f"S{nz[0] + 1}:{a[nz[0]]:.0f}"
    name = "EW" if len(nz) == 10 else ("Lo" if nz[0] == 0 else "Hi")
    return f"{name}:{a.sum():.0f}"


# ------------------------------------------------ exact one-step law (2^d)
def _outcomes():
    bits = np.array(list(itertools.product([0, 1], repeat=D_STOCKS)))  # 1 = up
    Z = np.where(bits == 1, R_UP, R_DN)
    pr = np.prod(np.where(bits == 1, P_UP, 1 - P_UP), axis=1)
    return Z, pr


Z_ALL, PR_ALL = _outcomes()


def project(y):
    """Phi_G: index of next state for pre-projection wealth y (array)."""
    y = np.asarray(y, dtype=float)
    idx = np.searchsorted(GRID, y + EPS_PROJ, side="right") - 1   # max g <= y
    out = np.where(y + EPS_PROJ < L, LOW, idx)
    return np.where(y >= H - EPS_PROJ, HIGH, out)


def build_mdp():
    """Return T[a,x,s'] (s' in 0..m+1) and R[a,x] = E[U(Y)] (infeasible -> nan)."""
    T = np.zeros((NA, M, M + 2)); R = np.full((NA, M), np.nan)
    for ai in range(NA):
        aZ = Z_ALL @ MENU[ai]                                   # (2^d,)
        Y = GRID[:, None] + aZ[None, :]                         # (m, 2^d)
        S = project(Y)
        U = utility(Y)
        for xi in range(M):
            if FEAS[ai, xi]:
                T[ai, xi] = np.bincount(S[xi], weights=PR_ALL, minlength=M + 2)
                R[ai, xi] = U[xi] @ PR_ALL
    return T, R


def q_from_v(v, T, R):
    """q[a,x] = R + gamma * sum_{x' in G} T v ; -inf where infeasible."""
    q = R + GAMMA * (T[:, :, :M] @ v)
    return np.where(FEAS, q, -np.inf)


def evaluate_policy(pi, T, R):
    """Exact v_pi for a stochastic policy pi[x,a] (rows sum to 1 on feasible a)."""
    Rz = np.nan_to_num(R)
    r_pi = np.einsum("xa,ax->x", pi, Rz)
    P_pi = np.einsum("xa,axs->xs", pi, T[:, :, :M])
    return np.linalg.solve(np.eye(M) - GAMMA * P_pi, r_pi)
