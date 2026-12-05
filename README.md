In my assignment, I used three methods to maximize expected discounted CARA utility in one finite MDP corresponding to 3 tasks, which are:
value iteration, policy iteration, first-visit Monte Carlo control.

## Files
| File | Purpose |
|---|---|
| `common.py` | The shared market, wealth grid, portfolio menu and exact MDP (kernel `T`, rewards `R`). No randomness. |
| `task1_value_iteration.py` | Task 1: value iteration -> `value_iteration.pdf` (Figure 1) |
| `task2_policy_iteration.py` | Task 2: policy iteration -> `policy_iteration.pdf` (Figure 2), Table 1 (stdout + `results/table1.tex`), agreement check with Task 1 |
| `task3_mc_control.py` | Task 3: exploring starts + two epsilon-greedy runs -> `exploration_sensitivity.pdf` (Figure 3), Table 2 (stdout + `results/table2.tex`) |
| `report.tex`, `report.pdf` | 2-page report in both tex and exported pdf format |

## Setup
Python >= 3.9.
```bash
pip install -r requirements.txt
```

## Run (from the repository root; order matters)
```bash
python task1_value_iteration.py     #Figure 1, results
python task2_policy_iteration.py    #Figure 2, Table 1, results
python task3_mc_control.py          #Figure 3, Table 2
```
Task 2 needs `results/task1.npz`; Task 3 needs `results/task2.npz` (the converged policy-iteration value is the
benchmark `v*`). Optional: `python task3_mc_control.py --pilot` (300 episodes, prints episode lengths);
`--only ES|eps0.05|eps0.2` trains and caches a single run in `results/run_*.pkl`
(delete these files to retrain from scratch). Compile the report with `pdflatex report.tex` (twice).

Expected headline numbers: `v*(x0=50)=8.45496`, greedy portfolio at `x0` = `Hi:50`; Task 1 converges in 172 sweeps;
policy iteration needs 3 improvement rounds and matches Task 1 to 8.5e-8.

## Design choices (all fixed across tasks)
* Market: d = 10 stocks, up/down returns `r+_i = 0.05+0.03(i-1)`, `r-_i = -(0.0375+0.025(i-1))`,
  up probabilities `p_i = 0.52+0.01(i-1)` (pairwise distinct).
* Wealth: `L=20, x0=50, H=80`, whole-dollar grid `{20,...,79}` (m=60). `alpha=0.03, gamma=0.9`.
* Menu: 78 portfolios ($20-$70 in one stock; or equal split over stocks 1-10 / 1-5 / 6-10 with totals $20-$70);
  `min b(a) = 20 = L`. Label `S3:50` = $50 in stock 3; `EW/Lo/Hi:s` = $s split equally over stocks 1-10 / 1-5 / 6-10.
* Known law (Tasks 1-2) is computed exactly by enumerating all 2^10 = 1024 return vectors.
  Reward and exit use the pre-projection wealth `Y`; next budget is `Phi_G(Y)` (floor to the grid).
* Task 1: `v0=0`, tolerance `eta=1e-8`.
* Task 2: initial policy = cheapest feasible portfolio; exact policy evaluation (linear solve);
  improvement keeps the current action unless another beats it by > 1e-10.
* Task 3: seeds 2026 (exploring starts), 2027 (eps=0.05), 2028 (eps=0.2); `q0 = 0`; ties -> lowest menu index;
  same initial policy as Task 2; exploring-start pairs uniform over all feasible `(x,a)`;
  30,000 episodes per run, checkpoints 100, 300, 1e3, 3e3, 1e4, 3e4; episodes are simulated to exit;
  forced exit after `m=60` consecutive all-down weeks is implemented with a counter (it never triggers,
  since every all-down week already lowers the grid wealth; the script prints the trigger count);
  checkpoint gaps evaluated exactly under the known law (greedy policy for ES, the eps-greedy policy otherwise).
  Table 2: 5,000 fresh episodes per policy (seeds 2226/2227).
* Why this market: with small positions or a wide grid the optimal policy survives for >1e5 weeks, so episodes
  cannot be simulated to exit; the volatile market with minimum stake = L gives E[tau] ~ 520 weeks under `pi*`.
