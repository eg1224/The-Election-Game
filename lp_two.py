"""Two candidates (N = 2), analysed with the methods of Lecture 9.

The election game with N = 2 is constant-sum: g_A + g_B = 100 for every
profile.  Subtracting 50 from every payoff gives an equivalent two-person
zero-sum game (Lecture 9, slide 3):
    a_ij = g_A(i, j) - 50     = what CP "pays" RP,
where RP (row player, candidate A) stands at position i and CP (column
player, candidate B) stands at position j.  Subtracting a constant from
all payoffs changes nobody's best responses, so the equilibria are the
same.

We then follow the lecture in order:
  1. Dominance (slides 9-17): repeated removal of dominated strategies.
  2. Security strategies and pure Nash equilibria (slides 18-25):
     alpha_i = min_j a_ij, beta_j = max_i a_ij, equilibrium iff
     alpha_{i*} = beta_{j*}.
  3. Mixed strategies via linear programming (slides 26-38):
     the CP and RP linear programmes.
  4. The minimax theorem (slide 39): V_RP = V_CP.

Run:  python lp_two.py [M]      (default M = 10)
Output is printed and saved to results/lp_two.txt.
"""
import sys
import numpy as np
from scipy.optimize import linprog

from core import payoffs, uniform_weights


# ---------------------------------------------------------------------------
# Payoff matrix
# ---------------------------------------------------------------------------
def payoff_matrix(M, weights=None):
    """M x M matrix with entries a_ij = g_A(i, j) - 50."""
    w = uniform_weights(M) if weights is None else weights
    A = np.zeros((M, M))
    for i in range(1, M + 1):
        for j in range(1, M + 1):
            A[i - 1, j - 1] = float(payoffs((i, j), w)[0]) - 50
    return A


# ---------------------------------------------------------------------------
# 1. Dominance (slide 16)
# ---------------------------------------------------------------------------
def row_dominated(A, rows, cols, i, k):
    """Row i is dominated by row k (slide 16): a_kj >= a_ij for all
    remaining j, and a_kj > a_ij for some j."""
    diff = A[np.ix_([k], cols)] - A[np.ix_([i], cols)]
    return np.all(diff >= 0) and np.any(diff > 0)


def col_dominated(A, rows, cols, j, k):
    """Column j is dominated by column k (slide 16): a_ik <= a_ij for all
    remaining i, and a_ik < a_ij for some i (CP wants to pay less)."""
    diff = A[np.ix_(rows, [k])] - A[np.ix_(rows, [j])]
    return np.all(diff <= 0) and np.any(diff < 0)


def iterated_dominance(A, order="lowest-first"):
    """Repeatedly remove a dominated row or column, as in the running
    example of the slides.

    order = "lowest-first"  : remove the first dominated strategy found,
                              scanning from position 1 upwards;
            "highest-first" : the same, scanning from position M downwards;
            "simultaneous"  : remove ALL currently dominated strategies at
                              once in each round.
    Returns the surviving rows and columns (as positions 1..M) and the log.
    """
    M = A.shape[0]
    rows, cols = list(range(M)), list(range(M))
    log = []
    scan = (lambda L: L) if order != "highest-first" else (lambda L: L[::-1])
    while True:
        dom_rows = [i for i in scan(rows)
                    if any(row_dominated(A, rows, cols, i, k)
                           for k in rows if k != i)]
        dom_cols = [j for j in scan(cols)
                    if any(col_dominated(A, rows, cols, j, k)
                           for k in cols if k != j)]
        if not dom_rows and not dom_cols:
            break
        if order == "simultaneous":
            rows = [i for i in rows if i not in dom_rows]
            cols = [j for j in cols if j not in dom_cols]
            log.append(f"remove rows {[i + 1 for i in dom_rows]}, "
                       f"columns {[j + 1 for j in dom_cols]}")
        elif dom_rows:
            rows.remove(dom_rows[0])
            log.append(f"remove row {dom_rows[0] + 1}")
        else:
            cols.remove(dom_cols[0])
            log.append(f"remove column {dom_cols[0] + 1}")
    return [i + 1 for i in rows], [j + 1 for j in cols], log


# ---------------------------------------------------------------------------
# 2. Security strategies and pure Nash equilibria (slides 20-25)
# ---------------------------------------------------------------------------
def security_strategies(A):
    """alpha_i = min_j a_ij (RP's worst case for row i),
    beta_j  = max_i a_ij (CP's worst-case cost for column j)."""
    alpha = A.min(axis=1)
    beta = A.max(axis=0)
    return alpha, beta


def pure_nash_equilibria(A):
    """All pure Nash equilibria (i*, j*) of the zero-sum game: a_{i*j*} is
    the minimum of its row and the maximum of its column, which is the
    same as alpha_{i*} = beta_{j*} (slide 25)."""
    alpha, beta = security_strategies(A)
    eqs = []
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if np.isclose(A[i, j], alpha[i]) and np.isclose(A[i, j], beta[j]):
                eqs.append((i + 1, j + 1))
    return eqs


# ---------------------------------------------------------------------------
# 3. Mixed strategies by linear programming (slides 36 and 38)
# ---------------------------------------------------------------------------
def solve_cp_lp(A):
    """Column player's LP (slide 36):
         min tau  s.t.  tau >= sum_j q_j a_ij  for all i,
                        sum_j q_j = 1,  q_j >= 0.
    Variables x = (q_1, ..., q_n, tau)."""
    m, n = A.shape
    c = np.r_[np.zeros(n), 1.0]                      # minimise tau
    A_ub = np.c_[A, -np.ones(m)]                     # sum_j q_j a_ij - tau <= 0
    b_ub = np.zeros(m)
    A_eq = np.r_[np.ones(n), 0.0].reshape(1, -1)     # sum_j q_j = 1
    bounds = [(0, None)] * n + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=bounds, method="highs")
    return res.x[:n], res.x[n]


def solve_rp_lp(A):
    """Row player's LP (slide 38):
         max tau  s.t.  tau <= sum_i p_i a_ij  for all j,
                        sum_i p_i = 1,  p_i >= 0.
    Variables x = (p_1, ..., p_m, tau)."""
    m, n = A.shape
    c = np.r_[np.zeros(m), -1.0]                     # maximise tau
    A_ub = np.c_[-A.T, np.ones(n)]                   # tau - sum_i p_i a_ij <= 0
    b_ub = np.zeros(n)
    A_eq = np.r_[np.ones(m), 0.0].reshape(1, -1)     # sum_i p_i = 1
    bounds = [(0, None)] * m + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=bounds, method="highs")
    return res.x[:m], res.x[m]


def fmt(v):
    return "(" + ", ".join(f"{x + 0.0:.3f}" for x in v) + ")"   # +0.0 avoids "-0.000"


def main(M=10):
    out = []
    A = payoff_matrix(M)
    out.append(f"Election game, N = 2, M = {M}")
    out.append("Payoff matrix a_ij = g_A(i, j) - 50  (rows: RP at i, "
               "columns: CP at j)")
    out.append(np.array2string(A, precision=1, suppress_small=True,
                               max_line_width=120))

    out.append("\n1. Repeated removal of dominated strategies (slide 16)")
    for order in ["lowest-first", "highest-first", "simultaneous"]:
        rows, cols, log = iterated_dominance(A, order)
        out.append(f"  order = {order:14s}: surviving rows {rows}, "
                   f"columns {cols}")
    out.append("  (Compare the three orders: does the result depend on the "
               "order of removal?  Cf. Prop. 2.14 of the notes.)")

    out.append("\n2. Security strategies (slides 20-23)")
    alpha, beta = security_strategies(A)
    out.append(f"  alpha_i = min_j a_ij : {fmt(alpha)}")
    out.append(f"  beta_j  = max_i a_ij : {fmt(beta)}")
    out.append(f"  max_i alpha_i = {alpha.max():.3f},  "
               f"min_j beta_j = {beta.min():.3f}")
    out.append(f"  pure Nash equilibria (alpha_i* = beta_j*): "
               f"{pure_nash_equilibria(A)}")

    out.append("\n3. Mixed strategies by linear programming (slides 36, 38)")
    q, V_cp = solve_cp_lp(A)
    p, V_rp = solve_rp_lp(A)
    out.append(f"  CP LP: q* = {fmt(np.abs(q))},  V_CP = {V_cp + 0.0:.6f}")
    out.append(f"  RP LP: p* = {fmt(np.abs(p))},  V_RP = {V_rp + 0.0:.6f}")
    out.append("  (The solver returns ONE optimal vertex; other optimal "
               "strategies may exist.)")

    out.append("\n4. Minimax theorem (slide 39)")
    out.append(f"  V_RP = V_CP ?  {np.isclose(V_rp, V_cp)}   "
               f"value of the game (vote share of A) = {V_rp + 50:.3f}")

    text = "\n".join(out)
    print(text)
    with open("results/lp_two.txt", "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
