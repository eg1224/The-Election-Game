"""Three candidates (N = 3): a symmetric mixed Nash equilibrium.

For N = 3 there is no pure equilibrium (search.py), but Nash's theorem
(Thm 3.23 of the notes; Lecture 9, slide 39) guarantees a mixed one.
The game is not two-person zero-sum, so the LPs of Lecture 9 do not apply
directly; we use the other ideas from the slides instead.

Notation, as in Lecture 9 (slides 28-34): every candidate plays the same
mixed strategy q = (q_1, ..., q_M).  Against two opponents playing q, the
expected payoff of standing at pure position x is
    alpha_x(q) = sum_{y, z} g(x, y, z) q_y q_z .
  * Slides 31-32 ("the inner program is trivial"): a best response to q
    puts all probability on positions with the largest alpha_x(q).
  * Slide 28 (definition of a mixed equilibrium): q is a symmetric
    equilibrium iff alpha_x(q) = v for every x in the support of q, and
    alpha_x(q) <= v for every x outside it (the equaliser idea of
    Prop. 3.22 in the notes).

Method:
  1. Replicator dynamics q_x <- q_x * alpha_x(q) / (q . alpha(q)) to find
     a candidate equilibrium and its support S.
  2. Solve the indifference equations alpha_x(q) = v (x in S),
     sum_x q_x = 1 accurately with scipy.optimize.least_squares.
  3. Verify the equilibrium conditions above.

Run:  python mixed3.py
Output: figures/mixed3.pdf and a summary printed to the screen.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from core import payoffs, uniform_weights

TOL = 1e-9


def payoff_tensor(weights):
    """G[x, y, z] = payoff of a candidate at x when the other two stand at
    y and z (positions 0..M-1 here).  Same tie rule as core.payoffs,
    vectorised with numpy."""
    w = np.asarray([float(a) for a in weights])
    M = len(w)
    x = np.arange(M)[:, None, None]
    y = np.arange(M)[None, :, None]
    z = np.arange(M)[None, None, :]
    G = np.zeros((M, M, M))
    count_x = 1 + (y == x) + (z == x)                  # candidates at x
    for v in range(M):
        dx, dy, dz = abs(v - x), abs(v - y), abs(v - z)
        dmin = np.minimum(np.minimum(dx, dy), dz)
        # number of distinct closest positions: 2 if both v - dmin and
        # v + dmin are occupied (and dmin > 0), otherwise 1
        left = (x == v - dmin) | (y == v - dmin) | (z == v - dmin)
        right = (x == v + dmin) | (y == v + dmin) | (z == v + dmin)
        k = np.where((dmin > 0) & left & right, 2, 1)
        G += np.where(dx == dmin, w[v] / k / count_x, 0.0)
    return G


def alpha(G, q):
    """alpha_x(q) = expected payoff of pure position x against q, q."""
    M = G.shape[0]
    return G.reshape(M, M * M) @ np.kron(q, q)


def replicator(G, iters=20000):
    M = G.shape[0]
    q = np.ones(M) / M
    for _ in range(iters):
        a = alpha(G, q)
        q = q * a / (q @ a)
    return q


def refine(G, q0, support):
    """Solve alpha_x(q) = v for x in the support, sum q = 1."""
    M = G.shape[0]
    S = np.array(support)

    def residual(z):
        q = np.zeros(M)
        q[S] = z[:-1]
        v = z[-1]
        return np.r_[alpha(G, q)[S] - v, q.sum() - 1.0]

    z0 = np.r_[q0[S] / q0[S].sum(), alpha(G, q0)[S].mean()]
    sol = least_squares(residual, z0, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    q = np.zeros(M)
    q[S] = sol.x[:-1]
    return q, sol.x[-1]


def verify(G, q, v):
    """Check the equilibrium conditions of slide 28 / Prop. 3.22."""
    a = alpha(G, q)
    S = q > TOL
    checks = {
        "q is a probability vector": bool(np.all(q >= -TOL)
                                          and abs(q.sum() - 1) < TOL),
        "alpha_x = v on the support": bool(np.all(abs(a[S] - v) < 1e-8)),
        "alpha_x <= v off the support": bool(np.all(a[~S] <= v + 1e-8)),
    }
    return checks, a


def solve(M, weights=None, iters=20000):
    w = uniform_weights(M) if weights is None else weights
    G = payoff_tensor(w)
    q0 = replicator(G, iters)
    support = [x for x in range(M) if q0[x] > 1e-6]
    q, v = refine(G, q0, support)
    checks, a = verify(G, q, v)
    return q, v, checks, a


def main():
    # Check the vectorised payoffs against the exact ones in core.py
    M = 10
    w = uniform_weights(M)
    G = payoff_tensor(w)
    for (x, y, z) in [(0, 2, 2), (3, 7, 7), (4, 4, 4), (1, 5, 8), (9, 0, 9)]:
        exact = float(payoffs((x + 1, y + 1, z + 1), w)[0])
        assert abs(G[x, y, z] - exact) < 1e-12
    print("Payoff tensor agrees with core.py")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, M in zip(axes, [10, 40]):
        q, v, checks, a = solve(M)
        print(f"\nM = {M}")
        print("  support (positions):", [x + 1 for x in range(M) if q[x] > TOL])
        print("  q =", np.round(q, 4))
        print(f"  equilibrium payoff v = {v:.6f}  (100/3 = {100 / 3:.6f})")
        for name, ok in checks.items():
            print(f"  {name}: {ok}")
        ax.bar(range(1, M + 1), q, color="tab:blue")
        ax.set_xlabel("position on spectrum")
        ax.set_ylabel("probability")
        ax.set_title(f"symmetric mixed equilibrium, N = 3, M = {M}")
    fig.tight_layout()
    fig.savefig("figures/mixed3.pdf")
    print("\nSaved figures/mixed3.pdf")
    print("(The replicator dynamics find ONE symmetric equilibrium; this does "
          "not show it is the only one.)")


if __name__ == "__main__":
    main()
