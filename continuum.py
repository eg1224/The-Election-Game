"""Continuous spectra and non-uniform voters (problem part (b)).

Part A -- exact continuous payoffs.
  Voters have a continuous distribution with cumulative distribution
  function F on the real line.  Candidates at the distinct positions
  t_1 < ... < t_k split the line at the midpoints; the voters between
  two midpoints go to the position between them, shared equally by the
  candidates standing there.  So the group at t_j receives
      F((t_j + t_{j+1}) / 2) - F((t_{j-1} + t_j) / 2)
  (with F = 0 at the far left and F = 1 at the far right), times 100.
  We test a proposed profile by trying every unilateral deviation on a
  fine grid, plus points just beside every other candidate.

Part B -- from discrete to continuous.
  Cut the distribution into M equal-width bins, give each bin its voter
  mass, and run the exhaustive search (Algorithm 1, search.py) for growing
  M.  If the discrete equilibria approach the continuous ones, the
  discrete model is a good approximation; differences are lattice effects.

Part C -- bimodal voters (optional extension).
  A mixture of two normal distributions; how does the number of pure
  equilibria change as the two peaks move apart?

Run:  python continuum.py
Output: figures/limit.pdf, results/continuum.txt
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from search import all_equilibria

EPS = 1e-7
GAIN_TOL = 1e-6


# ---------------------------------------------------------------------------
# Voter distributions (cumulative distribution functions)
# ---------------------------------------------------------------------------
def uniform_cdf(t):
    return np.clip(t, 0.0, 1.0)


def normal_cdf(t, mu=0.0, sigma=1.0):
    return norm.cdf(t, mu, sigma)


def bimodal_cdf(t, d):
    """Equal mixture of N(-d/2, 1) and N(d/2, 1)."""
    return 0.5 * norm.cdf(t, -d / 2, 1) + 0.5 * norm.cdf(t, d / 2, 1)


# ---------------------------------------------------------------------------
# Part A: exact continuous payoffs
# ---------------------------------------------------------------------------
def cont_payoffs(profile, F):
    """Percentage vote share of each candidate, voters with cdf F."""
    pos = sorted(set(profile))
    g = [0.0] * len(profile)
    for j, t in enumerate(pos):
        lo = F((pos[j - 1] + t) / 2) if j > 0 else 0.0
        hi = F((t + pos[j + 1]) / 2) if j < len(pos) - 1 else 1.0
        group = [i for i, s in enumerate(profile) if s == t]
        for i in group:
            g[i] = 100 * (hi - lo) / len(group)
    return g


def best_deviation(profile, F, lo, hi, grid_size=4001):
    """Largest gain any single candidate can get by moving.
    Returns (gain, i, new_position)."""
    current = cont_payoffs(profile, F)
    others_pts = set()
    for s in profile:
        others_pts.update([s - EPS, s, s + EPS])
    targets = np.unique(np.r_[np.linspace(lo, hi, grid_size),
                              list(others_pts)])
    best = (-np.inf, None, None)
    for i in range(len(profile)):
        for t in targets:
            new = list(profile)
            new[i] = float(t)
            gain = cont_payoffs(tuple(new), F)[i] - current[i]
            if gain > best[0]:
                best = (gain, i, float(t))
    return best


def check(name, profile, F, lo, hi, out):
    gain, i, t = best_deviation(profile, F, lo, hi)
    verdict = "EQUILIBRIUM" if gain <= GAIN_TOL else "not an equilibrium"
    line = (f"  {name:38s} {tuple(round(float(s), 4) for s in profile)}: "
            f"best deviation gain = {gain:+.4f}  -> {verdict}")
    if gain > GAIN_TOL:
        line += f"  (candidate {i + 1} moves to {t:.4f})"
    out.append(line)


# ---------------------------------------------------------------------------
# Part B: discretisation into M bins
# ---------------------------------------------------------------------------
def binned_weights(F, lo, hi, M):
    """Voter mass (in %) of M equal-width bins of [lo, hi], renormalised."""
    edges = np.linspace(lo, hi, M + 1)
    mass = np.diff(F(edges))
    return list(100 * mass / mass.sum())


def bin_centre(x, lo, hi, M):
    """Real-line coordinate of position x in 1..M."""
    return lo + (x - 0.5) * (hi - lo) / M


def main():
    out = []

    # ---------------- Part A ----------------
    out.append("PART A: exact continuous payoffs")
    out.append(" Uniform voters on [0, 1]:")
    U = (uniform_cdf, 0.0, 1.0)
    check("N = 2, both at the median", (0.5, 0.5), *U, out)
    check("N = 3, spread out", (0.25, 0.5, 0.75), *U, out)
    check("N = 4, pairs at the quartiles", (0.25, 0.25, 0.75, 0.75), *U, out)
    check("N = 5, (1/6, 1/6, 1/2, 5/6, 5/6)",
          (1 / 6, 1 / 6, 1 / 2, 5 / 6, 5 / 6), *U, out)
    out.append(" Normal voters N(0, 1):")
    Nm = (normal_cdf, -4.0, 4.0)
    q1 = norm.ppf(0.25)
    check("N = 2, both at the median", (0.0, 0.0), *Nm, out)
    check("N = 4, pairs at the quartiles", (q1, q1, -q1, -q1), *Nm, out)
    out.append("  (Add your own candidate profiles here, e.g. for N = 3 or 5.)")

    # ---------------- Part B ----------------
    out.append("\nPART B: discretised spectra, number of pure equilibria")
    M_values = [10, 20, 30, 40]
    cases = {"uniform": (uniform_cdf, 0.0, 1.0),
             "normal": (normal_cdf, -3.0, 3.0)}
    counts = {}
    uniform_N4_positions = {}
    for name, (F, lo, hi) in cases.items():
        for N in (2, 3, 4):
            counts[(name, N)] = []
            for M in M_values:
                eqs = all_equilibria(N, M, binned_weights(F, lo, hi, M))
                counts[(name, N)].append(len(eqs))
                if name == "uniform" and N == 4:
                    uniform_N4_positions[M] = [
                        [bin_centre(x, lo, hi, M) for x in e] for e in eqs]
            out.append(f"  {name:7s} N = {N}: M = {M_values} -> "
                       f"{counts[(name, N)]} equilibria")

    # ---------------- Part C ----------------
    out.append("\nPART C: bimodal voters (two normal peaks a distance d apart), "
               "M = 20 bins on [-d/2-3, d/2+3]")
    for d in [0, 1, 2, 3, 4, 5, 6]:
        lo, hi = -d / 2 - 3, d / 2 + 3
        w = binned_weights(lambda t: bimodal_cdf(t, d), lo, hi, 20)
        res = [len(all_equilibria(N, 20, w)) for N in (2, 3, 4)]
        out.append(f"  d = {d}: equilibria for N = 2, 3, 4: {res}")

    text = "\n".join(out)
    print(text)
    with open("results/continuum.txt", "w") as f:
        f.write(text + "\n")

    # ---------------- Figure ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    for M, eqs in uniform_N4_positions.items():
        for e in eqs:
            ax.plot([M] * len(e), e, "o", color="tab:blue", markersize=5)
    for level in (0.25, 0.75):
        ax.axhline(level, linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("number of positions M")
    ax.set_ylabel("equilibrium positions (scaled to [0, 1])")
    ax.set_title("uniform voters, N = 4 (dashed: 1/4 and 3/4)")

    ax = axes[1]
    styles = {("uniform", 2): "-o", ("uniform", 3): "-s", ("uniform", 4): "-^",
              ("normal", 2): "--o", ("normal", 3): "--s", ("normal", 4): "--^"}
    for key, c in counts.items():
        ax.plot(M_values, c, styles[key], label=f"{key[0]}, N = {key[1]}")
    ax.set_xlabel("number of positions M")
    ax.set_ylabel("number of pure equilibria")
    ax.set_title("uniform (solid) vs normal (dashed) voters")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/limit.pdf")
    print("Saved figures/limit.pdf and results/continuum.txt")


if __name__ == "__main__":
    main()
