"""Algorithm 1 of the report: exhaustive search for pure Nash equilibria.

A pure Nash equilibrium (Lecture 9, slide 25) is a profile in which no
player has an incentive to unilaterally deviate.  Candidates are
interchangeable, so a profile is described by a multiset of positions,
i.e. by the vector of counts c[x] = number of candidates at position x.
We loop over all C(N+M-1, N) multisets and test every unilateral deviation.
Because the search is exhaustive, its output is a (computer-assisted)
proof for every (N, M) it covers.

Speed: payoffs are computed from the counts vector with prefix sums, in
floating point with tolerance TOL.  The function `cross_check` compares
this fast routine with the exact routine in core.py.

Run:  python search.py                 (default: M = 10 and 11, N = 2..12)
      python search.py 10 2 8          (M = 10, N = 2..8)
Output: results/counts.csv and results/equilibria_M{M}.txt
"""
import sys
import csv
from itertools import combinations_with_replacement
from math import comb

from core import payoffs as exact_payoffs, uniform_weights, is_equilibrium

TOL = 1e-9


# ---------------------------------------------------------------------------
# Fast payoff from a counts vector (same tie rule as core.payoffs)
# ---------------------------------------------------------------------------
def prefix_sums(weights):
    P = [0.0]
    for w in weights:
        P.append(P[-1] + float(w))
    return P                       # sum of w_v for v in [l, r] = P[r] - P[l-1]


def group_payoff(y, counts, w, P):
    """Total vote share of the group of candidates standing at y, given the
    counts vector (counts[y] >= 1).  Positions are 1..M, counts[0] unused."""
    M = len(w)
    a = next((x for x in range(y - 1, 0, -1) if counts[x]), None)   # left
    b = next((x for x in range(y + 1, M + 1) if counts[x]), None)   # right
    total = float(w[y - 1])
    # voters strictly left of y
    if a is None:
        total += P[y - 1]
    else:
        mid2 = a + y                      # tie at v = (a + y) / 2
        lo = mid2 // 2 + 1                # first voter strictly closer to y
        total += P[y - 1] - P[lo - 1]
        if mid2 % 2 == 0:
            total += float(w[mid2 // 2 - 1]) / 2   # tie: half to each position
    # voters strictly right of y
    if b is None:
        total += P[M] - P[y]
    else:
        mid2 = y + b
        hi = (mid2 - 1) // 2              # last voter strictly closer to y
        total += P[hi] - P[y]
        if mid2 % 2 == 0:
            total += float(w[mid2 // 2 - 1]) / 2
    return total


def counts_is_equilibrium(counts, w, P):
    """Test every unilateral deviation.  Candidates at the same position
    are identical, so it is enough to move one candidate from each
    occupied position x to each other position y."""
    M = len(w)
    occupied = [x for x in range(1, M + 1) if counts[x]]
    current = {x: group_payoff(x, counts, w, P) / counts[x] for x in occupied}
    for x in occupied:
        counts[x] -= 1
        for y in range(1, M + 1):
            if y == x:
                continue
            counts[y] += 1
            gain = group_payoff(y, counts, w, P) / counts[y] - current[x]
            counts[y] -= 1
            if gain > TOL:
                counts[x] += 1
                return False
        counts[x] += 1
    return True


def all_equilibria(N, M, weights=None):
    """All pure equilibria of G(N, M, w), as sorted tuples of positions."""
    w = uniform_weights(M) if weights is None else weights
    P = prefix_sums(w)
    eqs = []
    for prof in combinations_with_replacement(range(1, M + 1), N):
        counts = [0] * (M + 1)
        for x in prof:
            counts[x] += 1
        if counts_is_equilibrium(counts, w, P):
            eqs.append(prof)
    return eqs


def cross_check(M_values=(5, 6, 7), N_values=(2, 3, 4)):
    """Compare the fast search with the exact check in core.py."""
    for M in M_values:
        w = uniform_weights(M)
        for N in N_values:
            fast = set(all_equilibria(N, M, w))
            exact = {p for p in combinations_with_replacement(range(1, M + 1), N)
                     if is_equilibrium(p, w)}
            assert fast == exact, (M, N, fast ^ exact)
    return True


def main(M_values=(10, 11), N_values=range(2, 13)):
    print("Cross-check against core.py:", cross_check())
    rows = []
    for M in M_values:
        w = uniform_weights(M)
        with open(f"results/equilibria_M{M}.txt", "w") as f:
            for N in N_values:
                eqs = all_equilibria(N, M, w)
                n_profiles = comb(N + M - 1, N)
                print(f"M = {M:2d}, N = {N:2d}: searched {n_profiles:7d} "
                      f"multisets, found {len(eqs):4d} equilibria")
                rows.append((M, N, n_profiles, len(eqs)))
                f.write(f"N = {N}: {len(eqs)} equilibria\n")
                for prof in eqs:
                    g = exact_payoffs(prof, w)
                    f.write(f"  {prof}  payoffs {[float(x) for x in g]}\n")
    with open("results/counts.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["M", "N", "multisets_searched", "equilibria"])
        writer.writerows(rows)
    print("Saved results/counts.csv and results/equilibria_M*.txt")


if __name__ == "__main__":
    if len(sys.argv) == 4:
        M, N_lo, N_hi = map(int, sys.argv[1:])
        main((M,), range(N_lo, N_hi + 1))
    else:
        main()
