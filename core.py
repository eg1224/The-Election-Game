"""Core definitions for the election game G(N, M, w).

Setting (problem sheet, Q5):
  * positions 1, ..., M on a line (the problem sheet uses M = 10);
  * w[v-1] is the percentage of voters standing at position v (sums to 100);
  * every voter votes for the closest candidate; if several candidates are
    equally close, the voter's share is split equally between them;
  * a candidate's payoff g_i is their percentage share of the vote.

Following Lecture 9 (slide 3): each player i = 1, ..., N chooses an action
x_i in X_i = {1, ..., M} and receives payoff J_i(x_1, ..., x_N).  We write
g_i for J_i, as in the course notes.

Pure Nash equilibrium (Lecture 9, slide 25): a profile in which no player
has an incentive to unilaterally deviate from their chosen strategy.

All arithmetic here is exact (fractions.Fraction), so ties are handled
correctly.  search.py uses a faster floating-point version and checks it
against this file.
"""
from fractions import Fraction
from itertools import product


# ---------------------------------------------------------------------------
# Voter distributions
# ---------------------------------------------------------------------------
def uniform_weights(M):
    """Equal share 100/M of the voters at each of the M positions."""
    return [Fraction(100, M)] * M


# ---------------------------------------------------------------------------
# Payoffs
# ---------------------------------------------------------------------------
def payoffs(profile, weights):
    """Payoff g_i (percentage vote share) of every candidate.

    Tie rule (problem sheet): a voter's share is split equally between the
    closest occupied POSITIONS (at most two, one on each side), and then
    equally between the candidates standing at each of those positions.
    E.g. candidates at 1, 3, 3: the voters at 2 give 5 to the candidate at 1
    and 2.5 to each candidate at 3.

    profile : tuple of positions in 1..M, one per candidate, e.g. (4, 8)
    weights : list of voter shares of length M
    returns : list of Fractions, one per candidate (they sum to 100)
    """
    g = [Fraction(0)] * len(profile)
    occupied = sorted(set(profile))
    at = {x: [i for i, y in enumerate(profile) if y == x] for x in occupied}
    for v, w_v in enumerate(weights, start=1):
        d_min = min(abs(v - x) for x in occupied)
        closest_positions = [x for x in occupied if abs(v - x) == d_min]
        per_position = Fraction(w_v) / len(closest_positions)
        for x in closest_positions:
            for i in at[x]:
                g[i] += per_position / len(at[x])
    return g


def payoff_of(i, profile, weights):
    """Payoff of player i only."""
    return payoffs(profile, weights)[i]


def deviate(profile, i, x):
    """The profile in which player i moves to position x (others fixed)."""
    return profile[:i] + (x,) + profile[i + 1:]


# ---------------------------------------------------------------------------
# Best responses and equilibrium
# ---------------------------------------------------------------------------
def best_responses(i, profile, weights):
    """All positions that maximise player i's payoff against the others,
    and the maximal payoff."""
    M = len(weights)
    values = {x: payoff_of(i, deviate(profile, i, x), weights)
              for x in range(1, M + 1)}
    best = max(values.values())
    return [x for x, val in values.items() if val == best], best


def profitable_deviation(profile, weights):
    """Return (i, x, gain) for some strictly profitable unilateral
    deviation, or None if there is none."""
    M = len(weights)
    current = payoffs(profile, weights)
    for i in range(len(profile)):
        for x in range(1, M + 1):
            if x == profile[i]:
                continue
            new = payoff_of(i, deviate(profile, i, x), weights)
            if new > current[i]:
                return i, x, new - current[i]
    return None


def is_equilibrium(profile, weights):
    """Pure Nash equilibrium: no player gains by deviating unilaterally."""
    return profitable_deviation(profile, weights) is None


def is_strict_equilibrium(profile, weights):
    """Every unilateral deviation makes the deviator strictly worse off."""
    M = len(weights)
    current = payoffs(profile, weights)
    for i in range(len(profile)):
        for x in range(1, M + 1):
            if x != profile[i] and \
               payoff_of(i, deviate(profile, i, x), weights) >= current[i]:
                return False
    return True


# ---------------------------------------------------------------------------
# Computer checks of the lemmas in Section 3 of the report
# (each returns a counterexample, or None if the lemma holds for all
#  profiles that were checked)
# ---------------------------------------------------------------------------
def check_copy_lemma(M_values=range(2, 13)):
    """Lemma (copying), N = 2: by moving onto the opponent's position a
    candidate always gets exactly 50, so in equilibrium both get >= 50."""
    for M in M_values:
        w = uniform_weights(M)
        for y in range(1, M + 1):
            if payoffs((y, y), w)[0] != 50:
                return M, y
    return None


def check_extreme_lemma(M_values=range(3, 11), N_values=range(2, 5)):
    """Lemma (extreme candidates): if the leftmost occupied position L has
    exactly one candidate and the next occupied position R satisfies
    R >= L + 2, that candidate strictly gains by moving to L + 1.
    (The rightmost case follows by reflection.)"""
    for M in M_values:
        w = uniform_weights(M)
        for N in N_values:
            for prof in product(range(1, M + 1), repeat=N):
                L = min(prof)
                if prof.count(L) != 1:
                    continue
                others = [x for x in prof if x != L]
                if not others or min(others) < L + 2:
                    continue
                i = prof.index(L)
                before = payoff_of(i, prof, w)
                after = payoff_of(i, deviate(prof, i, L + 1), w)
                if not after > before:
                    return M, prof
    return None


def check_empty_lemma(M_values=range(2, 11), N_values=range(2, 5)):
    """Lemma (empty positions): if position e is empty, any candidate who
    moves to e alone receives at least the voter share w_e."""
    for M in M_values:
        w = uniform_weights(M)
        for N in N_values:
            for prof in product(range(1, M + 1), repeat=N):
                for e in range(1, M + 1):
                    if e in prof:
                        continue
                    for i in range(N):
                        if payoff_of(i, deviate(prof, i, e), w) < w[e - 1]:
                            return M, prof, i, e
    return None


if __name__ == "__main__":
    # Example on the problem sheet: red at 4, blue at 8 -> 55 and 45.
    w10 = uniform_weights(10)
    print("Payoffs for profile (4, 8):", [str(g) for g in payoffs((4, 8), w10)])
    assert payoffs((4, 8), w10) == [55, 45]

    # Tie example on the problem sheet: candidates at 1, 3, 3 -> voters at
    # position 2 are split 5 / 2.5 / 2.5, so the totals are 15, 42.5, 42.5.
    print("Payoffs for profile (1, 3, 3):",
          [str(g) for g in payoffs((1, 3, 3), w10)])
    assert payoffs((1, 3, 3), w10) == [15, Fraction(85, 2), Fraction(85, 2)]

    print("\nLemma checks (None = no counterexample found):")
    print("  copy lemma   :", check_copy_lemma())
    print("  extreme lemma:", check_extreme_lemma())
    print("  empty lemma  :", check_empty_lemma())
