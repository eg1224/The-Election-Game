"""Core definitions for the election game G(N, M, w).

Positions are 1..M; w[v-1] is the share of voters at position v.
Use fractions.Fraction for exact arithmetic on discrete spectra.
"""
from fractions import Fraction


def uniform_weights(M):
    """Equal voter share at each of the M positions (sums to 100)."""
    # TODO
    raise NotImplementedError


def payoffs(profile, weights):
    """Vote share of each candidate.

    profile: tuple of positions, one per candidate, e.g. (4, 8)
    weights: list of voter shares, length M
    returns: list of payoffs, one per candidate
    """
    # TODO: for each voter position, find the nearest candidate(s)
    #       and split that voter share equally among them
    raise NotImplementedError


def is_equilibrium(profile, weights):
    """True if no candidate can strictly gain by moving alone."""
    # TODO
    raise NotImplementedError


if __name__ == "__main__":
    # Sanity check against the example on the problem sheet:
    # red at 4, blue at 8 should give payoffs 55 and 45.
    print(payoffs((4, 8), uniform_weights(10)))
