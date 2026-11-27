"""N = 2: solve the zero-sum version with the LP from Lecture 9.

Subtract 50 from every payoff, build the M x M matrix a_ij, then solve
max tau  s.t.  tau <= sum_i p_i a_ij for all j,  sum_i p_i = 1,  p >= 0
with scipy.optimize.linprog.
"""
# TODO
