# The Election Game

Code for our MATH60141/70141 *Introduction to Game Theory* group coursework
(Imperial College London, Department of Mathematics).

We study pure and mixed equilibria of a Hotelling–Downs election game with
many candidates, on discrete and continuous spectra, with uniform and
normally distributed voters.

## Setup

```bash
pip install -r requirements.txt
```

## Scripts and what they produce

| Script          | Purpose                                   | Output used in report          |
|-----------------|-------------------------------------------|--------------------------------|
| `core.py`       | payoff function, voter weights, lemma checks | Sections 2–3                |
| `lp_two.py`     | linear programme and dominance for N = 2  | Section 4                      |
| `search.py`     | exhaustive search for pure equilibria     | Table 1 → `results/counts.csv` |
| `dynamics.py`   | best-response dynamics                    | Figure 2(a) → `figures/cycle.pdf` |
| `mixed3.py`     | mixed equilibrium for N = 3               | Figure 2(b) → `figures/mixed3.pdf` |
| `continuum.py`  | continuous and normal spectra, M → ∞      | Section 6, Figure 3 → `figures/limit.pdf` |

Run any script from the repository root, e.g. `python search.py`.

## Authors

Name One, Name Two, Name Three, Name Four.

## Use of AI

See the statement in the report.
