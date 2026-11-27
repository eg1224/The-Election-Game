# The Election Game

Code for our MATH60141/70141 *Introduction to Game Theory* group coursework
(Imperial College London, Department of Mathematics).

We study pure and mixed equilibria of a Hotelling–Downs election game with
many candidates, on discrete and continuous spectra, with uniform and
normally distributed voters.

## Model conventions

* Positions 1..M with voter shares w_1..w_M (problem sheet: M = 10, 10% each).
* Voters vote for the closest candidate. **Tie rule (problem sheet):** a tied
  voter share is split equally between the closest *positions*, then equally
  between the candidates at each position (e.g. candidates at 1, 3, 3: the
  voters at 2 give 5% to the candidate at 1 and 2.5% to each candidate at 3).
* Methods follow Lecture 9 (OR 60016): payoff matrix a_ij, dominance,
  security strategies, pure Nash equilibrium, the RP/CP linear programmes and
  the minimax theorem.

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
| `continuum.py`  | continuous and normal spectra, M → ∞, bimodal voters | Section 6, Figure 3 → `figures/limit.pdf` |

Run any script from the repository root, e.g. `python search.py`.
Approximate run times on a laptop: `core.py` 20 s, `lp_two.py` 1 s,
`search.py` 20 s, `dynamics.py` 7 s, `mixed3.py` 2 s, `continuum.py` 10 s.
Text output is saved in `results/`, figures in `figures/`.

## Authors

Name One, Name Two, Name Three, Name Four.

## Use of AI

See the statement in the report.
