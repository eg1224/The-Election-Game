"""Best-response dynamics in the election game.

Candidates take turns (1, 2, ..., N, 1, 2, ...).  On their turn a candidate
moves to a best response (Lecture 9: the strategy that does best against
what the others are currently playing) if, and only if, this strictly
improves their payoff.  If several positions are best responses, they
move to the one closest to where they are (then the leftmost).

  * If the dynamics stop, nobody can improve: the final profile is a pure
    Nash equilibrium (slide 25).
  * If a profile repeats, the dynamics cycle for ever.  Every move in the
    cycle is a strict improvement for the mover.  In a potential game the
    potential strictly improves along every such move (proof of Thm 6.38
    in the notes), so a finite game with an improvement cycle is NOT a
    potential game.

Run:  python dynamics.py
Output: figures/cycle.pdf and a summary printed to the screen.
"""
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import payoffs, uniform_weights, best_responses, deviate


def best_response_path(start, weights, max_rounds=200):
    """Run the dynamics from `start`.  Returns (path, status, cycle_start)
    where path is the list of profiles visited (one per move), status is
    "equilibrium" or "cycle", and cycle_start is the index in path where
    the repeated profile first appeared."""
    profile = tuple(start)
    N = len(profile)
    path = [profile]
    seen = {(profile, 0): 0}
    quiet = 0                                   # consecutive non-movers
    for step in range(max_rounds * N):
        i = step % N
        g_now = payoffs(profile, weights)[i]
        brs, g_best = best_responses(i, profile, weights)
        if g_best > g_now:                      # strict improvement only
            x = min(brs, key=lambda y: (abs(y - profile[i]), y))
            profile = deviate(profile, i, x)
            path.append(profile)
            quiet = 0
        else:
            quiet += 1
            if quiet == N:                      # nobody wants to move
                return path, "equilibrium", None
        key = (profile, (step + 1) % N)
        if key in seen:
            return path, "cycle", seen[key]
        seen[key] = len(path) - 1
    return path, "undecided", None


def plot_path(ax, path, title, M):
    N = len(path[0])
    styles = ["-o", "--s", ":^", "-.d", "-v"]
    for i in range(N):
        ax.plot(range(len(path)), [p[i] for p in path], styles[i % 5],
                label=f"candidate {i + 1}", markersize=4)
    ax.set_xlabel("move number")
    ax.set_ylabel("position on spectrum")
    ax.set_ylim(0.5, M + 0.5)
    ax.set_yticks(range(1, M + 1))
    ax.set_title(title)
    ax.legend(fontsize=8)


def main(M=10, seed=1):
    w = uniform_weights(M)
    random.seed(seed)

    # Example paths for the figure
    examples = {3: (2, 5, 9), 4: (1, 2, 9, 10)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (N, start) in zip(axes, examples.items()):
        path, status, c0 = best_response_path(start, w)
        print(f"N = {N}, start {start}: {status} after {len(path) - 1} moves")
        if status == "cycle":
            cycle = path[c0:]
            print(f"  cycle of length {len(cycle) - 1}: {cycle}")
            # every move in the cycle strictly improves the mover's payoff
            gains = []
            for a, b in zip(cycle[:-1], cycle[1:]):
                i = next(k for k in range(N) if a[k] != b[k])
                gains.append(payoffs(b, w)[i] - payoffs(a, w)[i])
            print(f"  gains of the movers along the cycle: "
                  f"{[float(gn) for gn in gains]}")
            print("  -> a strict improvement cycle, so the game is not a "
                  "potential game for this N")
        else:
            print(f"  final profile: {path[-1]}")
        plot_path(ax, path[:40], f"N = {N}: {status}", M)
    fig.tight_layout()
    fig.savefig("figures/cycle.pdf")
    print("Saved figures/cycle.pdf")

    # How often do the dynamics converge from random starting points?
    print("\nRandom starts (100 each):")
    for N in range(2, 8):
        outcomes = {"equilibrium": 0, "cycle": 0, "undecided": 0}
        for _ in range(100):
            start = tuple(random.randint(1, M) for _ in range(N))
            outcomes[best_response_path(start, w)[1]] += 1
        print(f"  N = {N}: {outcomes}")


if __name__ == "__main__":
    main()
