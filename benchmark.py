"""
benchmark.py — Run many silent games between selected agents and report stats.

Usage:
    python3 benchmark.py
"""

import contextlib
import io
import sys
from dataclasses import dataclass, field
from typing import Callable

from pathlib import Path

from qwixx.constants import Color
from qwixx.game import Game
from qwixx.game_state import GameState
from qwixx.player import Player
from qwixx.players import CarefulPlayer, HumanPlayer, RandomPlayer

# ── Player registry (same keys as main.py, Human excluded) ────────────────
AGENT_TYPES: dict[str, tuple[str, Callable[[str], Player]]] = {
    "r":  ("Random AI",  lambda name: RandomPlayer(name)),
    "c1": ("Careful-1",  lambda name: CarefulPlayer(name, max_skip=1)),
    "c2": ("Careful-2",  lambda name: CarefulPlayer(name, max_skip=2)),
    "c3": ("Careful-3",  lambda name: CarefulPlayer(name, max_skip=3)),
    "c4": ("Careful-4",  lambda name: CarefulPlayer(name, max_skip=4)),
}

# Conditionally register the Imitation AI — only if the model has been trained.
# Run  venv/bin/python train_imitation.py  to generate it.
_IMITATION_DIR = Path("models/imitation")
if (_IMITATION_DIR / "action1.pt").exists():
    from qwixx.ml.imitation_player import ImitationPlayer
    AGENT_TYPES["il"] = (
        "Imitation AI",
        lambda name: ImitationPlayer(name, model_dir=_IMITATION_DIR),
    )


# ── Per-agent statistics accumulator ──────────────────────────────────────

@dataclass
class AgentStats:
    label: str                                   # display name
    games:            int   = 0
    score_sum:        int   = 0
    best_score:       int   = -9999
    worst_score:      int   =  9999
    wins:             int   = 0                  # outright or shared win
    placement_sum:    float = 0.0                # lower = better
    penalties_sum:    int   = 0
    rounds_sum:       int   = 0
    row_score_sums:   dict  = field(default_factory=lambda: {c: 0 for c in Color})

    # ── derived properties ────────────────────────────────────────────────

    @property
    def avg_score(self)     -> float: return self.score_sum     / self.games
    @property
    def win_rate(self)      -> float: return self.wins          / self.games
    @property
    def avg_placement(self) -> float: return self.placement_sum / self.games
    @property
    def avg_penalties(self) -> float: return self.penalties_sum / self.games
    @property
    def avg_rounds(self)    -> float: return self.rounds_sum    / self.games

    def avg_row(self, color: Color) -> float:
        return self.row_score_sums[color] / self.games

    # ── update from one finished game ────────────────────────────────────

    def record(self, score: int, placement: int, sheet, rounds: int) -> None:
        self.games          += 1
        self.score_sum      += score
        self.best_score      = max(self.best_score,  score)
        self.worst_score     = min(self.worst_score, score)
        self.placement_sum  += placement
        self.penalties_sum  += sheet.penalties
        self.rounds_sum     += rounds
        for color in Color:
            self.row_score_sums[color] += sheet.row_score(color)

    def add_win(self) -> None:
        self.wins += 1


# ── Helpers ───────────────────────────────────────────────────────────────

def _placements(final_state: GameState) -> dict[str, int]:
    """
    Rank players by score descending. Ties share the best rank.
    e.g. scores [50, 50, 30] → placements [1, 1, 3]
    """
    scores = {name: final_state.sheets[name].total_score()
              for name in final_state.player_order}
    sorted_scores = sorted(scores.values(), reverse=True)
    result = {}
    for name, score in scores.items():
        result[name] = sorted_scores.index(score) + 1  # 1-based
    return result


def _winners(final_state: GameState) -> list[str]:
    scores = {name: final_state.sheets[name].total_score()
              for name in final_state.player_order}
    best = max(scores.values())
    return [name for name, s in scores.items() if s == best]


def _progress(done: int, total: int, width: int = 30) -> str:
    filled = int(width * done / total)
    bar = "█" * filled + "░" * (width - filled)
    pct = 100 * done // total
    return f"  [{bar}] {done:>{len(str(total))}}/{total}  {pct:3d}%"


def _col(text: str, width: int, align: str = ">") -> str:
    """Fixed-width column, truncated if necessary."""
    s = str(text)
    if len(s) > width:
        s = s[:width - 1] + "…"
    if align == "<":
        return s.ljust(width)
    if align == "^":
        return s.center(width)
    return s.rjust(width)


# ── Setup wizard ──────────────────────────────────────────────────────────

def _ask_int(prompt: str, lo: int, hi: int) -> int:
    while True:
        try:
            v = int(input(prompt).strip())
            if lo <= v <= hi:
                return v
            print(f"  Please enter a number between {lo} and {hi}.")
        except ValueError:
            print("  Please enter a valid number.")


def _pick_agents() -> list[tuple[str, Callable[[str], Player]]]:
    """Return a list of (name, factory) pairs for the tournament."""
    print("\n  Available agent types:")
    for key, (label, _) in AGENT_TYPES.items():
        print(f"    [{key}]  {label}")

    n = _ask_int(
        f"\n  How many agents? (2–5): ",
        lo=2, hi=5,
    )

    agents: list[tuple[str, Callable[[str], Player]]] = []
    names_seen: set[str] = set()

    for i in range(n):
        print()
        # Type
        while True:
            print(f"  Agent {i + 1} type: ", end="", flush=True)
            raw = input().strip().lower()
            if raw in AGENT_TYPES:
                _, factory = AGENT_TYPES[raw]
                break
            print(f"  Unknown type '{raw}'. Choose from: {', '.join(AGENT_TYPES)}")

        # Name
        label_default = AGENT_TYPES[raw][0]
        while True:
            print(f"  Agent {i + 1} name [default: {label_default}]: ", end="", flush=True)
            name = input().strip() or label_default
            if name in names_seen:
                print(f"  '{name}' already taken. Pick another name.")
            else:
                names_seen.add(name)
                break

        agents.append((name, factory))
        print(f"  ✓ {name}  ({AGENT_TYPES[raw][0]})")

    return agents


# ── Runner ────────────────────────────────────────────────────────────────

def run_benchmark(
    agents: list[tuple[str, Callable[[str], Player]]],
    n_games: int,
) -> dict[str, AgentStats]:
    """Run n_games silently and return per-agent stats."""
    stats: dict[str, AgentStats] = {
        name: AgentStats(label=name) for name, _ in agents
    }

    print(f"\n  Running {n_games} games…\n")
    for g in range(n_games):
        # Print progress every 1% or at least every 10 games
        if n_games <= 100 or g % max(1, n_games // 100) == 0:
            print(f"\r{_progress(g, n_games)}", end="", flush=True)

        # Build fresh player instances for this game
        players = [factory(name) for name, factory in agents]

        game = Game(players, verbose=False)

        # Suppress any stray player-level prints
        with contextlib.redirect_stdout(io.StringIO()):
            final_state = game.run()

        # Collect results
        placements = _placements(final_state)
        winners    = _winners(final_state)

        for name, _ in agents:
            score     = final_state.sheets[name].total_score()
            placement = placements[name]
            sheet     = final_state.sheets[name]
            stats[name].record(score, placement, sheet, game.round_number)
            if name in winners:
                stats[name].add_win()

    print(f"\r{_progress(n_games, n_games)}\n")
    return stats


# ── Report printer ────────────────────────────────────────────────────────

def _sep(widths: list[int]) -> str:
    return "  " + "─┼─".join("─" * w for w in widths)

def _row_cells(cells: list, widths: list[int], aligns: list[str]) -> str:
    parts = [_col(c, w, a) for c, w, a in zip(cells, widths, aligns)]
    return "  " + " │ ".join(parts)

def print_report(stats: dict[str, AgentStats], n_games: int) -> None:
    agents = list(stats.values())

    print("=" * 72)
    print(f"  BENCHMARK RESULTS  —  {n_games} games  —  {len(agents)} agents")
    print("=" * 72)

    # ── Main table ────────────────────────────────────────────────────────
    print("\n  ── Overall Performance ──\n")
    hdrs   = ["Agent",    "Games", "Wins",  "Win%",  "Avg Score", "Best", "Worst", "Avg Place", "Avg Rounds"]
    widths = [16,         6,       6,       6,       10,          6,      7,       10,          11]
    aligns = ["<",        ">",     ">",     ">",     ">",         ">",    ">",     ">",         ">"]

    print(_row_cells(hdrs, widths, aligns))
    print(_sep(widths))

    # Sort by average score descending
    for s in sorted(agents, key=lambda x: x.avg_score, reverse=True):
        cells = [
            s.label,
            s.games,
            s.wins,
            f"{s.win_rate * 100:.1f}%",
            f"{s.avg_score:.1f}",
            s.best_score,
            s.worst_score,
            f"{s.avg_placement:.2f}",
            f"{s.avg_rounds:.1f}",
        ]
        print(_row_cells(cells, widths, aligns))

    # ── Row breakdown ─────────────────────────────────────────────────────
    print("\n  ── Average Points per Row ──\n")
    row_hdrs   = ["Agent",    "Red",   "Yellow", "Green",  "Blue",  "Penalty", "Total"]
    row_widths = [16,         6,       7,        6,        6,       8,         7]
    row_aligns = ["<",        ">",     ">",      ">",      ">",     ">",       ">"]

    print(_row_cells(row_hdrs, row_widths, row_aligns))
    print(_sep(row_widths))

    for s in sorted(agents, key=lambda x: x.avg_score, reverse=True):
        cells = [
            s.label,
            f"{s.avg_row(Color.RED):.1f}",
            f"{s.avg_row(Color.YELLOW):.1f}",
            f"{s.avg_row(Color.GREEN):.1f}",
            f"{s.avg_row(Color.BLUE):.1f}",
            f"{s.avg_penalties * 5:.1f}",
            f"{s.avg_score:.1f}",
        ]
        print(_row_cells(cells, row_widths, row_aligns))

    print()


# ── Entry point ───────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 72)
    print("  QWIXX BENCHMARK")
    print("=" * 72)

    agents  = _pick_agents()
    n_games = _ask_int("\n  Number of games to simulate: ", lo=1, hi=100_000)

    stats = run_benchmark(agents, n_games)
    print_report(stats, n_games)


if __name__ == "__main__":
    main()
