from pathlib import Path
from typing import Callable

from qwixx.game import Game
from qwixx.player import Player
from qwixx.players import CarefulPlayer, HumanPlayer, RandomPlayer

# Registry of available player types.
# Each entry maps a key → (display label, factory: name -> Player).
# To add a new AI, add one line here — nothing else needs changing.
PLAYER_TYPES: dict[str, tuple[str, Callable[[str], Player]]] = {
    "h":  ("Human",      lambda name: HumanPlayer(name)),
    "r":  ("Random AI",  lambda name: RandomPlayer(name)),
    "c1": ("Careful-1",  lambda name: CarefulPlayer(name, max_skip=1)),
    "c2": ("Careful-2",  lambda name: CarefulPlayer(name, max_skip=2)),
    "c3": ("Careful-3",  lambda name: CarefulPlayer(name, max_skip=3)),
    "c4": ("Careful-4",  lambda name: CarefulPlayer(name, max_skip=4)),
}

# Conditionally add Imitation AI once the model has been trained.
# Run  venv/bin/python train_imitation.py  to generate it.
_IMITATION_DIR = Path("models/imitation")
if (_IMITATION_DIR / "action1.pt").exists():
    from qwixx.ml.imitation_player import ImitationPlayer
    PLAYER_TYPES["il"] = (
        "Imitation AI",
        lambda name: ImitationPlayer(name, model_dir=_IMITATION_DIR),
    )


def _pick_player_type(player_number: int, name: str) -> tuple[Player, str]:
    """Prompt the user to choose a type. Returns (player, label)."""
    print(f"  Player {player_number} type (default: h):")
    for key, (label, _) in PLAYER_TYPES.items():
        print(f"    [{key}]  {label}")
    while True:
        print("  Your choice: ", end="", flush=True)
        raw = input().strip().lower() or "h"
        if raw in PLAYER_TYPES:
            label, factory = PLAYER_TYPES[raw]
            return factory(name), label
        print(f"  Unknown type '{raw}'. Please choose from: {', '.join(PLAYER_TYPES)}")


def setup() -> Game:
    print("=" * 64)
    print("  Welcome to QWIXX!")
    print("=" * 64)
    print()

    # ── Number of players ──────────────────────────────────────────
    while True:
        try:
            n = int(input("  Number of players (2-5): ").strip())
            if 2 <= n <= 5:
                break
            print("  Please enter a number between 2 and 5.")
        except ValueError:
            print("  Please enter a valid number.")

    # ── Player setup ───────────────────────────────────────────────
    players: list[Player] = []
    names_seen: set[str] = set()

    for i in range(n):
        print()
        # Name
        while True:
            name = input(f"  Player {i + 1} name: ").strip()
            if not name:
                print("  Name cannot be empty.")
            elif name in names_seen:
                print(f"  '{name}' is already taken. Choose a different name.")
            else:
                names_seen.add(name)
                break

        # Type
        player, label = _pick_player_type(i + 1, name)
        players.append(player)
        print(f"  ✓ {name} added as {label}")

    print()
    print("  Starting game…")
    print()
    return Game(players)


if __name__ == "__main__":
    game = setup()
    game.run()
