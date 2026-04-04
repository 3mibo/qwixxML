from qwixx.game import Game
from qwixx.player import Player
from qwixx.players import CarefulPlayer, HumanPlayer, RandomPlayer

# Registry of available player types.
# To add a new AI, just add an entry here — no other changes needed.
PLAYER_TYPES: dict[str, tuple[str, type[Player]]] = {
    "h": ("Human",      HumanPlayer),
    "r": ("Random AI",  RandomPlayer),
    "c": ("Careful AI", CarefulPlayer),
}


def _pick_player_type(player_number: int, name: str) -> Player:
    """Prompt the user to choose a type for this player slot."""
    options = "  /  ".join(
        f"[{key}] {label}" for key, (label, _) in PLAYER_TYPES.items()
    )
    while True:
        print(f"  Player {player_number} type  ({options})  [default: h]: ", end="", flush=True)
        raw = input().strip().lower() or "h"
        if raw in PLAYER_TYPES:
            label, cls = PLAYER_TYPES[raw]
            return cls(name)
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
        player = _pick_player_type(i + 1, name)
        players.append(player)
        label = PLAYER_TYPES[[k for k, (_, cls) in PLAYER_TYPES.items() if isinstance(player, cls)][0]][0]
        print(f"  ✓ {name} added as {label}")

    print()
    print("  Starting game…")
    print()
    return Game(players)


if __name__ == "__main__":
    game = setup()
    game.run()
