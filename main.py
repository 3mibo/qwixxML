from qwixx.game import Game
from qwixx.human_player import HumanPlayer


def setup() -> Game:
    print("=" * 64)
    print("  Welcome to QWIXX!")
    print("=" * 64)
    print()

    while True:
        try:
            n = int(input("  Number of players (2-5): ").strip())
            if 2 <= n <= 5:
                break
            print("  Please enter a number between 2 and 5.")
        except ValueError:
            print("  Please enter a valid number.")

    players = []
    names_seen: set[str] = set()
    for i in range(n):
        while True:
            name = input(f"  Player {i + 1} name: ").strip()
            if not name:
                print("  Name cannot be empty.")
            elif name in names_seen:
                print(f"  '{name}' is already taken. Choose a different name.")
            else:
                names_seen.add(name)
                players.append(HumanPlayer(name))
                break

    print()
    print("  Starting game...")
    print()
    return Game(players)


if __name__ == "__main__":
    game = setup()
    game.run()
