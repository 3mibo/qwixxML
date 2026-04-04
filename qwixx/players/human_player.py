from typing import Optional

from ..constants import Color
from ..game_state import GameState
from ..player import Player


class HumanPlayer(Player):
    """Terminal-based human player. Prompts via stdin/stdout."""

    def choose_action1(
        self,
        game_state: GameState,
        white_sum: int,
    ) -> Optional[Color]:
        valid = game_state.get_valid_action1_colors(self.name, white_sum)

        print(f"\n  [{self.name}] Action 1 — White sum: {white_sum}")
        if not valid:
            print("  No valid moves. (Press Enter to continue)")
            input()
            return None

        color_names = [c.value for c in valid]
        print(f"  You may mark {white_sum} in: {', '.join(color_names)}")
        print("  Enter color name or press Enter to skip: ", end="", flush=True)

        raw = input().strip().lower()
        if not raw:
            return None

        for color in valid:
            if color.value == raw:
                return color

        print(f"  '{raw}' is not a valid choice. Skipping.")
        return None

    def choose_action2(
        self,
        game_state: GameState,
        options: list[tuple[Color, int]],
    ) -> Optional[tuple[Color, int]]:
        print(f"\n  [{self.name}] Action 2 — Colored die + white die")

        if not options:
            print("  No valid moves. (Press Enter to continue)")
            input()
            return None

        for i, (color, value) in enumerate(options):
            print(f"    [{i}] Mark {value} in {color.value}")
        print("  Enter option number or press Enter to skip: ", end="", flush=True)

        raw = input().strip()
        if not raw:
            return None

        try:
            idx = int(raw)
            if 0 <= idx < len(options):
                return options[idx]
            print(f"  {idx} is out of range. Skipping.")
        except ValueError:
            print(f"  '{raw}' is not a valid number. Skipping.")

        return None

    def notify_turn_start(self, game_state: GameState) -> None:
        if game_state.active_player_name == self.name:
            print(f"\n  >>> {self.name}'s turn <<<")
        else:
            active = game_state.active_player_name
            print(f"\n  {active} is the active player. ({self.name}, watch for Action 1!)")
