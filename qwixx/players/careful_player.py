import random
from typing import Optional

from ..constants import Color, ROW_VALUES
from ..game_state import GameState
from ..player import Player

MAX_SKIP = 2  # Maximum positions that may be skipped in one move


class CarefulPlayer(Player):
    """
    AI player that plays like RandomPlayer but imposes a skip limit.

    Before picking randomly, it filters out any move that would leave more
    than MAX_SKIP positions uncrossed between the last mark and the new one.
    If all legal moves exceed the skip limit the player passes that action
    rather than making a "risky" leap forward in a row.

    Example — RED row [2 3 4 5 6 7 8 9 10 11 12], last marked = 4 (index 2):
        Marking 5 (idx 3) → skip 0  ✓
        Marking 6 (idx 4) → skip 1  ✓
        Marking 7 (idx 5) → skip 2  ✓  (MAX_SKIP)
        Marking 8 (idx 6) → skip 3  ✗  filtered out
    """

    def _skip_count(self, game_state: GameState, color: Color, value: int) -> int:
        """Number of positions skipped if value is marked in color row."""
        row = game_state.sheets[self.name].rows[color]
        idx = ROW_VALUES[color].index(value)
        last_idx = row._rightmost_index   # -1 when row is empty
        return idx - last_idx - 1

    def _filter(
        self,
        game_state: GameState,
        options: list[tuple[Color, int]],
    ) -> list[tuple[Color, int]]:
        """Keep only options that respect the MAX_SKIP constraint."""
        return [
            (color, value)
            for color, value in options
            if self._skip_count(game_state, color, value) <= MAX_SKIP
        ]

    def choose_action1(
        self,
        game_state: GameState,
        white_sum: int,
    ) -> Optional[Color]:
        valid_colors = game_state.get_valid_action1_colors(self.name, white_sum)
        all_options  = [(c, white_sum) for c in valid_colors]
        careful      = self._filter(game_state, all_options)

        if not careful:
            return None

        color, _ = random.choice(careful)
        print(f"  [🧐 {self.name}] Action 1 → marks {white_sum} in {color.value}")
        return color

    def choose_action2(
        self,
        game_state: GameState,
        options: list[tuple[Color, int]],
    ) -> Optional[tuple[Color, int]]:
        careful = self._filter(game_state, options)

        if not careful:
            return None

        choice = random.choice(careful)
        color, value = choice
        print(f"  [🧐 {self.name}] Action 2 → marks {value} in {color.value}")
        return choice

    def notify_turn_start(self, game_state: GameState) -> None:
        if game_state.active_player_name == self.name:
            print(f"\n  >>> {self.name}'s turn (Careful AI) <<<")
