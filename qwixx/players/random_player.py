import random
from typing import Optional

from ..constants import Color
from ..game_state import GameState
from ..player import Player


class RandomPlayer(Player):
    """
    AI player that picks uniformly at random from all legal moves.
    Always takes a move if one is available (never skips voluntarily).

    This is the simplest possible AI — useful as a baseline to beat.
    """

    def choose_action1(
        self,
        game_state: GameState,
        white_sum: int,
    ) -> Optional[Color]:
        valid = game_state.get_valid_action1_colors(self.name, white_sum)
        if not valid:
            return None
        choice = random.choice(valid)
        print(f"  [🎲 {self.name}] Action 1 → marks {white_sum} in {choice.value}")
        return choice

    def choose_action2(
        self,
        game_state: GameState,
        options: list[tuple[Color, int]],
    ) -> Optional[tuple[Color, int]]:
        if not options:
            return None
        choice = random.choice(options)
        color, value = choice
        print(f"  [🎲 {self.name}] Action 2 → marks {value} in {color.value}")
        return choice

    def notify_turn_start(self, game_state: GameState) -> None:
        if game_state.active_player_name == self.name:
            print(f"\n  >>> {self.name}'s turn (Random AI) <<<")
