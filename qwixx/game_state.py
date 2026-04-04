from dataclasses import dataclass, field
from typing import Optional

from .constants import Color
from .dice import DiceRoll
from .score_sheet import ScoreSheet


@dataclass
class GameState:
    """
    Read-only snapshot of the game passed to Player decision methods.
    Players must not mutate sheets — treat them as read-only.
    """
    sheets: dict[str, ScoreSheet]        # player_name -> ScoreSheet
    player_order: list[str]              # names in turn order
    active_player_name: str
    closed_rows: set[Color]              # globally closed rows (die removed)
    round_number: int
    last_roll: Optional[DiceRoll]

    def get_valid_action1_colors(self, player_name: str, white_sum: int) -> list[Color]:
        """
        Colors where player_name can legally mark the white_sum value.
        Excludes globally closed rows.
        """
        sheet = self.sheets[player_name]
        return [
            color for color in Color
            if color not in self.closed_rows
            and sheet.can_mark(color, white_sum)
        ]

    def get_valid_action2_options(self, player_name: str) -> list[tuple[Color, int]]:
        """
        (color, value) pairs the active player can mark via colored die + white die.
        Returns empty list if no roll exists or player is not active.
        """
        if self.last_roll is None:
            return []
        sheet = self.sheets[player_name]
        options = []
        for color in Color:
            if color in self.closed_rows:
                continue
            if color not in self.last_roll.colored:
                continue
            for value in self.last_roll.color_options(color):
                if sheet.can_mark(color, value):
                    options.append((color, value))
        return options
