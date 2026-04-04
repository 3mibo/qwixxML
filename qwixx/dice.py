import random
from dataclasses import dataclass, field

from .constants import Color


@dataclass
class DiceRoll:
    white1: int
    white2: int
    colored: dict[Color, int]  # Color -> face value (1-6); only active colors present

    @property
    def white_sum(self) -> int:
        return self.white1 + self.white2

    def color_options(self, color: Color) -> list[int]:
        """Both possible sums for a colored die: colored + white1, colored + white2."""
        if color not in self.colored:
            return []
        cv = self.colored[color]
        # Return unique values (in case both whites are equal)
        seen = set()
        result = []
        for w in (self.white1, self.white2):
            v = cv + w
            if v not in seen:
                seen.add(v)
                result.append(v)
        return result


def roll_dice(active_colors: set[Color]) -> DiceRoll:
    """Roll all six dice. Only colors still in play have a colored die."""
    return DiceRoll(
        white1=random.randint(1, 6),
        white2=random.randint(1, 6),
        colored={color: random.randint(1, 6) for color in active_colors},
    )
