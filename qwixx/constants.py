from enum import Enum


class Color(Enum):
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    BLUE = "blue"


# Ordered markable values per row (left to right on the score sheet)
ROW_VALUES: dict[Color, list[int]] = {
    Color.RED:    [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    Color.YELLOW: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    Color.GREEN:  [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2],
    Color.BLUE:   [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2],
}

# The rightmost (lock) value for each row
LOCK_VALUE: dict[Color, int] = {
    Color.RED:    12,
    Color.YELLOW: 12,
    Color.GREEN:  2,
    Color.BLUE:   2,
}

MIN_CROSSES_TO_LOCK = 5   # Need at least this many crosses to mark the lock number
MAX_PENALTIES = 4          # 4th penalty triggers game end
PENALTY_POINTS = -5        # Each penalty is worth -5 points
GAME_END_CLOSED_ROWS = 2   # Game ends when this many rows are globally closed


def triangular(n: int) -> int:
    """Score for n crosses in a row: n*(n+1)//2"""
    return n * (n + 1) // 2
