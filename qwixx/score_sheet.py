from dataclasses import dataclass, field

from .constants import Color, ROW_VALUES, LOCK_VALUE, MIN_CROSSES_TO_LOCK, triangular


@dataclass
class RowState:
    color: Color
    crossed: list[bool] = field(default_factory=list)
    locked: bool = False  # True when the player has marked the lock number

    def __post_init__(self) -> None:
        if not self.crossed:
            self.crossed = [False] * len(ROW_VALUES[self.color])

    @property
    def cross_count(self) -> int:
        """Total crosses including the lock cross (if locked)."""
        return sum(self.crossed) + (1 if self.locked else 0)

    @property
    def _rightmost_index(self) -> int:
        """Index of the last crossed number, or -1 if none crossed yet."""
        for i in range(len(self.crossed) - 1, -1, -1):
            if self.crossed[i]:
                return i
        return -1

    def can_mark(self, value: int) -> bool:
        """Return True if value can legally be marked in this row."""
        values = ROW_VALUES[self.color]
        if value not in values:
            return False
        if self.locked:
            return False
        idx = values.index(value)
        # Must be strictly to the right of the last crossed number
        if idx <= self._rightmost_index:
            return False
        # The lock number requires at least MIN_CROSSES_TO_LOCK existing crosses
        if value == LOCK_VALUE[self.color]:
            if self.cross_count < MIN_CROSSES_TO_LOCK:
                return False
        return True

    def mark(self, value: int) -> bool:
        """
        Mark value. Returns True if this action locked the row.
        Caller must ensure can_mark() returned True first.
        """
        values = ROW_VALUES[self.color]
        idx = values.index(value)
        self.crossed[idx] = True
        if value == LOCK_VALUE[self.color]:
            self.locked = True
            return True
        return False

    def score(self) -> int:
        return triangular(self.cross_count)

    def why_cant_mark(self, value: int) -> str:
        """Human-readable reason a value cannot be marked (for HumanPlayer feedback)."""
        values = ROW_VALUES[self.color]
        if value not in values:
            return f"{value} is not in the {self.color.value} row"
        if self.locked:
            return f"The {self.color.value} row is already locked"
        idx = values.index(value)
        if idx <= self._rightmost_index:
            last = values[self._rightmost_index]
            return f"Already passed {value} in {self.color.value} (last marked: {last})"
        if value == LOCK_VALUE[self.color]:
            needed = MIN_CROSSES_TO_LOCK - self.cross_count
            return (
                f"Need {needed} more cross(es) to lock {self.color.value} "
                f"(have {self.cross_count}, need {MIN_CROSSES_TO_LOCK})"
            )
        return "Unknown reason"


@dataclass
class ScoreSheet:
    player_name: str
    rows: dict[Color, RowState] = field(default_factory=dict)
    penalties: int = 0

    def __post_init__(self) -> None:
        if not self.rows:
            for color in Color:
                self.rows[color] = RowState(color=color)

    def add_penalty(self) -> None:
        self.penalties += 1

    def can_mark(self, color: Color, value: int) -> bool:
        return self.rows[color].can_mark(value)

    def mark(self, color: Color, value: int) -> bool:
        """Mark value in color row. Returns True if the row was locked."""
        return self.rows[color].mark(value)

    def total_score(self) -> int:
        row_scores = sum(r.score() for r in self.rows.values())
        return row_scores + self.penalties * -5

    def row_score(self, color: Color) -> int:
        return self.rows[color].score()
