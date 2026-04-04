import os
import sys
from typing import Optional

from .constants import Color, ROW_VALUES, LOCK_VALUE, PENALTY_POINTS
from .dice import DiceRoll
from .game_state import GameState
from .score_sheet import ScoreSheet

# ANSI escape codes
_ANSI: dict[str, str] = {
    "red":    "\033[91m",
    "yellow": "\033[93m",
    "green":  "\033[92m",
    "blue":   "\033[94m",
    "bold":   "\033[1m",
    "dim":    "\033[2m",
    "reset":  "\033[0m",
}

_COLOR_KEYS = {
    Color.RED:    "red",
    Color.YELLOW: "yellow",
    Color.GREEN:  "green",
    Color.BLUE:   "blue",
}

_COLOR_ABBR = {
    Color.RED:    "RED",
    Color.YELLOW: "YEL",
    Color.GREEN:  "GRN",
    Color.BLUE:   "BLU",
}


def _tty() -> bool:
    return sys.stdout.isatty() and os.name != "nt"


def _c(text: str, *keys: str) -> str:
    if not _tty():
        return text
    codes = "".join(_ANSI.get(k, "") for k in keys)
    return f"{codes}{text}{_ANSI['reset']}"


def _color_str(text: str, color: Color, *extra: str) -> str:
    return _c(text, _COLOR_KEYS[color], *extra)


# ---------------------------------------------------------------------------
# Score sheet rendering
# ---------------------------------------------------------------------------

def _render_row(row_state, closed: bool) -> str:
    """Render a single colored row as a string."""
    from .score_sheet import RowState
    color = row_state.color
    values = ROW_VALUES[color]
    lock_val = LOCK_VALUE[color]

    cells = []
    for i, val in enumerate(values):
        crossed = row_state.crossed[i]
        is_lock_num = (val == lock_val)
        if crossed:
            cell = f"[X{val:2d}]" if val < 10 else f"[X{val}]"
        else:
            cell = f"[ {val:2d}]" if val < 10 else f"[ {val}]"

        # Dim cells that have been passed
        if not crossed and i < row_state._rightmost_index:
            cell = _c(cell, "dim")
        elif crossed:
            cell = _color_str(cell, color, "bold")
        else:
            cell = _color_str(cell, color)

        cells.append(cell)

    # Lock symbol
    if row_state.locked:
        lock_cell = _color_str("[XL]", color, "bold")
    else:
        lock_cell = _color_str("[ L]", color)

    cells.append(lock_cell)

    row_label = _color_str(f"{color.value.upper():<7}", color, "bold")
    score_str = f"  {row_state.score():2d} pts"

    if closed:
        row_label = _c(row_label, "dim")
        score_str = _c(score_str, "dim")

    return f"  {row_label} {''.join(cells)}{score_str}"


def render_score_sheet(sheet: ScoreSheet, is_active: bool = False, closed_rows: Optional[set] = None) -> str:
    """Return a multi-line string block for one player's score sheet."""
    if closed_rows is None:
        closed_rows = set()

    name_display = sheet.player_name
    if is_active:
        name_display = _c(f"* {name_display} *", "bold")

    lines = []
    lines.append(f"  {'─' * 60}")
    lines.append(f"  {name_display}")

    for color in Color:
        row = sheet.rows[color]
        closed = color in closed_rows
        lines.append(_render_row(row, closed))

    # Penalties
    penalty_boxes = ""
    for i in range(4):
        if i < sheet.penalties:
            penalty_boxes += _c("[X]", "bold") + " "
        else:
            penalty_boxes += "[ ] "

    total = sheet.total_score()
    total_str = _c(f"Total: {total:3d} pts", "bold") if is_active else f"Total: {total:3d} pts"
    lines.append(f"  Fehlwürfe: {penalty_boxes}  {total_str}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dice rendering
# ---------------------------------------------------------------------------

def render_dice(roll: DiceRoll) -> None:
    """Print the current dice state."""
    w1 = _c(f"[{roll.white1}]", "bold")
    w2 = _c(f"[{roll.white2}]", "bold")
    ws = _c(str(roll.white_sum), "bold")

    colored_parts = []
    for color in Color:
        if color in roll.colored:
            val = roll.colored[color]
            abbr = _COLOR_ABBR[color]
            colored_parts.append(_color_str(f"{abbr}[{val}]", color, "bold"))

    colored_str = "  ".join(colored_parts) if colored_parts else "(no colored dice)"
    print(f"\n  Dice:  W{w1}{w2}  |  {colored_str}")
    print(f"  White sum: {ws}")


# ---------------------------------------------------------------------------
# Full game state render
# ---------------------------------------------------------------------------

def render_game_state(game_state: GameState) -> None:
    """Clear screen and render everything."""
    if _tty():
        print("\033[2J\033[H", end="")  # clear screen, move cursor to top

    title = _c("  Q W I X X", "bold")
    print("=" * 64)
    print(title)
    print(f"  Round {game_state.round_number}   Active player: {_c(game_state.active_player_name, 'bold')}")
    if game_state.closed_rows:
        closed_names = ", ".join(_color_str(c.value.upper(), c) for c in game_state.closed_rows)
        print(f"  Closed rows: {closed_names}")
    print("=" * 64)

    for name in game_state.player_order:
        sheet = game_state.sheets[name]
        is_active = (name == game_state.active_player_name)
        print(render_score_sheet(sheet, is_active=is_active, closed_rows=game_state.closed_rows))
        print()

    if game_state.last_roll:
        render_dice(game_state.last_roll)
    print()


# ---------------------------------------------------------------------------
# Final scores
# ---------------------------------------------------------------------------

def render_final_scores(game_state: GameState) -> None:
    """Render end-of-game score summary."""
    print("\n" + "=" * 64)
    print(_c("  GAME OVER — FINAL SCORES", "bold"))
    print("=" * 64)

    scores = [
        (name, game_state.sheets[name].total_score())
        for name in game_state.player_order
    ]
    scores.sort(key=lambda x: x[1], reverse=True)

    print(f"\n  {'Player':<20} {'Red':>5} {'Yellow':>7} {'Green':>6} {'Blue':>5} {'Penalty':>8} {'Total':>6}")
    print(f"  {'-'*60}")

    for name, _ in scores:
        sheet = game_state.sheets[name]
        red   = sheet.row_score(Color.RED)
        yel   = sheet.row_score(Color.YELLOW)
        grn   = sheet.row_score(Color.GREEN)
        blu   = sheet.row_score(Color.BLUE)
        pen   = sheet.penalties * abs(PENALTY_POINTS)
        total = sheet.total_score()
        print(f"  {name:<20} {red:>5} {yel:>7} {grn:>6} {blu:>5} {-pen:>8} {total:>6}")

    print(f"\n  {_c('Winner: ' + scores[0][0], 'bold')}  ({scores[0][1]} pts)")
    if len(scores) > 1 and scores[0][1] == scores[1][1]:
        print("  (Tie!)")
    print()
