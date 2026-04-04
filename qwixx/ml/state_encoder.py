"""
qwixx/ml/state_encoder.py
==========================
Converts a Qwixx GameState into fixed-size numeric vectors that a neural
network can consume, and maps actions back to integer class labels.

Why do we need this?
    Neural networks work on plain arrays of numbers, not on Python objects.
    This module bridges the gap between the rich GameState representation and
    the flat float tensors that PyTorch requires.

──────────────────────────────────────────────────────────────────────────────
BASE STATE VECTOR  (62 floats, same for both action heads)
──────────────────────────────────────────────────────────────────────────────
Indices  Size  Description
  0–47    48   Own score sheet — 12 floats per colour row × 4 rows
                  Per row: 11 crossed-number flags (0/1) + 1 locked flag (0/1)
                  Row order: RED, YELLOW, GREEN, BLUE
                  Number order: left-to-right on the physical score sheet
                    RED/YEL: 2,3,…,12  |  GRN/BLU: 12,11,…,2
  48       1   Own penalty count        (normalised: raw/4  → range 0–1)
  49–52    4   Globally closed rows     (0/1 per colour, order RED YEL GRN BLU)
  53       1   White die 1 value        (normalised: (v-1)/5 → range 0–1)
  54       1   White die 2 value        (normalised)
  55–58    4   Coloured die values      (normalised; 0.0 when that die is removed)
  59       1   White-sum                (normalised: (s-2)/10 → range 0–1)
  60       1   Is-active-player flag    (1.0 = active, 0.0 = passive)
  61       1   Round number             (normalised: min(round, 50)/50)
                                                            TOTAL: 62 floats

──────────────────────────────────────────────────────────────────────────────
ACTION 1  (predict which colour row to mark the white-sum value in)
──────────────────────────────────────────────────────────────────────────────
  Input : base state vector (62 floats)
  Output: one of 5 classes
    0 = skip (mark nothing)
    1 = RED   row
    2 = YELLOW row
    3 = GREEN  row
    4 = BLUE   row

──────────────────────────────────────────────────────────────────────────────
ACTION 2  (active player only: pick coloured-die + white-die combination)
──────────────────────────────────────────────────────────────────────────────
  Input : base state (62) + 16 option-slot features = 78 floats total
  Option slots (8 total, 2 floats each):
    Slot 0: RED   + white1   → [is_valid (0/1), normalised value (0–1)]
    Slot 1: RED   + white2
    Slot 2: YELLOW + white1
    Slot 3: YELLOW + white2
    Slot 4: GREEN  + white1
    Slot 5: GREEN  + white2
    Slot 6: BLUE   + white1
    Slot 7: BLUE   + white2
  Output: one of 9 classes
    0 = skip
    1–8 = slot index + 1
"""

from typing import Optional

import numpy as np

from ..constants import Color, ROW_VALUES
from ..dice import DiceRoll
from ..game_state import GameState

# ── Constants ────────────────────────────────────────────────────────────────

# Colour order used throughout (must be consistent everywhere)
COLOUR_ORDER: list[Color] = [Color.RED, Color.YELLOW, Color.GREEN, Color.BLUE]

# Action-1 label mapping
ACTION1_LABEL: dict[Optional[Color], int] = {
    None:         0,   # skip
    Color.RED:    1,
    Color.YELLOW: 2,
    Color.GREEN:  3,
    Color.BLUE:   4,
}
ACTION1_LABEL_TO_COLOR: dict[int, Optional[Color]] = {v: k for k, v in ACTION1_LABEL.items()}

# Action-2 slots: list of (Color, white_die_index) pairs
# white_die_index 0 → use white1,  white_die_index 1 → use white2
ACTION2_SLOTS: list[tuple[Color, int]] = [
    (Color.RED,    0), (Color.RED,    1),
    (Color.YELLOW, 0), (Color.YELLOW, 1),
    (Color.GREEN,  0), (Color.GREEN,  1),
    (Color.BLUE,   0), (Color.BLUE,   1),
]
# Label 0 = skip, labels 1–8 correspond to ACTION2_SLOTS[label-1]
N_ACTION1_CLASSES = 5   # skip + 4 colours
N_ACTION2_CLASSES = 9   # skip + 8 slots

# Dimensionality constants
BASE_STATE_DIM    = 62
ACTION2_EXTRA_DIM = 16   # 8 slots × 2 features each
ACTION1_STATE_DIM = BASE_STATE_DIM                    # 62
ACTION2_STATE_DIM = BASE_STATE_DIM + ACTION2_EXTRA_DIM  # 78


# ── Normalisation helpers ─────────────────────────────────────────────────────

def _norm_die(v: int) -> float:
    """Die face 1–6  →  0.0–1.0"""
    return (v - 1) / 5.0

def _norm_sum(s: int) -> float:
    """White sum 2–12  →  0.0–1.0"""
    return (s - 2) / 10.0

def _norm_value(v: int) -> float:
    """Board value 2–12  →  0.0–1.0  (same formula as white sum)"""
    return (v - 2) / 10.0


# ── Main encoder class ────────────────────────────────────────────────────────

class StateEncoder:
    """
    Stateless helper that converts GameState objects into numpy arrays.

    Usage
    -----
    encoder = StateEncoder()

    # Build the vector the action-1 network will receive:
    vec = encoder.encode_action1(game_state, player_name="Alice", white_sum=7)

    # Build the vector the action-2 network will receive:
    vec = encoder.encode_action2(game_state, player_name="Alice", options=[...])

    # Convert a teacher choice back to an integer label for training:
    label = encoder.action1_label(Color.RED)          # → 1
    label = encoder.action2_label((Color.RED, 8), roll) # → slot index + 1
    """

    # ── Public dimensions (used when constructing the network) ────────────────

    @property
    def action1_state_dim(self) -> int:
        return ACTION1_STATE_DIM   # 62

    @property
    def action2_state_dim(self) -> int:
        return ACTION2_STATE_DIM   # 78

    # ── Encoding entry points ─────────────────────────────────────────────────

    def encode_action1(
        self,
        game_state: GameState,
        player_name: str,
        white_sum: int,
    ) -> np.ndarray:
        """
        Return a 62-float vector for the action-1 decision.

        The white_sum is already embedded in the base state as feature[59],
        so we just return the base state directly.
        """
        return self._encode_base(game_state, player_name)

    def encode_action2(
        self,
        game_state: GameState,
        player_name: str,
        options: list[tuple[Color, int]],
    ) -> np.ndarray:
        """
        Return a 78-float vector for the action-2 decision.

        The first 62 floats are the base state; the last 16 describe which of
        the 8 (colour × white-die) slots are available and what value each
        would place.
        """
        base   = self._encode_base(game_state, player_name)    # shape (62,)
        extras = self._encode_action2_slots(game_state, options)  # shape (16,)
        return np.concatenate([base, extras])

    # ── Label conversion ──────────────────────────────────────────────────────

    @staticmethod
    def action1_label(choice: Optional[Color]) -> int:
        """
        Map a teacher's action-1 choice to a class index.
            None        → 0  (skip)
            Color.RED   → 1
            Color.YELLOW → 2
            Color.GREEN → 3
            Color.BLUE  → 4
        """
        return ACTION1_LABEL[choice]

    @staticmethod
    def action2_label(
        choice: Optional[tuple[Color, int]],
        roll: DiceRoll,
    ) -> int:
        """
        Map a teacher's action-2 choice to a class index 0–8.
            None    → 0  (skip)
            (c, v)  → slot index + 1  (1–8)

        We recover the slot by figuring out which white die produced the value:
            value = coloured_die + white_die  →  white_die_idx = 0 (white1) or 1 (white2)
        When white1 == white2, slot 0 is used by convention.
        """
        if choice is None:
            return 0   # skip label

        color, value = choice
        colored_val  = roll.colored[color]

        # Which white die was used?
        diff = value - colored_val
        if diff == roll.white1:
            white_die_idx = 0
        elif diff == roll.white2:
            white_die_idx = 1
        else:
            # Should never happen if the game engine is correct
            white_die_idx = 0

        slot = ACTION2_SLOTS.index((color, white_die_idx))
        return slot + 1   # labels are 1-indexed (0 = skip)

    @staticmethod
    def action2_label_to_option(
        label: int,
        roll: DiceRoll,
    ) -> Optional[tuple[Color, int]]:
        """
        Reverse of action2_label: given a predicted label, return the
        (Color, value) pair that the model wants to play.
        Returns None for label 0 (skip).
        """
        if label == 0:
            return None
        color, white_die_idx = ACTION2_SLOTS[label - 1]
        if color not in roll.colored:
            return None   # die was removed
        white_val = roll.white1 if white_die_idx == 0 else roll.white2
        value = roll.colored[color] + white_val
        return (color, value)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _encode_base(self, game_state: GameState, player_name: str) -> np.ndarray:
        """
        Build the 62-float base state vector.

        All features are normalised to [0, 1] for stable neural net training.
        Features that are unavailable (e.g. a closed row's die) are set to 0.
        """
        vec: list[float] = []

        sheet = game_state.sheets[player_name]
        roll  = game_state.last_roll   # may be None during unit tests

        # ── Own score sheet (48 floats) ───────────────────────────────────────
        # We iterate the rows in a fixed colour order so the network always
        # sees the same layout regardless of which player it is.
        for color in COLOUR_ORDER:
            row = sheet.rows[color]

            # 11 floats: 1.0 if the number at that position is crossed, else 0.0
            for crossed in row.crossed:
                vec.append(1.0 if crossed else 0.0)

            # 1 float: 1.0 if this row has been locked by this player
            vec.append(1.0 if row.locked else 0.0)

        # ── Own penalties (1 float) ───────────────────────────────────────────
        # Divided by 4 (the maximum) so it lives in [0, 1]
        vec.append(sheet.penalties / 4.0)

        # ── Globally closed rows (4 floats) ──────────────────────────────────
        # A closed row means the coloured die has been removed for everyone.
        for color in COLOUR_ORDER:
            vec.append(1.0 if color in game_state.closed_rows else 0.0)

        # ── Dice values (6 floats) ────────────────────────────────────────────
        if roll is not None:
            vec.append(_norm_die(roll.white1))
            vec.append(_norm_die(roll.white2))
            for color in COLOUR_ORDER:
                # If this colour's die has been removed, the value is 0
                val = roll.colored.get(color, 0)
                vec.append(_norm_die(val) if val else 0.0)
        else:
            # Fallback: all dice unknown (used in testing)
            vec.extend([0.0] * 6)

        # ── White sum (1 float) ───────────────────────────────────────────────
        # Encodes the announcement for action-1; also useful for action-2.
        if roll is not None:
            vec.append(_norm_sum(roll.white_sum))
        else:
            vec.append(0.0)

        # ── Is-active-player flag (1 float) ──────────────────────────────────
        # The active player has extra options (action 2), so the network needs
        # to know whether it is making a full-turn decision or just action-1.
        is_active = (game_state.active_player_name == player_name)
        vec.append(1.0 if is_active else 0.0)

        # ── Round number (1 float) ────────────────────────────────────────────
        # Capped at 50 and normalised; lets the network gauge game progress.
        vec.append(min(game_state.round_number, 50) / 50.0)

        # Sanity check
        assert len(vec) == BASE_STATE_DIM, f"Base state has {len(vec)} features, expected {BASE_STATE_DIM}"
        return np.array(vec, dtype=np.float32)

    def _encode_action2_slots(
        self,
        game_state: GameState,
        options: list[tuple[Color, int]],
    ) -> np.ndarray:
        """
        Build the 16-float extension for the action-2 network.

        For each of the 8 (colour, white-die) slots we produce 2 floats:
          [0] is_valid : 1.0 if this (colour, value) pair is in the options list
          [1] norm_val : the normalised board value this slot would mark (0 if invalid)

        The network uses these to understand which moves are actually available
        and what number each available move would place on the score sheet.
        """
        roll        = game_state.last_roll
        options_set = set(options)   # fast membership test
        extras: list[float] = []

        for color, white_die_idx in ACTION2_SLOTS:
            if roll is None or color not in roll.colored:
                # Die was removed or no roll yet → slot not available
                extras.extend([0.0, 0.0])
                continue

            white_val = roll.white1 if white_die_idx == 0 else roll.white2
            value     = roll.colored[color] + white_val

            if (color, value) in options_set:
                extras.append(1.0)                   # slot is a legal move
                extras.append(_norm_value(value))    # what number it places
            else:
                extras.extend([0.0, 0.0])            # slot not legal or not available

        assert len(extras) == ACTION2_EXTRA_DIM
        return np.array(extras, dtype=np.float32)
