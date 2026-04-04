from typing import Optional

from .constants import Color, MAX_PENALTIES, GAME_END_CLOSED_ROWS
from .dice import roll_dice, DiceRoll
from .score_sheet import ScoreSheet
from .game_state import GameState
from .player import Player
from .display import render_game_state, render_final_scores


class Game:
    """
    The Qwixx game engine. Owns all mutable state and enforces rules.
    Players are never given write access to ScoreSheet objects.
    """

    def __init__(self, players: list[Player], verbose: bool = True) -> None:
        if not (2 <= len(players) <= 5):
            raise ValueError("Qwixx requires 2-5 players.")
        names = [p.name for p in players]
        if len(names) != len(set(names)):
            raise ValueError("Player names must be unique.")

        self.players = players
        self.verbose = verbose
        self.sheets: dict[str, ScoreSheet] = {
            p.name: ScoreSheet(player_name=p.name) for p in players
        }
        self.closed_rows: set[Color] = set()
        self.round_number = 0
        self.active_index = 0
        self._game_over_flag = False

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> GameState:
        """Run the game to completion and return the final GameState."""
        while not self._game_over_flag:
            self._play_turn()
        state = self._build_state(None)
        for player in self.players:
            player.notify_game_end(state)
        if self.verbose:
            render_final_scores(state)
        return state

    # ------------------------------------------------------------------
    # Turn lifecycle
    # ------------------------------------------------------------------

    def _play_turn(self) -> None:
        self.round_number += 1
        active_player = self.players[self.active_index]

        # Roll dice (only colors whose rows are still open)
        active_colors = set(Color) - self.closed_rows
        roll = roll_dice(active_colors)

        state = self._build_state(roll)
        if self.verbose:
            render_game_state(state)

        for player in self.players:
            player.notify_turn_start(state)

        # ---- Action 1: white sum, offered to ALL players simultaneously ----
        # Collect decisions before applying any marks (simultaneous semantics)
        white_sum = roll.white_sum
        action1_choices: dict[str, Optional[Color]] = {}

        for player in self.players:
            valid = state.get_valid_action1_colors(player.name, white_sum)
            raw_choice = None
            try:
                raw_choice = player.choose_action1(state, white_sum)
            except Exception:
                pass  # defensive: AI error treated as skip
            if raw_choice in valid:
                action1_choices[player.name] = raw_choice
            else:
                action1_choices[player.name] = None

        # Apply all action1 marks; track which rows were locked by any player
        rows_locked_in_action1: set[Color] = set()
        active_marked_action1 = False

        for player in self.players:
            color = action1_choices[player.name]
            if color is not None:
                # At application time, only reject if globally closed
                if color not in self.closed_rows:
                    if self.sheets[player.name].can_mark(color, white_sum):
                        row_locked = self.sheets[player.name].mark(color, white_sum)
                        if player.name == active_player.name:
                            active_marked_action1 = True
                        if row_locked:
                            rows_locked_in_action1.add(color)

        # Now apply global row closures from action1
        for color in rows_locked_in_action1:
            self._close_row_globally(color)
            if self._game_over_flag:
                # Don't advance turn; game ends now
                self.active_index = (self.active_index + 1) % len(self.players)
                return

        # ---- Action 2: colored die + white die, ACTIVE PLAYER ONLY ----
        # Rebuild state after action1 mutations
        state = self._build_state(roll)
        options = state.get_valid_action2_options(active_player.name)

        active_marked_action2 = False
        if options:
            raw_choice2 = None
            try:
                raw_choice2 = active_player.choose_action2(state, options)
            except Exception:
                pass
            if raw_choice2 is not None and raw_choice2 in options:
                color2, value2 = raw_choice2
                if color2 not in self.closed_rows and self.sheets[active_player.name].can_mark(color2, value2):
                    row_locked = self.sheets[active_player.name].mark(color2, value2)
                    active_marked_action2 = True
                    if row_locked:
                        self._close_row_globally(color2)
                        if self._game_over_flag:
                            self.active_index = (self.active_index + 1) % len(self.players)
                            return

        # ---- Penalty if active player took no action ----
        if not active_marked_action1 and not active_marked_action2:
            self.sheets[active_player.name].add_penalty()
            if self.verbose:
                print(f"\n  {active_player.name} takes a Fehlwurf! "
                      f"({self.sheets[active_player.name].penalties}/{MAX_PENALTIES})")
            if self.sheets[active_player.name].penalties >= MAX_PENALTIES:
                if self.verbose:
                    print(f"\n  {active_player.name} has reached {MAX_PENALTIES} penalties — game over!")
                self._game_over_flag = True

        self.active_index = (self.active_index + 1) % len(self.players)

    # ------------------------------------------------------------------
    # Row closure
    # ------------------------------------------------------------------

    def _close_row_globally(self, color: Color) -> None:
        """Mark a row as globally closed (die removed). Check for game-end condition."""
        if color in self.closed_rows:
            return
        self.closed_rows.add(color)
        if self.verbose:
            from .display import _color_str
            print(f"\n  {_color_str(color.value.upper(), color)} row is now CLOSED for all players!")
        if len(self.closed_rows) >= GAME_END_CLOSED_ROWS:
            if self.verbose:
                print(f"\n  {len(self.closed_rows)} rows are closed — game over!")
            self._game_over_flag = True

    # ------------------------------------------------------------------
    # State snapshot
    # ------------------------------------------------------------------

    def _build_state(self, roll: Optional[DiceRoll]) -> GameState:
        return GameState(
            sheets=self.sheets,
            player_order=[p.name for p in self.players],
            active_player_name=self.players[self.active_index].name,
            closed_rows=set(self.closed_rows),
            round_number=self.round_number,
            last_roll=roll,
        )
