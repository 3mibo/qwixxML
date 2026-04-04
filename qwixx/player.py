from abc import ABC, abstractmethod
from typing import Optional

from .constants import Color
from .game_state import GameState


class Player(ABC):
    """
    Abstract base class for all Qwixx players.

    To add an AI player, subclass this and implement choose_action1 and
    choose_action2. No other changes to the game engine are needed.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def choose_action1(
        self,
        game_state: GameState,
        white_sum: int,
    ) -> Optional[Color]:
        """
        Called for ALL players on every turn (active and inactive alike).

        The white dice have been rolled and their sum is white_sum.
        Return a Color to mark that sum in, or None to skip.

        Use game_state.get_valid_action1_colors(self.name, white_sum) to
        find legal options before deciding.

        Returning an invalid Color is treated as None by the game engine.
        """
        ...

    @abstractmethod
    def choose_action2(
        self,
        game_state: GameState,
        options: list[tuple[Color, int]],
    ) -> Optional[tuple[Color, int]]:
        """
        Called ONLY for the active player, after action1.

        options: list of (Color, value) pairs that are currently legal.
        Return one of the provided options, or None to skip.

        Returning a (Color, value) not in options is treated as None.
        """
        ...

    def notify_turn_start(self, game_state: GameState) -> None:
        """Optional hook called at the start of each turn, before any actions."""

    def notify_game_end(self, game_state: GameState) -> None:
        """Optional hook called once when the game ends, before final scores."""
