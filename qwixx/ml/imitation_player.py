"""
qwixx/ml/imitation_player.py
=============================
A Qwixx player whose decisions are made by a trained neural network.

The two models (action-1 and action-2) are loaded from disk once at
construction time. At each decision point the player:
  1. Encodes the current game state into a numeric vector.
  2. Runs it through the appropriate neural network.
  3. Masks out any moves that are not currently legal (important! the network
     was not trained to respect the rules — the game engine enforces rules,
     the network only picks between valid options).
  4. Returns the legal move with the highest predicted score (argmax).

This module is intentionally kept free of training code so that it can be
imported in benchmark.py and main.py without pulling in PyTorch's full
training infrastructure.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np

from ..constants import Color
from ..game_state import GameState
from ..player import Player
from .state_encoder import (
    StateEncoder,
    ACTION1_LABEL_TO_COLOR,
    ACTION2_SLOTS,
    N_ACTION1_CLASSES,
    N_ACTION2_CLASSES,
    ACTION1_STATE_DIM,
    ACTION2_STATE_DIM,
)

# Default folder where train_imitation.py saves its outputs
DEFAULT_MODEL_DIR = Path("models/imitation")


class ImitationPlayer(Player):
    """
    Plays Qwixx using two trained feed-forward neural networks.

    Parameters
    ----------
    name       : player name shown on the score sheet
    model_dir  : directory that contains action1.pt, action2.pt, config.json
                 (produced by train_imitation.py)
    temperature: softmax temperature for action sampling (default 1.0 = argmax)
                 Values > 1 make the player more random; < 1 make it greedier.
    """

    def __init__(
        self,
        name: str,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        temperature: float = 1.0,
    ) -> None:
        super().__init__(name)
        self.temperature = temperature
        self._encoder    = StateEncoder()

        # Import PyTorch lazily so the rest of the game works without it
        try:
            import torch
            self._torch = torch
        except ImportError:
            raise ImportError(
                "PyTorch is required to run ImitationPlayer.\n"
                "Activate the project venv and run:  pip install torch"
            )

        model_dir = Path(model_dir)
        self._action1_net = self._load_model(model_dir / "action1.pt", model_dir / "config.json", head="action1")
        self._action2_net = self._load_model(model_dir / "action2.pt", model_dir / "config.json", head="action2")
        self._action1_net.eval()
        self._action2_net.eval()

    # ── Player interface ──────────────────────────────────────────────────────

    def choose_action1(
        self,
        game_state: GameState,
        white_sum: int,
    ) -> Optional[Color]:
        """
        Encode state → run action-1 network → return the highest-scoring
        legal colour (or None to skip if no legal move scores above skip).
        """
        valid_colors = game_state.get_valid_action1_colors(self.name, white_sum)

        # Which class labels are currently legal?
        # Label 0 = skip is always legal.
        legal_labels = {0}
        for c in valid_colors:
            from .state_encoder import ACTION1_LABEL
            legal_labels.add(ACTION1_LABEL[c])

        state_vec = self._encoder.encode_action1(game_state, self.name, white_sum)
        label     = self._predict(self._action1_net, state_vec, N_ACTION1_CLASSES, legal_labels)
        choice    = ACTION1_LABEL_TO_COLOR[label]

        if choice is not None:
            print(f"  [🤖 {self.name}] Action 1 → marks {white_sum} in {choice.value}")
        return choice

    def choose_action2(
        self,
        game_state: GameState,
        options: list[tuple[Color, int]],
    ) -> Optional[tuple[Color, int]]:
        """
        Encode state + slot features → run action-2 network → return the
        highest-scoring legal option (or None to skip).
        """
        if not options:
            return None

        # Build the set of legal labels for masking
        roll = game_state.last_roll
        legal_labels: set[int] = {0}   # skip is always legal

        if roll is not None:
            options_set = set(options)
            for slot_idx, (color, white_die_idx) in enumerate(ACTION2_SLOTS):
                if color not in roll.colored:
                    continue
                white_val = roll.white1 if white_die_idx == 0 else roll.white2
                value     = roll.colored[color] + white_val
                if (color, value) in options_set:
                    legal_labels.add(slot_idx + 1)

        state_vec = self._encoder.encode_action2(game_state, self.name, options)
        label     = self._predict(self._action2_net, state_vec, N_ACTION2_CLASSES, legal_labels)

        if label == 0:
            return None   # model chose skip

        # Convert the slot label back to a (Color, value) pair
        choice = self._encoder.action2_label_to_option(label, roll)
        if choice is not None and choice in options:
            color, value = choice
            print(f"  [🤖 {self.name}] Action 2 → marks {value} in {color.value}")
            return choice

        return None   # fallback: skip

    def notify_turn_start(self, game_state: GameState) -> None:
        if game_state.active_player_name == self.name:
            print(f"\n  >>> {self.name}'s turn (Imitation AI) <<<")

    # ── Inference helpers ─────────────────────────────────────────────────────

    def _predict(
        self,
        net,
        state_vec: np.ndarray,
        n_classes: int,
        legal_labels: set[int],
    ) -> int:
        """
        Run a forward pass, mask illegal labels to –∞, apply temperature
        scaling, and return the argmax label index.
        """
        torch = self._torch

        with torch.no_grad():
            x      = torch.tensor(state_vec, dtype=torch.float32).unsqueeze(0)
            logits = net(x).squeeze(0)   # shape (n_classes,)

        # Apply temperature: higher T → softer distribution → more random
        logits = logits / self.temperature

        # Mask illegal actions: set their logit to a very large negative number
        # so they can never win the argmax even with high temperature.
        mask = torch.full((n_classes,), float("-inf"))
        for label in legal_labels:
            mask[label] = 0.0   # unmask legal actions
        logits = logits + mask

        return int(torch.argmax(logits).item())

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model(self, weights_path: Path, config_path: Path, head: str):
        """
        Reconstruct the QwixxMLP architecture from the saved config, then
        load the trained weights.  The architecture must match what was used
        in train_imitation.py.
        """
        torch = self._torch

        if not weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found: {weights_path}\n"
                "Run train_imitation.py first to create the model."
            )

        with open(config_path) as f:
            cfg = json.load(f)

        # Re-create the same architecture the training script used
        input_dim  = cfg[f"{head}_input_dim"]
        hidden_dim = cfg["hidden_dim"]
        n_classes  = cfg[f"{head}_classes"]

        net = _QwixxMLP(input_dim, hidden_dim, n_classes)
        net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        return net


# ── Network architecture (must exactly mirror train_imitation.py) ─────────────
# The class structure (self.net = nn.Sequential) must match so that the
# state_dict keys ("net.0.weight", etc.) load correctly.

def _build_qwixx_mlp(input_dim: int, hidden_dim: int, n_classes: int):
    """
    Reconstruct the QwixxMLP used during training.
    Returns an nn.Module whose state_dict keys match the saved .pt files.
    """
    import torch.nn as nn

    class _QwixxMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim // 2, hidden_dim // 4),
                nn.ReLU(),
                nn.Linear(hidden_dim // 4, n_classes),
            )

        def forward(self, x):
            return self.net(x)

    return _QwixxMLP()


def _patched_load_model(self, weights_path, config_path, head):
    torch = self._torch
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {weights_path}\n"
            "Run  venv/bin/python train_imitation.py  first."
        )
    with open(config_path) as f:
        cfg = json.load(f)
    net = _build_qwixx_mlp(cfg[f"{head}_input_dim"], cfg["hidden_dim"], cfg[f"{head}_classes"])
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return net

ImitationPlayer._load_model = _patched_load_model
