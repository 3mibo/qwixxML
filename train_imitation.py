"""
train_imitation.py
==================
Trains a neural network to imitate Careful-2 — the strongest heuristic agent.

What is Imitation Learning / Behavioural Cloning?
--------------------------------------------------
We treat the Careful-2 agent as an "expert teacher". We watch it play thousands
of games, record every decision it makes (state → action), and then train a
neural network to reproduce those decisions. This is exactly like how a student
learns by watching a teacher — without needing to understand *why* the teacher
makes each choice.

Strengths:  simple, stable, fast to train, interpretable loss curves.
Limits:     the model can never exceed the teacher's skill level.
            It is a ceiling, not a foundation for further improvement.

How to run
----------
    venv/bin/python train_imitation.py

Output
------
  models/imitation/action1.pt   — trained action-1 network weights
  models/imitation/action2.pt   — trained action-2 network weights
  models/imitation/config.json  — architecture config (needed at inference)
  models/imitation/results.png  — training curves + benchmark win-rate plot
"""

# ── Standard library ──────────────────────────────────────────────────────────
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

# ── Third-party (check early so the user gets a clear error message) ──────────
def _require(pkg: str, install: str) -> None:
    try:
        __import__(pkg)
    except ImportError:
        print(f"\n[ERROR] '{pkg}' is not installed.")
        print(f"  Activate the venv and run:  pip install {install}\n")
        sys.exit(1)

_require("torch",      "torch")
_require("matplotlib", "matplotlib")
_require("numpy",      "numpy")

import matplotlib
matplotlib.use("Agg")   # non-interactive backend (works without a display)
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

# ── Project imports ───────────────────────────────────────────────────────────
from qwixx.constants import Color
from qwixx.game import Game
from qwixx.game_state import GameState
from qwixx.ml.state_encoder import (
    StateEncoder,
    ACTION1_STATE_DIM,
    ACTION2_STATE_DIM,
    N_ACTION1_CLASSES,
    N_ACTION2_CLASSES,
)
from qwixx.player import Player
from qwixx.players import CarefulPlayer

# ── Configuration ─────────────────────────────────────────────────────────────

MODEL_DIR      = Path("models/imitation")

# Data generation
N_GAMES        = 5_000   # number of games to watch the teacher play
N_PLAYERS      = 2       # players per game (2 keeps state space manageable)
TEACHER_SKIP   = 2       # Careful-N used as teacher

# Training
HIDDEN_DIM     = 256     # width of the hidden layers
EPOCHS         = 60      # total training epochs
BATCH_SIZE     = 512
LEARNING_RATE  = 1e-3
WEIGHT_DECAY   = 1e-4    # L2 regularisation to prevent overfitting
VAL_SPLIT      = 0.15    # fraction of data held out for validation

# Evaluation during training
BENCH_EVERY    = 10      # run a benchmark every N epochs
BENCH_GAMES    = 150     # games per benchmark call (higher → less noisy estimate)
BENCH_OPPONENT = CarefulPlayer  # who the imitation model plays against

# Reproducibility
RANDOM_SEED    = 42


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — DATA COLLECTION
# We subclass CarefulPlayer so we can intercept every decision and record it.
# ═════════════════════════════════════════════════════════════════════════════

class RecordingPlayer(CarefulPlayer):
    """
    A Careful-2 player that secretly logs its own decisions.

    Every time choose_action1 or choose_action2 is called:
      1. The parent (CarefulPlayer) makes the actual decision.
      2. We encode the game state + teacher's choice as a training sample.
      3. The sample is appended to the player's own record lists.

    After all games, we concatenate every player's records into one big dataset.
    """

    def __init__(self, name: str, encoder: StateEncoder, max_skip: int = TEACHER_SKIP) -> None:
        super().__init__(name, max_skip=max_skip)
        self._encoder = encoder

        # Accumulated training samples
        # Each entry: (state_vector, integer_label)
        self.action1_states:  list[np.ndarray] = []
        self.action1_labels:  list[int]        = []
        self.action2_states:  list[np.ndarray] = []
        self.action2_labels:  list[int]        = []

    def choose_action1(self, game_state: GameState, white_sum: int) -> Optional[Color]:
        # ① Let the teacher make its decision
        choice = super().choose_action1(game_state, white_sum)

        # ② Record the (state, label) pair
        state_vec = self._encoder.encode_action1(game_state, self.name, white_sum)
        label     = self._encoder.action1_label(choice)
        self.action1_states.append(state_vec)
        self.action1_labels.append(label)

        return choice   # return teacher's choice unchanged

    def choose_action2(
        self,
        game_state: GameState,
        options: list[tuple[Color, int]],
    ) -> Optional[tuple[Color, int]]:
        # ① Let the teacher decide
        choice = super().choose_action2(game_state, options)

        # ② Only record if we had options (skip when empty is trivial/uninformative)
        if options and game_state.last_roll is not None:
            state_vec = self._encoder.encode_action2(game_state, self.name, options)
            label     = self._encoder.action2_label(choice, game_state.last_roll)
            self.action2_states.append(state_vec)
            self.action2_labels.append(label)

        return choice


def generate_data(
    n_games: int,
    encoder: StateEncoder,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Play n_games with Careful-2 agents, collecting every decision as a
    supervised learning sample.

    Returns
    -------
    a1_states : float32 array of shape (N1, ACTION1_STATE_DIM)
    a1_labels : int64  array of shape (N1,)
    a2_states : float32 array of shape (N2, ACTION2_STATE_DIM)
    a2_labels : int64  array of shape (N2,)
    """
    all_a1_states, all_a1_labels = [], []
    all_a2_states, all_a2_labels = [], []

    print(f"\n  Generating data from {n_games:,} games (teacher: Careful-{TEACHER_SKIP})…\n")
    t0 = time.time()

    for g in range(n_games):
        # ── Progress bar (updates in-place on the same line) ─────────────────
        if g % max(1, n_games // 100) == 0:
            pct   = 100 * g // n_games
            width = 30
            done  = width * g // n_games
            bar   = "█" * done + "░" * (width - done)
            elapsed = time.time() - t0
            eta   = (elapsed / max(g, 1)) * (n_games - g)
            print(f"\r  [{bar}] {g:>{len(str(n_games))}}/{n_games}  {pct:3d}%"
                  f"  eta {eta:.0f}s", end="", flush=True)

        # ── Build a fresh game with recording players ─────────────────────────
        players = [
            RecordingPlayer(f"P{i}", encoder)
            for i in range(N_PLAYERS)
        ]
        game = Game(players, verbose=False)

        # Suppress the players' own print statements during data collection
        with contextlib.redirect_stdout(io.StringIO()):
            game.run()

        # ── Harvest records from each player ──────────────────────────────────
        for p in players:
            all_a1_states.extend(p.action1_states)
            all_a1_labels.extend(p.action1_labels)
            all_a2_states.extend(p.action2_states)
            all_a2_labels.extend(p.action2_labels)

    elapsed = time.time() - t0
    print(f"\r  [{'█' * 30}] {n_games}/{n_games}  100%  done in {elapsed:.1f}s")

    a1_states = np.array(all_a1_states, dtype=np.float32)
    a1_labels = np.array(all_a1_labels, dtype=np.int64)
    a2_states = np.array(all_a2_states, dtype=np.float32)
    a2_labels = np.array(all_a2_labels, dtype=np.int64)

    print(f"\n  Action-1 samples: {len(a1_labels):,}  (classes: {np.unique(a1_labels)})")
    print(f"  Action-2 samples: {len(a2_labels):,}  (classes: {np.unique(a2_labels)})\n")

    return a1_states, a1_labels, a2_states, a2_labels


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — MODEL ARCHITECTURE
# A simple multi-layer perceptron (MLP) with dropout for regularisation.
# ═════════════════════════════════════════════════════════════════════════════

class QwixxMLP(nn.Module):
    """
    Feed-forward neural network for predicting Qwixx actions.

    Architecture
    ─────────────
    Input  → Linear → ReLU → Dropout
           → Linear → ReLU → Dropout
           → Linear → ReLU
           → Linear → logits (raw scores, no softmax)

    Why no softmax at the end?
        PyTorch's CrossEntropyLoss combines softmax + negative log-likelihood
        internally, which is numerically more stable than doing them separately.
        At inference time we apply softmax (or just take the argmax of logits).

    Why Dropout?
        Dropout randomly zeros neurons during training, which forces the network
        to not rely too heavily on any single feature — a form of regularisation
        that helps generalise to unseen game states.
    """

    def __init__(self, input_dim: int, hidden_dim: int, n_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Layer 1: expand to full hidden size
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),   # drop 30 % of activations during training

            # Layer 2: compress slightly
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Layer 3: compress further
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),

            # Output: one logit per class (no activation)
            nn.Linear(hidden_dim // 4, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — TRAINING
# ═════════════════════════════════════════════════════════════════════════════

def make_weighted_loss(labels: np.ndarray, n_classes: int) -> nn.CrossEntropyLoss:
    """
    Compute class weights inversely proportional to class frequency.

    Why do we need this?
        In Qwixx the "skip" action (label 0) is often the most common choice,
        especially early in the game when few moves are legal under the careful
        skip-limit rule.  Without weighting, the model would simply learn to
        always predict "skip" and still achieve a misleadingly high accuracy.
        Weighting makes rare classes (e.g. marking BLUE) count as much as common
        ones in the loss.
    """
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    # Replace zeros with 1 to avoid division-by-zero for unseen classes
    counts = np.where(counts == 0, 1.0, counts)
    weights = 1.0 / counts
    weights = weights / weights.sum() * n_classes   # normalise so mean weight = 1
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))


def train_one_model(
    name: str,
    states: np.ndarray,
    labels: np.ndarray,
    input_dim: int,
    n_classes: int,
) -> tuple[nn.Module, dict]:
    """
    Train a single QwixxMLP.

    Returns the trained model and a metrics dict with keys:
        train_loss, val_loss, train_acc, val_acc
    Each is a list with one value per epoch.
    """
    print(f"\n  ── Training {name} network ──")
    print(f"     input_dim={input_dim}  classes={n_classes}"
          f"  samples={len(labels):,}  epochs={EPOCHS}\n")

    # ── Build datasets ────────────────────────────────────────────────────────
    X = torch.tensor(states, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)

    full_ds  = TensorDataset(X, y)
    n_val    = int(len(full_ds) * VAL_SPLIT)
    n_train  = len(full_ds) - n_val

    # random_split uses the seeded generator for reproducibility
    gen = torch.Generator().manual_seed(RANDOM_SEED)
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    # ── Model, loss, optimiser ────────────────────────────────────────────────
    model     = QwixxMLP(input_dim, HIDDEN_DIM, n_classes)
    criterion = make_weighted_loss(labels, n_classes)   # class-balanced loss
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    # Reduce LR when validation loss stops improving (patience = 8 epochs)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=8, verbose=False
    )

    metrics = {
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  [],
    }

    # ── Epoch loop ────────────────────────────────────────────────────────────
    for epoch in range(1, EPOCHS + 1):

        # ── Training phase ────────────────────────────────────────────────────
        model.train()   # enables Dropout
        tr_loss, tr_correct, tr_total = 0.0, 0, 0

        for batch_X, batch_y in train_loader:
            optimiser.zero_grad()          # clear previous gradients
            logits = model(batch_X)        # forward pass
            loss   = criterion(logits, batch_y)  # compute loss
            loss.backward()               # backpropagation
            optimiser.step()              # update weights

            tr_loss    += loss.item() * len(batch_y)
            tr_correct += (logits.argmax(dim=1) == batch_y).sum().item()
            tr_total   += len(batch_y)

        # ── Validation phase ──────────────────────────────────────────────────
        model.eval()   # disables Dropout (important for evaluation!)
        va_loss, va_correct, va_total = 0.0, 0, 0

        with torch.no_grad():   # no gradient tracking needed for evaluation
            for batch_X, batch_y in val_loader:
                logits = model(batch_X)
                loss   = criterion(logits, batch_y)
                va_loss    += loss.item() * len(batch_y)
                va_correct += (logits.argmax(dim=1) == batch_y).sum().item()
                va_total   += len(batch_y)

        # ── Record metrics ────────────────────────────────────────────────────
        avg_tr_loss = tr_loss / tr_total
        avg_va_loss = va_loss / va_total
        tr_acc      = 100 * tr_correct / tr_total
        va_acc      = 100 * va_correct / va_total

        metrics["train_loss"].append(avg_tr_loss)
        metrics["val_loss"].append(avg_va_loss)
        metrics["train_acc"].append(tr_acc)
        metrics["val_acc"].append(va_acc)

        scheduler.step(avg_va_loss)

        # ── Live console output ────────────────────────────────────────────────
        # Show a compact one-line summary every epoch
        lr_now = optimiser.param_groups[0]["lr"]
        print(
            f"  Epoch {epoch:>3}/{EPOCHS}"
            f"  │  loss  train {avg_tr_loss:.4f}  val {avg_va_loss:.4f}"
            f"  │  acc  train {tr_acc:.1f}%  val {va_acc:.1f}%"
            f"  │  lr {lr_now:.2e}"
        )

    return model, metrics


# ═════════════════════════════════════════════════════════════════════════════
# STEP 4 — BENCHMARK DURING TRAINING
# We periodically pause training to play games with the current model and
# measure how it performs against Careful-2.  This turns abstract loss numbers
# into a concrete "is the AI getting better at the game?" signal.
# ═════════════════════════════════════════════════════════════════════════════

class _LiveModelPlayer(Player):
    """
    Internal-only player that uses models directly (no file I/O).
    Used for mid-training benchmarking without having to save/reload weights.
    """

    def __init__(
        self,
        name: str,
        action1_net: nn.Module,
        action2_net: nn.Module,
        encoder: StateEncoder,
    ) -> None:
        super().__init__(name)
        self._a1  = action1_net
        self._a2  = action2_net
        self._enc = encoder

    def _predict(self, net, vec, n_classes, legal):
        with torch.no_grad():
            x      = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
            logits = net(x).squeeze(0)
        mask = torch.full((n_classes,), float("-inf"))
        for lbl in legal:
            mask[lbl] = 0.0
        return int((logits + mask).argmax().item())

    def choose_action1(self, game_state, white_sum):
        from qwixx.ml.state_encoder import ACTION1_LABEL, ACTION1_LABEL_TO_COLOR
        valid  = game_state.get_valid_action1_colors(self.name, white_sum)
        legal  = {0} | {ACTION1_LABEL[c] for c in valid}
        vec    = self._enc.encode_action1(game_state, self.name, white_sum)
        label  = self._predict(self._a1, vec, N_ACTION1_CLASSES, legal)
        return ACTION1_LABEL_TO_COLOR[label]

    def choose_action2(self, game_state, options):
        from qwixx.ml.state_encoder import ACTION2_SLOTS
        if not options:
            return None
        roll  = game_state.last_roll
        legal = {0}
        if roll:
            opts_set = set(options)
            for i, (c, wi) in enumerate(ACTION2_SLOTS):
                if c not in roll.colored:
                    continue
                v = roll.colored[c] + (roll.white1 if wi == 0 else roll.white2)
                if (c, v) in opts_set:
                    legal.add(i + 1)
        vec   = self._enc.encode_action2(game_state, self.name, options)
        label = self._predict(self._a2, vec, N_ACTION2_CLASSES, legal)
        if label == 0:
            return None
        choice = self._enc.action2_label_to_option(label, roll)
        return choice if choice in options else None


def benchmark(
    action1_net: nn.Module,
    action2_net: nn.Module,
    encoder: StateEncoder,
    n_games: int = BENCH_GAMES,
) -> tuple[float, float, float]:
    """
    Play n_games: ImitationModel (player 0) vs Careful-2 (player 1).

    Returns
    -------
    win_rate   : fraction of games where imitation model scored >= Careful-2
    avg_score  : imitation model's average total score
    opp_score  : Careful-2's average total score (reference line)
    """
    # Set nets to eval mode for inference (disables Dropout)
    action1_net.eval()
    action2_net.eval()

    wins       = 0
    score_sum  = 0.0
    opp_sum    = 0.0

    for _ in range(n_games):
        ai  = _LiveModelPlayer("AImit", action1_net, action2_net, encoder)
        opp = CarefulPlayer("Careful-2", max_skip=TEACHER_SKIP)
        game = Game([ai, opp], verbose=False)
        with contextlib.redirect_stdout(io.StringIO()):
            state = game.run()
        ai_score  = state.sheets["AImit"].total_score()
        opp_score = state.sheets["Careful-2"].total_score()
        score_sum += ai_score
        opp_sum   += opp_score
        if ai_score >= opp_score:
            wins += 1

    # Put nets back into train mode
    action1_net.train()
    action2_net.train()

    return wins / n_games, score_sum / n_games, opp_sum / n_games


# ═════════════════════════════════════════════════════════════════════════════
# STEP 5 — COMBINED TRAINING LOOP WITH PERIODIC BENCHMARKING
# ═════════════════════════════════════════════════════════════════════════════

def train_with_benchmarks(
    a1_states, a1_labels,
    a2_states, a2_labels,
    encoder: StateEncoder,
) -> tuple[nn.Module, nn.Module, dict, list]:
    """
    Train both networks in parallel (interleaved epoch-by-epoch) while
    periodically benchmarking the model against Careful-2.

    Why train both together?
        It lets us do a single benchmark call using the current snapshot of
        BOTH models, which is a more honest picture of how the combined player
        performs.

    Returns
    -------
    a1_net, a2_net  : trained models
    metrics         : per-epoch training metrics for both networks
    bench_results   : list of (epoch, win_rate, imit_avg, opp_avg)
    """
    print("\n" + "=" * 64)
    print("  TRAINING")
    print("=" * 64)

    # ── Build data loaders ────────────────────────────────────────────────────
    def make_loaders(states, labels):
        X = torch.tensor(states, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.long)
        ds    = TensorDataset(X, y)
        n_val = int(len(ds) * VAL_SPLIT)
        gen   = torch.Generator().manual_seed(RANDOM_SEED)
        tr_ds, va_ds = random_split(ds, [len(ds) - n_val, n_val], generator=gen)
        return (DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True),
                DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False))

    a1_tr, a1_va = make_loaders(a1_states, a1_labels)
    a2_tr, a2_va = make_loaders(a2_states, a2_labels)

    # ── Models ────────────────────────────────────────────────────────────────
    a1_net = QwixxMLP(ACTION1_STATE_DIM, HIDDEN_DIM, N_ACTION1_CLASSES)
    a2_net = QwixxMLP(ACTION2_STATE_DIM, HIDDEN_DIM, N_ACTION2_CLASSES)

    # ── Loss functions (class-balanced) ──────────────────────────────────────
    a1_crit = make_weighted_loss(a1_labels, N_ACTION1_CLASSES)
    a2_crit = make_weighted_loss(a2_labels, N_ACTION2_CLASSES)

    # ── Optimisers ────────────────────────────────────────────────────────────
    a1_opt = torch.optim.Adam(a1_net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    a2_opt = torch.optim.Adam(a2_net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    a1_sch = torch.optim.lr_scheduler.ReduceLROnPlateau(a1_opt, patience=8, factor=0.5)
    a2_sch = torch.optim.lr_scheduler.ReduceLROnPlateau(a2_opt, patience=8, factor=0.5)

    # ── Metric accumulators ───────────────────────────────────────────────────
    metrics = {k: [] for k in [
        "a1_train_loss", "a1_val_loss", "a1_train_acc", "a1_val_acc",
        "a2_train_loss", "a2_val_loss", "a2_train_acc", "a2_val_acc",
    ]}
    bench_results: list[tuple[int, float, float, float]] = []

    print(f"\n  {'Ep':>3}  {'A1 tr-loss':>10}  {'A1 va-loss':>10}  {'A1 va-acc':>9}"
          f"  {'A2 tr-loss':>10}  {'A2 va-loss':>10}  {'A2 va-acc':>9}")
    print("  " + "─" * 72)

    for epoch in range(1, EPOCHS + 1):

        # ── One pass through both training sets ───────────────────────────────
        def run_epoch(net, loader, criterion, optimiser, training: bool):
            net.train() if training else net.eval()
            total_loss, correct, total = 0.0, 0, 0
            ctx = contextlib.nullcontext() if training else torch.no_grad()
            with ctx:
                for X_b, y_b in loader:
                    if training:
                        optimiser.zero_grad()
                    logits = net(X_b)
                    loss   = criterion(logits, y_b)
                    if training:
                        loss.backward()
                        optimiser.step()
                    total_loss += loss.item() * len(y_b)
                    correct    += (logits.argmax(1) == y_b).sum().item()
                    total      += len(y_b)
            return total_loss / total, 100 * correct / total

        a1_tr_loss, a1_tr_acc = run_epoch(a1_net, a1_tr, a1_crit, a1_opt, training=True)
        a1_va_loss, a1_va_acc = run_epoch(a1_net, a1_va, a1_crit, a1_opt, training=False)
        a2_tr_loss, a2_tr_acc = run_epoch(a2_net, a2_tr, a2_crit, a2_opt, training=True)
        a2_va_loss, a2_va_acc = run_epoch(a2_net, a2_va, a2_crit, a2_opt, training=False)

        a1_sch.step(a1_va_loss)
        a2_sch.step(a2_va_loss)

        # ── Store metrics ─────────────────────────────────────────────────────
        metrics["a1_train_loss"].append(a1_tr_loss)
        metrics["a1_val_loss"].append(a1_va_loss)
        metrics["a1_train_acc"].append(a1_tr_acc)
        metrics["a1_val_acc"].append(a1_va_acc)
        metrics["a2_train_loss"].append(a2_tr_loss)
        metrics["a2_val_loss"].append(a2_va_loss)
        metrics["a2_train_acc"].append(a2_tr_acc)
        metrics["a2_val_acc"].append(a2_va_acc)

        print(
            f"  {epoch:>3}  {a1_tr_loss:>10.4f}  {a1_va_loss:>10.4f}  {a1_va_acc:>8.1f}%"
            f"  {a2_tr_loss:>10.4f}  {a2_va_loss:>10.4f}  {a2_va_acc:>8.1f}%"
        )

        # ── Periodic benchmark ────────────────────────────────────────────────
        if epoch % BENCH_EVERY == 0 or epoch == EPOCHS:
            win_rate, imit_avg, opp_avg = benchmark(a1_net, a2_net, encoder)
            bench_results.append((epoch, win_rate, imit_avg, opp_avg))
            print(
                f"\n  ┌─ Benchmark (epoch {epoch}, {BENCH_GAMES} games vs Careful-{TEACHER_SKIP})\n"
                f"  │  Win rate : {win_rate * 100:.1f}%\n"
                f"  │  Avg score: {imit_avg:.1f}  (Careful-2: {opp_avg:.1f})\n"
                f"  └{'─' * 52}\n"
            )

    return a1_net, a2_net, metrics, bench_results


# ═════════════════════════════════════════════════════════════════════════════
# STEP 6 — SAVE MODEL + CONFIG
# ═════════════════════════════════════════════════════════════════════════════

def save_models(
    a1_net: nn.Module,
    a2_net: nn.Module,
    model_dir: Path,
) -> None:
    """
    Save weights and architecture config so ImitationPlayer can reload them.
    """
    model_dir.mkdir(parents=True, exist_ok=True)

    torch.save(a1_net.state_dict(), model_dir / "action1.pt")
    torch.save(a2_net.state_dict(), model_dir / "action2.pt")

    config = {
        "action1_input_dim": ACTION1_STATE_DIM,
        "action2_input_dim": ACTION2_STATE_DIM,
        "action1_classes":   N_ACTION1_CLASSES,
        "action2_classes":   N_ACTION2_CLASSES,
        "hidden_dim":        HIDDEN_DIM,
        "teacher":           f"Careful-{TEACHER_SKIP}",
        "n_training_games":  N_GAMES,
        "epochs":            EPOCHS,
    }
    with open(model_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n  Models saved to  {model_dir}/")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 7 — VISUALISATION
# Two figures:
#   Figure 1 — Training curves (loss + accuracy for both heads)
#   Figure 2 — Benchmark results (win rate + avg score over training time)
# ═════════════════════════════════════════════════════════════════════════════

def plot_results(
    metrics: dict,
    bench_results: list,
    save_path: Path,
) -> None:
    """
    Produce and save a 2×4 grid of plots that summarise training and game performance.

    Reading the plots
    -----------------
    • Loss (lower is better): if val_loss diverges upward from train_loss,
      the model is overfitting — it memorised the training data but doesn't
      generalise.  Dropout + weight decay should keep this in check.

    • Accuracy (higher is better): measures how often the model picks the
      same action as the teacher.  Note that 100 % is not the goal — we just
      want the model to play well, not perfectly copy the teacher.

    • Win rate vs Careful-2: the most honest metric.  Even a model with
      moderate accuracy can win often if it learns the *important* decisions.

    • Avg score: useful to see whether the model is improving independently
      of wins (e.g. its score goes up even in losing games).
    """
    epochs    = list(range(1, EPOCHS + 1))
    bench_ep  = [b[0] for b in bench_results]
    bench_wr  = [b[1] * 100 for b in bench_results]   # as percentage
    bench_im  = [b[2] for b in bench_results]
    bench_opp = [b[3] for b in bench_results]

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle("Imitation Learning — Training Summary", fontsize=14, fontweight="bold")

    # ── Helper: draw a single subplot ────────────────────────────────────────
    def draw(ax, title, ylabel, *series):
        """series: list of (label, x_values, y_values, style_kwargs)"""
        for label, xs, ys, kw in series:
            ax.plot(xs, ys, label=label, **kw)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Row 0: Action-1 loss and accuracy
    draw(axes[0, 0], "Action-1  Loss",     "Cross-entropy loss",
         ("train", epochs, metrics["a1_train_loss"], {"color": "steelblue"}),
         ("val",   epochs, metrics["a1_val_loss"],   {"color": "steelblue", "linestyle": "--"}))

    draw(axes[0, 1], "Action-1  Accuracy", "Accuracy (%)",
         ("train", epochs, metrics["a1_train_acc"], {"color": "steelblue"}),
         ("val",   epochs, metrics["a1_val_acc"],   {"color": "steelblue", "linestyle": "--"}))

    # Row 0 cols 2-3: Benchmark
    draw(axes[0, 2], "Win Rate vs Careful-2", "Win rate (%)",
         ("Imitation AI", bench_ep, bench_wr,
          {"color": "darkorange", "marker": "o", "linewidth": 2}))
    axes[0, 2].axhline(50, color="grey", linestyle=":", linewidth=1, label="50 % line")
    axes[0, 2].legend(fontsize=8)

    draw(axes[0, 3], "Average Score vs Careful-2", "Total score",
         ("Imitation AI", bench_ep, bench_im,
          {"color": "darkorange", "marker": "o", "linewidth": 2}),
         ("Careful-2 (opponent)", bench_ep, bench_opp,
          {"color": "grey", "linestyle": "--"}))

    # Row 1: Action-2 loss and accuracy
    draw(axes[1, 0], "Action-2  Loss",     "Cross-entropy loss",
         ("train", epochs, metrics["a2_train_loss"], {"color": "seagreen"}),
         ("val",   epochs, metrics["a2_val_loss"],   {"color": "seagreen", "linestyle": "--"}))

    draw(axes[1, 1], "Action-2  Accuracy", "Accuracy (%)",
         ("train", epochs, metrics["a2_train_acc"], {"color": "seagreen"}),
         ("val",   epochs, metrics["a2_val_acc"],   {"color": "seagreen", "linestyle": "--"}))

    # Row 1 cols 2-3: class distribution notes (shown as text)
    for ax in (axes[1, 2], axes[1, 3]):
        ax.axis("off")

    note = (
        "Imitation Learning Summary\n\n"
        f"Teacher  :  Careful-{TEACHER_SKIP}\n"
        f"Training games  :  {N_GAMES:,}\n"
        f"Epochs   :  {EPOCHS}\n"
        f"Hidden dim  :  {HIDDEN_DIM}\n\n"
        f"Final val accuracy\n"
        f"  Action-1 :  {metrics['a1_val_acc'][-1]:.1f}%\n"
        f"  Action-2 :  {metrics['a2_val_acc'][-1]:.1f}%\n\n"
        f"Final benchmark\n"
        f"  Win rate :  {bench_wr[-1]:.1f}%\n"
        f"  Avg score (imit) :  {bench_im[-1]:.1f}\n"
        f"  Avg score (C-2)  :  {bench_opp[-1]:.1f}"
    )
    axes[1, 2].text(0.05, 0.95, note, transform=axes[1, 2].transAxes,
                    fontsize=9, verticalalignment="top", fontfamily="monospace",
                    bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Plot saved to  {save_path}")
    plt.close()


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("=" * 64)
    print("  QWIXX — Imitation Learning")
    print("=" * 64)
    print(f"  Teacher   : Careful-{TEACHER_SKIP}")
    print(f"  Games     : {N_GAMES:,}")
    print(f"  Epochs    : {EPOCHS}")
    print(f"  Hidden dim: {HIDDEN_DIM}")
    print(f"  Benchmark : every {BENCH_EVERY} epochs  ({BENCH_GAMES} games)")
    print(f"  Save to   : {MODEL_DIR}/")

    encoder = StateEncoder()

    # ── 1. Generate data ──────────────────────────────────────────────────────
    a1_states, a1_labels, a2_states, a2_labels = generate_data(N_GAMES, encoder)

    # ── 2. Train both networks with periodic benchmarking ─────────────────────
    a1_net, a2_net, metrics, bench_results = train_with_benchmarks(
        a1_states, a1_labels,
        a2_states, a2_labels,
        encoder,
    )

    # ── 3. Save models ────────────────────────────────────────────────────────
    save_models(a1_net, a2_net, MODEL_DIR)

    # ── 4. Plot ───────────────────────────────────────────────────────────────
    print("\n  Generating plots…")
    plot_results(metrics, bench_results, MODEL_DIR / "results.png")

    print("\n  Done!  You can now use the trained model with:")
    print("    python3 main.py         → select [il] Imitation AI")
    print("    python3 benchmark.py    → select [il] in the agent list")
    print()


if __name__ == "__main__":
    main()
