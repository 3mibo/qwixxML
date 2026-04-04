# qwixxML

A fully playable terminal implementation of the dice game **Qwixx**, built as a platform for developing and benchmarking AI agents — from simple heuristics to machine learning models.

---

## What is Qwixx?

Qwixx is a fast dice game for 2–5 players. Each player has a score sheet with four coloured rows of numbers. On every turn, the active player rolls six dice (two white, four coloured). All players may mark the white-dice sum in any row; the active player may additionally mark a coloured-die + white-die combination in the matching row. Numbers must be marked strictly left-to-right — skipped numbers are gone forever. The game ends when a player hits four penalties or two rows are closed. Most points wins.

Full rules are in `Spielanleitung-Qwixx.pdf`.

---

## Setup

```bash
# Clone and enter the project
git clone https://github.com/3mibo/qwixxML.git
cd qwixxML

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows

# Install dependencies
pip install torch matplotlib numpy
```

All scripts below assume the venv is active (`source venv/bin/activate`).

---

## Playing the Game

```bash
python main.py
```

The setup wizard asks for the number of players and a type for each:

| Key  | Agent        | Description |
|------|--------------|-------------|
| `h`  | Human        | You, via keyboard |
| `r`  | Random AI    | Picks any legal move at random |
| `c1` | Careful-1    | Random, but never skips more than 1 position in a row |
| `c2` | Careful-2    | Same, max skip = 2 |
| `c3` | Careful-3    | Same, max skip = 3 |
| `c4` | Careful-4    | Same, max skip = 4 |
| `il` | Imitation AI | Neural net trained on Careful-2 *(requires training first)* |

**During a turn:**
- **Action 1** — type a colour name (`red`, `yellow`, `green`, `blue`) to mark the white-dice sum, or press Enter to skip.
- **Action 2** *(active player only)* — type an option number to mark a coloured-die combination, or Enter to skip.
- Skipping both actions as the active player costs a Fehlwurf (−5 pts).

---

## Benchmarking Agents

Run many silent games between any combination of agents and get a full statistics report:

```bash
python benchmark.py
```

The wizard asks how many agents (2–5) and how many games to simulate. Example output:

```
── Overall Performance ──

Agent           │ Games │  Wins │  Win% │ Avg Score │  Best │ Worst │ Avg Place
────────────────┼───────┼───────┼───────┼───────────┼───────┼───────┼──────────
Careful-2       │   500 │   216 │ 43.2% │      50.4 │   108 │    -2 │      1.98
Careful-1       │   500 │   140 │ 28.0% │      42.3 │   103 │   -20 │      2.59
Random          │   500 │     6 │  1.2% │      15.1 │    57 │   -12 │      4.48

── Average Points per Row ──

Agent           │   Red │ Yellow │ Green │  Blue │ Penalty │  Total
────────────────┼───────┼────────┼───────┼───────┼─────────┼───────
Careful-2       │  14.5 │   14.2 │  13.9 │  13.8 │     6.0 │   50.4
```

---

## Imitation Learning

Train a neural network to imitate Careful-2 (the strongest heuristic agent):

```bash
python train_imitation.py
```

This will:
1. **Generate ~220 000 training samples** by watching Careful-2 play 5 000 games.
2. **Train two small MLPs** — one for each action type — using cross-entropy loss.
3. **Benchmark the model every 10 epochs** against Careful-2 and print win rate + avg score live.
4. **Save** weights and a summary plot to `models/imitation/`.

After training, the `[il] Imitation AI` option appears automatically in `main.py` and `benchmark.py`.

### Training output (example)

```
Ep   A1 tr-loss  A1 va-loss  A1 va-acc  A2 tr-loss  A2 va-loss  A2 va-acc
  1      1.1591      0.7813      63.0%      1.6356      1.0916      57.3%
 10      0.3682      0.3049      87.1%      0.6976      0.6407      71.1%

┌─ Benchmark (epoch 10, 150 games vs Careful-2)
│  Win rate : 52.7%
│  Avg score: 51.9  (Careful-2: 51.5)
└──────────────────────────────────────────────
```

The training plot is saved to `models/imitation/results.png`:

- **Loss curves** — action-1 and action-2 cross-entropy (train + validation)
- **Accuracy curves** — how often the model picks the same move as the teacher
- **Win rate over time** — the concrete game-performance signal
- **Avg score** — imitation model vs Careful-2 baseline

**Expected result:** the model converges to ~89% action-1 accuracy and plays roughly at parity with Careful-2 (~50% win rate). This is the ceiling of imitation learning — the model can copy the teacher but not exceed it.

---

## Project Structure

```
qwixxML/
│
├── main.py                  # Entry point — play a game interactively
├── benchmark.py             # Run many silent games, print statistics
├── train_imitation.py       # Imitation learning training pipeline
│
├── qwixx/                   # Core game engine (no ML dependencies)
│   ├── constants.py         # Color enum, row definitions, scoring formula
│   ├── dice.py              # DiceRoll dataclass + roll_dice()
│   ├── score_sheet.py       # RowState + ScoreSheet (all rule validation)
│   ├── game_state.py        # Read-only snapshot passed to players
│   ├── game.py              # Game loop and rule enforcement
│   ├── player.py            # Abstract Player base class
│   ├── display.py           # ANSI-coloured terminal rendering
│   │
│   ├── players/             # All agent implementations
│   │   ├── human_player.py  # Terminal prompts
│   │   ├── random_player.py # Picks any legal move at random
│   │   └── careful_player.py # Random with a configurable skip limit
│   │
│   └── ml/                  # Machine learning components
│       ├── state_encoder.py # GameState → numpy feature vector
│       └── imitation_player.py # Loads trained nets, implements Player
│
└── models/
    └── imitation/           # Created by train_imitation.py
        ├── action1.pt       # Action-1 network weights (PyTorch)
        ├── action2.pt       # Action-2 network weights
        ├── config.json      # Architecture metadata
        └── results.png      # Training summary plot
```

---

## Adding a New AI Agent

The only requirement is to subclass `Player` and implement two methods. The game engine, benchmark runner, and training pipeline need no changes.

```python
# qwixx/players/my_agent.py
from qwixx.player import Player
from qwixx.game_state import GameState
from qwixx.constants import Color
from typing import Optional

class MyAgent(Player):
    def choose_action1(self, game_state: GameState, white_sum: int) -> Optional[Color]:
        # game_state.get_valid_action1_colors(self.name, white_sum)
        # returns the list of legal colours to mark.
        ...

    def choose_action2(self, game_state: GameState, options: list) -> Optional[tuple]:
        # options is a list of (Color, value) pairs that are currently legal.
        ...
```

Then register it in `main.py` and/or `benchmark.py`:

```python
from qwixx.players.my_agent import MyAgent
PLAYER_TYPES["m"] = ("My Agent", lambda name: MyAgent(name))
```

---

## Scoring Reference

| Crosses in a row | Points |
|:-:|:-:|
| 1 | 1 |
| 2 | 3 |
| 3 | 6 |
| 4 | 10 |
| 5 | 15 |
| 6 | 21 |
| 7 | 28 |
| 8 | 36 |
| 9 | 45 |
| 10 | 55 |
| 11 | 66 |
| 12 | 78 |

Formula: `n × (n + 1) / 2`. The lock symbol counts as the 12th cross.
Each Fehlwurf (penalty): **−5 points**.

---

## Planned Next Steps

| Step | Method | Status |
|------|--------|--------|
| Imitation learning | Behavioural cloning from Careful-2 | ✅ Done |
| Q-learning / DQN | Reward shaping + replay buffer | Planned |
| PPO via Gymnasium | Wrap game as `gym.Env`, use stable-baselines3 | Planned |
| Self-play PPO | Train against past versions of itself | Planned |
| MCTS + neural net | AlphaZero-style planning | Planned |
