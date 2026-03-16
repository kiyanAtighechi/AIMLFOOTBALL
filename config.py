from dataclasses import dataclass, field
from typing import List

PLAY_TYPES = ["inside_run", "outside_run", "short_pass", "deep_pass"]
PLAY_TYPE_TO_IDX = {pt: i for i, pt in enumerate(PLAY_TYPES)}
NUM_PLAY_TYPES = len(PLAY_TYPES)

GAME_STATE_COLS = [
    "down_norm", "ydstogo_norm", "yardline_norm", "score_diff_norm",
    "game_seconds_norm", "half_seconds_norm", "off_timeouts_norm",
    "def_timeouts_norm", "shotgun", "no_huddle",
]

HISTORY_OUTCOME_COLS = [
    "yards_gained_norm", "epa_clip", "turnover", "first_down_achieved",
    "touchdown_scored", "down_norm", "ydstogo_norm", "yardline_norm",
]


@dataclass
class DataConfig:
    seasons: List[int] = field(default_factory=lambda: [2022, 2023, 2024])
    train_seasons: List[int] = field(default_factory=lambda: [2022, 2023])
    val_seasons: List[int] = field(default_factory=lambda: [2024])
    sequence_length: int = 10
    cache_dir: str = "data"


@dataclass
class ModelConfig:
    game_state_dim: int = len(GAME_STATE_COLS)
    play_history_dim: int = NUM_PLAY_TYPES + len(HISTORY_OUTCOME_COLS)
    play_type_classes: int = NUM_PLAY_TYPES
    embedding_dim: int = 16
    hidden_dim: int = 128
    context_dim: int = 64
    num_lstm_layers: int = 2
    dropout: float = 0.2
    num_quantiles: int = 9


@dataclass
class RACVConfig:
    alpha: float = 1.0
    beta: float = 0.5
    gamma: float = 0.2
    cvar_quantile: float = 0.1


@dataclass
class TrainConfig:
    batch_size: int = 256
    learning_rate: float = 1e-3
    epochs: int = 30
    patience: int = 5
    weight_decay: float = 1e-4
    device: str = "auto"
