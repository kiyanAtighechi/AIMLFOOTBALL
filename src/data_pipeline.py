import os
import pickle
from typing import List, Dict, Any

import nfl_data_py as nfl
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    PLAY_TYPES, PLAY_TYPE_TO_IDX, NUM_PLAY_TYPES,
    GAME_STATE_COLS, HISTORY_OUTCOME_COLS, DataConfig,
)


def load_pbp_data(seasons: List[int]) -> pd.DataFrame:
    """Load NFL play-by-play data and filter to offensive plays."""
    print(f"Loading play-by-play data for seasons: {seasons}")
    df = nfl.import_pbp_data(seasons)

    df = df[df["play_type"].isin(["run", "pass"])].copy()
    df = df[df["down"].notna()].copy()
    df = df[df["two_point_attempt"] == 0].copy()

    df = df.sort_values(["game_id", "drive", "play_id"]).reset_index(drop=True)
    print(f"Loaded {len(df):,} offensive plays across {df['game_id'].nunique()} games")
    return df


def classify_play_type(row) -> str:
    """Classify a play into one of 4 categories: inside_run, outside_run, short_pass, deep_pass."""
    if row["play_type"] == "run" or row.get("rush_attempt", 0) == 1:
        run_gap = row.get("run_gap", "")
        run_loc = row.get("run_location", "")
        if run_gap in ["guard", "tackle"] or run_loc == "middle":
            return "inside_run"
        return "outside_run"

    if row.get("pass_length", "") == "deep":
        return "deep_pass"
    return "short_pass"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build normalized features from raw play-by-play data."""
    df = df.copy()

    df["play_category"] = df.apply(classify_play_type, axis=1)
    df["play_category_idx"] = df["play_category"].map(PLAY_TYPE_TO_IDX).astype(int)

    df["down_norm"] = df["down"] / 4.0
    df["ydstogo_norm"] = df["ydstogo"].clip(0, 30) / 30.0
    df["yardline_norm"] = df["yardline_100"].fillna(50) / 100.0
    df["score_diff_norm"] = df["score_differential"].fillna(0).clip(-35, 35) / 35.0
    df["game_seconds_norm"] = df["game_seconds_remaining"].fillna(1800) / 3600.0
    df["half_seconds_norm"] = df["half_seconds_remaining"].fillna(900) / 1800.0
    df["off_timeouts_norm"] = df["posteam_timeouts_remaining"].fillna(3) / 3.0
    df["def_timeouts_norm"] = df["defteam_timeouts_remaining"].fillna(3) / 3.0
    df["shotgun"] = df["shotgun"].fillna(0).astype(float)
    df["no_huddle"] = df["no_huddle"].fillna(0).astype(float)

    df["yards_gained_norm"] = df["yards_gained"].fillna(0).clip(-20, 80) / 100.0
    df["epa_clip"] = df["epa"].fillna(0).clip(-5, 5) / 5.0
    df["turnover"] = (
        (df["interception"].fillna(0) == 1) | (df["fumble_lost"].fillna(0) == 1)
    ).astype(float)
    df["first_down_achieved"] = df["first_down"].fillna(0).astype(float)
    df["touchdown_scored"] = (df["touchdown"].fillna(0) == 1).astype(float)

    return df


def build_sequences(df: pd.DataFrame, sequence_length: int = 10) -> List[Dict[str, Any]]:
    """Build drive-level play sequences for model training.

    For each play, we collect up to ``sequence_length`` preceding plays
    in the same drive as context history.
    """
    feature_dim = NUM_PLAY_TYPES + len(HISTORY_OUTCOME_COLS)
    sequences: List[Dict[str, Any]] = []

    drive_groups = df.groupby(["game_id", "drive"], sort=False)
    for (_game_id, _drive_id), drive_df in tqdm(drive_groups, desc="Building sequences"):
        drive_df = drive_df.sort_values("play_id")
        plays = drive_df.to_dict("records")

        history_buffer: list = []
        for play in plays:
            # --- build play-type one-hot for this play ---
            onehot = [0.0] * NUM_PLAY_TYPES
            onehot[play["play_category_idx"]] = 1.0
            outcomes = [play[c] for c in HISTORY_OUTCOME_COLS]
            play_features = onehot + outcomes

            # --- game-state for the *current* play (the one we predict) ---
            game_state = [float(play[c]) for c in GAME_STATE_COLS]

            # --- history: the plays *before* this one ---
            hist = list(history_buffer[-sequence_length:])
            pad_len = sequence_length - len(hist)
            padded = [[0.0] * feature_dim] * pad_len + hist

            sequences.append({
                "history": padded,
                "game_state": game_state,
                "play_type": play["play_category_idx"],
                "yards_gained": float(play["yards_gained"] or 0),
                "epa": float(play["epa"] or 0),
                "turnover": float(play["turnover"]),
                "first_down": float(play["first_down_achieved"]),
                "touchdown": float(play["touchdown_scored"]),
                "season": int(play["season"]),
            })

            history_buffer.append(play_features)

    print(f"Built {len(sequences):,} training sequences")
    return sequences


class FootballDataset(Dataset):
    def __init__(self, sequences: List[Dict[str, Any]]):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        s = self.sequences[idx]
        return {
            "history": torch.tensor(s["history"], dtype=torch.float32),
            "game_state": torch.tensor(s["game_state"], dtype=torch.float32),
            "play_type": torch.tensor(s["play_type"], dtype=torch.long),
            "yards_gained": torch.tensor(s["yards_gained"], dtype=torch.float32),
            "epa": torch.tensor(s["epa"], dtype=torch.float32),
            "turnover": torch.tensor(s["turnover"], dtype=torch.float32),
            "first_down": torch.tensor(s["first_down"], dtype=torch.float32),
            "touchdown": torch.tensor(s["touchdown"], dtype=torch.float32),
        }


def prepare_data(cfg: DataConfig):
    """Full pipeline: load → engineer → sequence → split → return datasets."""
    cache_path = os.path.join(cfg.cache_dir, "sequences.pkl")

    if os.path.exists(cache_path):
        print(f"Loading cached sequences from {cache_path}")
        with open(cache_path, "rb") as f:
            all_seqs = pickle.load(f)
    else:
        df = load_pbp_data(cfg.seasons)
        df = engineer_features(df)
        all_seqs = build_sequences(df, cfg.sequence_length)

        os.makedirs(cfg.cache_dir, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(all_seqs, f)
        print(f"Cached sequences to {cache_path}")

    train_seqs = [s for s in all_seqs if s["season"] in cfg.train_seasons]
    val_seqs = [s for s in all_seqs if s["season"] in cfg.val_seasons]

    print(f"Train: {len(train_seqs):,} | Val: {len(val_seqs):,}")
    return FootballDataset(train_seqs), FootballDataset(val_seqs)


def create_dataloaders(train_ds, val_ds, batch_size=256):
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader
