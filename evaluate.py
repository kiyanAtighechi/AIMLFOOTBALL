"""
Evaluate a trained model by backtesting against real NFL games.

Compares RACV-recommended plays against what coaches actually called
and analyzes outcome differences.

Usage:
    python evaluate.py
    python evaluate.py --checkpoint checkpoints/best_model.pt
"""

import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (
    DataConfig, ModelConfig, RACVConfig,
    PLAY_TYPES, NUM_PLAY_TYPES,
)
from src.data_pipeline import prepare_data, create_dataloaders
from src.models import FootballModel
from src.racv import compute_racv, recommend_play, compute_play_value


def load_model(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = ckpt.get("model_cfg", ModelConfig())
    model = FootballModel(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded model from {checkpoint_path} (epoch {ckpt.get('epoch', '?')}, "
          f"val_loss={ckpt.get('val_loss', '?'):.4f})")
    return model, model_cfg


def evaluate_backtesting(model, val_loader, device, racv_cfg):
    """Compare model recommendations to actual play calls."""
    agreed = 0
    total = 0
    actual_epa_sum = 0.0
    recommended_value_sum = 0.0
    actual_value_sum = 0.0

    play_type_counts = {i: 0 for i in range(NUM_PLAY_TYPES)}
    recommended_counts = {i: 0 for i in range(NUM_PLAY_TYPES)}

    for batch in tqdm(val_loader, desc="Backtesting"):
        history = batch["history"].to(device)
        game_state = batch["game_state"].to(device)
        actual_play = batch["play_type"].to(device)
        actual_epa = batch["epa"]

        all_preds = model.predict_all_plays(history, game_state, NUM_PLAY_TYPES)
        racv_scores = compute_racv(
            all_preds,
            alpha=racv_cfg.alpha,
            beta=racv_cfg.beta,
            gamma=racv_cfg.gamma,
        )

        score_stack = torch.stack(
            [racv_scores[i] for i in range(NUM_PLAY_TYPES)], dim=-1
        )
        recommended = score_stack.argmax(dim=-1)

        for i in range(history.size(0)):
            act = actual_play[i].item()
            rec = recommended[i].item()

            play_type_counts[act] += 1
            recommended_counts[rec] += 1

            if act == rec:
                agreed += 1

            actual_epa_sum += actual_epa[i].item()

            rec_value = compute_play_value(
                {k: v[i] for k, v in all_preds[rec].items()}
            ).item()
            act_value = compute_play_value(
                {k: v[i] for k, v in all_preds[act].items()}
            ).item()
            recommended_value_sum += rec_value
            actual_value_sum += act_value

            total += 1

    return {
        "total_plays": total,
        "agreement_rate": agreed / total if total else 0,
        "avg_actual_epa": actual_epa_sum / total if total else 0,
        "avg_recommended_value": recommended_value_sum / total if total else 0,
        "avg_actual_value": actual_value_sum / total if total else 0,
        "value_improvement": (recommended_value_sum - actual_value_sum) / total if total else 0,
        "actual_play_dist": {PLAY_TYPES[k]: v / total for k, v in play_type_counts.items()},
        "recommended_play_dist": {PLAY_TYPES[k]: v / total for k, v in recommended_counts.items()},
    }


def print_results(results: dict):
    print("\n" + "=" * 60)
    print("  BACKTEST RESULTS")
    print("=" * 60)

    print(f"\n  Total plays evaluated:  {results['total_plays']:,}")
    print(f"  Agreement with coaches: {results['agreement_rate']:.1%}")
    print(f"  Avg actual EPA:         {results['avg_actual_epa']:+.3f}")
    print(f"  Avg model value (actual play):      {results['avg_actual_value']:+.3f}")
    print(f"  Avg model value (recommended play):  {results['avg_recommended_value']:+.3f}")
    print(f"  Estimated value improvement:         {results['value_improvement']:+.3f}")

    print("\n  Actual play distribution:")
    for name, pct in sorted(results["actual_play_dist"].items(), key=lambda x: -x[1]):
        bar = "█" * int(pct * 40)
        print(f"    {name:15s} {pct:5.1%}  {bar}")

    print("\n  Recommended play distribution:")
    for name, pct in sorted(results["recommended_play_dist"].items(), key=lambda x: -x[1]):
        bar = "█" * int(pct * 40)
        print(f"    {name:15s} {pct:5.1%}  {bar}")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    model, model_cfg = load_model(args.checkpoint, device)
    racv_cfg = RACVConfig()

    data_cfg = DataConfig()
    _, val_ds = prepare_data(data_cfg)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)

    results = evaluate_backtesting(model, val_loader, device, racv_cfg)
    print_results(results)


if __name__ == "__main__":
    main()
