"""
Interactive demo: enter a game situation and get AI play-call recommendations.

Usage:
    python demo.py
    python demo.py --checkpoint checkpoints/best_model.pt
"""

import argparse
import os

import torch
import numpy as np

from config import (
    ModelConfig, RACVConfig, NUM_PLAY_TYPES, PLAY_TYPES,
    GAME_STATE_COLS, HISTORY_OUTCOME_COLS,
)
from src.models import FootballModel
from src.racv import compute_racv, recommend_play


STYLE_PRESETS = {
    "balanced":     RACVConfig(alpha=1.0, beta=0.5, gamma=0.2),
    "aggressive":   RACVConfig(alpha=1.5, beta=0.2, gamma=0.1),
    "conservative": RACVConfig(alpha=0.5, beta=1.0, gamma=0.1),
    "deceptive":    RACVConfig(alpha=0.8, beta=0.4, gamma=0.6),
}


def load_model(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model_cfg = ckpt.get("model_cfg", ModelConfig())
    model = FootballModel(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, model_cfg


def get_game_state_from_user() -> dict:
    """Prompt the user for the current game situation."""
    print("\n--- Enter Game Situation ---")

    down = int(input("  Down (1-4): ") or "1")
    ydstogo = int(input("  Yards to go: ") or "10")
    yardline = int(input("  Yards from opponent end zone (1-99): ") or "65")
    score_diff = int(input("  Score differential (your score - their score): ") or "0")
    game_secs = int(input("  Game seconds remaining (0-3600): ") or "1800")
    half_secs = int(input("  Half seconds remaining (0-1800): ") or "900")
    off_timeouts = int(input("  Your timeouts remaining (0-3): ") or "3")
    def_timeouts = int(input("  Opponent timeouts remaining (0-3): ") or "3")
    shotgun_in = input("  Shotgun formation? (y/n): ").strip().lower()
    shotgun = 1.0 if shotgun_in == "y" else 0.0
    no_huddle_in = input("  No-huddle? (y/n): ").strip().lower()
    no_huddle = 1.0 if no_huddle_in == "y" else 0.0

    return {
        "down": down,
        "ydstogo": ydstogo,
        "yardline_100": yardline,
        "score_differential": score_diff,
        "game_seconds_remaining": game_secs,
        "half_seconds_remaining": half_secs,
        "off_timeouts": off_timeouts,
        "def_timeouts": def_timeouts,
        "shotgun": shotgun,
        "no_huddle": no_huddle,
    }


def game_state_to_tensor(state: dict) -> torch.Tensor:
    """Normalize a user-provided game state into a model-ready tensor."""
    features = [
        state["down"] / 4.0,
        min(state["ydstogo"], 30) / 30.0,
        state["yardline_100"] / 100.0,
        max(min(state["score_differential"], 35), -35) / 35.0,
        state["game_seconds_remaining"] / 3600.0,
        state["half_seconds_remaining"] / 1800.0,
        state["off_timeouts"] / 3.0,
        state["def_timeouts"] / 3.0,
        state["shotgun"],
        state["no_huddle"],
    ]
    return torch.tensor([features], dtype=torch.float32)


def format_situation(state: dict) -> str:
    ordinal = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
    down_str = ordinal.get(state["down"], f"{state['down']}th")
    mins = state["game_seconds_remaining"] // 60
    secs = state["game_seconds_remaining"] % 60
    diff = state["score_differential"]
    if diff > 0:
        score_str = f"leading by {diff}"
    elif diff < 0:
        score_str = f"trailing by {abs(diff)}"
    else:
        score_str = "tied"

    return (
        f"{down_str} & {state['ydstogo']} at the {state['yardline_100']}-yard line | "
        f"{mins}:{secs:02d} remaining | {score_str}"
    )


def display_recommendations(recs, preds_by_play, state):
    print("\n" + "=" * 60)
    print(f"  SITUATION: {format_situation(state)}")
    print("=" * 60)
    print(f"\n  {'Rank':<6}{'Play':^18}{'RACV':>8}  {'E[Yds]':>7}  {'P(TO)':>6}  {'P(1D)':>6}  {'P(TD)':>6}")
    print("  " + "-" * 58)

    for rank, (name, idx, score) in enumerate(recs, 1):
        preds = preds_by_play[idx]
        e_yards = preds["yards_quantiles"].mean().item()
        p_to = preds["turnover_prob"].item()
        p_fd = preds["first_down_prob"].item()
        p_td = preds["touchdown_prob"].item()

        marker = " ◄ RECOMMENDED" if rank == 1 else ""
        print(f"  {rank:<6}{name:^18}{score:>8.2f}  {e_yards:>7.1f}  {p_to:>5.1%}  {p_fd:>5.1%}  {p_td:>5.1%}{marker}")

    best = recs[0]
    print(f"\n  → Call: {best[0].upper().replace('_', ' ')} (RACV: {best[2]:.2f})")

    top_preds = preds_by_play[best[1]]
    quantiles = top_preds["yards_quantiles"].squeeze().tolist()
    labels = ["10th", "20th", "30th", "40th", "50th", "60th", "70th", "80th", "90th"]
    print(f"\n  Yards distribution for {best[0]}:")
    for lbl, val in zip(labels, quantiles):
        bar = "█" * max(1, int((val + 5) * 2))
        print(f"    {lbl:>5}: {val:>6.1f}  {bar}")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="AI Football Play-Caller Demo")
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

    if not os.path.exists(args.checkpoint):
        print(f"No checkpoint found at {args.checkpoint}.")
        print("Run `python train.py` first to train a model.")
        return

    model, model_cfg = load_model(args.checkpoint, device)
    seq_len = 10
    history_dim = model_cfg.play_history_dim

    print("\n" + "=" * 60)
    print("   AI FOOTBALL PLAY-CALLER")
    print("   Risk-Adjusted Contextual Value (RACV) Engine")
    print("=" * 60)

    print("\n  Coaching styles:")
    for name, cfg in STYLE_PRESETS.items():
        print(f"    {name:14s}  α={cfg.alpha:.1f}  β={cfg.beta:.1f}  γ={cfg.gamma:.1f}")

    style = input("\n  Choose coaching style (balanced/aggressive/conservative/deceptive): ").strip().lower()
    racv_cfg = STYLE_PRESETS.get(style, STYLE_PRESETS["balanced"])
    print(f"  Using style: {style} (α={racv_cfg.alpha}, β={racv_cfg.beta}, γ={racv_cfg.gamma})")

    play_history = torch.zeros(1, seq_len, history_dim)

    while True:
        try:
            state = get_game_state_from_user()
        except (ValueError, EOFError):
            print("Invalid input. Try again.")
            continue

        game_state_tensor = game_state_to_tensor(state).to(device)
        history_tensor = play_history.to(device)

        with torch.no_grad():
            all_preds = model.predict_all_plays(history_tensor, game_state_tensor, NUM_PLAY_TYPES)
            racv_scores = compute_racv(all_preds, racv_cfg.alpha, racv_cfg.beta, racv_cfg.gamma)
            recs = recommend_play(racv_scores, PLAY_TYPES)

        cpu_preds = {}
        for pt_idx, preds in all_preds.items():
            cpu_preds[pt_idx] = {k: v.cpu() for k, v in preds.items()}

        display_recommendations(recs, cpu_preds, state)

        cont = input("\n  Another situation? (y/n): ").strip().lower()
        if cont != "y":
            print("\n  Thanks for using the AI Football Play-Caller!")
            break


if __name__ == "__main__":
    main()
