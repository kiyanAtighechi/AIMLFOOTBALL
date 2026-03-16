"""
Training script for the Football Play-Calling model.

Usage:
    python train.py                     # default settings
    python train.py --epochs 50         # override epochs
    python train.py --device cpu        # force CPU
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from tqdm import tqdm

from config import DataConfig, ModelConfig, TrainConfig, NUM_PLAY_TYPES
from src.data_pipeline import prepare_data, create_dataloaders
from src.models import FootballModel

QUANTILE_LEVELS = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def quantile_loss(predictions: torch.Tensor, targets: torch.Tensor,
                  quantiles: torch.Tensor) -> torch.Tensor:
    """Pinball / quantile regression loss."""
    errors = targets.unsqueeze(-1) - predictions
    loss = torch.max(quantiles * errors, (quantiles - 1) * errors)
    return loss.mean()


def train_one_epoch(model, loader, optimizer, device, quantiles):
    model.train()
    total_loss = 0.0
    bce = nn.BCELoss()

    for batch in loader:
        history = batch["history"].to(device)
        game_state = batch["game_state"].to(device)
        play_type = batch["play_type"].to(device)
        yards = batch["yards_gained"].to(device)
        turnover = batch["turnover"].to(device)
        first_down = batch["first_down"].to(device)
        touchdown = batch["touchdown"].to(device)

        preds = model(history, game_state, play_type)

        loss_yards = quantile_loss(preds["yards_quantiles"], yards, quantiles.to(device))
        loss_to = bce(preds["turnover_prob"], turnover)
        loss_fd = bce(preds["first_down_prob"], first_down)
        loss_td = bce(preds["touchdown_prob"], touchdown)

        loss = loss_yards + loss_to + loss_fd + loss_td

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * history.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, device, quantiles):
    model.eval()
    total_loss = 0.0
    bce = nn.BCELoss()

    for batch in loader:
        history = batch["history"].to(device)
        game_state = batch["game_state"].to(device)
        play_type = batch["play_type"].to(device)
        yards = batch["yards_gained"].to(device)
        turnover = batch["turnover"].to(device)
        first_down = batch["first_down"].to(device)
        touchdown = batch["touchdown"].to(device)

        preds = model(history, game_state, play_type)

        loss_yards = quantile_loss(preds["yards_quantiles"], yards, quantiles.to(device))
        loss_to = bce(preds["turnover_prob"], turnover)
        loss_fd = bce(preds["first_down_prob"], first_down)
        loss_td = bce(preds["touchdown_prob"], touchdown)

        loss = loss_yards + loss_to + loss_fd + loss_td
        total_loss += loss.item() * history.size(0)

    return total_loss / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description="Train the AI Football Play-Caller")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    if args.epochs:
        train_cfg.epochs = args.epochs
    if args.batch_size:
        train_cfg.batch_size = args.batch_size
    if args.lr:
        train_cfg.learning_rate = args.lr
    if args.device:
        train_cfg.device = args.device

    device = resolve_device(train_cfg.device)
    print(f"Using device: {device}")

    # --- data ---
    train_ds, val_ds = prepare_data(data_cfg)
    train_loader, val_loader = create_dataloaders(train_ds, val_ds, train_cfg.batch_size)

    # --- model ---
    model = FootballModel(model_cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {param_count:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    quantiles = QUANTILE_LEVELS

    # --- training loop ---
    best_val_loss = float("inf")
    patience_counter = 0
    os.makedirs("checkpoints", exist_ok=True)

    print(f"\nStarting training: {train_cfg.epochs} epochs, batch_size={train_cfg.batch_size}")
    print("-" * 60)

    for epoch in range(1, train_cfg.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device, quantiles)
        val_loss = validate(model, val_loader, device, quantiles)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        improved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "model_cfg": model_cfg,
            }, "checkpoints/best_model.pt")
            improved = " ★"
        else:
            patience_counter += 1

        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} | "
              f"lr {lr:.1e} | {elapsed:.1f}s{improved}")

        if patience_counter >= train_cfg.patience:
            print(f"\nEarly stopping after {epoch} epochs (patience={train_cfg.patience})")
            break

    print(f"\nBest validation loss: {best_val_loss:.4f}")
    print(f"Model saved to checkpoints/best_model.pt")


if __name__ == "__main__":
    main()
