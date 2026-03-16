import torch
import torch.nn as nn


class ContextEncoder(nn.Module):
    """LSTM encoder that compresses a drive's play history into a context vector."""

    def __init__(self, input_dim: int, hidden_dim: int, context_dim: int,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.projection = nn.Linear(hidden_dim, context_dim)
        self.norm = nn.LayerNorm(context_dim)

    def forward(self, history_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            history_seq: (batch, seq_len, input_dim) — padded play history.
        Returns:
            context: (batch, context_dim)
        """
        _, (h_n, _) = self.lstm(history_seq)
        context = self.projection(h_n[-1])
        return self.norm(context)


class OutcomePredictor(nn.Module):
    """Predicts play outcome distributions given context + game state + play type.

    Heads:
        - yards_quantiles: quantile regression at [0.1, 0.2, ..., 0.9]
        - turnover_prob: P(interception or fumble lost)
        - first_down_prob: P(first down conversion)
        - touchdown_prob: P(touchdown)
    """

    def __init__(self, context_dim: int, game_state_dim: int, num_play_types: int,
                 embedding_dim: int = 16, hidden_dim: int = 128, num_quantiles: int = 9):
        super().__init__()
        self.play_embedding = nn.Embedding(num_play_types, embedding_dim)
        input_dim = context_dim + game_state_dim + embedding_dim

        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        self.yards_head = nn.Linear(hidden_dim, num_quantiles)
        self.turnover_head = nn.Linear(hidden_dim, 1)
        self.first_down_head = nn.Linear(hidden_dim, 1)
        self.touchdown_head = nn.Linear(hidden_dim, 1)

    def forward(self, context, game_state, play_type):
        play_emb = self.play_embedding(play_type)
        x = torch.cat([context, game_state, play_emb], dim=-1)
        h = self.shared(x)

        return {
            "yards_quantiles": self.yards_head(h),
            "turnover_prob": torch.sigmoid(self.turnover_head(h)).squeeze(-1),
            "first_down_prob": torch.sigmoid(self.first_down_head(h)).squeeze(-1),
            "touchdown_prob": torch.sigmoid(self.touchdown_head(h)).squeeze(-1),
        }


class FootballModel(nn.Module):
    """End-to-end model: LSTM context encoder → outcome predictor."""

    def __init__(self, model_cfg):
        super().__init__()
        self.encoder = ContextEncoder(
            input_dim=model_cfg.play_history_dim,
            hidden_dim=model_cfg.hidden_dim,
            context_dim=model_cfg.context_dim,
            num_layers=model_cfg.num_lstm_layers,
            dropout=model_cfg.dropout,
        )
        self.predictor = OutcomePredictor(
            context_dim=model_cfg.context_dim,
            game_state_dim=model_cfg.game_state_dim,
            num_play_types=model_cfg.play_type_classes,
            embedding_dim=model_cfg.embedding_dim,
            hidden_dim=model_cfg.hidden_dim,
            num_quantiles=model_cfg.num_quantiles,
        )

    def forward(self, history, game_state, play_type):
        context = self.encoder(history)
        return self.predictor(context, game_state, play_type)

    @torch.no_grad()
    def predict_all_plays(self, history, game_state, num_play_types: int):
        """Run inference for every candidate play type.

        Returns:
            dict[int, dict[str, Tensor]]: predictions keyed by play-type index.
        """
        context = self.encoder(history)
        batch_size = history.shape[0]
        results = {}
        for pt in range(num_play_types):
            pt_tensor = torch.full((batch_size,), pt, dtype=torch.long, device=history.device)
            results[pt] = self.predictor(context, game_state, pt_tensor)
        return results
