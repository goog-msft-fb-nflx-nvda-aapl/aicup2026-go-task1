"""Model grid for the cached-HumanSL and SGF-only Task 2 round."""

import numpy as np
import torch
from torch import nn


GRID = {
    "sgf_tab_lgbm": ("sgf_tab", "lgbm"),
    "sgf_tab_ordinal": ("sgf_tab", "ordinal"),
    "sgf_token_cnn": ("token", "cnn"),
    "sgf_token_transformer": ("token", "transformer"),
    "sgf_rules_cnn": ("rules", "cnn"),
    "sgf_rules_shapelet": ("shapelet", "ordinal"),
    "sgf_board_mean": ("board", "mean"),
    "sgf_board_temporal": ("board", "cnn"),
    "hsl_tab_lgbm": ("hsl_tab", "lgbm"),
    "hsl_tab_ordinal": ("hsl_tab", "ordinal"),
    "sgf_hsl_tab_lgbm": ("combined", "lgbm"),
    "sgf_hsl_tab_ordinal": ("combined", "ordinal"),
    "hsl_game_mean": ("hsl_games", "mean"),
    "hsl_game_attention": ("hsl_games", "attention"),
    "sgf_board_hsl_mean": ("board_hsl", "mean"),
    "sgf_board_hsl_temporal": ("board_hsl", "cnn"),
}


def masked_mean(x, mask, dim):
    return (x * mask.unsqueeze(-1)).sum(dim=dim) / mask.sum(dim=dim, keepdim=True).clamp_min(1)


class NeuralRank(nn.Module):
    def __init__(self, view, architecture, max_plies, width=64):
        super().__init__()
        self.view = view
        self.architecture = architecture
        self.width = width
        if view == "token":
            self.points = nn.Embedding(363, width, padding_idx=362)
            self.flags = nn.Linear(3, width)
            self.position = nn.Embedding(max_plies, width)
        if view == "rules":
            self.rules = nn.Linear(9, width)
        if view.startswith("board"):
            self.spatial = nn.Sequential(
                nn.Conv2d(3, 12, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(24, width, 3, padding=1), nn.ReLU(),
            )
            self.frame_flags = nn.Linear(3, width)
        if view in ("hsl_games", "board_hsl"):
            self.residual = nn.Sequential(nn.LayerNorm(432), nn.Linear(432, width), nn.GELU())
        if architecture == "cnn":
            self.time = nn.Sequential(nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
                                      nn.Conv1d(width, width, 3, padding=1), nn.GELU())
        if architecture == "transformer":
            layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=.1, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.time = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        if architecture == "attention":
            self.attention = nn.Linear(width, 1)
        self.context = nn.Linear(3, width)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                  nn.Dropout(.15), nn.Linear(width, 10))

    def forward(self, data, capture=None):
        game_mask = data["game_mask"]
        if self.view == "hsl_games":
            h = self.residual(data["hsl"])
            h = h + self.context(data["context"])
            if self.architecture == "attention":
                weights = self.attention(h).squeeze(-1).masked_fill(~game_mask, -1e4).softmax(dim=-1)
                return self.head((h * weights.unsqueeze(-1)).sum(dim=1))
            return self.head(masked_mean(h, game_mask, 1))

        if self.view.startswith("board"):
            mask = data["frame_mask"][game_mask]
            board = data["boards"][game_mask][mask]
            played = data["frame_points"][game_mask][mask]
            marker = torch.zeros((len(board), 362), device=board.device)
            marker.scatter_(1, played.unsqueeze(-1), 1)
            board_planes = torch.stack([board == 1, board == 2, marker[:, :361].bool()], 1)
            encoded = self.spatial(board_planes.reshape(-1, 3, 19, 19).float())
            if capture is not None:
                capture.append(encoded)
            dense = encoded.new_zeros((*mask.shape, self.width))
            dense[mask] = encoded.mean(dim=(-1, -2))
            sequence = dense + self.frame_flags(data["frame_flags"][game_mask])
        else:
            mask = data["move_mask"][game_mask]
            features = data["rules"][game_mask]
            if self.view == "token":
                tokens = data["tokens"][game_mask]
                sequence = (self.points(tokens) + self.position(torch.arange(tokens.shape[-1], device=tokens.device))
                            + self.flags(features[..., [2, 3, 7]]))
            else:
                sequence = self.rules(features)
        sequence = sequence * mask.unsqueeze(-1)
        if self.architecture == "cnn":
            sequence = self.time(sequence.transpose(1, 2)).transpose(1, 2)
        elif self.architecture == "transformer":
            safe_mask = mask.clone()
            safe_mask[:, 0] = True
            sequence = self.time(sequence, src_key_padding_mask=~safe_mask)
        game = masked_mean(sequence, mask, 1)
        if self.view == "board_hsl":
            game = game + self.residual(data["hsl"][game_mask])
        hidden = game.new_zeros((*game_mask.shape, self.width))
        hidden[game_mask] = game + self.context(data["context"][game_mask])
        return self.head(masked_mean(hidden, game_mask, 1))


class CumulativeLogistic:
    """Fit nine cumulative binary models and enforce monotone probabilities."""

    def fit(self, x, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler().fit(x)
        features = self.scaler.transform(x)
        self.models = [LogisticRegression(C=.1, max_iter=250).fit(features, y > k) for k in range(9)]
        return self

    def predict_proba(self, x):
        features = self.scaler.transform(x)
        tails = np.column_stack([model.predict_proba(features)[:, 1] for model in self.models])
        tails = np.minimum.accumulate(tails, axis=1)
        return -np.diff(np.column_stack((np.ones(len(x)), tails, np.zeros(len(x)))), axis=1)
