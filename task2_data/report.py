"""Competition decisions, subgroup results and paired uncertainty."""

import csv
import json
from pathlib import Path

import numpy as np

from prepare_split import RANKS


GRID = np.arange(10)
UTILITY = (GRID[:, None] == GRID) + np.exp(-1) * (np.abs(GRID[:, None] - GRID) == 1)


def measures(prob, labels):
    expected = prob @ UTILITY
    pred = expected.argmax(axis=1)
    distance = np.abs(pred - labels)
    return pred, UTILITY[labels, pred], distance


def csv_rows(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def evaluate(out, prob, data):
    labels = data.labels
    pred, score, distance = measures(prob, labels)
    bag_sizes = np.array([b["num_games"] for b in data.validation])
    colors = np.asarray([b["color"] for b in data.validation])
    players = np.asarray([b["player_id"] for b in data.validation])
    plies = np.asarray([np.mean(data.meta[bag, 3]) for bag in data.bags])
    handicaps = np.asarray([np.any(data.meta[bag, 2]) for bag in data.bags])
    complete = np.isin(players, players[bag_sizes == 20])
    masks = [("all", np.ones(len(labels), dtype=bool))]
    masks += [(f"rank:{rank}", labels == i) for i, rank in enumerate(RANKS)]
    masks += [(f"color:{color}", colors == color) for color in ("B", "W")]
    masks += [(f"bag:{size}", bag_sizes == size) for size in (5, 10, 15, 20)]
    masks += [(f"bag_matched:{size}", (bag_sizes == size) & complete) for size in (5, 10, 15, 20)]
    masks += [("hd0_only", ~handicaps), ("has_hd1", handicaps),
              ("mean_plies_le_160", plies <= 160), ("mean_plies_gt_160", plies > 160)]
    rows = []
    for group, mask in masks:
        if mask.any():
            rows.append([group, mask.sum(), len(np.unique(players[mask])), score[mask].mean(),
                         distance[mask].mean(), (distance[mask] == 0).mean(), (distance[mask] <= 1).mean()])
    csv_rows(out / "groups.csv", ["group", "n_bags", "n_players", "score", "mae", "accuracy", "within_one"], rows)
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (labels, pred), 1)
    csv_rows(out / "confusion.csv", ["true_rank", *RANKS], zip(RANKS, *matrix.T))
    csv_rows(out / "predictions.csv", ["player_id", "bag_size", "color", "true_rank", "prediction",
                                      "score", *[f"p_{rank}" for rank in RANKS]],
             ((p, n, c, RANKS[y], RANKS[z], s, *pr)
              for p, n, c, y, z, s, pr in zip(players, bag_sizes, colors, labels, pred, score, prob)))
    np.savez_compressed(out / "predictions.npz", probability=prob, score=score, players=players, labels=labels)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    normalized = matrix / matrix.sum(axis=1, keepdims=True).clip(1)
    fig.colorbar(ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues"), ax=ax)
    ax.set(xticks=GRID, yticks=GRID, xticklabels=RANKS, yticklabels=RANKS,
           xlabel="Predicted rank", ylabel="True rank")
    fig.savefig(out / "confusion.png", dpi=150)
    plt.close(fig)
    return {"score": float(score.mean()), "mae": float(distance.mean()),
            "accuracy": float((distance == 0).mean()), "n_bags": len(labels),
            "n_players": len(np.unique(players))}


def aggregate(root, names):
    ready = [name for name in names if (root / name / "result.json").exists()]
    if not ready:
        return
    rows = [json.loads((root / name / "result.json").read_text()) for name in ready]
    columns = list(rows[0])
    csv_rows(root / "summary.csv", columns,
             ([r[k] for k in columns] for r in sorted(rows, key=lambda r: -r["score"])))
    predictions = {}
    for name in ready:
        with np.load(root / name / "predictions.npz") as f:
            predictions[name] = (f["players"], f["score"])
    players = predictions[ready[0]][0]
    _, inverse = np.unique(players, return_inverse=True)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(123)
    samples = rng.integers(len(counts), size=(2000, len(counts)))
    comparisons = []
    pairs = [(name, "sgf_tab_lgbm") for name in ready if name != "sgf_tab_lgbm"]
    pairs += [
        ("sgf_hsl_tab_lgbm", "hsl_tab_lgbm"),
        ("sgf_token_transformer", "sgf_token_cnn"),
        ("sgf_rules_shapelet", "sgf_rules_cnn"),
        ("hsl_game_attention", "hsl_game_mean"),
        ("sgf_board_temporal", "sgf_board_mean"),
        ("sgf_board_hsl_temporal", "sgf_board_hsl_mean"),
        ("sgf_board_hsl_mean", "sgf_board_mean"),
        ("sgf_board_hsl_temporal", "sgf_board_temporal"),
    ]
    for name, baseline in pairs:
        if name not in predictions or baseline not in predictions:
            continue
        for member in (name, baseline):
            if not np.array_equal(players, predictions[member][0]):
                raise ValueError(f"Cannot pair different validation bags: {member}")
        delta = predictions[name][1] - predictions[baseline][1]
        by_player = np.bincount(inverse, weights=delta)
        draws = by_player[samples].sum(axis=1) / counts[samples].sum(axis=1)
        comparisons.append((name, baseline, delta.mean(), *np.quantile(draws, [.025, .975])))
    csv_rows(root / "paired_deltas.csv", ["model", "baseline", "score_delta", "ci_low", "ci_high"], comparisons)
