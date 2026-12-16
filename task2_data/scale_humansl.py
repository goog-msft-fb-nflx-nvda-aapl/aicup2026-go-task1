"""Compare the same cached-HumanSL attention architecture across widths and data sizes."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiment_data import Data, bags_for_groups
from prepare_experiment import RANKS, allocate, residuals, select, stable
from report import csv_rows, evaluate
from train_round1 import atomic_json, explain_cases, explain_common, neural_predict, train_neural


WIDTHS = (64, 512)
VIEW = "hsl_games"


def manifest(split, name):
    with gzip.open(split / f"{name}_games.csv.gz", "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            yield row["game_key"], row["player_id"], row["rank"], row["color"], int(row["handicap"]), int(row["plies"])


def nested_selections(rows, anchor, sizes, seed):
    tune_keys = {key for group in anchor["tune"] for key in group}
    tune_players = {rows[key][0] for key in tune_keys}
    groups = defaultdict(list)
    for key, (player, rank, color, _, _) in rows.items():
        if player not in tune_players:
            groups[rank, player, color].append(key)
    selected = {tuple(rows[game_keys[0]][i] for i in (1, 0, 2)): list(game_keys)
                for game_keys in anchor["train"]}
    out = {sizes[0]: anchor["train"]}
    for rank in RANKS:
        candidates = [k for k, keys in groups.items() if k[0] == rank and len(keys) >= 5]
        candidates.sort(key=lambda k: stable(seed, "train", *k))
        for group in candidates:
            groups[group].sort(key=lambda key: stable(seed, key))
        for size in sizes[1:]:
            quota, remainder = divmod(size, len(RANKS))
            quota += RANKS.index(rank) < remainder
            needed = quota - sum(len(selected.get(group, ())) for group in candidates)
            limit = 40
            max_available = max(len(groups[group]) for group in candidates)
            while needed > 0:
                for group in candidates:
                    prev = len(selected.get(group, ()))
                    take = min(needed, min(limit, len(groups[group])) - prev)
                    if take <= 0 or (not prev and take < 5):
                        continue
                    selected[group] = groups[group][:prev + take]
                    needed -= take
                    if needed == 0:
                        break
                if limit >= max_available:
                    if needed > 4:
                        raise ValueError(f"Insufficient {rank} games for {size}, short by {needed}")
                    break
                limit *= 2
            out.setdefault(size, []).extend(list(selected[group]) for group in candidates if group in selected)
    return out


class ResidualData(Data):
    """Use the round-one bag encoder with metadata and residuals only."""

    def __init__(self, work, size):
        self.index = json.loads((work / "scale_index.json").read_text(encoding="utf-8"))
        self.index["train"] = self.index.pop("selections")[str(size)]
        self.meta = np.load(work / "meta.npy", mmap_mode="r")
        self.hsl = np.load(work / "hsl.npy", mmap_mode="r")
        self.max_plies = 160
        self.validation = self.index["validation"]
        self.bags = [bag["indices"] for bag in self.validation]
        self.labels = np.array([self.meta[bag[0], 0] for bag in self.bags])
        self.train_ids = np.array([i for group in self.index["train"] for i in group])


def prepare(args):
    if not args.cache.exists():
        raise FileNotFoundError(args.cache)
    stamp = {"version": 1, "sizes": args.sizes, "seed": args.seed, "validation_per_rank": args.validation_per_rank,
             "split": str(args.split.resolve()), "cache": str(args.cache.resolve())}
    ready = args.work / "scale_ready.json"
    args.work.mkdir(parents=True, exist_ok=True)
    if ready.exists():
        done = json.loads(ready.read_text(encoding="utf-8"))
        if done["settings"] != stamp:
            raise ValueError("Prepared data options differ. Choose a new work directory.")
        return done["selection_sha256"]
    anchor = select(args.split, args.sizes[0], args.seed, args.validation_per_rank)
    encoded = json.dumps(anchor, separators=(",", ":")).encode()
    expected = Path(__file__).with_name("round1_selection.sha256")
    if args.sizes[0] == 100000 and args.seed == 20261216 and args.validation_per_rank == 80:
        if hashlib.sha256(encoded).hexdigest() != expected.read_text().strip():
            raise ValueError("10w anchor differs from the verified round-one selection")
    rows = {key: tuple(meta) for key, *meta in manifest(args.split, "train")}
    sizes = nested_selections(rows, anchor, args.sizes, args.seed)
    selection = {"selections": sizes, "tune": anchor["tune"], "validation": anchor["validation"]}
    actual = {size: sum(map(len, groups)) for size, groups in sizes.items()}
    selection_hash = hashlib.sha256(json.dumps(selection, separators=(",", ":")).encode()).hexdigest()
    previous = set()
    for size, groups in sizes.items():
        current = {key for group in groups for key in group}
        if len(current) != actual[size] or not previous.issubset(current):
            raise ValueError(f"Training selection {size} is not nested")
        previous = current
    keys = list(dict.fromkeys(key for group in sizes[args.sizes[-1]] + anchor["tune"] for key in group))
    val_keys = list(dict.fromkeys(key for bag in anchor["validation"] for key in bag["game_keys"]))
    if set(keys).intersection(val_keys):
        raise ValueError("Validation games overlap with training or tuning")
    wanted = set(val_keys)
    rows.update((key, tuple(meta)) for key, *meta in manifest(args.split, "validation") if key in wanted)
    keys.extend(val_keys)
    index = {key: i for i, key in enumerate(keys)}
    players = [rows[key][0] for key in keys]
    tune_players = {rows[key][0] for group in anchor["tune"] for key in group}
    train_players = {rows[key][0] for group in sizes[args.sizes[-1]] for key in group}
    val_players = {bag["player_id"] for bag in anchor["validation"]}
    if train_players & tune_players or train_players & val_players or tune_players & val_players:
        raise ValueError("Player overlap between training, tuning and validation")
    meta = allocate(args.work, "meta", (len(keys), 4), "int16")
    for i, key in enumerate(keys):
        _, rank, color, hd, length = rows[key]
        meta[i] = (RANKS.index(rank), int(color == "W"), hd, length)
    hsl = allocate(args.work, "hsl", (len(keys), 432), "float32")
    print(f"Selected games {actual}; reading cached residuals for {len(keys)} games", flush=True)
    residuals(args.cache, index, players, hsl)
    atomic_json(args.work / "scale_index.json", {
        "keys": keys, "players": players,
        "selections": {size: [[index[k] for k in g] for g in groups] for size, groups in sizes.items()},
        "tune": [[index[k] for k in g] for g in anchor["tune"]],
        "validation": [{**bag, "indices": [index[k] for k in bag["game_keys"]]} for bag in anchor["validation"]],
    })
    hsl.flush()
    meta.flush()
    atomic_json(ready, {"settings": stamp, "selection_sha256": selection_hash})
    print("Prepared metadata and cached residuals; HumanSL inference calls: 0", flush=True)
    return selection_hash


def final_tables(root, sizes, seed):
    paths = [root / f"games_{size}" / f"width_{width}" for size in sizes for width in WIDTHS]
    ready = [path for path in paths if (path / "result.json").is_file()]
    if not ready:
        return
    rows = [json.loads((p / "result.json").read_text()) for p in ready]
    csv_rows(root / "summary.csv", rows[0].keys(), (row.values() for row in rows))
    results = {}
    for out, row in zip(ready, rows):
        with np.load(out / "predictions.npz", allow_pickle=False) as f:
            results[(row["target_games"], row["width"])] = (f["players"], f["score"])
    players = next(iter(results.values()))[0]
    _, inverse = np.unique(players, return_inverse=True)
    counts = np.bincount(inverse)
    draws = np.random.default_rng(seed).integers(len(counts), size=(2000, len(counts)))
    comparisons = []
    pairs = [((n, 512), (n, 64)) for n in sizes]
    pairs += [((after, w), (before, w)) for w in WIDTHS for before, after in zip(sizes, sizes[1:])]
    for candidate, baseline in pairs:
        if candidate not in results or baseline not in results:
            continue
        a, score = results[candidate]
        b, control = results[baseline]
        if not (np.array_equal(players, a) and np.array_equal(players, b)):
            raise ValueError("Validation predictions do not align across settings")
        delta = score - control
        grouped = np.bincount(inverse, weights=delta)
        bootstrap = grouped[draws].sum(axis=1) / counts[draws].sum(axis=1)
        comparisons.append((*candidate, *baseline, delta.mean(), *np.quantile(bootstrap, [.025, .975])))
    csv_rows(root / "paired_deltas.csv",
             ["games", "width", "base_games", "base_width", "score_delta", "ci_low", "ci_high"], comparisons)


def run(args):
    digest = prepare(args)
    conf = {name: getattr(args, name) for name in (
        "sizes", "seed", "epochs", "patience", "batch", "lr", "explain_cases")}
    conf["selection_sha256"] = digest
    conf["widths"] = list(WIDTHS)
    args.output.mkdir(parents=True, exist_ok=True)
    config = args.output / "config.json"
    if config.exists() and json.loads(config.read_text()) != conf:
        raise ValueError("Output already belongs to another scaling configuration")
    atomic_json(config, conf)
    torch.set_num_threads(args.threads)
    for size in args.run_sizes or args.sizes:
        data = ResidualData(args.work, size)
        tune, y = bags_for_groups(data.index["tune"], data.meta[:, 0], args.seed + 50000)
        for width in WIDTHS:
            out = args.output / f"games_{size}" / f"width_{width}"
            if (out / "result.json").exists():
                print(f"{size} games / width {width}: already completed", flush=True)
                continue
            out.mkdir(parents=True, exist_ok=True)
            args.width = width
            args.run_label = f"{size} games / width {width}"
            print(f"Starting {args.run_label}", flush=True)
            clock = time.perf_counter()
            model = train_neural(out, data, VIEW, "attention", tune, y, args)
            with (out / "history.csv").open(newline="", encoding="utf-8") as stream:
                history = list(csv.DictReader(stream))
            best = max(history, key=lambda row: float(row["inner_score"]))

            def predict(bags):
                return neural_predict(model, data, bags, VIEW, args)

            prob = predict(data.bags)
            if prob.shape != (len(data.bags), 10) or not np.isfinite(prob).all():
                raise ValueError(f"Invalid probabilities for {args.run_label}")
            metrics = evaluate(out, prob, data)
            cases = explain_cases(data, args.explain_cases, args.seed)
            if cases:
                explain_common(out, data, predict, prob, cases, args, VIEW, model)
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            actual = len(data.train_ids)
            atomic_json(out / "result.json", {"target_games": size, "train_games": actual, "width": width,
                        "train_players": len({data.index["players"][i] for i in data.train_ids}),
                        "train_games_per_rank": np.bincount(data.meta[data.train_ids, 0], minlength=10).tolist(),
                        "parameters": params, "epochs_ran": len(history), "best_epoch": int(best["epoch"]),
                        "best_inner_score": float(best["inner_score"]), "seed": args.seed,
                        "train_seconds": sum(float(row["seconds"]) for row in history),
                        "current_session_seconds": time.perf_counter() - clock, **metrics})
            final_tables(args.output, args.sizes, args.seed)
    final_tables(args.output, args.sizes, args.seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[100000, 300000, 700000])
    parser.add_argument("--run-sizes", type=int, nargs="+")
    parser.add_argument("--validation-per-rank", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--explain-cases", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.sizes != sorted(set(args.sizes)) or args.sizes[0] < 50:
        parser.error("--sizes must be strictly increasing with at least 50 games per size")
    if args.run_sizes and not set(args.run_sizes) <= set(args.sizes):
        parser.error("--run-sizes must come from --sizes")
    if not 1 <= args.validation_per_rank <= 80 or min(args.epochs, args.batch, args.threads) < 1 or args.patience < 0:
        parser.error("Invalid training configuration")
    run(args)
