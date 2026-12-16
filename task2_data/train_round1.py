"""Train, score and explain the sixteen Task 2 round-one models."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiment_data import Data, bags_for_groups
from models import CumulativeLogistic, GRID, NeuralRank
from report import aggregate, csv_rows, evaluate, measures, UTILITY


def chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_torch(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def neural_predict(model, data, bags, view, args, omit=None):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([
            model(data.batch(batch, view, args.device, omit)).float().softmax(dim=-1).cpu().numpy()
            for batch in chunks(bags, args.batch)
        ])


def train_neural(out, data, view, architecture, tune, tune_y, args):
    torch.manual_seed(args.seed)
    model = NeuralRank(view, architecture, data.max_plies, args.width).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    grid = torch.arange(10, device=args.device)
    best_score, history, start, best_epoch = -1, [], 0, 0
    patience = getattr(args, "patience", 0)
    checkpoint = out / "resume.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=args.device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best_score, history, start = state["best_score"], state["history"], state["epoch"]
        best_epoch = max(history, key=lambda row: row[2])[0] if history else 0
    stop_epoch = start if patience and start - best_epoch >= patience else args.epochs
    for epoch in range(start, stop_epoch):
        clock = time.perf_counter()
        seed = args.seed + epoch
        torch.manual_seed(seed)
        model.train()
        bags, labels = bags_for_groups(data.index["train"], data.meta[:, 0], seed)
        order = np.random.default_rng(seed).permutation(len(bags))
        losses = []
        for batch_ids in chunks(order, args.batch):
            batch = data.batch([bags[i] for i in batch_ids], view, args.device)
            target = torch.as_tensor(labels[batch_ids], device=args.device)
            soft = torch.softmax(-torch.abs(grid - target[:, None]).float(), dim=1)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = -(soft * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        _, scores, error = measures(neural_predict(model, data, tune, view, args), tune_y)
        score = float(scores.mean())
        row = [epoch + 1, float(np.mean(losses)), score, float(error.mean()),
               len(bags), time.perf_counter() - clock]
        history.append(row)
        print(f"{out.name} epoch {epoch+1} loss={row[1]:.4f} inner_score={score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            atomic_torch(out / "best.pt", model.state_dict())
        atomic_torch(checkpoint, {"epoch": epoch + 1, "model": model.state_dict(),
                                  "optimizer": optimizer.state_dict(), "history": history, "best_score": best_score})
        if patience and epoch + 1 - best_epoch >= patience:
            print(f"{out.name}: early stop at epoch {epoch + 1}, best epoch {best_epoch}", flush=True)
            break
    csv_rows(out / "history.csv", ["epoch", "loss", "inner_score", "inner_mae", "train_bags", "seconds"], history)
    model.load_state_dict(torch.load(out / "best.pt", map_location=args.device, weights_only=True))
    model.eval()
    return model


def train_tabular(out, data, view, architecture, tune, tune_y, args):
    import joblib

    if view == "shapelet":
        data.prepare_shapelets(args.seed)
        np.savez_compressed(out / "shapelets.npz",
                            game_indices=[x[0] for x in data.templates], plies=[x[1] for x in data.templates],
                            templates=[x[2] for x in data.templates])
        atomic_json(out / "shapelet_sources.json", [
            {"game_key": data.index["keys"][i], "first_ply": start + 1}
            for i, start, _ in data.templates
        ])
    train, labels = bags_for_groups(data.index["train"], data.meta[:, 0], args.seed)
    x = data.bag_table(view, train)
    x_tune = data.bag_table(view, tune)
    if architecture == "lgbm":
        import lightgbm as lgb
        model = lgb.LGBMClassifier(objective="multiclass", n_estimators=args.trees, num_leaves=15,
                                   learning_rate=.05, min_child_samples=10, random_state=args.seed,
                                   n_jobs=args.threads, verbosity=-1)
        history = {}
        model.fit(x, labels, eval_set=[(x_tune, tune_y)], eval_metric="multi_logloss",
                  callbacks=[lgb.early_stopping(25, verbose=False), lgb.record_evaluation(history)])
        values = history["valid_0"]["multi_logloss"]
        csv_rows(out / "history.csv", ["iteration", "inner_multiclass_logloss"], enumerate(values, 1))
    else:
        model = CumulativeLogistic().fit(x, labels)
    joblib.dump(model, out / "model.joblib", compress=3)
    _, scores, error = measures(model.predict_proba(x_tune), tune_y)
    atomic_json(out / "inner_metrics.json", {"score": float(scores.mean()), "mae": float(error.mean())})
    return model


def explain_cases(data, count, seed):
    rng = np.random.default_rng(seed)
    buckets = {}
    used = set()
    for i in rng.permutation(len(data.validation)):
        bag = data.validation[i]
        if bag["player_id"] not in used:
            used.add(bag["player_id"])
            buckets.setdefault(data.labels[i], []).append(i)
    balanced = [bucket[j] for j in range(max(map(len, buckets.values())))
                for _, bucket in sorted(buckets.items()) if j < len(bucket)]
    return balanced[:count]


def case_target(i, data):
    rank = data.labels[i]
    rival = rank + 1 if rank < 9 else rank - 1
    return int(rank), rival, UTILITY[:, rank] - UTILITY[:, rival]


def explain_common(out, data, predict, prob, cases, args, view, model=None):
    rng = np.random.default_rng(args.seed)
    removals, windows, maps = [], [], []
    for i in cases:
        bag = data.bags[i]
        rank, rival, utility = case_target(i, data)
        baseline = float(prob[i] @ utility)
        dropped = [bag[:j] + bag[j+1:] for j in range(len(bag))]
        margins = predict(dropped) @ utility
        control = int(rng.integers(len(bag)))
        for j, (game, margin) in enumerate(zip(bag, margins)):
            removals.append((i, data.validation[i]["player_id"], rank, rival, data.index["keys"][game],
                             baseline, float(margin), float(baseline - margin), j == control))
        if view not in ("token", "rules", "board", "board_hsl"):
            continue
        # Choose the most influential game and scan aligned valid windows.
        game_index = int(np.argmax(np.abs(baseline - margins)))
        game = bag[game_index]
        reordered = [game] + [g for j, g in enumerate(bag) if j != game_index]
        length = int((data.tokens[game] < 362).sum())
        span = min(20, max(1, length // 3))
        starts = list(range(0, length - span + 1, span))
        if not starts:
            continue
        changes = [baseline - float(neural_predict(model, data, [reordered], view, args,
                                                    (start, start + span))[0] @ utility) for start in starts]
        high = int(np.argmax(np.abs(changes)))
        pool = [j for j in range(len(starts)) if j != high]
        random = int(rng.choice(pool)) if pool else -1
        for j, (start, change) in enumerate(zip(starts, changes)):
            windows.append((i, data.index["keys"][game], rank, rival, start + 1, start + span,
                            float(change), j == high, j == random))
        if view.startswith("board") and len(maps) < args.gradcam_cases:
            batch = data.batch([reordered], view, args.device)
            capture = []
            p = model(batch, capture=capture).softmax(dim=-1)
            activation = capture[0]
            gradient = torch.autograd.grad((p * torch.as_tensor(utility, device=args.device)).sum(),
                                           activation)[0]
            positions = data.frames[game]
            valid = np.flatnonzero(positions >= 0)
            if len(valid):
                center = starts[high] + span / 2
                frame = int(valid[np.argmin(np.abs(positions[valid] - center))])
                weights = gradient[frame].mean(dim=(-1, -2))
                cam = (weights[:, None, None] * activation[frame]).sum(dim=0).detach().cpu().numpy()
                maps.append((i, game, frame, rank, rival, cam))
    csv_rows(out / "leave_one_game.csv", ["bag", "player_id", "target_rank_index", "rival_rank_index",
                                          "removed_game", "base_margin", "new_margin", "delta", "random_control"],
             removals)
    if windows:
        csv_rows(out / "time_occlusion.csv", ["bag", "game_key", "target_rank_index", "rival_rank_index",
                                              "first_ply", "last_ply", "delta", "top_window", "random_control"],
                 windows)
    if maps:
        gradcam_figures(out, data, maps)


def gradcam_figures(out, data, maps):
    import matplotlib.pyplot as plt

    for bag, game, frame, rank, rival, cam in maps:
        fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
        board = data.boards[game, frame].reshape(19, 19)
        limit = max(abs(cam).max(), 1e-10)
        ax.imshow(cam, cmap="coolwarm", vmin=-limit, vmax=limit, extent=(-.5, 18.5, 18.5, -.5),
                  interpolation="bilinear", alpha=.65)
        for value, color in ((1, "black"), (2, "white")):
            y, x = np.where(board == value)
            ax.scatter(x, y, s=25, c=color, edgecolors="black", linewidths=.3)
        ply = int(data.frames[game, frame])
        point = data.tokens[game, ply]
        if point < 361:
            ax.scatter(point % 19, point // 19, marker="+", c="green", s=100)
        ax.set(xticks=range(19), yticks=range(19), xticklabels=[], yticklabels=[],
               title=f"{data.index['keys'][game]} | ply {ply+1} | rank indices {rank} / {rival}")
        ax.grid(alpha=.2)
        fig.savefig(out / f"gradcam_bag_{bag}.png", dpi=150)
        plt.close(fig)
        np.save(out / f"gradcam_bag_{bag}.npy", cam)


def explain_tabular(out, data, view, architecture, model, prob, cases, args):
    names = data.feature_names(view)
    x = data.bag_table(view, data.bags)
    groups = {}
    for i, name in enumerate(names):
        content = name.split(".", 1)[1]
        if content.startswith("residual_"):
            group = "cached_hsl_residual"
        elif content.startswith("shapelet_"):
            group = "shapelet_distances"
        elif content in ("color", "handicap", "game_plies"):
            group = content
        else:
            group = content.split(".", 1)[0]
        groups.setdefault(group, []).append(i)
    rng = np.random.default_rng(args.seed)
    base = measures(prob, data.labels)[1].mean()
    results = []
    # Shuffle entire feature families and only across players, within bag size.
    sizes = np.asarray([b["num_games"] for b in data.validation])
    players = np.asarray([b["player_id"] for b in data.validation])
    for group, ids in groups.items():
        changed = x.copy()
        for size in np.unique(sizes):
            rows = np.flatnonzero(sizes == size)
            if len(rows) > 1:
                source = np.roll(rng.permutation(rows), 1)
                # Rows are one bag per player at this size; a cyclic map has no self-pairs.
                target = np.roll(source, 1)
                if np.any(players[target] == players[source]):
                    raise ValueError("Expected one validation bag per player and size")
                changed[np.ix_(target, ids)] = x[np.ix_(source, ids)]
        score = measures(model.predict_proba(changed), data.labels)[1].mean()
        results.append((group, base, score, base - score))
    csv_rows(out / "feature_group_permutation.csv", ["group", "base_score", "permuted_score", "drop"], results)
    if architecture == "lgbm" and cases:
        contrib = model.booster_.predict(x[cases], pred_contrib=True)
        if isinstance(contrib, list):
            contrib = np.stack([np.asarray(a) for a in contrib], axis=1)
        else:
            contrib = np.asarray(contrib).reshape(len(cases), 10, len(names) + 1)
        rows = []
        for j, i in enumerate(cases):
            rank, rival, _ = case_target(i, data)
            delta = contrib[j, rank, :-1] - contrib[j, rival, :-1]
            for k in np.argsort(np.abs(delta))[-20:][::-1]:
                rows.append((i, rank, rival, names[k], x[i, k], delta[k]))
        csv_rows(out / "tree_shap_top.csv", ["bag", "rank_index", "rival_index", "feature", "value",
                                              "raw_logit_margin_contribution"], rows)
    elif architecture == "ordinal":
        csv_rows(out / "ordinal_coefficients.csv", ["threshold", "feature", "standardized_weight"],
                 ((k, name, weight) for k, binary in enumerate(model.models)
                  for name, weight in zip(names, binary.coef_[0])))
    if view == "shapelet" and cases:
        rows = []
        for case in cases:
            for game in data.bags[case]:
                length = int((data.tokens[game] < 362).sum())
                if length < 5:
                    continue
                sequence = data.rules[game, :length, :][:, [2, 3, 4, 5, 6, 8]].astype("float32")
                windows = np.lib.stride_tricks.sliding_window_view(sequence, 5, axis=0).swapaxes(-1, -2)
                for j, (_, _, template) in enumerate(data.templates):
                    distances = np.square(windows - template).mean(axis=(1, 2))
                    start = int(distances.argmin())
                    rows.append((case, data.index["keys"][game], j, start + 1, float(distances[start])))
        csv_rows(out / "shapelet_matches.csv", ["bag", "game_key", "shapelet", "first_ply", "distance"], rows)


def run(args):
    names = args.models or list(GRID)
    data = Data(args.work)
    tune, tune_y = bags_for_groups(data.index["tune"], data.meta[:, 0], args.seed + 50000)
    args.output.mkdir(parents=True, exist_ok=True)
    signature = {"preparation": json.loads((args.work / "ready.json").read_text()), "epochs": args.epochs,
                 "seed": args.seed, "trees": args.trees, "width": args.width, "lr": args.lr,
                 "batch": args.batch, "explain_cases": args.explain_cases, "gradcam_cases": args.gradcam_cases}
    config = args.output / "config.json"
    if config.exists() and json.loads(config.read_text()) != signature:
        raise ValueError("Output already belongs to another configuration")
    atomic_json(config, signature)
    train_players = {data.index["players"][i] for i in data.train_ids}
    tune_ids = {i for group in data.index["tune"] for i in group}
    tune_players = {data.index["players"][i] for i in tune_ids}
    validation_players = {bag["player_id"] for bag in data.validation}
    if train_players & tune_players or train_players & validation_players or tune_players & validation_players:
        raise ValueError("Player overlap between train, inner tune and validation")
    atomic_json(args.output / "data_summary.json", {
        "train_games": len(data.train_ids), "train_players": len(train_players),
        "train_games_per_rank": np.bincount(data.meta[data.train_ids, 0], minlength=10).tolist(),
        "inner_tune_games": len(tune_ids), "inner_tune_players": len(tune_players),
        "frozen_validation_bags": len(data.validation), "frozen_validation_players": len(validation_players),
        "sgf_play_prefix_limit": data.tokens.shape[1], "sampled_board_frames": data.frames.shape[1],
        "replays_truncated_by_board_checks": data.index["truncated_replays"],
        "cached_humansl_features": "fixed 3d, 432-D, mean over up to 48 target-player positions",
    })
    torch.set_num_threads(args.threads)
    for name in names:
        out = args.output / name
        if (out / "result.json").exists():
            print(f"{name}: already completed", flush=True)
            continue
        out.mkdir(exist_ok=True)
        view, architecture = GRID[name]
        started = time.perf_counter()
        print(f"{name}: starting", flush=True)
        if architecture in ("lgbm", "ordinal"):
            model = train_tabular(out, data, view, architecture, tune, tune_y, args)
            def predict(bags):
                return model.predict_proba(data.bag_table(view, bags))
            parameters = sum(m.coef_.size + m.intercept_.size for m in model.models) if architecture == "ordinal" else None
        else:
            model = train_neural(out, data, view, architecture, tune, tune_y, args)
            def predict(bags):
                return neural_predict(model, data, bags, view, args)
            parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        fit_seconds = time.perf_counter() - started
        prob = predict(data.bags)
        if prob.shape != (len(data.bags), 10) or not np.isfinite(prob).all():
            raise ValueError(f"Invalid probabilities from {name}: {prob.shape}")
        result = evaluate(out, prob, data)
        cases = explain_cases(data, args.explain_cases, args.seed)
        if cases:
            explain_common(out, data, predict, prob, cases, args, view, model)
            if architecture in ("lgbm", "ordinal"):
                explain_tabular(out, data, view, architecture, model, prob, cases, args)
        atomic_json(out / "result.json", {"model": name, "input": view, "architecture": architecture, **result,
                                          "trainable_parameters": parameters, "fit_seconds": fit_seconds,
                                          "seed": args.seed})
        aggregate(args.output, GRID)
    aggregate(args.output, GRID)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=GRID)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--trees", type=int, default=350)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--explain-cases", type=int, default=20)
    parser.add_argument("--gradcam-cases", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(parser.parse_args())
