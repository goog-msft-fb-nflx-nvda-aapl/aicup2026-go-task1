"""Train and evaluate the three Task 1 research baselines."""
import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from task1_storage import digest, sync


class Coordinate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.point = nn.Embedding(363, width, padding_idx=362)
        self.color = nn.Embedding(2, width)
        self.ply = nn.Embedding(200, width)
        self.target = nn.Embedding(2, width)
        self.handicap = nn.Embedding(2, width)
        layer = nn.TransformerEncoderLayer(width, 4, 4 * width, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 3, norm=nn.LayerNorm(width),
                                             enable_nested_tensor=False)

    def forward(self, points, colors, target, handicap):
        valid = points != 362
        ply = torch.arange(points.shape[1], device=points.device)
        condition = self.target(target) + self.handicap(handicap)
        values = self.point(points) + self.color(colors) + self.ply(ply) + condition[:, None]
        values = self.encoder(values, src_key_padding_mask=~valid)
        own = (colors == target[:, None]) & valid
        return torch.cat([
            (values * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
            for mask in (own, valid)
        ], dim=1)


class Baseline(nn.Module):
    def __init__(self, model, classes, width, mean, scale):
        super().__init__()
        self.coordinate = Coordinate(width) if model in ("m1", "m3") else None
        self.human = model in ("m2", "m3")
        if self.human:
            self.register_buffer("mean", torch.as_tensor(mean))
            self.register_buffer("scale", torch.as_tensor(scale))
        dimensions = (2 * width if self.coordinate else 0) + (432 if self.human else 0)
        self.project = nn.Sequential(nn.LayerNorm(dimensions), nn.Linear(dimensions, 512),
                                     nn.GELU(), nn.Dropout(.15), nn.Linear(512, 256))
        self.proxies = nn.Parameter(torch.randn(classes, 256) * .05)

    def forward(self, points, colors, target, handicap, residual):
        parts = []
        if self.coordinate is not None:
            parts.append(self.coordinate(points, colors, target, handicap))
        if self.human:
            parts.append((residual - self.mean) / self.scale)
        return F.normalize(self.project(torch.cat(parts, dim=1)).float(), dim=1)

    def loss(self, embeddings, labels):
        cosine = embeddings @ F.normalize(self.proxies, dim=1).T
        angle = cosine.gather(1, labels[:, None]).clamp(-1 + 1e-6, 1 - 1e-6).acos()
        logits = cosine.scatter(1, labels[:, None], (angle + .3).cos()) * 30
        return F.cross_entropy(logits, labels)


def evaluate(pool, embed):
    aliases = sorted(pool["references"])
    questions = pool["questions"]
    reference = np.asarray([pool["references"][alias] for alias in aliases])
    all_indices = np.unique(np.concatenate([reference.ravel()] + [q["games"] for q in questions]))
    features = embed(all_indices)

    def normalized_mean(rows):
        values = features[np.searchsorted(all_indices, rows)].mean(axis=-2)
        return values / np.linalg.norm(values, axis=-1, keepdims=True).clip(1e-12)

    prototypes = normalized_mean(reference)
    query = np.stack([normalized_mean(q["games"]) for q in questions])
    order = np.argsort(-(query @ prototypes.T), axis=1, kind="stable")
    index = {alias: i for i, alias in enumerate(aliases)}
    answers = np.array([index[q["answer"]] for q in questions])
    ranks = np.argmax(order == answers[:, None], axis=1) + 1
    rows = [[q["question_id"], *(aliases[i] for i in predicted[:5])]
            for q, predicted in zip(questions, order)]
    return ranks, rows


def metrics(ranks):
    return dict(count=len(ranks), official=float(np.where(ranks <= 5, np.exp(1.0 - ranks), 0).mean()),
                top1=float((ranks == 1).mean()), top5=float((ranks <= 5).mean()),
                mrr=float((1.0 / ranks).mean()))


def run(args):
    work, backup = args.work, args.backup
    split = work / "split.json"
    manifest = json.loads(split.read_text(encoding="utf-8"))
    model_dir = Path(args.model)
    (work / model_dir).mkdir(exist_ok=True)
    latest, best = model_dir / "latest.pt", model_dir / "best.pt"
    sync(work, backup, [latest, best])
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    with np.load(work / "moves.npz") as moves:
        points, colors = moves["points"], moves["colors"]
    target = np.array([row["color"] == "W" for row in manifest["rows"]])
    handicap = np.array([row["handicap"] for row in manifest["rows"]])
    train = list(manifest["train"].values())
    train_indices = np.concatenate(train)
    labels = np.full(len(points), -1)
    for label, indices in enumerate(train):
        labels[indices] = label
    residuals, mean, scale, feature_digest = None, None, None, None
    if args.model in ("m2", "m3"):
        from task1_humansl import SHARD_SIZE
        signature_file = Path("human/settings.json")
        files = [Path(f"human/{start:06d}.npy") for start in range(0, len(points), SHARD_SIZE)]
        sync(work, backup, [signature_file, *files])
        signature = json.loads((work / signature_file).read_text())
        if signature["split"] != digest(split) or signature["moves"] != digest(work / "moves.npz"):
            raise ValueError("HumanSL shards refer to different data")
        residuals = np.concatenate([np.load(work / f) for f in files])
        if residuals.shape != (len(points), 432) or not np.isfinite(residuals).all():
            raise ValueError("Invalid HumanSL features")
        mean = residuals[train_indices].mean(0)
        scale = residuals[train_indices].std(0).clip(1e-4)
        feature_digest = digest(work / signature_file)
    model = Baseline(args.model, len(train), args.width, mean, scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    fingerprint = dict(split=digest(split), moves=digest(work / "moves.npz"), human=feature_digest,
                       model=args.model, width=args.width, epochs=args.epochs,
                       batch=args.batch_size, lr=args.lr, seed=args.seed)

    def tensor(array, indices):
        return torch.as_tensor(array[indices], device=device).long()

    def forward(indices):
        features = None if residuals is None else torch.as_tensor(residuals[indices], device=device)
        return model(tensor(points, indices), tensor(colors, indices), tensor(target, indices),
                     tensor(handicap, indices), features)

    @torch.inference_mode()
    def embed(indices):
        model.eval()
        return np.concatenate([forward(indices[start:start + args.batch_size]).cpu().numpy()
                               for start in range(0, len(indices), args.batch_size)])

    def save(checkpoint, relative):
        path = work / relative
        temp = path.with_suffix(".tmp")
        torch.save(checkpoint, temp)
        temp.replace(path)
        sync(work, backup, [relative])

    begin, history, best_score = 0, [], -1
    if (work / latest).exists():
        ck = torch.load(work / latest, map_location="cpu", weights_only=True)
        if ck["fingerprint"] != fingerprint:
            raise ValueError("Run configuration changed. Use a separate directory.")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        if device.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], device)
        random.setstate(ck["python_rng"])
        begin, history, best_score = ck["epoch"], ck["history"], ck["best_score"]
        print(f"{args.model} resumed at epoch {begin + 1}", flush=True)
    end = min(args.epochs, begin + args.run_epochs) if args.run_epochs else args.epochs
    for epoch in range(begin, end):
        model.train()
        shuffled = train_indices[torch.randperm(len(train_indices)).numpy()]
        total = 0.0
        for offset in range(0, len(shuffled), args.batch_size):
            indices = shuffled[offset:offset + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(forward(indices), tensor(labels, indices))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(indices)
        scheduler.step()
        score = metrics(evaluate(manifest["pools"]["val"], embed)[0])
        history.append(dict(epoch=epoch + 1, loss=total / len(shuffled), validation=score))
        print(json.dumps(history[-1]), flush=True)
        better = score["official"] > best_score
        best_score = max(best_score, score["official"])
        checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                          scheduler=scheduler.state_dict(), fingerprint=fingerprint,
                          epoch=epoch + 1, history=history, best_score=best_score,
                          rng=torch.get_rng_state(), python_rng=random.getstate(),
                          cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        if better:
            save(dict(model=checkpoint["model"], epoch=epoch + 1, fingerprint=fingerprint), best)
        save(checkpoint, latest)
    if end < args.epochs:
        return
    fitted = torch.load(work / best, map_location="cpu", weights_only=True)
    if fitted["fingerprint"] != fingerprint:
        raise ValueError("Best checkpoint does not match run")
    model.load_state_dict(fitted["model"])
    predictions, results, ranks = [], {}, {}
    for prefix in ("pub", "pub2", "priv", "priv2"):
        ranks[prefix], rows = evaluate(manifest["pools"][prefix], embed)
        predictions.extend(rows)
        results[prefix] = metrics(ranks[prefix])
    results["public"] = metrics(np.concatenate([ranks["pub"], ranks["pub2"]]))
    results["private"] = metrics(np.concatenate([ranks["priv"], ranks["priv2"]]))
    results["overall"] = metrics(np.concatenate(list(ranks.values())))
    with (work / model_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["question_id", *(f"top_{i}" for i in range(1, 6))])
        writer.writerows(predictions)
    report = dict(model=args.model, smoke=manifest["smoke"], settings=fingerprint, best_epoch=fitted["epoch"],
                  history=history, test=results)
    (work / model_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    sync(work, backup, [model_dir / "predictions.csv", model_dir / "metrics.json"])
    print(json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("model", choices=["m1", "m2", "m3"])
    parser.add_argument("--backup", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--run-epochs", type=int, help="Limit epochs for this invocation")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.width, args.run_epochs or 1) < 1 or args.width % 4:
        parser.error("Positive sizes required and width must be divisible by four")
    run(args)


if __name__ == "__main__":
    main()
