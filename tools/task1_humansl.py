"""Extract the legacy 432-D HumanSL policy residual into resumable shards."""
import argparse
import datetime
import json
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from task1_storage import digest, sync

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "src"))
from codex_policy_residual_pilot_1119 import initialize_worker, replay_game

WEIGHT_SHA = "84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27"
SHARD_SIZE = 64


def extract(work, backup, source, weights, positions, batch_size, workers):
    sys.path.insert(0, str(source.resolve()))
    from katago.game.sgfmetadata import SGFMetadata
    from katago.train.load_model import load_model

    if digest(weights) != WEIGHT_SHA:
        raise ValueError("HumanSL checkpoint SHA256 mismatch")
    signature = dict(split=digest(work / "split.json"), moves=digest(work / "moves.npz"),
                     weights=WEIGHT_SHA, positions=positions, version=1)
    folder = work / "human"
    folder.mkdir(exist_ok=True)
    identity = Path("human/settings.json")
    sync(work, backup, [identity])
    if (work / identity).is_file() and json.loads((work / identity).read_text()) != signature:
        raise ValueError("HumanSL settings differ. Use a separate run directory.")
    (work / identity).write_text(json.dumps(signature))
    sync(work, backup, [identity])

    manifest = json.loads((work / "split.json").read_text(encoding="utf-8"))
    with np.load(work / "moves.npz") as packed:
        points, colors, lengths = (packed[name] for name in ("points", "colors", "lengths"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    # The exact verified upstream checkpoint contains a legacy defaultdict.
    with patch("katago.train.load_model.load_checkpoint",
               lambda path: torch.load(path, map_location="cpu", weights_only=False)):
        model, _, _ = load_model(str(weights), use_swa=False, device=device, pos_len=19, verbose=False)
    model.eval().requires_grad_(False)
    profile = SGFMetadata(inverseBRank=7, inverseWRank=7, bIsHuman=True, wIsHuman=True,
                          gameRatednessIsUnknown=True, tcIsUnknown=False, tcIsByoYomi=True,
                          mainTimeSeconds=1200, periodTimeSeconds=30, byoYomiPeriods=5,
                          gameDate=datetime.date(2020, 3, 1), source=SGFMetadata.SOURCE_KGS)
    metadata = torch.tensor(profile.get_metadata_row("b", 361), device=device)[None]
    captured = {}
    model.policy_head.conv1p.register_forward_pre_hook(lambda _, args: captured.update(trunk=args[0]))
    model.policy_head.conv2p.register_forward_pre_hook(lambda _, args: captured.update(policy=args[0]))

    with mp.get_context("spawn").Pool(workers, initializer=initialize_worker) as pool:
        for start in range(0, len(points), SHARD_SIZE):
            end = min(len(points), start + SHARD_SIZE)
            relative = Path(f"human/{start:06d}.npy")
            sync(work, backup, [relative])
            if (work / relative).exists():
                existing = np.load(work / relative)
                if existing.shape != (end - start, 432) or not np.isfinite(existing).all():
                    raise ValueError(f"Invalid cached shard {relative}")
                continue
            tasks = []
            for i in range(start, end):
                row = manifest["rows"][i]
                moves = [(int(c), int(p)//19, int(p)%19) if p != 361 else (int(c), -1, -1)
                         for p, c in zip(points[i, :lengths[i]], colors[i, :lengths[i]])]
                tasks.append((moves, row["handicap"], int(row["color"] == "W"),
                              200, positions, model.config))
            replayed = pool.map(replay_game, tasks)
            for i, replay in enumerate(replayed, start):
                if "error" in replay:
                    row = manifest["rows"][i]
                    raise ValueError(f"HumanSL replay failed at {row['source']} row {row['row']}: {replay['error']}")
            binary = np.concatenate([r["binary"] for r in replayed])
            global_features = np.concatenate([r["global"] for r in replayed])
            targets = np.concatenate([r["positions"] for r in replayed])
            residuals = []
            with torch.inference_mode():
                for offset in range(0, len(targets), batch_size):
                    chunk = slice(offset, offset + batch_size)
                    b = torch.as_tensor(binary[chunk], device=device, dtype=torch.float32)
                    g = torch.as_tensor(global_features[chunk], device=device, dtype=torch.float32)
                    target = torch.as_tensor(targets[chunk], device=device)
                    outputs = model(b, g, input_meta=metadata.expand(len(b), -1).contiguous())
                    probabilities = model.postprocess_output(outputs)[0][0][:, 0, :361].float().softmax(-1)
                    spatial = torch.cat([captured["trunk"].flatten(2), captured["policy"].flatten(2)], dim=1).float()
                    actual = spatial.gather(2, target[:, None, None].expand(-1, spatial.shape[1], 1)).squeeze(-1)
                    residuals.append((actual - (spatial * probabilities[:, None]).sum(-1)).cpu().numpy())
            values = np.concatenate(residuals)
            boundaries = np.cumsum([len(r["positions"]) for r in replayed])[:-1]
            means = np.stack([v.mean(axis=0) for v in np.split(values, boundaries)])
            if means.shape != (end - start, 432) or not np.isfinite(means).all():
                raise ValueError(f"Invalid residuals in rows {start}:{end}")
            temp = folder / "shard.tmp"
            with temp.open("wb") as destination:
                np.save(destination, means)
            temp.replace(work / relative)
            sync(work, backup, [relative])
            print(f"HumanSL {end}/{len(points)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--backup", type=Path)
    parser.add_argument("--source", required=True, type=Path, help="Pinned KataGo python directory")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--positions", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.positions, args.batch_size, args.workers) < 1:
        parser.error("Positions, batch size and workers must be positive")
    extract(args.work, args.backup, args.source, args.weights, args.positions, args.batch_size, args.workers)


if __name__ == "__main__":
    main()
