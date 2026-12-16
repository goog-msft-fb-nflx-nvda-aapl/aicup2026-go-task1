"""Bags, tabular summaries and padded sequence batches for the model grid."""

import json

import numpy as np
import torch


def bags_for_groups(groups, labels, seed):
    rng = np.random.default_rng(seed)
    bags, targets = [], []
    for group in groups:
        ordered = rng.permutation(group)
        start = 0
        while start < len(ordered):
            remaining = len(ordered) - start
            eligible = [size for size in (5, 10, 15, 20) if size <= remaining]
            size = int(rng.choice(eligible)) if eligible else 5
            chosen = ordered[min(start, len(ordered) - size):min(start, len(ordered) - size) + size]
            bags.append(chosen)
            targets.append(labels[chosen[0]])
            start += size
    return bags, np.asarray(targets)


class Data:
    def __init__(self, work):
        self.index = json.loads((work / "index.json").read_text(encoding="utf-8"))
        for name in ("tokens", "rules", "boards", "frames", "meta", "hsl"):
            setattr(self, name, np.load(work / f"{name}.npy", mmap_mode="r"))
        self.max_plies = self.tokens.shape[1]
        self.validation = self.index["validation"]
        self.bags = [bag["indices"] for bag in self.validation]
        self.labels = np.array([self.meta[bag[0], 0] for bag in self.bags])
        self.train_ids = np.array([i for group in self.index["train"] for i in group])
        self.summary = {}
        self.templates = []

    def batch(self, bags, view, device, omit=None):
        width = max(map(len, bags))
        padded = np.full((len(bags), width), -1, dtype=int)
        for i, bag in enumerate(bags):
            padded[i, :len(bag)] = bag
        safe = np.maximum(padded, 0)
        metadata = self.meta[safe]
        full_length = np.minimum(metadata[..., 3], self.max_plies)
        payload = {"game_mask": padded >= 0,
                   "context": np.stack([metadata[..., 1], metadata[..., 2],
                                        full_length / self.max_plies], axis=-1).astype("float32")}
        if view in ("board_hsl", "hsl_games"):
            payload["hsl"] = self.hsl[safe]
        if view in ("token", "rules"):
            payload["rules"] = self.rules[safe].astype("float32")
            points = self.tokens[safe]
            payload["tokens"] = points.astype("int64")
            payload["move_mask"] = points < 362
            if omit is not None:
                payload["move_mask"][:, 0, omit[0]:omit[1]] = False
        if view.startswith("board"):
            frames = self.frames[safe]
            flat = np.maximum(frames, 0).astype("int64")
            payload["boards"] = self.boards[safe]
            payload["frame_points"] = self.tokens[safe[..., None], flat].astype("int64").clip(0, 361)
            payload["frame_mask"] = frames >= 0
            chosen = self.rules[safe[..., None], flat].astype("float32")
            payload["frame_flags"] = chosen[..., [2, 3, 7]]
            if omit is not None:
                payload["frame_mask"][:, 0] &= (frames[:, 0] < omit[0]) | (frames[:, 0] >= omit[1])
        return {name: torch.as_tensor(value, device=device) for name, value in payload.items()}

    def prepare_shapelets(self, seed):
        rng = np.random.default_rng(seed)
        channels = [2, 3, 4, 5, 6, 8]
        templates = []
        for rank in range(10):
            ids = self.train_ids[self.meta[self.train_ids, 0] == rank]
            ids = ids[(self.tokens[ids] < 362).sum(axis=1) >= 5]
            for i in rng.choice(ids, size=min(2, len(ids)), replace=False):
                end = int((self.tokens[i] < 362).sum())
                start = int(rng.integers(end - 4))
                templates.append((int(i), start, self.rules[i, start:start + 5, channels].astype("float32").T))
        self.templates = templates

    def game_table(self, view):
        if view in self.summary:
            return self.summary[view]
        if view == "hsl_tab":
            result = self.hsl
        elif view == "combined":
            result = np.concatenate([self.game_table("sgf_tab"), self.hsl], axis=1)
        else:
            parts = []
            for start in range(0, len(self.meta), 256):
                sl = slice(start, start + 256)
                rules = self.rules[sl].astype("float32")
                valid = self.tokens[sl] < 362
                if view == "shapelet":
                    signal = rules[..., [2, 3, 4, 5, 6, 8]]
                    windows = np.lib.stride_tricks.sliding_window_view(signal, 5, axis=1).swapaxes(-1, -2)
                    possible = np.lib.stride_tricks.sliding_window_view(valid, 5, axis=1).all(axis=-1)
                    distances = [np.where(possible, np.square(windows - template).mean(axis=(2, 3)), np.inf)
                                 for _, _, template in self.templates]
                    nearest = np.stack([d.min(axis=1) for d in distances], axis=1)
                    parts.append(np.where(np.isfinite(nearest), nearest, 10).astype("float32"))
                else:
                    def statistics(values, mask):
                        count = mask.sum(axis=1, keepdims=True).clip(1)
                        avg = (values * mask[..., None]).sum(axis=1) / count
                        sd = (((values - avg[:, None]) ** 2 * mask[..., None]).sum(axis=1) / count) ** .5
                        return np.concatenate([avg, sd], axis=1)
                    half = rules.shape[1] // 2
                    split = np.arange(rules.shape[1]) < half
                    parts.append(np.concatenate([
                        statistics(rules, valid & (rules[..., 2] > 0)),
                        statistics(rules, valid & (rules[..., 2] == 0)),
                        statistics(rules, valid & split), statistics(rules, valid & ~split),
                        self.meta[sl, 1:].astype("float32"),
                    ], axis=1))
            result = np.concatenate(parts)
        self.summary[view] = result
        return result

    def bag_table(self, view, bags):
        table = self.game_table(view)
        return np.stack([np.concatenate((table[bag].mean(axis=0), table[bag].std(axis=0)))
                         for bag in bags]).astype("float32")

    def feature_names(self, view):
        rule_fields = ["x", "y", "own", "pass", "log_captures", "log_liberties", "stones", "ply", "edge_distance"]
        names = [f"{phase}.{kind}.{field}" for phase in ("own", "opponent", "early", "late")
                 for kind in ("mean", "std") for field in rule_fields] + ["color", "handicap", "game_plies"]
        residual = [f"residual_{i:03d}" for i in range(432)]
        if view == "hsl_tab":
            names = residual
        elif view == "combined":
            names += residual
        elif view == "shapelet":
            names = [f"shapelet_{i:02d}" for i in range(len(self.templates))]
        return [f"bag_{stat}.{name}" for stat in ("mean", "std") for name in names]
