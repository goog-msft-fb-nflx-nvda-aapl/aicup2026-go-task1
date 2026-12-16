"""Select frozen training games and build reusable SGF inputs for Task 2."""

import argparse
from collections import Counter, defaultdict
import csv
import ctypes
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import numpy as np

from prepare_split import RANKS


ROOT = Path(__file__).resolve().parent
MOVES = re.compile(r";([BW])\[([a-s]{2}|tt|)\]")


def stable(*parts):
    return hashlib.sha256(":".join(str(x) for x in parts).encode()).digest()


def select(split, games, seed, validation_per_rank):
    groups = defaultdict(list)
    with gzip.open(split / "train_games.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["rank"], row["player_id"], row["color"]].append(row["game_key"])
    train, tune = [], []
    tune_players = set()
    for rank in RANKS:
        candidates = [k for k, v in groups.items() if k[0] == rank and len(v) >= 5]
        candidates.sort(key=lambda k: stable(seed, "tune", *k))
        picked = 0
        for key in candidates:
            if key[1] in tune_players:
                continue
            tune_players.add(key[1])
            tune.append(sorted(groups[key], key=lambda g: stable(seed, g))[:20])
            picked += 1
            if picked == min(20, max(1, games // 500)):
                break
    rank_counts = Counter()
    cap, extra = divmod(games, len(RANKS))
    for i, rank in enumerate(RANKS):
        candidates = [k for k, v in groups.items() if k[0] == rank and k[1] not in tune_players and len(v) >= 5]
        candidates.sort(key=lambda k: stable(seed, "train", *k))
        remaining = cap + int(i < extra)
        for key in candidates:
            if remaining < 5:
                break
            selected = sorted(groups[key], key=lambda g: stable(seed, g))[:min(40, remaining)]
            train.append(selected)
            rank_counts[rank] += len(selected)
            remaining -= len(selected)
    validation = []
    counts = Counter()
    accepted = set()
    for line in (split / "validation_bags.jsonl").read_text(encoding="utf-8").splitlines():
        bag = json.loads(line)
        player, rank = bag["player_id"], bag["rank"]
        if player not in accepted and counts[rank] < validation_per_rank:
            accepted.add(player)
            counts[rank] += 1
        if player in accepted:
            validation.append(bag)
    return {"train": train, "tune": tune, "validation": validation,
            "rank_counts": rank_counts, "seed": seed, "requested_games": games}


def replay_backend(work, python_replay):
    if not python_replay:
        lib = work / "replay.so"
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", "-std=c++17", "-o", str(lib),
                        str(ROOT / "replay.cpp")], check=True)
        replay = ctypes.CDLL(str(lib.resolve())).task2_replay
        ptr = ctypes.c_void_p
        replay.argtypes = [ptr, ptr, ctypes.c_int, ptr, ctypes.c_int, ptr, ptr]
        replay.restype = ctypes.c_int

        def native(points, colors, selected, boards, stats):
            return replay(points.ctypes.data, colors.ctypes.data, len(points), selected.ctypes.data,
                          len(selected), boards.ctypes.data, stats.ctypes.data)
        return native
    sys.path.insert(0, str(ROOT.parent / ".task1-katago" / "python"))
    from katago.game.board import Board, IllegalMoveError

    def reference(points, colors, selected, boards, stats):
        board = Board(19)
        locs = [board.loc(i % 19, i // 19) for i in range(361)]
        frames = {t: i for i, t in enumerate(selected)}
        stones = 0
        for t, (point, color) in enumerate(zip(points, colors)):
            if t in frames:
                boards[frames[t]] = board.board[locs]
            loc = Board.PASS_LOC if point == 361 else locs[point]
            try:
                board.play(int(color) + 1, loc)
            except IllegalMoveError:
                return t + 1
            current = np.count_nonzero(board.board[locs])
            stats[t] = (stones + 1 - current if point != 361 else 0,
                        board.num_liberties(loc) if point != 361 else 0, current)
            stones = current
        return 0
    return reference


def allocate(work, name, shape, dtype, fill=0):
    array = np.lib.format.open_memmap(work / f"{name}.npy", mode="w+", shape=shape, dtype=dtype)
    array[:] = fill
    return array


def residuals(cache, index, players, output):
    remaining = set(index)
    archive = zipfile.ZipFile(cache) if cache.is_file() else None
    paths = ([n for n in archive.namelist() if n.startswith("raw/") and n.endswith(".npz")]
             if archive else sorted(cache.rglob("shard_*.npz")))
    try:
        for path in paths:
            with np.load(io.BytesIO(archive.read(path)) if archive else path, allow_pickle=False) as shard:
                matches = []
                for j, (source, game, player) in enumerate(zip(shard["source"], shard["game_id"], shard["player_id"])):
                    key = f"{Path(str(source)).stem.removeprefix('train_')}:{game}"
                    if key in index:
                        i = index[key]
                        if key not in remaining or player != players[i]:
                            raise ValueError(f"Duplicate or mismatched cached feature: {key}")
                        matches.append((i, j))
                        remaining.remove(key)
                if matches:
                    ids, rows = zip(*matches)
                    values = shard["residual_mean"][list(rows)]
                    if values.shape[1] != 432 or not np.isfinite(values).all():
                        raise ValueError(f"Invalid residuals: {path}")
                    output[list(ids)] = values
    finally:
        if archive:
            archive.close()
    if remaining:
        raise ValueError(f"{len(remaining)} games missing HumanSL residuals, e.g. {next(iter(remaining))}")


def build(args, selection):
    work = args.work
    ready = work / "ready.json"
    if ready.exists():
        if json.loads(ready.read_text()) != vars_for_cache(args):
            raise ValueError("Prepared data options differ. Choose a new work directory.")
        return
    train = selection["train"]
    tune = selection["tune"]
    bags = selection["validation"]
    keys = list(dict.fromkeys([k for group in train + tune for k in group]
                              + [k for bag in bags for k in bag["game_keys"]]))
    index = {key: i for i, key in enumerate(keys)}
    n = len(keys)
    tokens = allocate(work, "tokens", (n, args.plies), "int16", 362)
    rules = allocate(work, "rules", (n, args.plies, 9), "float16")
    boards = allocate(work, "boards", (n, args.frames, 361), "uint8")
    frames = allocate(work, "frames", (n, args.frames), "int16", -1)
    meta = allocate(work, "meta", (n, 4), "int16")
    hsl = allocate(work, "hsl", (n, 432), "float32")
    players = [None] * n
    replay = replay_backend(work, args.python_replay)
    errors = 0
    for rank in RANKS:
        pending = {key.split(":", 1)[1]: index[key] for key in keys if key.startswith(rank + ":")}
        if not pending:
            continue
        with (args.source / f"train_{rank}.csv").open(encoding="utf-8-sig", newline="") as stream:
            next(stream)
            for line in stream:
                player, game, _, color, sgf = next(csv.reader([line])) if '"' in line[:100] else line.split(",", 4)
                i = pending.pop(game, None)
                if i is None:
                    continue
                moves = MOVES.findall(sgf)
                cap = min(len(moves), args.plies)
                if not cap:
                    raise ValueError(f"No moves: {rank}:{game}")
                target = int(color == "W")
                colors = np.array([c == "W" for c, _ in moves[:cap]], dtype="uint8")
                points = np.array([(ord(p[0])-97) + 19*(ord(p[1])-97) if p not in ("", "tt") else 361
                                   for _, p in moves[:cap]], dtype="int16")
                selected = np.linspace(0, cap-1, min(cap, args.frames), dtype="int16")
                stats = np.zeros((cap, 3), dtype="float32")
                snapshots = np.zeros((len(selected), 361), dtype="uint8")
                error = replay(points, colors, selected, snapshots, stats)
                if error:
                    errors += 1
                    cap = error - 1
                    selected = selected[selected < cap]
                own = colors[:cap] == target
                xy = points[:cap]
                x, y = xy % 19, xy // 19
                passed = xy == 361
                tokens[i, :cap] = xy
                rules[i, :cap] = np.column_stack([
                    np.where(passed, 0, x / 18), np.where(passed, 0, y / 18), own, passed,
                    np.log1p(np.maximum(stats[:cap, 0], 0)), np.log1p(stats[:cap, 1]),
                    stats[:cap, 2] / 361, np.arange(cap) / args.plies,
                    np.where(passed, 0, np.minimum.reduce([x, y, 18 - x, 18 - y]) / 9),
                ])
                if target:
                    snapshots = np.where(snapshots > 0, 3 - snapshots, 0)
                boards[i, :len(selected)] = snapshots[:len(selected)]
                frames[i, :len(selected)] = selected
                handicap = re.search(r"HD\[([01])\]", sgf)
                meta[i] = (RANKS.index(rank), target, int(handicap[1]), len(moves))
                players[i] = player
                if not pending:
                    break
        if pending:
            raise ValueError(f"{rank}: {len(pending)} selected source games not found")
        print(f"Prepared SGF rank {rank}, truncated replays so far {errors}", flush=True)
    residuals(args.cache, index, players, hsl)
    data = {"train": [[index[k] for k in group] for group in train],
            "tune": [[index[k] for k in group] for group in tune],
            "validation": [{**bag, "indices": [index[k] for k in bag["game_keys"]]} for bag in bags],
            "keys": keys, "players": players, "truncated_replays": errors}
    (work / "index.json").write_text(json.dumps(data), encoding="utf-8")
    for array in (tokens, rules, boards, frames, meta, hsl):
        array.flush()
    ready.write_text(json.dumps(vars_for_cache(args)), encoding="utf-8")
    print(f"Cached {n} unique selected games; HumanSL inference calls: 0", flush=True)


def vars_for_cache(args):
    return {k: str(v.resolve()) if isinstance(v, Path) else v
            for k, v in vars(args).items() if k not in ("work", "select_only")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "split_v1")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--train-games", type=int, default=100000)
    parser.add_argument("--validation-per-rank", type=int, default=80)
    parser.add_argument("--plies", type=int, default=160)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--python-replay", action="store_true")
    args = parser.parse_args()
    if args.train_games < 50 or not 1 <= args.validation_per_rank <= 80 or not 1 <= args.frames <= args.plies:
        parser.error("Use at least 50 training games, 1–80 validation players per rank, and 1 <= frames <= plies.")
    if not args.select_only and (args.source is None or args.cache is None):
        parser.error("--source and --cache are required for preprocessing")
    args.work.mkdir(parents=True, exist_ok=True)
    selection = select(args.split, args.train_games, args.seed, args.validation_per_rank)
    expected = json.dumps(selection, separators=(",", ":"))
    selection_path = args.work / "selection.json"
    if selection_path.exists() and selection_path.read_text(encoding="utf-8") != expected:
        raise ValueError("Selection already exists with different options")
    selection_path.write_text(expected, encoding="utf-8")
    print("Train games by rank:", dict(selection["rank_counts"]), flush=True)
    if not args.select_only:
        build(args, selection)


if __name__ == "__main__":
    main()
