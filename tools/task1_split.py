"""Build a deterministic Task 1 manifest and packed move data."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from task1_data_audit import HANDICAP

MOVE = re.compile(r";([BW])\[((?:[a-s]{2}|tt)?)\]")
FIELDS = ("player_id", "game_id", "rank", "color", "sgf_content")


def scan(directory):
    csv.field_size_limit(10**9)
    index = defaultdict(list)
    files = sorted(directory.glob("train_*.csv"))
    if not files:
        raise ValueError(f"No train_*.csv in {directory}")
    seen = set()
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not set(FIELDS) <= set(reader.fieldnames or ()):
                raise ValueError(f"Unexpected columns in {path}")
            for row_number, row in enumerate(reader, 1):
                sgf = row["sgf_content"]
                handicap = HANDICAP.search(sgf)
                if not handicap or int(handicap[1]) > 1 or row["color"] not in ("B", "W"):
                    continue
                matches = MOVE.findall(sgf)
                if len(matches) < 40 or len(matches) != sgf.count(";B[") + sgf.count(";W["):
                    continue
                if sgf.count("(") != 1 or "SZ[19]" not in sgf or "AB[" in sgf or "AW[" in sgf:
                    continue
                if not any(color == row["color"] and point not in ("", "tt")
                           for color, point in matches[8:200]):
                    continue
                positions = tuple((color, point if point != "tt" else "") for color, point in matches)
                digest = sha256(repr(positions).encode("ascii")).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                index[row["player_id"]].append(
                    (path.name, row_number, row["game_id"], row["rank"], row["color"], int(handicap[1]), digest)
                )
        print(f"Indexed {path.name}: {len(seen):,} unique games", flush=True)
    return index


def build(index, seed, smoke):
    rng = random.Random(seed)
    available = set(index)
    rows, train, pools = [], {}, {}

    def players(count, minimum):
        eligible = sorted(player for player in available if len(index[player]) >= minimum)
        if len(eligible) < count:
            raise ValueError(f"Need {count} unused players with {minimum} games, found {len(eligible)}")
        selected = rng.sample(eligible, count)
        available.difference_update(selected)
        return selected

    def add(player, games):
        ids = list(range(len(rows), len(rows) + len(games)))
        for source, line, game, rank, color, handicap, digest in games:
            rows.append(dict(source=source, row=line, game_id=game, rank=rank, color=color,
                             handicap=handicap, sha256=digest, player=player))
        return ids

    def pool(prefix, count, questions, references, sizes):
        # Reserve enough unused games for the largest question for every candidate.
        chosen = players(count, references + (sum(sizes) if prefix == "val" and not smoke else max(sizes)))
        refs, spare = {}, {}
        for n, player in enumerate(chosen, 1):
            alias = f"{prefix}_p_{n:04d}"
            games = index[player].copy()
            rng.shuffle(games)
            refs[alias] = add(player, games[:references])
            spare[alias] = (player, games[references:])
        aliases = sorted(refs)
        queries = []
        schedule = [sizes[i % len(sizes)] for i in range(questions)]
        rng.shuffle(schedule)
        if prefix == "val" and not smoke:
            schedule = list(sizes) * count
        for number, size in enumerate(schedule, 1):
            feasible = [alias for alias in aliases if len(spare[alias][1]) >= size]
            if not feasible:
                raise ValueError(f"Insufficient unused games for {prefix} question {number}")
            if prefix == "val" and not smoke:
                alias = aliases[(number - 1) // len(sizes)]
            else:
                alias = rng.choice(feasible)
            if alias not in feasible:
                raise ValueError(f"Player {alias} has insufficient games for {prefix} question {number}")
            player, games = spare[alias]
            queries.append(dict(question_id=f"{prefix}_q_{number:04d}", answer=alias,
                                games=add(player, games[:size])))
            del games[:size]
        pools[prefix] = dict(references=refs, questions=queries)

    for prefix, refs, sizes in (
        ("pub", 100, tuple(range(5, 21))), ("priv", 100, tuple(range(5, 21))),
        ("pub2", 10, (1, 2, 3, 5)), ("priv2", 10, (1, 2, 3, 5)),
    ):
        pool(prefix, 5 if smoke else 400, 4 if smoke else 400,
             2 if smoke else refs, (1, 2) if smoke else sizes)

    for label, player in enumerate(players(6 if smoke else 600, 4 if smoke else 50)):
        train[str(label)] = add(player, rng.sample(index[player], 4 if smoke else 50))
    pool("val", 5 if smoke else 200, 5 if smoke else 600,
         2 if smoke else 10, (1, 2) if smoke else (5, 3, 2))
    return dict(version=1, seed=seed, smoke=smoke, rows=rows, train=train, pools=pools)


def materialize(directory, manifest, output):
    import numpy as np

    wanted = defaultdict(dict)
    for i, row in enumerate(manifest["rows"]):
        wanted[row["source"]][row["row"]] = i
    points = np.full((len(manifest["rows"]), 200), 362, dtype=np.int16)
    colors = np.zeros_like(points, dtype=np.uint8)
    lengths = np.zeros(len(points), dtype=np.uint8)
    for filename, indices in wanted.items():
        with (directory / filename).open(encoding="utf-8-sig", newline="") as source:
            for line, row in enumerate(csv.DictReader(source), 1):
                if line not in indices:
                    continue
                i = indices[line]
                expected = manifest["rows"][i]
                keys = {"player": "player_id", "game_id": "game_id", "rank": "rank", "color": "color"}
                if any(expected[key] != row[column] for key, column in keys.items()):
                    raise ValueError(f"Source metadata changed at {filename} row {line}")
                matches = MOVE.findall(row["sgf_content"])
                normalized = tuple((c, p if p != "tt" else "") for c, p in matches)
                if sha256(repr(normalized).encode("ascii")).hexdigest() != manifest["rows"][i]["sha256"]:
                    raise ValueError(f"Source changed at {filename} row {line}")
                for ply, (color, point) in enumerate(normalized[:200]):
                    points[i, ply] = 361 if not point else (ord(point[0])-97)*19 + ord(point[1])-97
                    colors[i, ply] = color == "W"
                lengths[i] = min(200, len(matches))
    if not lengths.all():
        raise ValueError("Source rows missing")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "moves.tmp").open("wb") as target:
        np.savez(target, points=points, colors=colors, lengths=lengths)
    (output / "moves.tmp").replace(output / "moves.npz")
    temp = output / "split.tmp"
    temp.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    temp.replace(output / "split.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    materialize(args.training_dir, build(scan(args.training_dir), args.seed, args.smoke), args.output)


if __name__ == "__main__":
    main()
