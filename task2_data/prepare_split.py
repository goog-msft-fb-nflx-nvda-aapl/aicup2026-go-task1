"""Freeze player-disjoint Task 2 manifests from the released training CSVs."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re


RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
SEED = "20261216"
BAG_SIZES = (5, 10, 15, 20)
VALIDATION_PER_RANK = 80
ROOT_PROPERTY = re.compile(r"([A-Z]+)\[([^\]]*)\]")


def stable_order(*parts):
    return hashlib.sha256(":".join((SEED, *parts)).encode()).digest()


def read_games(source):
    groups = defaultdict(Counter)
    rows = []
    audit = {key: Counter() for key in ("board_size", "handicap", "rules", "komi")}
    counts = Counter()
    for rank in RANKS:
        ids = set()
        with (source / f"train_{rank}.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                player, game, color = (row[name] for name in ("player_id", "game_id", "color"))
                if not player or not game or game in ids or color not in ("B", "W") or row["rank"] != rank:
                    raise ValueError(f"Invalid or repeated record: {game}")
                ids.add(game)
                root, _, moves = row["sgf_content"].split(";", 1)[1].partition(";")
                props = dict(ROOT_PROPERTY.findall(root))
                for key, prop in (("board_size", "SZ"), ("handicap", "HD"), ("rules", "RU"), ("komi", "KM")):
                    audit[key][props.get(prop, "missing")] += 1
                counts["total"] += 1
                handicap = props.get("HD")
                if props.get("SZ") != "19" or handicap not in ("0", "1"):
                    counts["excluded_board_or_handicap"] += 1
                    continue

                plies = moves.count(";B[") + moves.count(";W[") + int(moves.startswith(("B[", "W[")))
                if not plies:
                    raise ValueError(f"No moves: {game}")
                digest = hashlib.blake2b(moves.strip().encode(), digest_size=16).digest()
                rows.append((game, player, rank, color, int(handicap), plies, digest))
                groups[player][rank, color] += 1
    return rows, groups, audit, counts


def choose_validation(groups):
    buckets = defaultdict(list)
    for player, counts in groups.items():
        rank, color = min(counts, key=lambda group: (-counts[group], RANKS.index(group[0]), group[1]))
        if counts[rank, color] >= BAG_SIZES[0]:
            buckets[rank].append((player, color))
    validation = {}
    for rank in RANKS:
        candidates = sorted(buckets[rank], key=lambda entry: stable_order("validation", entry[0]))
        if len(candidates) < VALIDATION_PER_RANK:
            raise ValueError(f"Too few {rank} validation candidates: {len(candidates)}")
        validation.update((player, (rank, color)) for player, color in candidates[:VALIDATION_PER_RANK])
    return validation


def write_csv(path, header, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    options = {"compresslevel": 3} if path.suffix == ".gz" else {}
    with opener(path, "wt", encoding="utf-8", newline="", **options) as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def build(source, output):
    rows, groups, properties, counts = read_games(source)
    validation = choose_validation(groups)
    validation_digests = {
        digest for _, player, _, _, _, _, digest in rows if player in validation
    }
    games_by_split = {"train": [], "validation": []}
    validation_games = defaultdict(list)
    per_split_rank = defaultdict(Counter)
    for game, player, rank, color, handicap, plies, digest in rows:
        in_validation = player in validation
        if not in_validation and digest in validation_digests:
            counts["excluded_train_matching_validation_moves"] += 1
            continue
        split = "validation" if in_validation else "train"
        games_by_split[split].append((game, player, rank, color, handicap, plies))
        per_split_rank[split][rank] += 1
        if in_validation and validation[player] == (rank, color):
            validation_games[player].append(game)

    output.mkdir(parents=True, exist_ok=False)
    header = ("game_key", "game_id", "player_id", "rank", "color", "handicap", "plies")
    for split, games in games_by_split.items():
        write_csv(output / f"{split}_games.csv.gz", header, (
            (f"{row[2]}:{row[0]}", *row) for row in games
        ))

    train_players = {game[1] for game in games_by_split["train"]}
    write_csv(output / "players.csv", ("player_id", "split", "validation_rank", "validation_color"), [
        (player, "validation", *validation[player]) if player in validation else (player, "train", "", "")
        for player in sorted(train_players | validation.keys())
    ])
    bags = []
    bag_counts = Counter()
    bags_by_rank = defaultdict(Counter)
    for player, (rank, color) in sorted(validation.items()):
        games = sorted(validation_games[player], key=lambda game: stable_order("bag", game))
        for size in BAG_SIZES:
            if len(games) >= size:
                bags.append({"player_id": player, "rank": rank, "color": color, "num_games": size,
                             "game_keys": [f"{rank}:{game}" for game in games[:size]]})
                bag_counts[size] += 1
                bags_by_rank[rank][size] += 1
    with (output / "validation_bags.jsonl").open("w", encoding="utf-8") as stream:
        for bag in bags:
            stream.write(json.dumps(bag) + "\n")
    summary = {
        "seed": SEED,
        "eligibility": {"board_size": 19, "allowed_hd": [0, 1]},
        "row_counts": dict(counts),
        "game_counts": {split: len(games) for split, games in games_by_split.items()},
        "games_per_rank": per_split_rank,
        "player_counts": {"train": len(train_players), "validation": len(validation)},
        "validation_bags_by_size": bag_counts,
        "validation_bags_by_rank_and_size": bags_by_rank,
        "sgf_root_properties": properties,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("row_counts", "game_counts", "player_counts", "validation_bags_by_size")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data_task1/training"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for the split artifacts")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    build(args.source, args.output)
