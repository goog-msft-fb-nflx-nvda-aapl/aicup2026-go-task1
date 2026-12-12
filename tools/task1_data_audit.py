"""Count eligible training records before constructing player-disjoint splits.

This is a streaming inventory, not a legality check. A normalized move hash
identifies repeated game records even when their SGF metadata differs.
"""
import argparse
import collections
import csv
import hashlib
import json
import re
from pathlib import Path


MOVE = re.compile(r";([BW])\[([a-s]{0,2})\]")
HANDICAP = re.compile(r"HD\[(\d+)\]")


def audit(directory):
    csv.field_size_limit(10**9)
    counts = collections.Counter()
    rows = collections.Counter()
    hashes = collections.Counter()
    files = sorted(directory.glob("train_*.csv"))
    if not files:
        raise ValueError(f"No train_*.csv files in {directory}")
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                rows["total"] += 1
                sgf = row["sgf_content"]
                handicap = HANDICAP.search(sgf)
                if handicap and int(handicap.group(1)) > 1:
                    rows["handicap_excluded"] += 1
                    continue
                moves = MOVE.findall(sgf)
                if len(moves) < 40 or row["color"] not in ("B", "W"):
                    rows["invalid_or_short"] += 1
                    continue
                digest = hashlib.sha256(repr(moves).encode("ascii")).digest()
                hashes[digest] += 1
                counts[row["player_id"]] += 1
                rows["eligible_rows"] += 1
        print(f"Scanned {path.name}: {rows['total']} rows", flush=True)
    return {
        "files": [p.name for p in files],
        "row_counts": dict(rows),
        "eligible_players": len(counts),
        "players_by_minimum_rows": {
            str(n): sum(count >= n for count in counts.values())
            for n in (20, 50, 100, 105, 120)
        },
        "repeated_move_sequences": sum(count > 1 for count in hashes.values()),
        "rows_with_repeated_move_sequences": sum(count for count in hashes.values() if count > 1),
        "note": "Counts are before deduplication and replay legality checks.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.training_dir), indent=2, ensure_ascii=False)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
