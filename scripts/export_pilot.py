"""Prepare one development group for human inspection. Keep raw Pi transcripts private."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


FIELDS = {
    "episode":{"group","index","cached"},
    "group":{"group","rewards","changed","ties","seconds","peak_mib"},
    "snapshot":{"phase","update","train","validation","train_correct","validation_correct",
                "seconds","elapsed","loss","peak_mib","training_ns","round_trip_ns"},
    "outcome":{"slot","elapsed","status","seconds","capped","reward"},
}


def extract(rows):
    """Stop if the logger changes. Expose opaque response digests and tool names only."""
    scores, trace = [], []
    for row in rows:
        kind = row["event"]
        if kind in FIELDS:
            if row.keys() - FIELDS[kind] - {"time","event","experiment"}:
                raise ValueError(f"Unexpected {kind} field")
            scores.append(row)
        if kind == "response":
            trace.append(dict(time=row["time"],action_sha256=sha256(row["raw"].encode()).hexdigest(),
                              tools=[c["function"]["name"] for c in row.get("tool_calls",[])]))
    return scores,trace


def write(path, records):
    """Use a staging directory. Never upload, publish or overwrite source logs."""
    lines = "".join(json.dumps(r,allow_nan=False)+"\n" for r in records)
    path.write_text(lines,encoding="utf-8",newline="\n")


def main():
    """Read finished logs in session order. Repeated slots are reconciled in measurements.py."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs",nargs="+",type=Path)
    parser.add_argument("--out",type=Path,default=Path(".local/release-check"))
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    for path in sorted(args.logs):
        with path.open(encoding="utf-8") as file:
            scores,trace = extract(map(json.loads,file))
        records.extend(scores)
        write(args.out / f"{path.stem}.digest.jsonl",trace)
    write(args.out / "pilot.jsonl",records)


if __name__ == "__main__":
    main()
