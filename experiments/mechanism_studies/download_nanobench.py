"""Fetch pinned NanoBench files and verify each Git blob before use."""
from pathlib import Path
import argparse
import hashlib
import json
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
TREE = json.loads((ROOT / "nanobench_tree.json").read_text(encoding="utf8"))
COMMIT = TREE["sha"]
BASE = f"https://raw.githubusercontent.com/syediu/nanobench/{COMMIT}/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, help="Optional parent of the two historical flight-study directories")
    args = parser.parse_args()
    first = ROOT / "nc_flight_replay_20261123/source"
    second = ROOT / "nc_nme_20261124_flight/source"
    first.mkdir(parents=True, exist_ok=True)
    (first / "github_tree.json").write_text(json.dumps(TREE), encoding="utf8")
    for entry in TREE["tree"]:
        name = entry["path"]
        dest = first / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            data = dest.read_bytes()
        else:
            candidates = []
            if args.cache_root:
                candidates.append(args.cache_root / "nc_flight_replay_20261123/source" / name)
                if name.startswith("datasets/dataset/"):
                    candidates.append(args.cache_root / "nc_nme_20261124_flight/source" / Path(name).name)
            cached = next((path for path in candidates if path.is_file()), None)
            if cached:
                data = cached.read_bytes()
            else:
                data = fetch(name)
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != entry["sha"]:
            raise ValueError(f"Git blob mismatch: {name}")
        dest.write_bytes(data)
        if name.startswith("datasets/dataset/"):
            second.mkdir(parents=True, exist_ok=True)
            (second / Path(name).name).write_bytes(data)
        print("verified", name, flush=True)


def fetch(name):
    for attempt in range(4):
        try:
            request = urllib.request.Request(BASE + name, headers={"User-Agent": "lnn-adaptive-memory"})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


if __name__ == "__main__":
    main()
