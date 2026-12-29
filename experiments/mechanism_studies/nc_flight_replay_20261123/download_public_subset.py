"""Pinned public NanoBench subset. Does not access any NC protected material."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
COMMIT = "934a1ab92c458cad99c9278a5cb63bf68af6e56c"
REPO = "syediu/nanobench"
BASE = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"


def fetch(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "NC-public-flight-replay"}), timeout=25) as r:
                return r.read()
        except (TimeoutError, OSError) as exc:
            if attempt == 3:
                raise
            print("retry", attempt + 1, type(exc).__name__, url, flush=True)
            time.sleep(1)


def main():
    dest = ROOT / "source"
    dest.mkdir(exist_ok=True)
    tree_bytes = fetch(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1")
    tree = json.loads(tree_bytes)
    assert tree["sha"] == COMMIT and not tree.get("truncated"), "Incomplete pinned Git tree"
    (dest / "github_tree.json").write_bytes(tree_bytes)
    items = {x["path"]: x for x in tree["tree"] if x["type"] == "blob"}
    selection = []
    for family, train_rep in [("B2_circle", 2), ("B8_star", 1)]:
        for speed in ["slow", "medium", "fast"]:
            for split, rep in [("train", train_rep), ("evaluation", 3)]:
                name = f"{family}_{speed}_rep{rep}"
                selection.append({"flight_id": name, "split": split, "family": family, "speed": speed,
                                  "csv": f"datasets/dataset/{name}.csv", "metadata": f"datasets/dataset/{name}_metadata.yaml"})
    paths = ["README.md", "LICENSE"] + [x[k] for x in selection for k in ["csv", "metadata"]]
    expected_bytes = sum(items[p]["size"] for p in paths)
    assert expected_bytes <= 50_000_000, expected_bytes
    records = []
    for path in paths:
        entry = items[path]
        local = dest / path
        local.parent.mkdir(exist_ok=True, parents=True)
        data = local.read_bytes() if local.exists() else fetch(BASE + path)
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        assert blob == entry["sha"] and len(data) == entry["size"], path
        if not local.exists():
            local.write_bytes(data)
        records.append({"path": path, "bytes": len(data), "git_blob_sha1": blob,
                        "sha256": hashlib.sha256(data).hexdigest(), "url": BASE + path})
        print("verified", path, len(data), flush=True)
    assert len({items[x["csv"]]["sha"] for x in selection}) == len(selection), "Duplicated CSV file across flights"
    manifest = {"kind": "public_external_real_motion_synthetic_sensor_replay_subset", "repository": REPO,
                "commit": COMMIT, "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "whole_flight_split": selection, "files": records, "total_bytes": expected_bytes,
                "data_license": "BSD-3-Clause; source/LICENSE retained", "protected_nc_material_accessed": False,
                "scope": "Development replay only. The released timeline is offline aligned/resampled. No real latency or closed-loop claim."}
    (ROOT / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("COMPLETE", expected_bytes, "bytes", len(selection), "flights", flush=True)


if __name__ == "__main__":
    main()
