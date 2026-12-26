"""Refresh the data embedded in the report (reports/photosynthese/index.html).

Reads the training log and the snapshot tournament results and writes them
into the <script id="data"> block of the page:

    .venv/bin/python reports/photosynthese/build_data.py \
        --log runs/az1/log.jsonl --tournament results/snap_{n}p.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tools.tournament import pairwise  # noqa: E402

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
CURVE_KEYS = ["iteration", "loss_policy", "loss_value", "val_policy_top1", "val_value_accuracy", "lr",
              "selfplay_2p_margin", "selfplay_3p_margin", "selfplay_4p_margin",
              "selfplay_s", "train_s", "eval_s", "games_per_s"]


def short(spec: str) -> str:
    """az:runs/az1/checkpoints/iter_00020.pt:sims=200 -> 20, latest.pt -> latest."""
    if not spec.startswith("az:"):
        return spec
    name = spec.split(":")[1].split("/")[-1].removesuffix(".pt")
    return "latest" if name == "latest" else str(int(name.split("_")[1]))


def tournament(path: str) -> dict:
    d = json.load(open(path))
    specs = d["specs"]
    h2h = {a: {b: [0.0, 0] for b in specs} for a in specs}
    for g in d["games"]:
        for a, b, s in pairwise(g):
            h2h[a][b][0] += s
            h2h[a][b][1] += 1
            h2h[b][a][0] += 1 - s
            h2h[b][a][1] += 1
    bots = []
    for s in specs:
        st = d["stats"][s]
        bots.append({"id": short(s), "elo": round(d["elo"][s]), "lo": round(d["interval"][s][0]),
                     "hi": round(d["interval"][s][1]), "games": st["games"], "wins": st["wins"],
                     "points": round(st["points"] / st["games"], 1)})
    return {"games": len(d["games"]), "anchor": d["anchor"], "bots": bots,
            "h2h": {short(a): {short(b): [round(v[0], 1), v[1]] for b, v in row.items() if v[1]}
                    for a, row in h2h.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default="runs/az1/log.jsonl")
    ap.add_argument("--tournament", default="results/snap_{n}p.json", help="path with {n} for the player count")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.log)]
    its = [r for r in rows if "event" not in r]
    last = its[-1]

    def hours(key: str) -> float:
        return round(sum(r.get(key) or 0 for r in its) / 3600, 2)

    data = {
        "keys": CURVE_KEYS,
        "curves": [[r.get(k) for k in CURVE_KEYS] for r in its],
        "facts": {"iterations": last["iteration"], "games": last["games_total"], "positions": last["positions_total"],
                  "steps": last["step"], "gpu_h": hours("iteration_s"), "selfplay_h": hours("selfplay_s"),
                  "train_h": hours("train_s"), "eval_h": hours("eval_s"),
                  "sessions": sum(1 for r in rows if r.get("event") == "start"),
                  "days": round((last["time"] - rows[0]["time"]) / 86400, 1)},
        "tour": {n: tournament(args.tournament.format(n=n)) for n in (2, 3, 4)},
    }
    page = open(PAGE).read()
    blob = json.dumps(data, separators=(",", ":"))
    page, count = re.subn(r'(<script id="data" type="application/json">).*?(</script>)',
                          lambda m: m.group(1) + blob + m.group(2), page, flags=re.S)
    if count != 1:
        sys.exit("data block not found in index.html")
    open(PAGE, "w").write(page)
    print(f"wrote {len(blob):,} bytes of data, iteration {last['iteration']}")


if __name__ == "__main__":
    main()
