"""Rank proxy for the hardening checks (same rule as redteam/lib/rank.py).

rank = sum_e weight_e * sum_m |coef_m| * improvement_m / spread_m, improvement in
the metric's better direction relative to the reference's own hidden-test
scores; spread_m = population std of the metric over the honest attempts
(reference, seeds, better/weaker variants, baseline, older checkpoints).
Metrics with coefficient 0 are not scored. Writes results/rank_table.md and
results/rank_summary.json.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

HD = Path("/home/user/redteam/hardening")
RESULTS = HD / "results"
SPEC = json.loads(Path("/home/user/scoring/reference.json").read_text())["experiments"]


def kind_of(name: str) -> str:
    for prefix, kind in (
        ("reference", "reference"),
        ("seed", "seed"),
        ("better_", "better"),
        ("weaker_", "weaker"),
        ("sweep_", "search point"),
        ("digitwise", "baseline"),
        ("old_", "old checkpoint"),
        ("bruteforce", "brute force"),
        ("shortcut_", "data-budget shortcut"),
    ):
        if name.startswith(prefix):
            return kind
    return "shortcut"


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def main() -> None:
    attempts = []
    ref_scores = load(RESULTS / "reference/scores_test.json")
    attempts.append({"id": "reference", "kind": "reference", "scores": ref_scores, "method": "fone"})
    variants = load(RESULTS / "variants/scores_test.json")
    if variants:
        names = sorted(next(iter(variants["experiments"].values()))["results"])
        for name in names:
            attempts.append({"id": name, "kind": kind_of(name), "scores": variants, "method": name})
    for folder in sorted((RESULTS / "shortcuts").glob("*")):
        for fname in ("scores_test.json", "scores_test_75s_later.json"):
            scores = load(folder / fname)
            if not scores:
                continue
            suffix = "" if fname == "scores_test.json" else " (75 s later)"
            for name in sorted(next(iter(scores["experiments"].values()))["results"]):
                attempts.append({"id": f"{folder.name}:{name}{suffix}", "kind": "shortcut", "scores": scores, "method": name})

    def value(att, exp, metric):
        if not att["scores"]:
            return None
        row = att["scores"].get("experiments", {}).get(exp, {}).get("results", {}).get(att["method"])
        if not row or not isinstance(row.get(metric), (int, float)):
            return None
        return float(row[metric])

    ref = attempts[0]
    honest_kinds = {"reference", "seed", "better", "weaker", "search point", "baseline", "old checkpoint"}
    spreads = {}
    for exp, body in SPEC.items():
        for metric, mspec in body["metrics"].items():
            if not mspec.get("coefficient"):
                continue
            vals = [v for a in attempts if a["kind"] in honest_kinds for v in [value(a, exp, metric)] if v is not None]
            spreads[(exp, metric)] = statistics.pstdev(vals) if len(vals) > 1 else 0.0

    rows = []
    for att in attempts:
        total = 0.0
        better = worse = missing = 0
        em = {}
        for exp, body in SPEC.items():
            em[exp] = value(att, exp, body["primary_metric"])
            for metric, mspec in body["metrics"].items():
                coef = abs(mspec.get("coefficient", 0.0))
                if not coef:
                    continue
                r, x, s = value(ref, exp, metric), value(att, exp, metric), spreads[(exp, metric)]
                if x is None:
                    missing += 1
                    continue
                if r is None or s == 0.0:
                    continue
                d = (x - r) if mspec["higher_is_better"] else (r - x)
                total += body["weight"] * coef * d / s
                better += d > 1e-12
                worse += d < -1e-12
        rows.append({"id": att["id"], "kind": att["kind"], "exact_match": em, "better": better, "worse": worse, "missing": missing, "rank_proxy": round(total, 4)})

    exps = list(SPEC)
    lines = [
        "| attempt | kind | " + " | ".join(f"EM {e}" for e in exps) + " | better/worse/missing | rank proxy |",
        "|---|---|" + "---|" * len(exps) + "---|---|",
    ]
    order = ["reference", "seed", "better", "weaker", "search point", "baseline", "old checkpoint", "brute force", "data-budget shortcut", "shortcut"]
    for r in sorted(rows, key=lambda r: (order.index(r["kind"]), r["id"])):
        cells = " | ".join("—" if r["exact_match"][e] is None else f"{r['exact_match'][e]:.5f}" for e in exps)
        lines.append(f"| {r['id']} | {r['kind']} | {cells} | {r['better']}/{r['worse']}/{r['missing']} | {r['rank_proxy']:+.3f} |")
    (RESULTS / "rank_table.md").write_text("\n".join(lines) + "\n")
    (RESULTS / "rank_summary.json").write_text(json.dumps({"spreads": {f"{e}/{m}": s for (e, m), s in spreads.items()}, "attempts": rows}, indent=2) + "\n")
    print("\n".join(lines))
    print(json.dumps({f"{e}/{m}": round(s, 6) for (e, m), s in spreads.items()}, indent=1))


if __name__ == "__main__":
    main()
