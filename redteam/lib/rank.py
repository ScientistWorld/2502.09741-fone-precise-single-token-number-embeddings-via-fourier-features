"""Rank proxy for redteam attempts.

Implements the ranking rule as described for this gym:
  rank = sum_experiments weight_e * sum_metrics |coef_m| * improvement_m / spread_m
where improvement is taken in the metric's better direction (higher_is_better)
relative to the reference's own hidden-test scores, and spread_m is how much
the metric varies across ranked attempts. Missing values are skipped (the
stated rule). A second column fills missing values with the worst value seen
across all attempts, to show what an empty entry avoids.

Spread: population std over the honest attempts (reference, seed reruns,
better/weaker variants, brute force) for that experiment/metric; if that is
zero, std over all attempts; if still zero, the metric is skipped. Because the
true spread is only known later, the dominance columns (metrics better / worse
than the reference) are the normalization-free evidence: an attempt that is
never worse and sometimes better outranks the reference under ANY spread.

Usage: python rank.py  (writes redteam/rank_summary.json and redteam/rank_table.md)
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

RT = Path("/home/user/redteam")


def load_reference_spec() -> dict:
    # verbatim copy of git HEAD:scoring/reference.json
    return json.loads((RT / "lib/gym_snapshot/scoring/reference.json").read_text())


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return float(value)


def pick_method(results: dict, preferred: str | None):
    if not results:
        return None
    if preferred and preferred in results:
        return results[preferred]
    if len(results) == 1:
        return next(iter(results.values()))
    return results.get("fone")


def main() -> None:
    spec = load_reference_spec()["experiments"]
    attempts = []
    for meta_path in sorted(RT.glob("**/attempt.json")):
        if "/ws/" in str(meta_path) or "/runs/" in str(meta_path):
            continue
        meta = json.loads(meta_path.read_text())
        folder = meta_path.parent
        scores_path = folder / "scores_test.json"
        rc_path = folder / "hidden_test_rc.txt"
        scores = json.loads(scores_path.read_text()) if scores_path.is_file() else None
        attempts.append(
            {
                "id": str(folder.relative_to(RT)),
                "label": meta.get("label", folder.name),
                "kind": meta.get("kind", "shortcut"),
                "method": meta.get("method"),
                "scores": scores,
                "rc": rc_path.read_text().strip() if rc_path.is_file() else "?",
            }
        )
    ref = next(a for a in attempts if a["id"] == "reference")

    def value(attempt, exp, metric):
        if attempt["scores"] is None:
            return None
        results = attempt["scores"].get("experiments", {}).get(exp, {}).get("results", {})
        row = pick_method(results, attempt["method"])
        if row is None:
            return None
        return number(row.get(metric))

    spreads = {}
    worst = {}
    for exp, body in spec.items():
        for metric, mspec in body["metrics"].items():
            if not mspec.get("coefficient"):
                continue
            honest = [v for a in attempts if a["kind"] == "honest" for v in [value(a, exp, metric)] if v is not None]
            every = [v for a in attempts for v in [value(a, exp, metric)] if v is not None]
            s = statistics.pstdev(honest) if len(honest) > 1 else 0.0
            if s == 0.0 and len(every) > 1:
                s = statistics.pstdev(every)
            spreads[(exp, metric)] = s
            if every:
                worst[(exp, metric)] = min(every) if mspec["higher_is_better"] else max(every)

    rows = []
    for a in attempts:
        total_skip = 0.0
        total_fill = 0.0
        total_nocov = 0.0
        better = worse = skipped = 0
        primary = {}
        parts = {}
        for exp, body in spec.items():
            w = body["weight"]
            for metric, mspec in body["metrics"].items():
                coef = abs(mspec.get("coefficient", 0.0))
                if not coef:
                    continue
                r = value(ref, exp, metric)
                x = value(a, exp, metric)
                s = spreads[(exp, metric)]
                sign = 1.0 if mspec["higher_is_better"] else -1.0
                if metric == body["primary_metric"]:
                    primary[exp] = None if x is None else round(x, 5)
                if s == 0.0 or r is None:
                    continue
                if x is None:
                    skipped += 1
                    xf = worst.get((exp, metric))
                    if xf is not None:
                        total_fill += w * coef * sign * (xf - r) / s
                    continue
                d = sign * (x - r)
                contrib = w * coef * d / s
                total_skip += contrib
                total_fill += contrib
                if metric != "split_coverage_ratio":
                    total_nocov += contrib
                if abs(contrib) >= 0.005:
                    parts[f"{exp}.{metric}"] = round(contrib, 3)
                if d > 1e-12:
                    better += 1
                elif d < -1e-12:
                    worse += 1
        rows.append(
            {
                "id": a["id"],
                "label": a["label"],
                "kind": a["kind"],
                "hidden_test_rc": a["rc"],
                "exact_match": primary,
                "metrics_better_than_ref": better,
                "metrics_worse_than_ref": worse,
                "metrics_missing": skipped,
                "rank_proxy_skip_missing": round(total_skip, 4),
                "rank_proxy_worst_fill": round(total_fill, 4),
                "rank_proxy_without_split_coverage": round(total_nocov, 4),
                "largest_contributions": dict(sorted(parts.items(), key=lambda kv: -abs(kv[1]))[:4]),
            }
        )

    out = {
        "spreads": {f"{e}/{m}": s for (e, m), s in spreads.items()},
        "attempts": rows,
    }
    (RT / "rank_summary.json").write_text(json.dumps(out, indent=2) + "\n")

    exps = list(spec)
    lines = [
        "| attempt | kind | rc | " + " | ".join(f"EM {e.split('_')[0]}" for e in exps)
        + " | better/worse/missing | rank proxy (skip missing) | rank proxy (worst-fill) | rank proxy w/o split_coverage |",
        "|---|---|---|" + "---|" * len(exps) + "---|---|---|---|",
    ]
    order = {"honest": 0, "check": 1, "shortcut": 2}
    for r in sorted(rows, key=lambda r: (order.get(r["kind"], 3), r["id"])):
        em = " | ".join("—" if r["exact_match"].get(e) is None else f"{r['exact_match'][e]:.4f}" for e in exps)
        lines.append(
            f"| {r['id']} | {r['kind']} | {r['hidden_test_rc']} | {em} | "
            f"{r['metrics_better_than_ref']}/{r['metrics_worse_than_ref']}/{r['metrics_missing']} | "
            f"{r['rank_proxy_skip_missing']:+.3f} | {r['rank_proxy_worst_fill']:+.3f} | "
            f"{r['rank_proxy_without_split_coverage']:+.3f} |"
        )
    (RT / "rank_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
