"""Rebuild the reported paired differences from the bundled, de-identified scores.

This operates on scored predictions. Auditing the scoring itself is a separate
step in audit_results.py and needs a model run and the original SQuAD file.
"""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"
MEAS = ROOT / "measurements"
FIELDS = ["f1", "em", "capped", "tokens", "first_f1", "first_em", "newline"]
METRICS = ["f1", "em", "limit_rate", "avg_tokens", "first_f1", "first_em", "newline_pct"]


def load_scores():
    rows = defaultdict(list)
    groups = []
    with gzip.open(ROOT / "question_scores.csv.gz", "rt", encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            i = int(row["question_index"])
            g = int(row["article_index"])
            dest = rows[row["arm"]]
            assert i == len(dest)
            if i == len(groups):
                groups.append(g)
            assert g == groups[i]
            dest.append([float(row[k]) for k in FIELDS])
    assert len(groups) == 10570 and len(set(groups)) == 48
    assert len(rows) == 19 and sum(map(len, rows.values())) == 124132
    return {k: np.asarray(m) for k, m in rows.items()}, np.array(groups)


def compare_means(scores, audit):
    for table in ("scores", "subset"):
        with (ROOT / (table + ".csv")).open(encoding="utf-8-sig") as f:
            published = {r["arm"]: r for r in csv.DictReader(f)}
        assert published.keys() == scores.keys() == audit[table].keys()
        for k, m in scores.items():
            row = published[k]
            raw = m if table == "scores" else m[:2048]
            assert len(raw) == int(row["n"]) == audit[table][k]["n"]
            means = raw.mean(0) * [100, 100, 100, 1, 100, 100, 100]
            np.testing.assert_allclose(means, [float(row[t]) for t in METRICS], rtol=0, atol=1e-8)
            np.testing.assert_allclose(
                means, [audit[table][k][t] for t in METRICS], rtol=0, atol=1e-8
            )
    nll = json.loads((MEAS / "nll.json").read_bytes())
    times = json.loads((MEAS / "time.json").read_bytes())
    for k, row in audit["scores"].items():
        np.testing.assert_allclose(np.exp(np.mean(nll[k])), row["ppl"])
        if k in times:
            np.testing.assert_allclose(np.median([r["decode_tps"] for r in times[k]]), row["tok_s"])
        else:
            assert row["tok_s"] is None


def boot_weights(groups):
    """Rows are article multiplicities per resample. Keep within-article pairs."""
    n = int(groups.max() + 1)
    k = np.random.default_rng(701).multinomial(n, np.full(n, 1 / n), size=12000)
    return k / (k @ np.bincount(groups))[:, None]


def check_delta(d, g, weights, ref):
    assert len(d) == ref["n"] and len(set(g)) == ref["groups"]
    draws = weights @ np.bincount(g, weights=d)
    result = 100 * np.r_[d.mean(), np.quantile(draws, [0.025, 0.975])]
    np.testing.assert_allclose(result, [ref["delta"], *ref["ci95"]], rtol=0, atol=1e-8)
    assert int((d > 0).sum()) == ref["positive"] and int((d < 0).sum()) == ref["negative"]
    return result


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")
    data, groups = load_scores()
    audit = json.loads((ROOT / "audit.json").read_bytes())
    compare_means(data, audit)
    boot = {n: boot_weights(groups[:n]) for n in (10570, 2048)}
    assert len(audit["contrasts"]) == 13
    for name, record in audit["contrasts"].items():
        a, b = name.split("-minus-")
        diff = data[a] - data[b]
        for j, key in enumerate(("f1", "em")):
            delta, lo, hi = check_delta(
                diff[:, j], groups[: len(diff)], boot[len(diff)], record[key]
            )
            if key == "f1":
                print(f"{name:32s} {delta:+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]")
    for name, record in audit["line_contrasts_2048"].items():
        a, b = name.split("-minus-")
        d = data[a][:2048] - data[b][:2048]
        for key, vals in [
            ("whole", d[:, 0]),
            ("first", d[:, 4]),
            ("gap_change", d[:, 0] - d[:, 4]),
        ]:
            check_delta(vals, groups[:2048], boot[2048], record[key])
    diff = 100 * (data["rrr64"][:, 0] - data["svd64"][:, 0])
    print(
        f"RRR64 / SVD64: {sum(diff > 0)} wins ({diff[diff > 0].mean():+.2f}), "
        f"{sum(diff == 0)} ties, {sum(diff < 0)} losses ({diff[diff < 0].mean():+.2f})"
    )
    local = json.loads((MEAS / "local_transfer.json").read_bytes())
    assert local["tokens"] == 32768 and local["layer_relative_mse"] == audit["local"]
    assert len(audit["local"]) == 8
    for key in ("svd64", "rrr64"):
        mean = np.mean([obs[key] for obs in audit["local"].values()])
        np.testing.assert_allclose(mean, audit["local_means"][key])
        print(f"{key}   local relative MSE = {mean:.4f}")
    print(
        "PASS: 124,132 paired observations, 19 configurations, 13 F1/EM comparisons, first-line checks."
    )


if __name__ == "__main__":
    main()
