"""Audit the completed 19-arm ResidualRepair run without running any code from the input ZIP.
python tools/audit_results.py Repair_FINAL.zip dev-v1.1.json RepairRun/audit
Requires numpy. Public SQuAD file must match the frozen SHA-256.
"""

import csv
import gzip
import hashlib
import io
import json
import math
import random
import re
import string
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

PUNCT = str.maketrans("", "", string.punctuation)
ARTICLE = re.compile(r"\b(?:the|an|a)\b")


def normalize(s):
    return ARTICLE.sub(" ", s.lower().translate(PUNCT)).split()


def score(pred, refs):
    a = normalize(pred)
    c = Counter(a)
    best = 0.0
    for b, c2 in refs:
        common = sum(min(w, c.get(t, 0)) for t, w in c2.items())
        if common:
            best = max(best, 2 * common / (len(a) + len(b)))
    return best, int(any(a == b for b, _ in refs))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def paired(x, groups):
    # Sample whole articles, not individual questions. Use question-weighted differences.
    n = len(x)
    _, ix = np.unique(groups[:n], return_inverse=True)
    sizes = np.bincount(ix)
    cluster_total = np.bincount(ix, weights=x)
    k = len(sizes)
    draws = np.random.default_rng(701).multinomial(k, np.full(k, 1 / k), size=12000)
    boot = (draws @ cluster_total) / (draws @ sizes)
    return dict(
        n=n,
        groups=k,
        delta=100 * x.mean(),
        ci95=(100 * np.quantile(boot, [0.025, 0.975])).tolist(),
        positive=int((x > 0).sum()),
        negative=int((x < 0).sum()),
    )


def verify(src, corpus, *, scores_file=None):
    with zipfile.ZipFile(src) as z:
        names = set(z.namelist())
        assert len(names) == len(z.namelist()) and z.testzip() is None

        def get(k):
            return json.loads(z.read(k + ".json"))

        cfg = get("frozen")
        assert all(get("DONE_%02d" % i)["stage"] == i for i in range(1, 6))
        assert {
            n[4:]: sha(z.read(n)) for n in names if n.startswith("src/") and n.endswith(".py")
        } == cfg["code"]
        dev = Path(corpus).read_bytes()
        assert (
            sha(dev)
            == cfg["sha256"]["dev-v1.1.json"]
            == "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
        )
        items = [
            (a["title"], q["id"], [normalize(u["text"]) for u in q["answers"]])
            for a in json.loads(dev)["data"]
            for p in a["paragraphs"]
            for q in p["qas"]
        ]
        random.Random(20261224).shuffle(items)
        assert len(items) == len({x[1] for x in items}) == 10570
        assert sha("".join(v[1] for v in items).encode()) == cfg["stats"]["test_order"]
        groups = [a[0] for a in items]
        assert len(set(groups)) == 48
        refs = [[(a, Counter(a)) for a in ans] for _, _, ans in items]
        nll, timing = get("nll"), get("time")
        table = get("summary")
        arms = cfg["primary_arms"] + cfg["secondary_arms"] + cfg["repeat_arms"]
        assert len(arms) == len(set(arms)) == 19 and set(arms) == set(nll) == set(table["scores"])
        medians = {}
        for arm, results in timing.items():
            assert len(results) == 12
            assert all(
                np.isfinite(row["decode_tps"]) and row["decode_tps"] > 0 and row["prefill_ms"] > 0
                for row in results
            )
            medians[arm] = {
                k: float(np.median([row[k] for row in results]))
                for k in ["decode_tps", "prefill_ms"]
            }
        full_speed = medians["full"]["decode_tps"]
        scores, subset, raw, allfiles = {}, {}, {}, set()
        for arm in arms:
            n = 2048 if arm in cfg["secondary_arms"] else 10570
            obs = []
            for j in range(0, n, 128):
                file = f"qa/{arm}/{j:06d}"
                allfiles.add(file + ".json")
                records = get(file)
                assert len(records) == min(128, n - j)
                for i, row in enumerate(records, j):
                    assert (row["title"], row["id"]) == items[i][:2]
                    assert 0 <= row["tokens"] <= 32 and row["capped"] == (row["tokens"] == 32)
                    t = row["prediction"]
                    f1, em = score(t, refs[i])
                    assert abs(row["f1"] - f1) < 1e-12 and row["em"] == em, (arm, i)
                    line = t.partition("\n")[0]
                    f1_1, em_1 = score(line, refs[i]) if t != line else (f1, em)
                    obs.append(
                        [f1, em, int(row["capped"]), row["tokens"], f1_1, em_1, int(t != line)]
                    )
            raw[arm] = v = np.asarray(obs, dtype=np.float64)
            assert len(nll[arm]) == 326 and np.isfinite(nll[arm]).all()
            tps = medians.get(arm, {}).get("decode_tps")
            for a, out in [(v, scores), (v[:2048], subset)]:
                f, e, hit, tok, one, em1, nl = a.mean(0)
                out[arm] = dict(
                    n=len(a),
                    f1=f * 100,
                    em=e * 100,
                    limit_rate=hit * 100,
                    avg_tokens=tok,
                    first_f1=one * 100,
                    first_em=em1 * 100,
                    newline_pct=nl * 100,
                    ppl=math.exp(np.mean(nll[arm])),
                    tok_s=tps,
                    speedup=tps / full_speed if tps else None,
                )
            for key, want in table["scores"][arm].items():
                actual = scores[arm][key]
                assert actual == want if want is None else abs(actual - want) < 1e-8, (
                    key,
                    actual,
                    want,
                )
        assert allfiles == {n for n in names if n.startswith("qa/")}
        total = sum(s["n"] for s in scores.values())
        assert total == 124132
        comparisons = {}
        for key, record in table["contrasts"].items():
            a, b = key.split("-minus-")
            comparisons[key] = {}
            for j, metric in enumerate(["f1", "em"]):
                diff = raw[a][:, j] - raw[b][:, j]
                stat = paired(diff, groups)
                ref = record[metric]
                assert abs(stat["delta"] - ref["delta_pp"]) < 1e-9 and np.allclose(
                    stat["ci95"], ref["ci95_pp"], atol=1e-8
                )
                assert stat["positive"] == ref["wins"] and stat["negative"] == ref["losses"]
                comparisons[key][metric] = stat
        # Exploratory paired diagnostic. Identical shuffled prefix in all arms.
        lines = {}
        for a, b in [
            ("svd64_k4", "skip_k4"),
            ("rrr64_k4", "skip_k4"),
            ("svd64", "skip"),
            ("rrr64", "skip"),
            ("svd64_k4", "full"),
            ("skip_k4", "full"),
            ("rrr64_k4", "full"),
            ("svd64_k4", "svd64"),
            ("rrr64", "svd64"),
            ("svd256", "svd64"),
            ("rrr256", "rrr64"),
        ]:
            d = raw[a][:2048] - raw[b][:2048]
            lines[a + "-minus-" + b] = dict(
                whole=paired(d[:, 0], groups),
                first=paired(d[:, 4], groups),
                gap_change=paired(d[:, 0] - d[:, 4], groups),
            )
        x, y = raw["rrr64"], raw["svd64"]
        cap = []
        for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            keep = (x[:, 2] == a) & (y[:, 2] == b)
            cap.append(
                dict(
                    rrr_capped=a,
                    svd_capped=b,
                    n=int(keep.sum()),
                    contribution=100 * float((x[keep, 0] - y[keep, 0]).sum() / len(x)),
                )
            )
        mask = get("mask")
        ranked = sorted(map(int, mask["scores"]), key=lambda i: (mask["scores"][str(i)], i))
        assert mask["removed"] == ranked[:8]
        train = {}
        for g in ["base", "small", "s1", "s2"]:
            stats = [get(f"fits/{g}_{i}")["stat"] for i in ranked[:8]]
            train[g] = {k: np.mean([v[k] for v in stats]) for k in stats[0] if k != "lambda"}
            for stat in stats:
                assert stat["rrr64"] <= stat["svd64"] + 1e-7
        local = get("local_transfer")["layer_relative_mse"]
        assert set(map(int, local)) == set(ranked[:8])
        means = {k: np.mean([v[k] for v in local.values()]) for k in ["rrr64", "svd64", "bias"]}
        events = [json.loads(v) for v in z.read("events.jsonl").splitlines()]
        assert sum(e["signal"] == "STAGE_DONE" for e in events) == 5
        elapsed = {}
        for k in cfg["primary_arms"]:
            stamps = [
                datetime.fromisoformat(e["time_utc"])
                for e in events
                if e["stage"] == "03"
                and e["task"].endswith(" " + k)
                and (e["signal"] == "TASK_START" or e.get("进度") == "10570/10570")
            ]
            # A resumed job can have several TASK_START events. A wall-clock
            # interval spanning a pause is not comparable to an uninterrupted run.
            elapsed[k] = int((stamps[1] - stamps[0]).total_seconds()) if len(stamps) == 2 else None
        if scores_file is not None:
            export_question_scores(items, raw, scores_file)
        return dict(
            model=cfg["model"],
            gpu=cfg["gpu"],
            primary=cfg["primary"],
            predictions=total,
            archive_sha256=sha(Path(src).read_bytes()),
            stages=5,
            elapsed=elapsed,
            scores=scores,
            subset=subset,
            local=local,
            local_means=means,
            training=train,
            mask=mask["removed"],
            contrasts=comparisons,
            timing=medians,
            elapsed_run_sec=round(
                (
                    datetime.fromisoformat(events[-1]["time_utc"])
                    - datetime.fromisoformat(events[0]["time_utc"])
                ).total_seconds()
            ),
            line_contrasts_2048=lines,
            cap_breakdown=cap,
            first_line_definition="Exploratory: keep everything preceding first LF on the stored stripped prediction. No decoding rerun.",
            note="PPL and fixed-workload throughput use their own workloads in both tables. Elapsed QA seconds are single log intervals, not latency benchmarks.",
        )


def export_question_scores(items, raw, path):
    """Share paired numerical observations without redistributing passages or predictions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = {g: i for i, g in enumerate(sorted({row[0] for row in items}))}
    with (
        path.open("wb") as binary,
        gzip.GzipFile(filename="", fileobj=binary, mode="wb", mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf8", newline="") as text,
    ):
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(
            [
                "arm",
                "question_index",
                "article_index",
                "f1",
                "em",
                "capped",
                "tokens",
                "first_f1",
                "first_em",
                "newline",
            ]
        )
        for arm, data in raw.items():
            for i, (f, e, cap, tok, first, em1, nl) in enumerate(data):
                writer.writerow(
                    [
                        arm,
                        i,
                        groups[items[i][0]],
                        float(f),
                        int(e),
                        int(cap),
                        int(tok),
                        float(first),
                        int(em1),
                        int(nl),
                    ]
                )


def export(result, out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    (out / "audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    for key in ["scores", "subset"]:
        with (out / (key + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["arm", *result[key]["full"].keys()])
            for arm, row in result[key].items():
                w.writerow([arm, *row.values()])


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Use Python without -O.")
    data = verify(
        sys.argv[1], sys.argv[2], scores_file=Path(sys.argv[3]) / "question_scores.csv.gz"
    )
    export(data, sys.argv[3])
    print(
        "Verified",
        data["predictions"],
        "predictions:",
        len(data["scores"]),
        "arms and",
        len(data["contrasts"]),
        "paired contrasts.",
    )
    print(data["local_means"], data["elapsed"])
    for k, v in list(data["line_contrasts_2048"].items())[:5]:
        print(k, [(p, round(t["delta"], 3), np.round(t["ci95"], 3).tolist()) for p, t in v.items()])
