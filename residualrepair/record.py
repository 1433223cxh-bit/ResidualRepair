"""Atomic stage records, time windows, run summaries and paired article bootstrap."""

import csv
import io
import json
import math
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def save(f, value):
    f = Path(f)
    f.parent.mkdir(exist_ok=True, parents=True)
    tmp = f.with_name(f.name + ".partial")
    tmp.write_text(
        json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    tmp.replace(f)


def read(f):
    return json.loads(Path(f).read_bytes())


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Pause(Exception):
    pass


class Run:
    def __init__(self, root, seconds, windows, deadline):
        self.root = Path(root).resolve()
        self.res = self.root / "results"
        self.res.mkdir(exist_ok=True, parents=True)
        self.t0 = self.start = time.monotonic()
        self.window = 0
        self.last = 0
        self.limit = seconds
        self.windows = windows
        self.deadline = datetime.fromisoformat(deadline).timestamp() if deadline else float("inf")
        self.stage = "00"
        self.step = "START"
        self.info = {}

    def signal(self, flag, **info):
        data = dict(
            time_utc=now(),
            signal=flag,
            stage=self.stage,
            task=self.step,
            invocation_hours=round((time.monotonic() - self.t0) / 3600, 4),
            **info,
        )
        save(self.root / "STATUS.json", data)
        with (self.root / "events.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
        print(
            f"[{flag}] 阶段 {self.stage} / {self.step}",
            " ".join(f"{k}={v}" for k, v in info.items()),
            flush=True,
        )

    def pack(self, name):
        target = self.root / (name + ".zip")
        tmp = target.with_suffix(".partial")
        files = sorted(
            f
            for f in self.res.rglob("*")
            if f.is_file() and f.suffix in (".csv", ".json", ".jsonl")
        )
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for f in files:
                z.write(f, f.relative_to(self.res).as_posix())
            for f in Path(__file__).parent.glob("*.py"):
                z.write(f, "src/" + f.name)
            for f in [self.root / "STATUS.json", self.root / "events.jsonl"]:
                if f.exists():
                    z.write(f, f.name)
        with zipfile.ZipFile(tmp) as z:
            assert z.testzip() is None
        tmp.replace(target)
        return target.name

    def check(self, j=None, n=None, force=False):
        t = time.monotonic()
        if (force or t - self.last >= 60) and j is not None:
            elapsed = t - self.batch_start if hasattr(self, "batch_start") else 0
            extra = {}
            if j > getattr(self, "initial", 0) and elapsed > 0:
                extra["本任务预计剩余分钟"] = round(elapsed * (n - j) / (j - self.initial) / 60, 1)
            self.signal("RUNNING", 进度=f"{j}/{n}", **extra)
            self.last = t
        if time.time() >= self.deadline:
            raise Pause("已到运行截止时间，保留当前进度")
        if t - self.start >= self.limit:
            self.window += 1
            file = self.pack("Repair_window_latest")
            self.signal("WINDOW_SAVED", 已完成时间段=self.window, 阶段状态="仍在进行", 文件=file)
            if self.windows and self.window >= self.windows:
                raise Pause("已完成设定的运行时间窗口")
            self.start = time.monotonic()

    def task(self, s, initial=0):
        self.step = s
        self.initial = initial
        self.batch_start = time.monotonic()
        self.last = self.batch_start
        self.signal("TASK_START", 已完成=initial)
        self.check()

    def phase(self, num, fn):
        self.stage = str(num).zfill(2)
        done = self.res / f"DONE_{self.stage}.json"
        name = f"Repair_stage_{self.stage}"
        if done.exists():
            if not (self.root / (name + ".zip")).exists():
                self.pack(name)
            self.signal("RESUMED", 说明="已有完整阶段，跳过")
            return
        self.task(fn.__name__)
        start = time.monotonic()
        fn()
        save(done, dict(end_utc=now(), stage=num, last_invocation_s=time.monotonic() - start))
        self.step = fn.__name__
        file = self.pack(name)
        self.signal("STAGE_DONE", 文件=file)

    def finish(self):
        self.step = "全部实验"
        file = self.pack("Repair_FINAL")
        self.signal("ALL_DONE", 结果文件=file)


def bootstrap(a, b, field, nboot=12000):
    assert len(a) == len(b) and all(
        x["id"] == y["id"] and x["title"] == y["title"] for x, y in zip(a, b)
    )
    ix = {x: i for i, x in enumerate(sorted({r["title"] for r in a}))}
    ids = [ix[x["title"]] for x in a]
    sizes = np.bincount(ids)
    diff = np.array([x[field] - y[field] for x, y in zip(a, b)])
    sums = np.bincount(ids, weights=diff)
    g = len(ix)
    counts = np.random.default_rng(701).multinomial(g, [1 / g] * g, size=nboot)
    draws = 100 * (counts @ sums) / (counts @ sizes)
    return dict(
        questions=len(a),
        articles=g,
        delta_pp=100 * float(diff.mean()),
        ci95_pp=np.quantile(draws, [0.025, 0.975]).tolist(),
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
    )


def summarize(res):
    rows = {}
    for f in sorted((res / "qa").glob("*/*.json")):
        rows.setdefault(f.parent.name, []).extend(read(f))
    wiki = read(res / "nll.json") if (res / "nll.json").exists() else {}
    timing = read(res / "time.json") if (res / "time.json").exists() else {}
    tps = {k: float(np.median([x["decode_tps"] for x in v])) for k, v in timing.items()}
    s = {}
    for k, v in rows.items():
        assert len({x["id"] for x in v}) == len(v)
        s[k] = dict(
            n=len(v),
            f1=100 * float(np.mean([x["f1"] for x in v])),
            em=100 * float(np.mean([x["em"] for x in v])),
            limit_rate=100 * float(np.mean([x["capped"] for x in v])),
            ppl=math.exp(np.mean(wiki[k])) if k in wiki else None,
            tok_s=tps.get(k),
            speedup=tps[k] / tps["full"] if k in tps and "full" in tps else None,
        )
    pairs = {}
    for a, b in [
        ("rrr64", "svd64"),
        ("svd64", "skip"),
        ("rrr64", "skip"),
        ("rrr64", "bias"),
        ("rrr64", "tail"),
        ("rrr64", "full"),
        ("svd64", "full"),
        ("rrr16", "svd16"),
        ("rrr256", "svd256"),
        ("rrr64_k4", "svd64_k4"),
        ("rrr64_s1", "svd64_s1"),
        ("rrr64_s2", "svd64_s2"),
        ("rrr64_small", "svd64_small"),
    ]:
        if a in rows and b in rows:
            pairs[a + "-minus-" + b] = {
                key: bootstrap(rows[a], rows[b], key) for key in ["f1", "em"]
            }
    save(
        res / "summary.json",
        dict(
            scores=s,
            contrasts=pairs,
            primary="rrr64-minus-svd64 / f1",
            unit="SQuAD article cluster, paired percentile 95%, conditional on fixed calibration and checkpoint",
        ),
    )
    if s:
        buf = io.StringIO()
        cw = csv.DictWriter(buf, fieldnames=["arm", *next(iter(s.values())).keys()])
        cw.writeheader()
        for k, v in s.items():
            cw.writerow(dict(arm=k, **v))
        (res / "scores.csv").write_text(buf.getvalue(), encoding="utf-8-sig")
        print("方法 | 题数 | F1 | EM | 触顶% | PPL | token/s", flush=True)
        for k, v in s.items():
            print(
                k,
                *[round(x, 3) if x is not None else "-" for x in list(v.values())[:-1]],
                sep=" | ",
                flush=True,
            )
        if "rrr64-minus-svd64" in pairs:
            print("主比较", pairs["rrr64-minus-svd64"]["f1"], flush=True)
