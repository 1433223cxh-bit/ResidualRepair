"""Compare low-rank residual corrections with a frozen Mistral backbone."""

import argparse
import gc
import math
import os
import platform
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from .inputs import HASH, MODEL, digest, fetch, metric, prepare, read_tokenizer
from .record import Pause, Run, read, save, summarize
from .repair import accumulate, bench, compact, generate, nll, solve

PRIMARY = ["full", "skip", "svd64", "rrr64", "bias", "tail"]
ABLATIONS = [
    "svd16",
    "rrr16",
    "svd256",
    "rrr256",
    "svd64_k4",
    "rrr64_k4",
    "skip_k4",
    "svd64_small",
    "rrr64_small",
]
REPEATS = ["svd64_s1", "rrr64_s1", "svd64_s2", "rrr64_s2"]


def adaptive(run, fn, b):
    while True:
        try:
            return fn(b)
        except torch.cuda.OutOfMemoryError:
            if b == 1:
                raise
        b = max(1, b // 2)
        gc.collect()
        torch.cuda.empty_cache()
        run.signal("BATCH_RETRY", 新批量=b)


def chunks(rows, b, fn):
    out = []
    for j in range(0, len(rows), b):
        out.extend(fn(rows[j : j + b]))
    return out


class Study:
    def __init__(self, run, m, tk, data, batch, mini=False):
        self.run, self.res, self.m, self.tk, self.bs = run, run.res, m, tk, batch
        self.design, self.sets, self.pilot, self.test, self.wiki, self.stats = data
        self.weights = run.root / "patches"
        self.weights.mkdir(exist_ok=True)
        self.n = len(m.model.layers)
        self.small = mini
        self.k = 2 if mini else 8
        self.ranks = [2, 4, 8] if mini else [16, 64, 256]
        self.tile = 4 if mini else 128
        self.limit = 5 if mini else 32
        self.order = []
        self.timings = {}

    def selection(self):
        f = self.res / "mask.json"
        if not f.exists():
            self.run.task("BI · 完整模型逐层测量")
            bi = adaptive(
                self.run,
                lambda b: accumulate(
                    self.m, self.design, list(range(self.n)), b, True, self.run.check
                ),
                min(8, self.bs),
            )
            order = sorted(bi, key=lambda i: (bi[i], i))
            save(
                f,
                dict(
                    scores=bi,
                    order=order,
                    removed=order[: self.k],
                    tail=list(range(self.n - self.k, self.n)),
                ),
            )
        self.order = read(f)["order"]
        assert sorted(self.order) == list(range(self.n))
        print("固定剪层", self.order[: self.k], flush=True)

    def fit(self, group, rows, allranks=False):
        indices = self.order[: self.k]
        jobs = [
            i
            for i in indices
            if not (self.weights / f"{group}_{i}.safetensors").exists()
            or not (self.res / "fits" / f"{group}_{i}.json").exists()
        ]
        if not jobs:
            return
        self.run.task(group + " · 流式累计校准统计量")
        st = adaptive(
            self.run,
            lambda b: accumulate(self.m, rows, jobs, b, False, self.run.check),
            min(self.bs, 4),
        )
        for i in jobs:
            self.run.task(f"{group} · 第 {i} 层闭式求解")
            params, log = solve(*st.pop(i), self.ranks if allranks else self.ranks[1:2])
            tensors = {}
            for k, weights in params.items():
                if self.small:
                    for j, r in enumerate(self.ranks):
                        k = k.replace(str(r), str([16, 64, 256][j])) if k.endswith(str(r)) else k
                for z, t in zip("pqb", weights):
                    if z != "b" and k != "bias":
                        tensors[k + "_" + z] = t.contiguous().clone()
            tensors["bias"] = params["bias"][2].contiguous().clone()
            target = self.weights / f"{group}_{i}.safetensors"
            tmp = target.with_suffix(".part")
            save_file(tensors, str(tmp))
            tmp.replace(target)
            save(
                self.res / "fits" / f"{group}_{i}.json",
                dict(sha256=digest(target), stat=log, blocks=len(rows)),
            )
            del params, tensors
        gc.collect()
        if self.m.device.type == "cuda":
            torch.cuda.empty_cache()

    def config(self, name):
        method, _, suffix = name.partition("_")
        if method == "full":
            return [], None
        if method == "tail":
            return list(range(self.n - self.k, self.n)), None
        idx = self.order[: self.k // 2 if suffix == "k4" else self.k]
        if method == "skip":
            return idx, None
        group = "base" if suffix in ("", "k4") else suffix
        weights = {}
        for i in idx:
            f = self.weights / f"{group}_{i}.safetensors"
            assert digest(f) == read(self.res / "fits" / f"{group}_{i}.json")["sha256"]
            data = load_file(str(f))
            b = data["bias"]
            weights[i] = (
                (b.new_empty((b.numel(), 0)), b.new_empty((0, b.numel())), b)
                if method == "bias"
                else (data[method + "_p"], data[method + "_q"], b)
            )
        return idx, weights

    def pilot_test(self, name):
        # Pilot is from reserved TRAIN articles, separate from model calibration and the final dev questions.
        self.run.task("预检 " + name)
        m = self.m
        with compact(m, *self.config(name)):
            ids = torch.tensor([self.design[0][:32]], device=m.device)
            ref = m(ids, use_cache=False, logits_to_keep=1).logits.float()
            cache = m(ids[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
            got = m(ids[:, -1:], past_key_values=cache, use_cache=True).logits.float()
            cos = float(torch.nn.functional.cosine_similarity(got, ref, dim=-1).min())
            if not cos > 0.97:
                raise RuntimeError(f"{name} KV 自检失败 {cos}")
            samples = sorted(self.pilot, key=lambda q: len(q["ids"]))
            t = time.monotonic()
            out = adaptive(
                self.run,
                lambda b: chunks(
                    samples, b, lambda rs: generate(m, self.tk, [q["ids"] for q in rs], self.limit)
                ),
                self.bs,
            )
            f1 = float(
                np.mean([metric(x[0], q["answers"])[1] for x, q in zip(out, samples, strict=True)])
            )
            secs = time.monotonic() - t
            print(
                f"[PILOT] {name} KV cos={cos:.5f} 训练预检 F1={100 * f1:.2f} 约 {len(samples) / secs:.1f} 题/秒",
                flush=True,
            )
            return dict(
                kv_cos=cos, f1=f1, seconds=secs, n=len(samples), capped=sum(x[2] for x in out)
            )

    def setup(self):
        self.fit("base", self.sets[0], True)
        self.check_transfer()
        f = self.res / "pilot.json"
        p = read(f) if f.exists() else {}
        for key in PRIMARY:
            if key not in p:
                p[key] = self.pilot_test(key)
                save(f, p)
        # Technical guard against broken tokenizer/prompts or unsupported model.
        # No run is stopped because one repair does worse than the other.
        if not self.small and p["full"]["f1"] < 0.15:
            raise RuntimeError("完整模型在 256 道训练预检题上 F1 低于 15%，预检未通过。")
        predicted = sum(v["seconds"] / v["n"] for v in p.values()) * len(self.test) / 3600
        print(
            f"主问答阶段预计约 {predicted:.2f} 小时，按预检吞吐估算。长输出和分批会影响实耗。",
            flush=True,
        )
        work = len(self.test) * (len(PRIMARY) + len(REPEATS)) + min(len(self.test), 2048) * len(
            ABLATIONS
        )
        print(
            f"全部 {work:,} 次正式问答粗估 {predicted * work / (len(PRIMARY) * len(self.test)):.2f} 小时，另计 PPL、拟合与测速。",
            flush=True,
        )

    def check_transfer(self):
        # Compare predictions on *intact* inputs in disjoint train articles.
        # This separates the local fit from the error accumulated down the network.
        dest = self.res / "local_transfer.json"
        if dest.exists():
            return
        self.run.task("独立训练篇章 · 修复误差")
        methods = ["bias", "svd64", "rrr64"]
        pairs = {k: self.config(k)[1] for k in methods}
        idx = self.order[: self.k]
        samples = []
        for q in self.pilot:
            samples.extend(q["ids"])
        width = 16 if self.small else 256
        rows = [samples[i : i + width] for i in range(0, len(samples) - width + 1, width)][:128]
        assert rows

        def measure(b):
            sums = {i: torch.zeros(4, dtype=torch.float64, device=self.m.device) for i in idx}
            hooks = []
            try:
                for i in idx:
                    abcs = [tuple(w.to(self.m.device) for w in pairs[k][i]) for k in methods]

                    def compare(layer, args, out, i=i, abcs=abcs):
                        x = args[0].float()
                        y = out.float() - x
                        sums[i][0] += y.square().sum()
                        for j, (P, Q, B) in enumerate(abcs, 1):
                            pred = (x @ P) @ Q + B if P.numel() else B
                            sums[i][j] += (pred - y).square().sum()

                    hooks.append(self.m.model.layers[i].register_forward_hook(compare))
                for j in range(0, len(rows), b):
                    self.m.model(
                        input_ids=torch.tensor(rows[j : j + b], device=self.m.device),
                        use_cache=False,
                    )
            finally:
                for h in hooks:
                    h.remove()
            return {i: dict(zip(methods, (sums[i][1:] / sums[i][0]).tolist())) for i in idx}

        save(
            dest,
            dict(
                tokens=len(rows) * width,
                layer_relative_mse=adaptive(self.run, measure, min(self.bs, 4)),
            ),
        )

    def ppl(self, arms):
        dest = self.res / "nll.json"
        result = read(dest) if dest.exists() else {}
        for name in arms:
            start = len(result.get(name, []))
            if start == len(self.wiki):
                continue
            self.run.task("WikiText " + name, start)
            with compact(self.m, *self.config(name)):
                for j in range(start, len(self.wiki), 16):
                    rows = self.wiki[j : j + 16]
                    vals = adaptive(
                        self.run,
                        lambda b: chunks(rows, b, lambda xx: nll(self.m, xx)),
                        min(3, self.bs),
                    )
                    assert np.isfinite(vals).all()
                    result.setdefault(name, []).extend(vals)
                    save(dest, result)
                    self.run.check(j + len(rows), len(self.wiki))
            print("PPL", name, round(math.exp(np.mean(result[name])), 3), flush=True)

    def latency(self):
        # Run interleaved fixed-workload warmups and paired trials. Timing excludes loading adapters.
        dest = self.res / "time.json"
        if dest.exists():
            return
        seq = self.design[0][:256]
        self.run.task("KV 推理测速")
        arms = PRIMARY + ["rrr64_unmerged", "svd64_unmerged"]
        times = {a: [] for a in arms}
        configs = {a: self.config(a.removesuffix("_unmerged")) for a in arms}
        rounds = 3 if self.small else 14
        for j in range(rounds):
            order = arms.copy()
            random.Random(432 + j).shuffle(order)
            for key in order:
                idx, patch = configs[key]
                with compact(self.m, idx, patch, merge=not key.endswith("_unmerged")):
                    # First pass warms the just-constructed cache and the patch kernels.
                    bench(self.m, seq, 2)
                    val = bench(self.m, seq, 4 if self.small else 64)
                if j >= 2:
                    times[key].append(val)
            self.run.check(j + 1, rounds)
        save(dest, times)

    def qa(self, arms, count):
        sample = self.test[:count]
        for name in arms:
            folder = self.res / "qa" / name
            folder.mkdir(parents=True, exist_ok=True)
            tasks = []
            for j in range(0, len(sample), self.tile):
                path = folder / f"{j:06d}.json"
                seq = sample[j : j + self.tile]
                if path.exists():
                    assert [x["id"] for x in read(path)] == [x["id"] for x in seq]
                else:
                    tasks.append((j, seq, path))
            if not tasks:
                continue
            self.run.task(f"生成问答 {name}", tasks[0][0])
            with compact(self.m, *self.config(name)):

                def infer(group):
                    ans = generate(self.m, self.tk, [q["ids"] for q in group], self.limit)
                    rows = []
                    for q, (out, length, capped) in zip(group, ans, strict=True):
                        em, f1 = metric(out, q["answers"])
                        rows.append(
                            dict(
                                id=q["id"],
                                title=q["title"],
                                prediction=out,
                                em=em,
                                f1=f1,
                                tokens=length,
                                capped=capped,
                            )
                        )
                    return rows

                for j, seq, path in tasks:
                    items = sorted(seq, key=lambda q: len(q["ids"]))
                    rows = adaptive(self.run, lambda b: chunks(items, b, infer), self.bs)
                    lookup = {row["id"]: row for row in rows}
                    save(path, [lookup[q["id"]] for q in seq])
                    self.run.check(j + len(seq), len(sample), j + len(seq) == len(sample))
            print(f"[ARM_DONE] {name} 完成 {len(sample)} 道", flush=True)
        summarize(self.res)

    def speed_and_language(self):
        self.ppl(PRIMARY)
        self.latency()

    def main_qa(self):
        self.qa(PRIMARY, len(self.test))

    def rank_and_budget(self):
        self.fit("small", self.sets[0][:32])
        self.ppl(ABLATIONS)
        self.qa(ABLATIONS, min(len(self.test), 2048))

    def new_calibration(self):
        for i in (1, 2):
            self.fit(f"s{i}", self.sets[i])
        self.ppl(REPEATS)
        self.qa(REPEATS, len(self.test))

    def execute(self, until=5):
        self.selection()
        stages = [
            self.setup,
            self.speed_and_language,
            self.main_qa,
            self.rank_and_budget,
            self.new_calibration,
        ]
        for i, fn in enumerate(stages[:until], 1):
            self.run.phase(i, fn)
        if until < 5:
            self.run.signal("PLANNED_STOP", 完成阶段=until)
            return
        summarize(self.res)
        summary = read(self.res / "summary.json")
        assert set(summary["scores"]) == set(PRIMARY + ABLATIONS + REPEATS)
        for k, v in summary["scores"].items():
            assert v["n"] == (min(2048, len(self.test)) if k in ABLATIONS else len(self.test))
            assert v["ppl"] is not None
        self.run.finish()


@torch.inference_mode()
def real(run, args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("实验需要支持 BF16 的 CUDA 设备。")
    if transformers.__version__ != "4.57.3":
        raise RuntimeError("依赖版本不匹配，要求 transformers 4.57.3")
    torch.manual_seed(3407)
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    run.task("公开数据及权重完整性校验")
    folder = run.root / "cache"
    model_dir = fetch(folder, args.model)
    tk = read_tokenizer(model_dir)
    data = prepare(folder, tk)
    assert (
        data[-1]["test_order"] == "a4004b9cf2b0385e768a82d87287e030b4a19b801ad24c3a4d937118d141fe4c"
    )
    freeze = dict(
        model=MODEL,
        sha256=HASH,
        stats=data[-1],
        primary="BI8 RRR64 minus SVD64 SQuAD dev article-paired token F1",
        seed=3407,
        lambda_relative=0.001,
        max_new_tokens=32,
        tf32=False,
        ranks=[16, 64, 256],
        primary_arms=PRIMARY,
        secondary_arms=ABLATIONS,
        repeat_arms=REPEATS,
        code={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        torch=torch.__version__,
        transformers=transformers.__version__,
        batch=args.batch,
        gpu=torch.cuda.get_device_name(0),
        dtype="bfloat16",
        python=platform.python_version(),
    )
    frozen = run.res / "frozen.json"
    if frozen.exists() and read(frozen) != freeze:
        raise RuntimeError("当前运行目录内的配置或源码版本与本次实验不匹配。")
    save(frozen, freeze)
    run.task("Mistral BF16 权重加载")
    model = (
        AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=False,
        )
        .eval()
        .to("cuda")
    )
    assert model.config.hidden_size == 4096 and len(model.model.layers) == 32
    print(
        "已加载",
        sum(p.numel() for p in model.parameters()),
        "参数",
        torch.cuda.memory_allocated() / 2**30,
        "GiB",
        flush=True,
    )
    Study(run, model, tk, data, args.batch).execute(args.until)


def main():
    p = argparse.ArgumentParser(description="Mistral-7B residual repair on SQuAD and WikiText-2")
    p.add_argument("--root", default="RepairRun")
    p.add_argument("--model", default="")
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--until", type=int, choices=range(1, 6), default=5)
    p.add_argument("--hours", type=float, default=6, help="Checkpoint interval in hours")
    p.add_argument(
        "--windows",
        type=int,
        default=0,
        help="Number of time windows per invocation (0 = unlimited)",
    )
    p.add_argument("--deadline", default="", help="Optional ISO 8601 timestamp with UTC offset")
    a = p.parse_args()
    assert a.hours > 0 and a.windows >= 0 and a.batch >= 1
    if sys.platform != "linux":
        raise RuntimeError("The GPU experiment requires Linux and CUDA.")
    import fcntl

    r = Run(a.root, 3600 * a.hours, a.windows, a.deadline)
    with (r.root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("当前目录已有活动进程，状态记录见 STATUS.json。")
        try:
            real(r, a)
        except Pause as e:
            r.signal("PAUSED", 原因=str(e))
            r.pack("Repair_partial")
        except Exception as e:
            save(
                r.root / "ERROR.json",
                dict(
                    task=r.step, stage=r.stage, error=str(e), trace=traceback.format_exc()[-4000:]
                ),
            )
            r.signal("FAILED", 错误=type(e).__name__)
            raise


if __name__ == "__main__":
    main()
