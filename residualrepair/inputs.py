"""Pinned, resumable data and checkpoint downloads. No remote model code."""

import hashlib
import json
import random
import re
import string
import time
import urllib.request
from collections import Counter
from pathlib import Path

MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
HASH = {
    "dev-v1.1.json": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
    "train-v1.1.json": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
    "wikitest.parquet": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    "config.json": "affafc6478ec0fd07a32f0ca57aa2fc57743f4d17d6730f86a96ac24d1507f99",
    "tokenizer_config.json": "0533dec9cfe319163801b6618d0f3ec9cfa126b6288e3df5deca6e32acb09cd2",
    "tokenizer.json": "e553af6fff7d7ad76e830608b218c5c0b0822998d5a1a96099a74cd3c1cb1a49",
    "model.safetensors.index.json": "e489ba553b87cde188d921b1a8283c2e0b9d33d635b88147d96ff0fcd6250016",
    "model-00001-of-00003.safetensors": "ce6fb6f6f4d0183f4813cbf4ece24109da629a08d4210da46f77e1d8b0bd5c19",
    "model-00002-of-00003.safetensors": "8c0e72f148366b6a3709e002a98706a33d31aec8515090c856c95b2044f92ae0",
    "model-00003-of-00003.safetensors": "905dd405363e43d95779c1c1155a2dbfd36155914ae95dbd934e12e490cfb4ca",
}


def digest(f):
    h = hashlib.sha256()
    with Path(f).open("rb") as inp:
        for b in iter(lambda: inp.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sources(name):
    if name.endswith("v1.1.json"):
        return [
            base + name
            for base in [
                "https://rajpurkar.github.io/SQuAD-explorer/dataset/",
                "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/",
                "https://cdn.jsdelivr.net/gh/rajpurkar/SQuAD-explorer@master/dataset/",
            ]
        ]
    hf = ["https://huggingface.co/", "https://hf-mirror.com/"]
    if name == "wikitest.parquet":
        return [
            h
            + "datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"
            for h in hf
        ]
    return ["https://modelscope.cn/models/" + MODEL + "/resolve/master/" + name] + [
        h + MODEL + "/resolve/main/" + name for h in hf
    ]


def obtain(path):
    name = path.name
    if path.exists():
        if digest(path) == HASH[name]:
            return
        raise ValueError(f"{path} 的 SHA-256 与实验配置不匹配。")
    partial = path.with_suffix(path.suffix + ".part")
    print("下载并校验", name, flush=True)
    for url in sources(name) * 2:
        try:
            n = partial.stat().st_size if partial.exists() else 0
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "ResidualRepair/1.0", "Range": f"bytes={n}-"}
                if n
                else {"User-Agent": "ResidualRepair/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status == 206:
                    if not resp.headers.get("Content-Range", "").startswith(
                        "bytes " + str(n) + "-"
                    ):
                        raise ValueError("Range mismatch")
                elif resp.status == 200:
                    n = 0
                else:
                    raise ValueError(resp.status)
                now = time.monotonic()
                with partial.open("ab" if n else "wb") as f:
                    while block := resp.read(2 << 20):
                        f.write(block)
                        if time.monotonic() - now > 30:
                            print(name, round(f.tell() / 2**20), "MiB", flush=True)
                            now = time.monotonic()
            if digest(partial) != HASH[name]:
                partial.write_bytes(b"")
                raise ValueError("SHA-256 mismatch")
            partial.replace(path)
            return
        except Exception as e:
            if getattr(e, "code", 0) == 416 and partial.exists():
                partial.write_bytes(b"")
            print("换源", url.split("/")[2], type(e).__name__, str(e)[:65], flush=True)
    raise IOError("下载未成功，可将原文件放到 " + str(path) + " 后重跑。来源 " + sources(name)[0])


def fetch(folder, local=""):
    folder.mkdir(exist_ok=True, parents=True)
    model = Path(local).resolve() if local else folder / "mistral"
    if not local:
        model.mkdir(exist_ok=True)
    for name in HASH:
        data = name.endswith("v1.1.json") or name == "wikitest.parquet"
        target = (folder if data else model) / name
        if local and not data:
            if not target.exists() or digest(target) != HASH[name]:
                raise ValueError("本地模型缺文件或版本不同 " + str(target))
        else:
            obtain(target)
    return model


def read_tokenizer(p):
    from transformers import PreTrainedTokenizerFast

    cfg = json.loads((p / "tokenizer_config.json").read_bytes())
    tk = PreTrainedTokenizerFast(
        tokenizer_file=str(p / "tokenizer.json"),
        bos_token="<s>",
        eos_token="</s>",
        pad_token="</s>",
        unk_token="<unk>",
        chat_template=cfg["chat_template"],
        padding_side="left",
    )
    assert len(tk) == 32768 and tk.apply_chat_template(
        [dict(role="user", content="Hi")], tokenize=True
    ) == [1, 3, 16127, 4]
    return tk


def encode_question(tk, p, q):
    msg = (
        "Read the passage. Answer the question by copying the shortest exact answer span from the passage. "
        "Return only that span, without explaining.\n\nPassage: " + p + "\n\nQuestion: " + q
    )
    return tk.apply_chat_template(
        [dict(role="user", content=msg)], tokenize=True, add_generation_prompt=True
    )


def prepare(folder, tk):
    import pyarrow.parquet as pq

    def data(s):
        return json.loads((folder / (s + "-v1.1.json")).read_bytes())["data"]

    train, test = data("train"), data("dev")
    assert len(train) == 442 and len(test) == 48
    assert not ({a["title"] for a in train} & {a["title"] for a in test})
    random.Random(73).shuffle(train)
    excluded = {p["context"].strip() for a in test for p in a["paragraphs"]}

    def blocks(articles, n, width):
        paragraphs = list(
            dict.fromkeys(
                p["context"].strip()
                for a in articles
                for p in a["paragraphs"]
                if p["context"].strip() not in excluded
            )
        )
        random.Random(96).shuffle(paragraphs)
        ids = []
        for i in range(0, len(paragraphs), 100):
            for seq in tk(paragraphs[i : i + 100], add_special_tokens=False)["input_ids"]:
                ids.extend(seq + [2])
            if len(ids) > n * (width - 1):
                break
        assert len(ids) >= n * (width - 1)
        return [[1] + ids[j : j + width - 1] for j in range(0, n * (width - 1), width - 1)]

    def qa(articles):
        for a in articles:
            for p in a["paragraphs"]:
                for q in p["qas"]:
                    yield dict(
                        title=a["title"],
                        id=q["id"],
                        ids=encode_question(tk, p["context"], q["question"]),
                        answers=[v["text"] for v in q["answers"]],
                    )

    design = blocks(train[:180], 2000, 256)
    sets = [blocks(train[180 + 70 * i : 250 + 70 * i], 256, 512) for i in range(3)]
    pilot = []
    for a in train[390:]:
        ps = list(qa([a]))
        random.Random(168).shuffle(ps)
        pilot += ps[:5]
    assert len(pilot) >= 256
    public = list(qa(test))
    assert len({q["id"] for q in public}) == len(public) == 10570
    random.Random(20261224).shuffle(public)
    wiki = "\n\n".join(pq.read_table(folder / "wikitest.parquet")["text"].to_pylist())
    wiki = tk.encode(wiki, add_special_tokens=False)
    # No token is silently dropped except the last partial 1024-token block.
    w = [wiki[i : i + 1024] for i in range(0, len(wiki) - 1023, 1024)]
    assert len(w) > 100
    sizes = [len(x["ids"]) for x in public]
    stats = dict(
        qa=len(public),
        articles=len(test),
        prompt_tokens=sum(sizes),
        max_prompt=max(sizes),
        wiki_blocks=len(w),
        wiki_scored_tokens=len(w) * 1023,
        bi_tokens=512000,
        fit_tokens_per_split=131072,
        test_order=hashlib.sha256("".join(q["id"] for q in public).encode()).hexdigest(),
    )
    print("已核验输入", stats, flush=True)
    return design, sets, pilot[:256], public, w, stats


def normalize(x):
    x = x.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", x).split())


def metric(out, answers):
    x = normalize(out)

    def scores(y):
        y = normalize(y)
        n = sum((Counter(x.split()) & Counter(y.split())).values())
        return int(x == y), 2 * n / (len(x.split()) + len(y.split())) if n else 0.0

    return [max(v) for v in zip(*(scores(y) for y in answers))]
