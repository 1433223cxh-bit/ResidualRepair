"""Reconstruct padded greedy decode loop work from recorded lengths and original prompts.
Usage: python tools/replay_batches.py Repair_FINAL.zip dev-v1.1.json tokenizer.json batch_work.json
Uses the pinned Mistral v0.3 single-turn template. No model weights required.
"""

import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path
from statistics import mean

from tokenizers import Tokenizer


def reconstruct(archive, dev, vocab):
    with zipfile.ZipFile(archive) as z:
        cfg = json.loads(z.read("frozen.json"))
        assert (
            cfg["batch"] == 12
            and cfg["max_new_tokens"] == 32
            and b"BATCH_RETRY" not in z.read("events.jsonl")
        )
        for p, n in [(dev, "dev-v1.1.json"), (vocab, "tokenizer.json")]:
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == cfg["sha256"][n]
        tk = Tokenizer.from_file(str(vocab))
        rows = []
        for a in json.loads(Path(dev).read_bytes())["data"]:
            for p in a["paragraphs"]:
                for q in p["qas"]:
                    msg = (
                        "Read the passage. Answer the question by copying the shortest exact answer span from the passage. "
                        "Return only that span, without explaining.\n\nPassage: "
                        + p["context"]
                        + "\n\nQuestion: "
                        + q["question"]
                    )
                    rows.append((q["id"], "<s>[INST] " + msg + "[/INST]"))
        random.Random(20261224).shuffle(rows)
        ids, strings = zip(*rows)
        lengths = []
        for i in range(0, len(strings), 128):
            lengths.extend(
                len(t.ids)
                for t in tk.encode_batch(list(strings[i : i + 128]), add_special_tokens=False)
            )
        assert hashlib.sha256("".join(ids).encode()).hexdigest() == cfg["stats"]["test_order"]
        assert (
            sum(lengths) == cfg["stats"]["prompt_tokens"]
            and max(lengths) == cfg["stats"]["max_prompt"]
        )
        results = {}
        for key in cfg["primary_arms"] + cfg["secondary_arms"] + cfg["repeat_arms"]:
            counts = []
            for f in sorted(
                n for n in z.namelist() if n.startswith("qa/" + key + "/") and n.endswith(".json")
            ):
                offset = int(Path(f).stem)
                predictions = json.loads(z.read(f))
                assert [x["id"] for x in predictions] == list(
                    ids[offset : offset + len(predictions)]
                )
                indices = sorted(range(len(predictions)), key=lambda j: lengths[offset + j])
                for j in range(0, len(indices), 12):
                    step_counts = [
                        predictions[i]["tokens"] + int(not predictions[i]["capped"])
                        for i in indices[j : j + 12]
                    ]
                    counts.append(max(step_counts))
            results[key] = dict(
                batches=len(counts),
                avg_steps=mean(counts),
                hit_32_pct=100 * counts.count(32) / len(counts),
                decode_forwards=sum(counts) - len(counts),
            )
        return results


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Do not disable assertions.")
    result = reconstruct(*sys.argv[1:4])
    Path(sys.argv[4]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    for k in ("full", "svd64", "rrr64", "skip_k4", "svd64_k4"):
        print(k, result[k])
