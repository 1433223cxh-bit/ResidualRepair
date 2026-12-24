"""Offline integration test. Never uses downloadable or production checkpoints."""

import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from transformers import MistralConfig, MistralForCausalLM

from residualrepair.experiment import Study
from residualrepair.record import Pause, Run, read


@torch.inference_mode()
def run_checks():
    torch.manual_seed(733)
    torch.set_num_threads(2)
    m = MistralForCausalLM(
        MistralConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            sliding_window=None,
        )
    ).eval()
    seq = torch.randint(3, 125, (20, 19)).tolist()
    q = [
        dict(id=str(i), title="doc" + str(i // 3), ids=x[: 8 + i % 4], answers=["test"])
        for i, x in enumerate(seq[:9])
    ]
    data = (seq, [seq, seq[::-1], seq[1:]], q[:3], q, seq[:5], {})
    tk = SimpleNamespace(decode=lambda s, **kw: str(s), eos_token_id=2, pad_token_id=2)
    with TemporaryDirectory() as root:

        def study(seconds=200, windows=0):
            return Study(Run(root, seconds, windows, ""), m, tk, data, 3, mini=True)

        try:
            study(0.00001, 1).execute()
        except Pause:
            pass
        else:
            raise AssertionError("did not pause")
        study().execute(2)
        assert read(Path(root) / "STATUS.json")["signal"] == "PLANNED_STOP"
        work = study()
        work.execute()
        res = Path(root) / "results"
        assert read(Path(root) / "STATUS.json")["signal"] == "ALL_DONE"
        with zipfile.ZipFile(Path(root) / "Repair_FINAL.zip") as z:
            assert z.testzip() is None
            assert {"src/experiment.py", "src/repair.py", "summary.json", "scores.csv"} <= set(
                z.namelist()
            )
            assert not any(name.endswith(".html") for name in z.namelist())
        s = read(res / "summary.json")
        study().execute()
        assert read(res / "summary.json") == s
        assert len(s["scores"]) == 19 and len(s["contrasts"]) == 13
        print("PASS all phases, pause, resume, scores, zip, idempotence")


class PipelineTests(unittest.TestCase):
    def test_pipeline(self):
        run_checks()


if __name__ == "__main__":
    unittest.main()
