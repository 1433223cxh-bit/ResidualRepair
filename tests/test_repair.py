"""Offline test. Uses a small randomly initialized Mistral and no pretrained weights."""

import math
import unittest
from types import SimpleNamespace

import torch
from transformers import MistralConfig, MistralForCausalLM

from residualrepair.inputs import metric
from residualrepair.repair import (
    accumulate,
    apply,
    bench,
    chain,
    compact,
    generate,
    nll,
    solve,
)


@torch.inference_mode()
def run_checks():
    torch.manual_seed(4321)
    torch.set_num_threads(2)
    d = 32
    x = torch.randn(500, d, dtype=torch.double) * torch.linspace(0.05, 1.0, d)
    y = x @ torch.randn(d, d, dtype=torch.double) + 0.1 * torch.randn_like(x) + 1.0
    X = torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype)], 1)
    res, log = solve(X.T @ X, X.T @ y, (y * y).sum(), [4, 8, 32])
    for k, (p, q, b) in res.items():
        w = p.double() @ q.double()
        cost = (
            ((x @ w + b - y) ** 2).sum() + log["lambda"] * ((w * w).sum() + (b * b).sum())
        ) / y.square().sum()
        assert abs(float(cost) - log[k if k != "bias" else "bias_obj"]) < 1e-5
    assert log["rrr4"] < log["svd4"] and abs(log["rrr32"] - log["dense_obj"]) < 1e-9
    p, q = res["rrr4"], res["svd8"]
    torch.testing.assert_close(
        apply(x.float(), chain(p, q)), apply(apply(x.float(), p), q), rtol=1e-4, atol=3e-5
    )
    cfg = MistralConfig(
        vocab_size=128,
        hidden_size=d,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=None,
    )
    cfg._attn_implementation = "sdpa"
    m = MistralForCausalLM(cfg).eval()
    inputs = torch.randint(3, 125, (12, 20))
    orig = m(inputs, use_cache=False).logits
    ranks = [4, 8]
    bi = accumulate(m, inputs.tolist(), list(range(6)), 4, True)
    assert len(bi) == 6
    for mask in [[1, 2], [0, 3, 5], [3, 4, 5]]:
        st = accumulate(m, inputs.tolist(), mask, 3)
        patches = {i: solve(*st[i], ranks)[0]["rrr4"] for i in mask}
        with compact(m, mask, patches, False):
            raw = m(inputs, use_cache=False).logits
        with compact(m, mask, patches):
            now = m(inputs, use_cache=False).logits
            torch.testing.assert_close(raw, now, atol=1e-5, rtol=1e-4)
            out = m(inputs[:, :-1], use_cache=True, logits_to_keep=1)
            logits = m(inputs[:, -1:], past_key_values=out.past_key_values, use_cache=True).logits
            torch.testing.assert_close(now[:, -1:], logits, atol=1e-5, rtol=1e-4)
            assert all(math.isfinite(v) for v in nll(m, inputs.tolist()))
            tk = SimpleNamespace(decode=lambda s, **kw: str(s), eos_token_id=2, pad_token_id=2)
            seq = [inputs[0, :5].tolist(), inputs[2, :8].tolist()]
            assert generate(m, tk, seq, 7) == sum([generate(m, tk, [s], 7) for s in seq], [])
            assert bench(m, seq[0], 4)["decode_tps"] > 0
        assert torch.equal(m(inputs, use_cache=False).logits, orig)
    assert metric("The quick fox.", ["quick fox"]) == [1, 1.0]
    print(
        "PASS | objective, rank, fusion, layer 0 and tail, KV cache, left padding, NLL, restoration, QA"
    )


class RepairTests(unittest.TestCase):
    def test_repair(self):
        run_checks()


if __name__ == "__main__":
    unittest.main()
