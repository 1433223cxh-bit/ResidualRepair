"""Mistral residual repair: dense ridge, weight SVD and reduced-rank ridge with identical bias."""

import math
import time
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn


def solve(xx, xy, yy, ranks, relative=0.001):
    # Sufficient statistics include the appended constant column.
    # Solve in double precision on host. Never form an explicit inverse.
    g = xx.cpu().double()
    g = (g + g.T) * 0.5
    c = xy.cpu().double()
    lam = relative * g[:-1, :-1].diagonal().mean().item()
    g.diagonal().add_(lam)
    full = torch.cholesky_solve(c, torch.linalg.cholesky(g))
    a, b = full[:-1], full[-1]
    scale = float(yy)
    assert scale > 0 and lam > 0
    ga = g[:-1, :-1] @ a
    loss0 = scale - (full * c).sum().item()
    result = {"bias": (a[:, :0].float(), a[:0].float(), b.float().clone())}
    log = {
        "lambda": lam,
        "dense_obj": loss0 / scale,
        "bias_obj": (loss0 + (ga * a).sum().item()) / scale,
    }
    for method, m in [("svd", a.T @ a), ("rrr", a.T @ ga)]:
        _, v = torch.linalg.eigh((m + m.T) * 0.5)
        top = v[:, -max(ranks) :].flip(1).contiguous()
        for r in ranks:
            q = top[:, :r]
            p = a @ q
            # f(A_r,b*) - f(A*,b*) = ||L^T(A_r-A*)||_F^2 for LL^T=G.
            loss = loss0 + (ga * a).sum().item() - ((ga @ q) * p).sum().item()
            name = method + str(r)
            result[name] = (p.float().contiguous(), q.T.float().contiguous(), b.float().clone())
            log[name] = loss / scale
    assert all(math.isfinite(t) and t >= -1e-6 for t in log.values())
    for r in ranks:
        assert log["rrr" + str(r)] <= log["svd" + str(r)] + 1e-7
    return result, log


def chain(a, b):
    # (x + xPQ + c) followed by (y + yUV + d), exactly in real arithmetic.
    p, q, c = a
    u, v, d = b
    return torch.cat([p, u + p @ (q @ u)], 1), torch.cat([q, v], 0), c + d + (c @ u) @ v


def apply(x, abc):
    p, q, b = abc
    if not p.numel():
        return x + b
    return x + ((x @ p) @ q + b)


@contextmanager
def compact(m, removed, patches=None, merge=True):
    core = m.model
    orig = core.layers
    n = len(orig)
    assert (
        m.config.num_hidden_layers == n and n > len(removed) and len(set(removed)) == len(removed)
    )
    assert set(removed) <= set(range(n)) and (not patches or set(patches) == set(removed))
    keep = []
    hooks = []
    pending = []
    try:
        for i in range(n + 1):
            if i in removed:
                if patches:
                    abc = tuple(t.float() for t in patches[i])
                    if merge and pending:
                        pending = [chain(pending[0], abc)]
                    else:
                        pending.append(abc)
                continue
            if pending:
                dest = orig[i] if i < n else core.norm
                parts = [tuple(t.to(m.device, m.dtype) for t in a) for a in pending]

                def before(mod, args, parts=parts):
                    x = args[0]
                    for p in parts:
                        x = apply(x, p)
                    return (x,) + args[1:]

                hooks.append(dest.register_forward_pre_hook(before))
                pending = []
            if i < n:
                orig[i].self_attn.layer_idx = len(keep)
                keep.append(orig[i])
        core.layers = nn.ModuleList(keep)
        m.config.num_hidden_layers = len(keep)
        yield m
    finally:
        for h in hooks:
            h.remove()
        core.layers = orig
        m.config.num_hidden_layers = n
        for i, layer in enumerate(orig):
            layer.self_attn.layer_idx = i


def accumulate(m, rows, indices, batch, bi=False, ping=lambda *a: None):
    d = m.config.hidden_size
    dev = m.device
    hs = []
    stat = {}
    for i in indices:
        if bi:
            stat[i] = torch.zeros((), device=dev, dtype=torch.float64)
        else:
            stat[i] = [
                torch.zeros(shape, device=dev, dtype=dt)
                for shape, dt in [
                    ((d + 1, d + 1), torch.float32),
                    ((d + 1, d), torch.float32),
                    ((), torch.float64),
                ]
            ]
    try:
        for i in indices:

            def grab(layer, inputs, output, i=i):
                x = inputs[0].flatten(0, 1).float()
                y = output.flatten(0, 1).float()
                if bi:
                    stat[i].add_((1 - F.cosine_similarity(x, y, dim=1)).sum(dtype=torch.float64))
                else:
                    delta = y - x
                    X = F.pad(x, (0, 1), value=1.0)
                    xx, xy, yy = stat[i]
                    xx.addmm_(X.T, X)
                    xy.addmm_(X.T, delta)
                    yy.add_((delta * delta).sum(dtype=torch.float64))

            hs.append(m.model.layers[i].register_forward_hook(grab))
        for j in range(0, len(rows), batch):
            m.model(input_ids=torch.tensor(rows[j : j + batch], device=dev), use_cache=False)
            ping(min(j + batch, len(rows)), len(rows))
    finally:
        for h in hs:
            h.remove()
    if bi:
        return {i: float(v) / (len(rows) * len(rows[0])) for i, v in stat.items()}
    return stat


def generate(m, tk, seqs, limit=32):
    # Left padding is masked at prefill and decode. EOS is the only stop.
    n = len(seqs)
    width = max(map(len, seqs))
    x = torch.tensor([[tk.pad_token_id] * (width - len(v)) + v for v in seqs], device=m.device)
    mask = torch.tensor([[0] * (width - len(v)) + [1] * len(v) for v in seqs], device=m.device)
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    past = None
    decoded = []
    done = torch.zeros(n, dtype=torch.bool, device=m.device)
    for j in range(limit):
        out = m(
            input_ids=x,
            attention_mask=mask,
            position_ids=pos,
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
        past = out.past_key_values
        tok = out.logits[:, -1].argmax(-1)
        decoded.append(tok)
        done |= tok.eq(tk.eos_token_id)
        if bool(done.all()):
            break
        x = tok[:, None]
        pos = pos[:, -1:] + 1
        mask = F.pad(mask, (0, 1), value=1)
    result = []
    for line in torch.stack(decoded, 1).tolist():
        end = line.index(tk.eos_token_id) if tk.eos_token_id in line else len(line)
        result.append(
            (
                tk.decode(
                    line[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False
                ).strip(),
                end,
                end == len(line),
            )
        )
    return result


def nll(m, rows):
    x = torch.tensor(rows, device=m.device)
    h = m.model(input_ids=x, use_cache=False).last_hidden_state
    nll = torch.zeros(len(x), device=x.device)
    for j in range(0, x.size(1) - 1, 128):
        stop = min(j + 128, x.size(1) - 1)
        scores = m.lm_head(h[:, j:stop]).float()
        nll += F.cross_entropy(
            scores.transpose(1, 2), x[:, j + 1 : stop + 1], reduction="none"
        ).sum(1)
    return (nll / (x.size(1) - 1)).tolist()


def synchronize(m):
    if m.device.type == "cuda":
        torch.cuda.synchronize()


def bench(m, seq, steps=64):
    x = torch.tensor([seq], device=m.device)
    synchronize(m)
    start = time.perf_counter()
    out = m(input_ids=x, use_cache=True, logits_to_keep=1)
    synchronize(m)
    t1 = time.perf_counter()
    for _ in range(steps):
        x = out.logits[:, -1].argmax(-1, keepdim=True)
        out = m(input_ids=x, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
    synchronize(m)
    t2 = time.perf_counter()
    return {"prefill_ms": 1000 * (t1 - start), "decode_tps": steps / (t2 - t1)}
