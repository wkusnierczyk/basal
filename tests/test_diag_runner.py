"""Throwaway diagnostics for the macOS runner (fork only, never upstream): prints, asserts nothing."""
import platform

import pytest
import torch
import torch.nn.functional as F


def _ranges(xs):
    out, a = [], None
    for x in xs:
        if a is None:
            a = b = x
        elif x == b + 1:
            b = x
        else:
            out.append((a, b)); a = b = x
    if a is not None:
        out.append((a, b))
    return out


def test_diag_env():
    print("\nDIAG env:", platform.platform(), platform.machine(), "torch", torch.__version__,
          "mps", torch.backends.mps.is_available())
    try:
        import mlx.core as mx
        print("DIAG mlx", mx.__version__, mx.metal.device_info() if hasattr(mx, "metal") else None)
    except Exception as e:  # noqa: BLE001
        print("DIAG mlx import:", e)


def test_diag_mps_fp16_sdpa():
    if not torch.backends.mps.is_available():
        pytest.skip("no MPS")
    for dev in ("cpu", "mps"):
        q = torch.full((1, 1, 2, 16), 200.0, dtype=torch.float16, device=dev)
        k = q.clone()
        v = torch.tensor([[[[4.0] * 16, [-4.0] * 16]]], dtype=torch.float16, device=dev)
        add = torch.tensor([[0.0, float("-inf")], [0.0, 0.0]], dtype=torch.float16, device=dev)[None, None]
        fmin = torch.tensor([[0.0, torch.finfo(torch.float16).min], [0.0, 0.0]], dtype=torch.float16, device=dev)[None, None]
        boolm = add == 0

        def col(t):
            return t[0, 0, :, 0].float().tolist()
        print(f"DIAG {dev} fp16 matmul score:", (q @ k.transpose(-1, -2))[0, 0, 0, 0].item())
        print(f"DIAG {dev} fp16 sdpa additive -inf :", col(F.scaled_dot_product_attention(q, k, v, attn_mask=add)))
        print(f"DIAG {dev} fp16 sdpa additive fmin :", col(F.scaled_dot_product_attention(q, k, v, attn_mask=fmin)))
        print(f"DIAG {dev} fp16 sdpa bool mask     :", col(F.scaled_dot_product_attention(q, k, v, attn_mask=boolm)))
        print(f"DIAG {dev} fp16 sdpa is_causal     :", col(F.scaled_dot_product_attention(q, k, v, is_causal=True)))
        print(f"DIAG {dev} fp16 sdpa no mask       :", col(F.scaled_dot_product_attention(q, k, v)))
        print(f"DIAG {dev} fp32 sdpa additive -inf :",
              col(F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=add.float())))
        print(f"DIAG {dev} fp32 sdpa is_causal     :",
              col(F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)))
        # bf16: no overflow expected (max ~3.4e38)
        qb, kb, vb = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
        try:
            print(f"DIAG {dev} bf16 sdpa additive -inf :",
                  col(F.scaled_dot_product_attention(qb, kb, vb, attn_mask=add.to(torch.bfloat16))))
        except Exception as e:  # noqa: BLE001
            print(f"DIAG {dev} bf16 sdpa: {type(e).__name__}: {str(e)[:120]}")


def test_diag_mlx_rows():
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn

    from basal.engine import MLXBackend
    if not mx.metal.is_available():
        pytest.skip("no Metal")
    n = 4096
    for shape in ((1536, 768), (768, 1536), (768, 768), (128, 768)):
        lin = nn.Linear(shape[1], shape[0], bias=False)
        lin.set_dtype(mx.bfloat16)
        xs = [mx.random.normal((n, shape[1]), key=mx.random.key(k)).astype(mx.bfloat16) for k in range(3)]
        refs = [lin(z) for z in xs]
        mx.eval(*refs)
        per_input = [[r for r in range(1, n + 1) if not bool(mx.array_equal(lin(z[:r]), ref[:r]).item())]
                     for z, ref in zip(xs, refs)]
        bad = sorted(set().union(*per_input))
        be = MLXBackend.__new__(MLXBackend)
        be.mx = mx
        probed = be._kernel_rows(lambda y: lin(y), mx.zeros((4, shape[1]), dtype=mx.bfloat16), lin["weight"],
                                 {"bias": False})
        print(f"DIAG mlx {shape}: probe says {probed} | true boundary {(bad[-1] + 1) if bad else 1} | "
              f"row counts that differ: {len(bad)} in ranges {_ranges(bad)[:12]} | per input: "
              f"{[len(b) for b in per_input]}")
