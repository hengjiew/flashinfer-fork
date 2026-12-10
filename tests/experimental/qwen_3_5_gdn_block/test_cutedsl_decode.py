# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""GPU (SM100): the cutedsl decode backend against the pure-torch reference of the whole fused chain, at the
Qwen3.8-27B (48 V heads) and Qwen3.6-35B-A3B (32 V heads) geometries, with both conv pool layouts and both input forms
(``hidden`` + ``ba_weight``: the BA-projection kernel; ``ba``: the ba-input kernel); and the ba-input kernel, given the
BA projection's b and a, against the BA-projection kernel bit for bit.

Tolerances are the FROST decode test's: FP8 bytes agree on more than 99.9% of the live outputs, the BF16 normed value
within 2^-6 relative + 1e-3, the conv state bitwise, written SSM slots within 1e-4 of the FP64 recurrence and every
other slot untouched; padding rows are zero; the FP8 output equals the static quantization of the kernel's own BF16
value bitwise.
"""

import pytest
import torch

from flashinfer.qwen_3_5_gdn_block import (
    Qwen35GdnGeometry,
    prepare_qwen_3_5_gdn_block,
    qwen_3_5_gdn_block_decode,
    qwen_3_5_gdn_block_support,
)
from tests.experimental.qwen_3_5_gdn_block.reference import (
    QWEN36_35B_A3B,
    QWEN38_27B,
    ba_projection,
    make_case,
    quant_fp8,
    reference,
    same_bytes,
)

BACKEND = "cutedsl"
GEOMETRIES = {"27b": QWEN38_27B, "35b": QWEN36_35B_A3B}
# 1-4: one unit per claim (q / k history tickets); 8, 16, 64, 128: item claims; 32: item claims and, on a 148-SM
# B200, a last round of one-unit claims
ROWS = [1, 2, 3, 4, 8, 16, 32, 64, 128]
# input form: hidden + ba_weight (False) or b and a precomputed in ba (True)
BA_INPUT = pytest.mark.parametrize("ba_input", [False, True], ids=["hidden", "ba"])


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device (SM100)")
    dev = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(dev) != (10, 0):
        pytest.skip("requires sm_100 (cc 10.0)")
    sup = qwen_3_5_gdn_block_support(
        dev, Qwen35GdnGeometry(**QWEN38_27B), "decode", backend=BACKEND
    )
    if not sup.served:
        pytest.skip(f"cutedsl is not served here: {sup.reason}")
    return dev


def _tensors(case, ssm, conv, ba_input=False):
    ba_operands = (
        dict(hidden=None, ba_weight=None, ba=ba_projection(case))
        if ba_input
        else dict(hidden=case.hidden, ba_weight=case.ba_weight)
    )
    return dict(
        qkv=case.qkv,
        z=case.z,
        **ba_operands,
        A_log=case.A_log,
        dt_bias=case.dt_bias,
        ssm_state=ssm,
        state_indices=case.state_indices,
        norm_weight=case.norm_weight,
        out_scale=case.out_scale,
        conv_state=conv,
        conv_weight=case.conv_weight,
    )


def _outputs(geometry, rows, dev):
    shape = (rows, geometry["num_v_heads"], geometry["head_v_dim"])
    return (
        torch.empty(shape, dtype=torch.float8_e4m3fn, device=dev),
        torch.empty(shape, dtype=torch.bfloat16, device=dev),
    )


def _check(case, q, out, ssm, conv):
    ref_out, ref_q, ref_ssm, ref_conv, live = reference(case, "decode")
    diff = (out.float() - ref_out.float()).abs()
    bad = diff > ref_out.float().abs() * 2**-6 + 1e-3
    assert not bad.any(), (int(bad.sum()), float(diff.max()))
    assert same_bytes(q[live], ref_q[live]) > 0.999
    assert torch.equal(
        q.view(torch.uint8), quant_fp8(out, case.out_scale).view(torch.uint8)
    )
    assert not q[~live].view(torch.uint8).any() and not out[~live].any()
    assert torch.equal(conv, ref_conv)
    written = torch.zeros(ssm.shape[0], dtype=torch.bool, device=ssm.device)
    written[case.state_indices[case.state_indices > 0].long()] = True
    assert torch.equal(ssm[~written], case.ssm_state[~written])
    err = float((ssm[written] - ref_ssm[written]).abs().max())
    assert err < 1e-4, err


@BA_INPUT
@pytest.mark.parametrize(
    "conv_dim_first", [False, True], ids=["channel_last", "dim_first"]
)
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_decode_matches_reference(device, model, rows, conv_dim_first, ba_input):
    g = GEOMETRIES[model]
    case = make_case(
        rows,
        1,
        seed=rows,
        device=device,
        form="decode",
        conv_dim_first=conv_dim_first,
        g=g,
    )
    ssm, conv = case.ssm_state.clone(), case.conv_state.clone()
    q, out = _outputs(g, rows, device)
    ret = qwen_3_5_gdn_block_decode(
        **_tensors(case, ssm, conv, ba_input),
        geometry=Qwen35GdnGeometry(**g),
        out=q,
        out_bf16=out,
        backend=BACKEND,
    )
    assert ret is q
    torch.cuda.synchronize()
    _check(case, q, out, ssm, conv)


@BA_INPUT
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_decode_fp32_params_without_bf16_output(device, model, ba_input):
    """FP32 dt_bias and norm weight (another plan), no BF16 output, the plan's own FP8 output."""
    g = GEOMETRIES[model]
    case = make_case(
        4,
        1,
        seed=7,
        device=device,
        form="decode",
        param_dtypes=(torch.float32, torch.float32, torch.float32),
        g=g,
    )
    ssm, conv = case.ssm_state.clone(), case.conv_state.clone()
    q = qwen_3_5_gdn_block_decode(
        **_tensors(case, ssm, conv, ba_input),
        geometry=Qwen35GdnGeometry(**g),
        backend=BACKEND,
    )
    torch.cuda.synchronize()
    ref_out, ref_q, ref_ssm, ref_conv, live = reference(case, "decode")
    assert same_bytes(q[live], ref_q[live]) > 0.999
    assert not q[~live].view(torch.uint8).any()
    assert torch.equal(conv, ref_conv)


@BA_INPUT
@pytest.mark.parametrize("rows", [4, 32], ids=["unit_claims", "mixed_claims"])
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_decode_cuda_graph_replay_matches_eager(device, model, rows, ba_input):
    """Eager then graph replay: the q / k history tickets are back to 0 after every launch."""
    g = GEOMETRIES[model]
    case = make_case(rows, 1, seed=11, device=device, form="decode", g=g)
    plan = prepare_qwen_3_5_gdn_block(
        "decode",
        geometry=Qwen35GdnGeometry(**g),
        device=device,
        requests=rows,
        backend=BACKEND,
        ba_input=ba_input,
    )
    ssm_a, conv_a = case.ssm_state.clone(), case.conv_state.clone()
    q_a, out_a = _outputs(g, rows, device)
    plan.run(**_tensors(case, ssm_a, conv_a, ba_input), out=q_a, out_bf16=out_a)

    ssm_b, conv_b = case.ssm_state.clone(), case.conv_state.clone()
    q_b, out_b = _outputs(g, rows, device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plan.run(**_tensors(case, ssm_b, conv_b, ba_input), out=q_b, out_bf16=out_b)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(q_a.view(torch.uint8), q_b.view(torch.uint8))
    assert torch.equal(out_a, out_b)
    assert torch.equal(ssm_a, ssm_b) and torch.equal(conv_a, conv_b)
    _check(case, q_b, out_b, ssm_b, conv_b)


_KERNELS: dict = {}


def _host(device, model, ba_input):
    """One host object per (model, kernel), so each compiles once for the whole module."""
    from flashinfer.experimental.qwen_3_5_gdn_block.backends.cutedsl import gdn

    key = (model, ba_input)
    if key not in _KERNELS:
        g = Qwen35GdnGeometry(**GEOMETRIES[model])
        if ba_input:
            _KERNELS[key] = gdn.CuteDslGdnBaInput(device, g.norm_eps, g.num_v_heads)
        else:
            _KERNELS[key] = gdn.CuteDslGdn(device, g.norm_eps, g.num_v_heads, g.d_model)
    return _KERNELS[key]


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("model", list(GEOMETRIES))
def test_ba_input_kernel_matches_ba_projection_kernel(device, model, rows):
    """The ba-input kernel given the BA projection's BF16 b and a (exact in make_case) against the BA-projection
    kernel: the FP8 and BF16 outputs, the SSM pool and the conv pool bit for bit."""
    g = GEOMETRIES[model]
    case = make_case(rows, 1, seed=100 + rows, device=device, form="decode", g=g)
    runs = (
        (_host(device, model, False), (case.hidden, case.ba_weight)),
        (_host(device, model, True), (ba_projection(case),)),
    )
    results = []
    for kernel, ba_operands in runs:
        ssm, conv = case.ssm_state.clone(), case.conv_state.clone()
        q, out = _outputs(g, rows, device)
        args = (
            case.qkv,
            case.z,
            *ba_operands,
            conv,
            case.conv_weight,
            ssm,
            case.state_indices,
            case.A_log,
            case.dt_bias,
            case.norm_weight,
            case.out_scale,
            q,
            out,
        )
        kernel.compile(*args)
        kernel(*args)
        results.append((q.view(torch.uint8), out.view(torch.int16), ssm, conv))
    torch.cuda.synchronize()
    first, second = results
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])
    assert torch.equal(first[2].view(torch.int32), second[2].view(torch.int32))
    assert torch.equal(first[3].view(torch.int16), second[3].view(torch.int16))
