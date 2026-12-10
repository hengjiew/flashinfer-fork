# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
r"""cutedsl: the Qwen 3.5 GDN decode step as one persistent, warp-specialized CuTe DSL kernel for SM100, in two
variants: the BA-projection kernel (``cutedsl_gdn_kernel``, ``CuteDslGdn``) computes b and a from ``hidden`` and
``ba_weight``; the ba-input kernel (``cutedsl_gdn_ba_input_kernel``, ``CuteDslGdnBaInput``) reads them precomputed from
``ba`` ([rows, 2 num_heads_v] BF16). Both run the same code (``_gdn_cta``) apart from where b and a come from and how
many compute warpgroups there are.

Per token and V head (the block's semantics, ``README.md``): BA projection ``ba = hidden ba_weight^T`` (BF16), causal
conv1d + SiLU of the q / k / v channels (conv state updated in place), q / k L2 norm (q times 1/sqrt(128)), the gated
delta rule on the FP32 SSM state (updated in place), gated RMSNorm of the BF16 core output with SiLU(z), and static FP8
E4M3 quantization; ``out_bf16`` optionally receives the BF16 normed value. A row whose slot is <= 0 is padding: zero
outputs, no state read or written.

Geometry: 16 K heads, head dims 128, conv kernel 4; ``num_heads_v`` = 16 R V heads with R = 2 (32 V heads,
Qwen3.6-35B-A3B and Qwen4-35B-A3B) or R = 3 (48 V heads, Qwen3.8-27B); the BA-projection kernel: ``d_model`` any
multiple of 256.

Work. A unit is one (token, V head) (units token-major: unit = token num_heads_v + head_v): the head's two state tiles
(tile t = head_dim_v rows 64 t .. 64 t + 63 x 128 head_dim_qk, FP32, 32 KB), both run by the compute warpgroup. A claim
is either an item claim, the R units of an item (token, qk head = head_v / R) in one CTA, which reads the item's q / k
conv history, convolves it once (with the first unit) and writes the new history; or a unit claim, one unit, which
convolves its item's q / k itself, so the R units of an item may be R readers on R CTAs: they take an atom.inc ticket
per (token, qk head) once their history copy landed, the last reader (ticket R - 1) writes the new history, and the
ticket wraps to 0, ready for the next launch. Claims below `item_claims` (a launch argument chosen by the host from the
row count) are item claims. Each unit writes its own v history.

Per unit the load warp brings into one input stage the unit's v, z, their conv weights and v history, and with the
item's first unit (every unit of a unit claim) its q, k, weights and history; then the 2 state tiles into the state
ring (tile t of unit c in ring slot 2 c + t). The BA warps compute the unit's b and a (the CTA's first unit without
waiting for the load warp); the ba-input kernel has no BA warps: the load warp also copies the token's row of ``ba``
into the input stage, and the v helper reads the unit's b and a there. The q/k helper convolves and normalizes q / k into the q/k ring; the v helper convolves v,
copies z and computes the gates into the operand ring, and runs the unit's gated RMSNorm + FP8 once its 128 core
outputs are in the head ring.

Warps (BA-projection kernel: 12, 384 threads; one CTA per SM):
  0      load: slot table, mbarrier inits, the bulk copies of each unit's inputs and tiles, CLC claims
  1      q/k helper: q / k conv + L2 norm into the q/k ring
  2      store: the tiles and the new conv history back to global memory (bulk copies), the q / k history tickets
  3      v helper: v conv, z, gates into the operand ring; gated RMSNorm + FP8 of each unit
  4-7    compute warpgroup: the delta rule on both tiles of every unit, in place
  8-11   BA warpgroup: the unit's b and a, BA warp w taking the 256-element steps w, w + 4, .. of d_model
The ba-input kernel: warps 0-3 as above, then compute_warpgroups compute warpgroups: one, warps 4-7 as above (the
default, 8 warps, 256 threads), or two, warps 4-11 (384 threads), each on half the rows of every tile.

Rings (shared memory, mbarrier hand-offs):
  state    state_stages x 32 KB         load -state_full-> compute -state_written-> store -state_empty-> load
  input    input_stages x 6400 B        load -input_meta-> BA warps -ba_full-> v helper; load -input_full-> helpers
           (ba-input: + the ba row)     -input_written-> store -input_empty-> load (ba-input: no input_meta, ba_full)
  operand  operand_stages (v, z, gates) v helper -operand_full-> compute, norm -operand_empty-> v helper
  q/k      qk_stages x 1 KB             q/k helper -qk_full-> compute (the item's units) -qk_empty-> q/k helper
  head     head_stages x 128 BF16       compute -head_full-> v helper -head_empty-> compute

Scheduling: cluster launch control; the grid has one CTA per claim, CTA k < SMs holds claims k, k + SMs, ... below
static_units x SMs, the rest one claim each; a CTA claims the next claim (try_cancel) with its claim's first unit.
"""

from __future__ import annotations

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.memory
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from flashinfer.cute_dsl.fp4_common import get_ptr_as_int64

# ---------------------------------------------------------------- geometry shared by both served models
NUM_HEADS_QK = 16
HEAD_DIM = 128  # head_k_dim = head_v_dim
KEY_DIM = NUM_HEADS_QK * HEAD_DIM  # 2048 conv channels of q, then 2048 of k
CONV_WIDTH = 4
CONV_STATE_LEN = CONV_WIDTH - 1
BF16_BYTES = 2
FP32_BYTES = 4
HEAD_STATE_ELEMENTS = HEAD_DIM * HEAD_DIM  # FP32 state of one V head

# ---------------------------------------------------------------- tiles and units
TILE_ROWS = 64  # head_dim_v rows of a state tile
TILE_ELEMENTS = TILE_ROWS * HEAD_DIM
TILE_BYTES = TILE_ELEMENTS * FP32_BYTES  # 32 KB
# a unit's tiles go through the state ring in order, tile 0 then tile 1
TILES_PER_UNIT = 2
UNIT_CHANNELS = 3 * HEAD_DIM  # q | k | v of the unit
# a helper lane converts one block of 8 channels (one 16-B vector)
CHANNELS_PER_LANE = 8
# 48: blocks 0-15 q, 16-31 k, 32-47 v
CHANNEL_BLOCKS = UNIT_CHANNELS // CHANNELS_PER_LANE
V_FIRST_BLOCK = 32
V_BLOCKS = HEAD_DIM // CHANNELS_PER_LANE  # 16: the v helper's lanes 0-15
STAGE_CONV_ELEMENTS = UNIT_CHANNELS * CONV_STATE_LEN  # 1152 BF16
STAGE_WEIGHT_ELEMENTS = UNIT_CHANNELS * CONV_WIDTH  # 1536 BF16
ROW_BYTES = HEAD_DIM * BF16_BYTES  # one head's q, k, v or z
HEAD_CONV_BYTES = HEAD_DIM * CONV_STATE_LEN * BF16_BYTES
HEAD_WEIGHT_BYTES = HEAD_DIM * CONV_WIDTH * BF16_BYTES
# conv pool layouts: [slot][channel][tap], [slot][tap][channel]
CONV_DIM_FIRST, CONV_CHANNEL_LAST = 0, 1

# ---------------------------------------------------------------- threads
WARP_THREADS = 32
WARPGROUP_THREADS = 128
WARPS_PER_WARPGROUP = 4
LOAD_WARP, QK_HELPER_WARP, STORE_WARP, V_HELPER_WARP = 0, 1, 2, 3
FIRST_COMPUTE_WARP = 4
# the BA-projection kernel: compute warps 4-7, BA warps 8-11 (BA warp w sums the d_model steps w, w + 4, ..)
FIRST_BA_WARP = FIRST_COMPUTE_WARP + WARPS_PER_WARPGROUP  # 8
BA_WARPS = 4
CTA_THREADS = (FIRST_BA_WARP + BA_WARPS) * WARP_THREADS  # 384
HELPER_THREADS = 2 * WARP_THREADS
# compute thread: a row group of 8 threads owns rows_per_group rows of a tile (two compute warpgroups: warpgroup w the
# rows 32 w .. 32 w + 31); thread lane_in_group owns, per row, the 4 quads head_dim_qk 32 j + 4 lane_in_group .. + 3
# (j = 0..3): per quad and row group 128 contiguous bytes, so the tile's 16-byte shared-memory loads and stores are
# conflict-free. Held row h of a thread is row rows_per_group row_group + (permutation ^ h), permutation =
# (lane_in_group >> permutation_shift) & (rows_per_group - 1), so the row sums are a transposed butterfly.
QUADS = 4
QUAD_ELEMENTS = 4
ROW_GROUP_THREADS = 8
ROW_GROUPS = WARPGROUP_THREADS // ROW_GROUP_THREADS  # 16
NORM_OUTPUTS_PER_LANE = HEAD_DIM // WARP_THREADS  # 4
BF16_BITS = 16
BF16_HIGH_MASK = -65536

# ---------------------------------------------------------------- numerics and schedule
LOG2_E = 1.4426950408889634
RCP_FAST_LIMIT = 2.0**126
L2_NORM_EPS = 1e-6
SOFTPLUS_THRESHOLD = 20.0
CLC_RESPONSE_BYTES = 16
MAX_TOKENS = 128  # tokens the load warp's slot table holds
SLOT_TABLE_ENTRIES = MAX_TOKENS // WARP_THREADS
BA_STEP_ELEMENTS = WARP_THREADS * 8  # hidden elements per GEMV step (8 per lane)
TICKETS = MAX_TOKENS * NUM_HEADS_QK  # q / k history tickets, one per (token, qk head)


def rows_per_group(compute_warpgroups: int) -> int:
    """Rows of a tile a row group holds: 4, or 2 when two compute warpgroups split each tile's rows."""
    return TILE_ROWS // ROW_GROUPS // compute_warpgroups


def permutation_shift(rows: int) -> int:
    """8 threads = 3 bits: 1 for 4 rows, 2 for 2 rows."""
    return 3 - (rows.bit_length() - 1)


def cta_threads(ba_input: bool, compute_warpgroups: int) -> int:
    """The BA-projection kernel: 384; the ba-input kernel: warps 0-3 and the compute warpgroups (256 or 384)."""
    if not ba_input:
        return CTA_THREADS
    warps = FIRST_COMPUTE_WARP + compute_warpgroups * WARPS_PER_WARPGROUP
    return warps * WARP_THREADS


def _ba_row_bytes(ba_input: bool, num_heads_v: int) -> int:
    """Bytes of one token's row of ba (b and a of every V head, BF16) the ba-input kernel copies per unit."""
    return 2 * num_heads_v * BF16_BYTES if ba_input else 0


def first_ba_warp_of(ba_input: bool, compute_warpgroups: int) -> int:
    """The first BA warp; the ba-input kernel has none: its warp count, an index no warp reaches."""
    return (
        cta_threads(ba_input, compute_warpgroups) // WARP_THREADS
        if ba_input
        else FIRST_BA_WARP
    )


# ---------------------------------------------------------------- numeric helpers
def _rcp_rn_fast_path(denominator):
    """The value of rcp.rn.f32 for 2^-126 <= denominator < 2^126 without its slow-path branch (one Newton step on the
    approximate reciprocal); the caller checks the range."""
    approximate = cute.math.rcp(denominator, approx=True, ftz=True)
    error = -cute.math.fma(denominator, approximate, Float32(-1.0))
    return cute.math.fma(approximate, error, approximate)


def _bf16_round(x):
    """FP32 -> BF16 (round to nearest even) -> FP32."""
    return Float32(BFloat16(x))


@dsl_user_op
def ticket_inc(address: Int64, limit: Int32, *, loc=None, ip=None) -> Int32:
    """atom.acq_rel.gpu.global.inc.u32: the old value; the counter wraps to 0 after `limit`. Inline PTX because
    CuTe DSL's atomics (cute.arch.atomic_*) have no wrapping increment."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [address.ir_value(loc=loc, ip=ip), limit.ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.inc.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# ---------------------------------------------------------------- mbarriers
class RingBarriers:
    """mbarriers of the rings, one Int64 array; regions() gives the layout and arrival counts.
    state_full / input_full: 1 (the load warp's arrive.expect_tx) + the bytes of the stage's copies;
    state_written: the compute threads; state_empty / input_empty: 1 (store warp);
    input_meta: 1 (load warp, once the stage's unit is written); ba_full: the 128 BA threads (both: none in the
    ba-input kernel); input_written: the 64 helper lanes; operand_full: the v helper's 32 lanes; operand_empty: the
    compute threads and the v helper's 32 lanes after the unit's norm; qk_full: the q/k helper's 32 lanes; qk_empty:
    the compute threads; head_full: the compute threads; head_empty: the v helper's 32 lanes; clc_full: 1 + the 16-B
    response."""

    # __init__ sets these by name from regions(): each is the address of the region's first mbarrier
    state_full: cute.Pointer
    state_written: cute.Pointer
    state_empty: cute.Pointer
    input_full: cute.Pointer
    input_meta: cute.Pointer
    ba_full: cute.Pointer
    input_written: cute.Pointer
    input_empty: cute.Pointer
    operand_full: cute.Pointer
    operand_empty: cute.Pointer
    qk_full: cute.Pointer
    qk_empty: cute.Pointer
    head_full: cute.Pointer
    head_empty: cute.Pointer
    clc_full: cute.Pointer

    def __init__(self, barrier_array, variant):
        first = 0
        for name, size, _ in RingBarriers.regions(variant):
            setattr(self, name, barrier_array + first)
            first += size

    @staticmethod
    def regions(variant):
        """variant: ((state, input, operand, q/k, head stages), ba_input, compute_warpgroups)."""
        stages, ba_input, compute_warpgroups = variant
        state_stages, input_stages, operand_stages, qk_stages, head_stages = stages
        compute_threads = compute_warpgroups * WARPGROUP_THREADS
        ba_stages = 0 if ba_input else input_stages
        return [
            ("state_full", state_stages, 1),
            ("state_written", state_stages, compute_threads),
            ("state_empty", state_stages, 1),
            ("input_full", input_stages, 1),
            ("input_meta", ba_stages, 1),
            ("ba_full", ba_stages, BA_WARPS * WARP_THREADS),
            ("input_written", input_stages, HELPER_THREADS),
            ("input_empty", input_stages, 1),
            ("operand_full", operand_stages, WARP_THREADS),
            ("operand_empty", operand_stages, compute_threads + WARP_THREADS),
            ("qk_full", qk_stages, WARP_THREADS),
            ("qk_empty", qk_stages, compute_threads),
            ("head_full", head_stages, compute_threads),
            ("head_empty", head_stages, WARP_THREADS),
            ("clc_full", 1, 1),
        ]

    @staticmethod
    def count(variant):
        return sum(size for _, size, _ in RingBarriers.regions(variant))

    @staticmethod
    def init_rounds(variant):
        """Lane-parallel mbarrier.init: round r inits barriers 32 r + lane; per round (first index, full round,
        arrival count at the first index, [(index, new count)] where the count changes inside the round)."""
        changes = []
        first = 0
        for _, size, arrivals in RingBarriers.regions(variant):
            if size > 0 and (not changes or changes[-1][1] != arrivals):
                changes.append((first, arrivals))
            first += size
        count = first
        rounds = []
        for round_first in range(0, count, WARP_THREADS):
            round_end = round_first + WARP_THREADS
            start = [a for index, a in changes if index <= round_first][-1]
            rounds.append(
                (
                    round_first,
                    round_end <= count,
                    start,
                    [
                        (index, a)
                        for index, a in changes
                        if round_first < index < round_end
                    ],
                )
            )
        return rounds


# ---------------------------------------------------------------- kernels
@cute.kernel
def cutedsl_gdn_kernel(
    qkv: cute.Tensor,  # [rows, conv_dim] BF16, row-strided
    z: cute.Tensor,  # [rows, num_heads_v * 128] BF16, row-strided
    hidden: cute.Tensor,  # flat [rows * d_model] BF16
    ba_weight: cute.Tensor,  # flat [2 num_heads_v * d_model] BF16: b rows, then a rows
    conv_state: cute.Tensor,  # flat BF16 view of the conv pool
    conv_weight: cute.Tensor,  # flat [conv_dim * 4] BF16
    ssm_state: cute.Tensor,  # flat FP32 view of the SSM pool
    indices: cute.Tensor,  # [rows] int32
    A_log: cute.Tensor,  # [num_heads_v] FP32 or BF16
    dt_bias: cute.Tensor,  # [num_heads_v] FP32 or BF16
    norm_weight: cute.Tensor,  # [128] FP32 or BF16
    out_scale: cute.Tensor,  # [1] FP32
    out: cute.Tensor,  # flat [rows * num_heads_v * 128] FP8 E4M3
    out_bf16: cute.Tensor,  # flat [rows * num_heads_v * 128] BF16 (unused unless write_bf16)
    tickets: cute.Tensor,  # [TICKETS] int32 q / k history tickets, all 0 between launches
    eps: Float32,
    num_tokens: Int32,
    item_claims: Int32,  # claims 0 .. item_claims - 1 take a whole item (R units), the rest one unit each
    num_heads_v: cutlass.Constexpr[int],
    d_model: cutlass.Constexpr[int],
    conv_layout: cutlass.Constexpr[int],
    conv_slot_stride: cutlass.Constexpr[int],
    conv_tap_stride: cutlass.Constexpr[int],
    state_slot_stride: cutlass.Constexpr[int],
    write_bf16: cutlass.Constexpr[bool],
    state_stages: cutlass.Constexpr[int],
    input_stages: cutlass.Constexpr[int],
    operand_stages: cutlass.Constexpr[int],
    qk_stages: cutlass.Constexpr[int],
    head_stages: cutlass.Constexpr[int],
    store_groups: cutlass.Constexpr[int],
    resident_ctas: cutlass.Constexpr[int],
    static_units: cutlass.Constexpr[int],
):
    """The BA-projection kernel: b and a from hidden and ba_weight (the BA warps)."""
    _gdn_cta(
        qkv,
        z,
        hidden,
        ba_weight,
        None,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        out_bf16,
        tickets,
        eps,
        num_tokens,
        item_claims,
        num_heads_v,
        d_model,
        conv_layout,
        conv_slot_stride,
        conv_tap_stride,
        state_slot_stride,
        write_bf16,
        state_stages,
        input_stages,
        operand_stages,
        qk_stages,
        head_stages,
        store_groups,
        resident_ctas,
        static_units,
        False,
        1,
    )


@cute.kernel
def cutedsl_gdn_ba_input_kernel(
    qkv: cute.Tensor,  # [rows, conv_dim] BF16, row-strided
    z: cute.Tensor,  # [rows, num_heads_v * 128] BF16, row-strided
    ba: cute.Tensor,  # [rows, 2 num_heads_v] BF16, row-strided: b, then a
    conv_state: cute.Tensor,
    conv_weight: cute.Tensor,
    ssm_state: cute.Tensor,
    indices: cute.Tensor,
    A_log: cute.Tensor,
    dt_bias: cute.Tensor,
    norm_weight: cute.Tensor,
    out_scale: cute.Tensor,
    out: cute.Tensor,
    out_bf16: cute.Tensor,
    tickets: cute.Tensor,
    eps: Float32,
    num_tokens: Int32,
    item_claims: Int32,
    num_heads_v: cutlass.Constexpr[int],
    conv_layout: cutlass.Constexpr[int],
    conv_slot_stride: cutlass.Constexpr[int],
    conv_tap_stride: cutlass.Constexpr[int],
    state_slot_stride: cutlass.Constexpr[int],
    write_bf16: cutlass.Constexpr[bool],
    state_stages: cutlass.Constexpr[int],
    input_stages: cutlass.Constexpr[int],
    operand_stages: cutlass.Constexpr[int],
    qk_stages: cutlass.Constexpr[int],
    head_stages: cutlass.Constexpr[int],
    store_groups: cutlass.Constexpr[int],
    resident_ctas: cutlass.Constexpr[int],
    static_units: cutlass.Constexpr[int],
    compute_warpgroups: cutlass.Constexpr[int],
):
    """The ba-input kernel: b and a read from `ba` (the load warp copies the unit's token row); no BA warps."""
    _gdn_cta(
        qkv,
        z,
        None,
        None,
        ba,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        out_bf16,
        tickets,
        eps,
        num_tokens,
        item_claims,
        num_heads_v,
        0,
        conv_layout,
        conv_slot_stride,
        conv_tap_stride,
        state_slot_stride,
        write_bf16,
        state_stages,
        input_stages,
        operand_stages,
        qk_stages,
        head_stages,
        store_groups,
        resident_ctas,
        static_units,
        True,
        compute_warpgroups,
    )


@cute.jit
def _gdn_cta(
    qkv,
    z,
    hidden,
    ba_weight,
    ba,
    conv_state,
    conv_weight,
    ssm_state,
    indices,
    A_log,
    dt_bias,
    norm_weight,
    out_scale,
    out,
    out_bf16,
    tickets,
    eps,
    num_tokens,
    item_claims,
    num_heads_v: cutlass.Constexpr[int],
    d_model: cutlass.Constexpr[int],
    conv_layout: cutlass.Constexpr[int],
    conv_slot_stride: cutlass.Constexpr[int],
    conv_tap_stride: cutlass.Constexpr[int],
    state_slot_stride: cutlass.Constexpr[int],
    write_bf16: cutlass.Constexpr[bool],
    state_stages: cutlass.Constexpr[int],
    input_stages: cutlass.Constexpr[int],
    operand_stages: cutlass.Constexpr[int],
    qk_stages: cutlass.Constexpr[int],
    head_stages: cutlass.Constexpr[int],
    store_groups: cutlass.Constexpr[int],
    resident_ctas: cutlass.Constexpr[int],
    static_units: cutlass.Constexpr[int],
    ba_input: cutlass.Constexpr[bool],
    compute_warpgroups: cutlass.Constexpr[int],
):
    """One CTA of either kernel: shared memory, mbarriers, and the warp roles."""
    num_units = num_tokens * num_heads_v
    stages = (state_stages, input_stages, operand_stages, qk_stages, head_stages)
    variant = (stages, ba_input, compute_warpgroups)
    threads = cta_threads(ba_input, compute_warpgroups)
    # the BA-projection kernel's BA warps; none in the ba-input kernel (no warp reaches this index)
    first_ba_warp = first_ba_warp_of(ba_input, compute_warpgroups)
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    cta, _, _ = cute.arch.block_idx()

    smem = cutlass.memory.SmemAllocator()
    state_ring = smem.allocate_tensor(
        Float32,
        cute.make_layout(
            (state_stages, TILE_ROWS, HEAD_DIM), stride=(TILE_ELEMENTS, HEAD_DIM, 1)
        ),
        128,
    )
    input_qkv = smem.allocate_tensor(
        BFloat16,
        cute.make_layout(
            (input_stages, CHANNEL_BLOCKS, CHANNELS_PER_LANE),
            stride=(UNIT_CHANNELS, CHANNELS_PER_LANE, 1),
        ),
        128,
    )
    input_conv_state = smem.allocate_tensor(
        BFloat16,
        cute.make_layout(
            (input_stages, STAGE_CONV_ELEMENTS), stride=(STAGE_CONV_ELEMENTS, 1)
        ),
        128,
    )
    input_conv_weight = smem.allocate_tensor(
        BFloat16,
        cute.make_layout(
            (input_stages, CHANNEL_BLOCKS, CHANNELS_PER_LANE * CONV_WIDTH),
            stride=(STAGE_WEIGHT_ELEMENTS, CHANNELS_PER_LANE * CONV_WIDTH, 1),
        ),
        128,
    )
    input_z = smem.allocate_tensor(
        BFloat16, cute.make_layout((input_stages, HEAD_DIM), stride=(HEAD_DIM, 1)), 128
    )
    if cutlass.const_expr(ba_input):
        # the unit's token's row of ba: [stage][b (num_heads_v), then a (num_heads_v)], BF16
        input_ba = smem.allocate_tensor(
            BFloat16,
            cute.make_layout(
                (input_stages, 2 * num_heads_v), stride=(2 * num_heads_v, 1)
            ),
            16,
        )
    else:
        # BA partials of the unit: [stage][BA warp][b, a], FP32
        input_ba = smem.allocate_tensor(
            Float32,
            cute.make_layout((input_stages, BA_WARPS, 2), stride=(2 * BA_WARPS, 2, 1)),
            16,
        )
    input_unit = smem.allocate_tensor(Int32, cute.make_layout(input_stages), 16)
    input_slot = smem.allocate_tensor(Int32, cute.make_layout(input_stages), 16)
    operand_v = smem.allocate_tensor(
        BFloat16, cute.make_layout((operand_stages, HEAD_DIM), stride=(HEAD_DIM, 1)), 16
    )
    operand_z = smem.allocate_tensor(
        BFloat16, cute.make_layout((operand_stages, HEAD_DIM), stride=(HEAD_DIM, 1)), 16
    )
    operand_gates = smem.allocate_tensor(
        Float32, cute.make_layout((operand_stages, 2), stride=(2, 1)), 16
    )
    operand_unit = smem.allocate_tensor(Int32, cute.make_layout(operand_stages), 16)
    operand_slot = smem.allocate_tensor(Int32, cute.make_layout(operand_stages), 16)
    # normalized q | k of a unit's item, FP32
    qk_ring = smem.allocate_tensor(
        Float32,
        cute.make_layout((qk_stages, 2, HEAD_DIM), stride=(2 * HEAD_DIM, HEAD_DIM, 1)),
        16,
    )
    head_ring = smem.allocate_tensor(
        BFloat16, cute.make_layout((head_stages, HEAD_DIM), stride=(HEAD_DIM, 1)), 16
    )
    clc_response = smem.allocate_tensor(
        Int32, cute.make_layout(CLC_RESPONSE_BYTES // 4), CLC_RESPONSE_BYTES
    )
    barrier_array = smem.allocate_array(
        Int64, RingBarriers.count(variant), byte_alignment=8
    )
    barriers = RingBarriers(barrier_array, variant)

    if warp == LOAD_WARP:
        lane = cute.arch.lane_idx()
        slot_table = [Int32(0)] * SLOT_TABLE_ENTRIES
        for entry in cutlass.range_constexpr(SLOT_TABLE_ENTRIES):
            token = entry * WARP_THREADS + lane
            slot_table[entry] = indices[token if token < num_tokens else num_tokens - 1]
        _init_barriers(barrier_array, lane, variant)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        cute.arch.barrier_arrive(barrier_id=0, number_of_threads=threads, aligned=False)
        _load_warp(
            qkv,
            z,
            ba,
            conv_state,
            conv_weight,
            ssm_state,
            state_ring,
            input_qkv,
            input_conv_state,
            input_conv_weight,
            input_z,
            input_ba,
            input_unit,
            input_slot,
            clc_response,
            barriers,
            cta,
            num_units,
            slot_table,
            num_heads_v,
            conv_layout,
            conv_slot_stride,
            conv_tap_stride,
            state_slot_stride,
            state_stages,
            input_stages,
            resident_ctas,
            static_units,
            item_claims,
            ba_input,
        )
    else:
        cute.arch.barrier(barrier_id=0, number_of_threads=threads)
        if warp == STORE_WARP:
            _store_warp(
                conv_state,
                ssm_state,
                state_ring,
                input_conv_state,
                input_unit,
                input_slot,
                tickets,
                barriers,
                num_heads_v,
                conv_layout,
                conv_slot_stride,
                conv_tap_stride,
                state_slot_stride,
                state_stages,
                input_stages,
                store_groups,
                item_claims,
            )
        elif warp >= first_ba_warp:
            if cutlass.const_expr(not ba_input):
                _ba_warp(
                    warp - FIRST_BA_WARP,
                    hidden,
                    ba_weight,
                    input_unit,
                    input_ba,
                    barriers,
                    cta,
                    item_claims,
                    num_heads_v,
                    d_model,
                    input_stages,
                    resident_ctas,
                    static_units,
                )
        elif warp == QK_HELPER_WARP:
            _qk_helper_warp(
                input_qkv,
                input_conv_state,
                input_conv_weight,
                input_unit,
                qk_ring,
                barriers,
                num_heads_v,
                conv_layout,
                input_stages,
                qk_stages,
                item_claims,
            )
        elif warp == V_HELPER_WARP:
            _v_helper_warp(
                input_qkv,
                input_z,
                input_conv_state,
                input_conv_weight,
                input_ba,
                input_unit,
                input_slot,
                operand_v,
                operand_z,
                operand_gates,
                operand_unit,
                operand_slot,
                head_ring,
                barriers,
                A_log,
                dt_bias,
                norm_weight,
                out_scale,
                out,
                out_bf16,
                eps,
                num_heads_v,
                conv_layout,
                write_bf16,
                input_stages,
                operand_stages,
                head_stages,
                ba_input,
            )
        else:
            _compute_warpgroup(
                state_ring,
                operand_v,
                operand_gates,
                operand_unit,
                qk_ring,
                head_ring,
                barriers,
                (warp - FIRST_COMPUTE_WARP) // WARPS_PER_WARPGROUP,
                tid % WARPGROUP_THREADS,
                num_heads_v,
                state_stages,
                operand_stages,
                qk_stages,
                head_stages,
                item_claims,
                compute_warpgroups,
            )


@cute.jit
def _init_barriers(barrier_array, lane, variant: cutlass.Constexpr):
    rounds = RingBarriers.init_rounds(variant)
    total = RingBarriers.count(variant)
    for r in cutlass.range_constexpr(len(rounds)):
        round_first, full_round, start_arrivals, changes = rounds[r]
        index = round_first + lane
        arrivals = Int32(start_arrivals)
        for c in cutlass.range_constexpr(len(changes)):
            arrivals = Int32(changes[c][1]) if index >= changes[c][0] else arrivals
        if cutlass.const_expr(full_round):
            cute.arch.mbarrier_init(barrier_array + index, arrivals)
        else:
            if index < total:
                cute.arch.mbarrier_init(barrier_array + index, arrivals)


@cute.jit
def _slot_of(slot_table, token):
    held = slot_table[0]
    for entry in cutlass.range_constexpr(1, SLOT_TABLE_ENTRIES):
        held = slot_table[entry] if token >= entry * WARP_THREADS else held
    return cute.arch.shuffle_sync(held, token % WARP_THREADS)


@cute.jit
def _unit_head(unit, num_heads_v: cutlass.Constexpr[int]):
    """(token, head_v) of unit `unit` (>= 0)."""
    token = unit // num_heads_v
    return token, unit - token * num_heads_v


# ---------------------------------------------------------------- load warp
@cute.jit
def _load_unit_inputs(
    qkv,
    z,
    ba,
    conv_state,
    conv_weight,
    input_qkv,
    input_conv_state,
    input_conv_weight,
    input_z,
    input_ba,
    input_unit,
    input_slot,
    barriers: RingBarriers,
    unit_count,
    unit,
    slot_table,
    with_qk,
    num_heads_v: cutlass.Constexpr[int],
    conv_layout: cutlass.Constexpr[int],
    conv_slot_stride: cutlass.Constexpr[int],
    conv_tap_stride: cutlass.Constexpr[int],
    input_stages: cutlass.Constexpr[int],
    ba_input: cutlass.Constexpr[bool],
):
    """Load warp: the inputs of unit `unit` into input stage unit_count % input_stages (its item's q / k channels only
    if with_qk; the ba-input kernel: also the token's row of ba); returns the unit's slot. The unit number is
    published (input_meta, so the BA warps start) before the slot lookup."""
    stage = unit_count % input_stages
    cute.arch.mbarrier_wait(
        barriers.input_empty + stage, ((unit_count // input_stages) % 2) ^ 1
    )
    with cute.arch.elect_one():
        input_unit[stage] = unit
        if cutlass.const_expr(not ba_input):
            cute.arch.mbarrier_arrive(barriers.input_meta + stage)
    token, head_v = _unit_head(unit, num_heads_v)
    slot = _slot_of(slot_table, token)
    live = slot > 0
    q_channel = (head_v // (num_heads_v // NUM_HEADS_QK)) * HEAD_DIM
    k_channel = KEY_DIM + q_channel
    v_channel = 2 * KEY_DIM + head_v * HEAD_DIM
    with cute.arch.elect_one():
        input_slot[stage] = slot
        input_full = barriers.input_full + stage
        qk_bytes = Int32(2 * ROW_BYTES + 2 * HEAD_WEIGHT_BYTES) + (
            Int32(2 * HEAD_CONV_BYTES) if live else 0
        )
        cute.arch.mbarrier_arrive_and_expect_tx(
            input_full,
            Int32(
                2 * ROW_BYTES + HEAD_WEIGHT_BYTES + _ba_row_bytes(ba_input, num_heads_v)
            )
            + (Int32(HEAD_CONV_BYTES) if live else 0)
            + (qk_bytes if with_qk else 0),
        )
        qkv_row = qkv[token, None].iterator
        qkv_destination = input_qkv[stage, None, None].iterator
        weight_destination = input_conv_weight[stage, None, None].iterator
        weight_base = conv_weight.iterator
        if with_qk:
            prims.cp_async_bulk_shared_cluster_global(
                qkv_destination, qkv_row + q_channel, input_full, ROW_BYTES
            )
            prims.cp_async_bulk_shared_cluster_global(
                qkv_destination + HEAD_DIM, qkv_row + k_channel, input_full, ROW_BYTES
            )
            prims.cp_async_bulk_shared_cluster_global(
                weight_destination,
                weight_base + q_channel * CONV_WIDTH,
                input_full,
                HEAD_WEIGHT_BYTES,
            )
            prims.cp_async_bulk_shared_cluster_global(
                weight_destination + HEAD_DIM * CONV_WIDTH,
                weight_base + k_channel * CONV_WIDTH,
                input_full,
                HEAD_WEIGHT_BYTES,
            )
        prims.cp_async_bulk_shared_cluster_global(
            qkv_destination + 2 * HEAD_DIM, qkv_row + v_channel, input_full, ROW_BYTES
        )
        prims.cp_async_bulk_shared_cluster_global(
            input_z[stage, None].iterator,
            z[token, None].iterator + head_v * HEAD_DIM,
            input_full,
            ROW_BYTES,
        )
        if cutlass.const_expr(ba_input):
            prims.cp_async_bulk_shared_cluster_global(
                input_ba[stage, None].iterator,
                ba[token, None].iterator,
                input_full,
                _ba_row_bytes(ba_input, num_heads_v),
            )
        prims.cp_async_bulk_shared_cluster_global(
            weight_destination + 2 * HEAD_DIM * CONV_WIDTH,
            weight_base + v_channel * CONV_WIDTH,
            input_full,
            HEAD_WEIGHT_BYTES,
        )
        if live:
            conv_slot = conv_state.iterator + Int64(slot) * conv_slot_stride
            conv_destination = input_conv_state[stage, None].iterator
            if cutlass.const_expr(conv_layout == CONV_DIM_FIRST):
                head_elements = HEAD_DIM * CONV_STATE_LEN
                if with_qk:
                    prims.cp_async_bulk_shared_cluster_global(
                        conv_destination,
                        conv_slot + q_channel * CONV_STATE_LEN,
                        input_full,
                        HEAD_CONV_BYTES,
                    )
                    prims.cp_async_bulk_shared_cluster_global(
                        conv_destination + head_elements,
                        conv_slot + k_channel * CONV_STATE_LEN,
                        input_full,
                        HEAD_CONV_BYTES,
                    )
                prims.cp_async_bulk_shared_cluster_global(
                    conv_destination + 2 * head_elements,
                    conv_slot + v_channel * CONV_STATE_LEN,
                    input_full,
                    HEAD_CONV_BYTES,
                )
            else:
                for tap in cutlass.range_constexpr(CONV_STATE_LEN):
                    tap_source = conv_slot + tap * conv_tap_stride
                    tap_destination = conv_destination + tap * UNIT_CHANNELS
                    if with_qk:
                        prims.cp_async_bulk_shared_cluster_global(
                            tap_destination,
                            tap_source + q_channel,
                            input_full,
                            ROW_BYTES,
                        )
                        prims.cp_async_bulk_shared_cluster_global(
                            tap_destination + HEAD_DIM,
                            tap_source + k_channel,
                            input_full,
                            ROW_BYTES,
                        )
                    prims.cp_async_bulk_shared_cluster_global(
                        tap_destination + 2 * HEAD_DIM,
                        tap_source + v_channel,
                        input_full,
                        ROW_BYTES,
                    )
    return slot


@cute.jit
def _load_unit_tiles(
    ssm_state,
    state_ring,
    barriers: RingBarriers,
    unit_count,
    slot,
    head_v,
    state_slot_stride: cutlass.Constexpr[int],
    state_stages: cutlass.Constexpr[int],
):
    """Load warp: the unit's 2 state tiles, in ring order; a padding slot loads nothing (plain arrive)."""
    live = slot > 0
    head_state = (
        ssm_state.iterator
        + Int64(slot if live else 0) * state_slot_stride
        + head_v * HEAD_STATE_ELEMENTS
    )
    for tile in cutlass.range_constexpr(TILES_PER_UNIT):
        tile_count = unit_count * TILES_PER_UNIT + tile
        stage = tile_count % state_stages
        cute.arch.mbarrier_wait(
            barriers.state_empty + stage, ((tile_count // state_stages) % 2) ^ 1
        )
        with cute.arch.elect_one():
            state_full = barriers.state_full + stage
            if live:
                cute.arch.mbarrier_arrive_and_expect_tx(state_full, TILE_BYTES)
                prims.cp_async_bulk_shared_cluster_global(
                    state_ring[stage, None, None].iterator,
                    head_state + tile * TILE_ELEMENTS,
                    state_full,
                    TILE_BYTES,
                )
            else:
                cute.arch.mbarrier_arrive(state_full)


@cute.jit
def _unit_of_cta_slot(
    index, resident_ctas: cutlass.Constexpr[int], static_units: cutlass.Constexpr[int]
):
    """The first unit of grid CTA `index` (CTAs below the resident count hold units index, index + SMs, ..)."""
    first = index
    if cutlass.const_expr(static_units > 1):
        first = (
            index
            if index < resident_ctas
            else index + (static_units - 1) * resident_ctas
        )
    return first


@cute.jit
def _claimed_unit(
    clc_response,
    barriers: RingBarriers,
    clc_parity,
    num_units,
    resident_ctas: cutlass.Constexpr[int],
    static_units: cutlass.Constexpr[int],
):
    cute.arch.mbarrier_wait(barriers.clc_full, clc_parity)
    index, _, _, canceled = cute.arch.clc_response(clc_response.iterator)
    cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.sync_warp()
    first = _unit_of_cta_slot(index, resident_ctas, static_units)
    return first if canceled != 0 else num_units


@cute.jit
def _load_warp(
    qkv,
    z,
    ba,
    conv_state,
    conv_weight,
    ssm_state,
    state_ring,
    input_qkv,
    input_conv_state,
    input_conv_weight,
    input_z,
    input_ba,
    input_unit,
    input_slot,
    clc_response,
    barriers: RingBarriers,
    cta,
    num_units,
    slot_table,
    num_heads_v: cutlass.Constexpr[int],
    conv_layout: cutlass.Constexpr[int],
    conv_slot_stride: cutlass.Constexpr[int],
    conv_tap_stride: cutlass.Constexpr[int],
    state_slot_stride: cutlass.Constexpr[int],
    state_stages: cutlass.Constexpr[int],
    input_stages: cutlass.Constexpr[int],
    resident_ctas: cutlass.Constexpr[int],
    static_units: cutlass.Constexpr[int],
    item_claims,
    ba_input: cutlass.Constexpr[bool],
):
    """Load warp: per claim (claims below item_claims: the R units of one item, its q / k inputs with the first;
    the rest: one unit with its item's q / k inputs), each unit's inputs then its 2 tiles; claims past the static ones
    come from CLC."""
    heads_per_qk = num_heads_v // NUM_HEADS_QK
    head_units = item_claims * heads_per_qk  # the first unit of the one-unit claims
    num_claims = item_claims + (num_units - head_units)
    claim = _unit_of_cta_slot(cta, resident_ctas, static_units)
    static_end = (
        Int32(static_units * resident_ctas)
        if static_units * resident_ctas < num_claims
        else num_claims
    )
    unit_count = Int32(0)
    clc_parity = Int32(0)
    while claim < num_claims:
        query = claim + resident_ctas >= static_end
        is_item = claim < item_claims
        first_unit = (
            claim * heads_per_qk if is_item else head_units + (claim - item_claims)
        )
        for position in cutlass.range(heads_per_qk if is_item else 1):
            unit = first_unit + position
            slot = _load_unit_inputs(
                qkv,
                z,
                ba,
                conv_state,
                conv_weight,
                input_qkv,
                input_conv_state,
                input_conv_weight,
                input_z,
                input_ba,
                input_unit,
                input_slot,
                barriers,
                unit_count,
                unit,
                slot_table,
                position == 0,
                num_heads_v,
                conv_layout,
                conv_slot_stride,
                conv_tap_stride,
                input_stages,
                ba_input,
            )
            if position == 0 and query:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        barriers.clc_full, CLC_RESPONSE_BYTES
                    )
                    cute.arch.issue_clc_query(
                        barriers.clc_full, clc_response.iterator, multicast=False
                    )
            _, head_v = _unit_head(unit, num_heads_v)
            _load_unit_tiles(
                ssm_state,
                state_ring,
                barriers,
                unit_count,
                slot,
                head_v,
                state_slot_stride,
                state_stages,
            )
            unit_count = unit_count + 1
        next_claim = claim + resident_ctas
        if query:
            next_claim = _claimed_unit(
                clc_response,
                barriers,
                clc_parity,
                num_claims,
                resident_ctas,
                static_units,
            )
            clc_parity = clc_parity ^ 1
        claim = next_claim
    # end of the CTA's units: unit -1 into the next input stage
    stage = unit_count % input_stages
    cute.arch.mbarrier_wait(
        barriers.input_empty + stage, ((unit_count // input_stages) % 2) ^ 1
    )
    with cute.arch.elect_one():
        input_unit[stage] = -1
        if cutlass.const_expr(not ba_input):
            cute.arch.mbarrier_arrive(barriers.input_meta + stage)
        cute.arch.mbarrier_arrive(barriers.input_full + stage)


# ---------------------------------------------------------------- BA warpgroup
@cute.jit
def _ba_partials(
    hidden,
    ba_weight,
    token,
    head_v,
    ba_index,
    lane,
    num_heads_v: cutlass.Constexpr[int],
    d_model: cutlass.Constexpr[int],
):
    """BA warp `ba_index`: the partial dot products hidden[token] . ba_weight[head_v] (b) and
    hidden[token] . ba_weight[num_heads_v + head_v] (a) over the 256-element steps ba_index, ba_index + 4, .. of d_model
    (lane `lane` takes 8 elements per step: three 16-byte global loads), FP32, reduced over the warp."""
    steps = d_model // BA_STEP_ELEMENTS
    row_vectors = d_model // 8
    partial_b = Float32(0.0)
    partial_a = Float32(0.0)
    for i in cutlass.range_constexpr((steps + BA_WARPS - 1) // BA_WARPS):
        step = i * BA_WARPS + ba_index
        if cutlass.const_expr(steps % BA_WARPS == 0):
            vector = step * WARP_THREADS + lane
            x = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
            wb = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
            wa = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
            cute.autovec_copy(
                cute.local_tile(hidden, (8,), (token * row_vectors + vector,)), x
            )
            cute.autovec_copy(
                cute.local_tile(ba_weight, (8,), (head_v * row_vectors + vector,)), wb
            )
            cute.autovec_copy(
                cute.local_tile(
                    ba_weight, (8,), ((num_heads_v + head_v) * row_vectors + vector,)
                ),
                wa,
            )
            for e in cutlass.range_constexpr(8):
                partial_b = cute.math.fma(Float32(x[e]), Float32(wb[e]), partial_b)
                partial_a = cute.math.fma(Float32(x[e]), Float32(wa[e]), partial_a)
        else:
            if step < steps:
                vector = step * WARP_THREADS + lane
                x = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                wb = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                wa = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                cute.autovec_copy(
                    cute.local_tile(hidden, (8,), (token * row_vectors + vector,)), x
                )
                cute.autovec_copy(
                    cute.local_tile(ba_weight, (8,), (head_v * row_vectors + vector,)),
                    wb,
                )
                cute.autovec_copy(
                    cute.local_tile(
                        ba_weight,
                        (8,),
                        ((num_heads_v + head_v) * row_vectors + vector,),
                    ),
                    wa,
                )
                for e in cutlass.range_constexpr(8):
                    partial_b = cute.math.fma(Float32(x[e]), Float32(wb[e]), partial_b)
                    partial_a = cute.math.fma(Float32(x[e]), Float32(wa[e]), partial_a)
    for offset in [16, 8, 4, 2, 1]:
        partial_b = partial_b + cute.arch.shuffle_sync_bfly(partial_b, offset=offset)
        partial_a = partial_a + cute.arch.shuffle_sync_bfly(partial_a, offset=offset)
    return partial_b, partial_a


@cute.jit
def _ba_warp(
    ba_index,
    hidden,
    ba_weight,
    input_unit,
    input_ba,
    barriers: RingBarriers,
    cta,
    item_claims,
    num_heads_v: cutlass.Constexpr[int],
    d_model: cutlass.Constexpr[int],
    input_stages: cutlass.Constexpr[int],
    resident_ctas: cutlass.Constexpr[int],
    static_units: cutlass.Constexpr[int],
):
    """BA warp `ba_index` (0-3): per unit, its partials of b and a into the unit's input stage; then all 128 BA
    threads arrive on ba_full (the v helper sums the 4 partials in warp order). The CTA's first unit follows from the
    CTA index (every launched CTA that runs has one), so its dot products start without waiting for the load warp;
    later units come from input_meta."""
    heads_per_qk = num_heads_v // NUM_HEADS_QK
    lane = cute.arch.lane_idx()
    unit_count = Int32(0)
    claim = _unit_of_cta_slot(cta, resident_ctas, static_units)
    unit = (
        claim * heads_per_qk
        if claim < item_claims
        else item_claims * heads_per_qk + (claim - item_claims)
    )
    while unit >= 0:
        stage = unit_count % input_stages
        token, head_v = _unit_head(unit, num_heads_v)
        partial_b, partial_a = _ba_partials(
            hidden, ba_weight, token, head_v, ba_index, lane, num_heads_v, d_model
        )
        if lane == 0:
            input_ba[stage, ba_index, 0] = partial_b
            input_ba[stage, ba_index, 1] = partial_a
        cute.arch.mbarrier_arrive(barriers.ba_full + stage)
        unit_count = unit_count + 1
        stage = unit_count % input_stages
        cute.arch.mbarrier_wait(
            barriers.input_meta + stage, (unit_count // input_stages) % 2
        )
        unit = input_unit[stage]


# ---------------------------------------------------------------- store warp
@cute.jit
def _store_history(
    conv_state,
    input_conv_state,
    stage,
    slot,
    channel,
    source_offset: cutlass.Constexpr[int],
    conv_layout: cutlass.Constexpr[int],
    conv_slot_stride: cutlass.Constexpr[int],
    conv_tap_stride: cutlass.Constexpr[int],
):
    """Store warp, elected lane: the new conv history of one head's 128 channels (`channel` ..), held in the input
    stage at channel offset source_offset (updated in place by a helper), back to its slot."""
    conv_slot = conv_state.iterator + Int64(slot) * conv_slot_stride
    source = input_conv_state[stage, None].iterator
    if cutlass.const_expr(conv_layout == CONV_DIM_FIRST):
        prims.cp_async_bulk_global_shared_cta(
            conv_slot + channel * CONV_STATE_LEN,
            source + source_offset * CONV_STATE_LEN,
            HEAD_CONV_BYTES,
        )
    else:
        for tap in cutlass.range_constexpr(CONV_STATE_LEN):
            prims.cp_async_bulk_global_shared_cta(
                conv_slot + tap * conv_tap_stride + channel,
                source + tap * UNIT_CHANNELS + source_offset,
                ROW_BYTES,
            )


@cute.jit
def _store_warp(
    conv_state,
    ssm_state,
    state_ring,
    input_conv_state,
    input_unit,
    input_slot,
    tickets,
    barriers: RingBarriers,
    num_heads_v: cutlass.Constexpr[int],
    conv_layout: cutlass.Constexpr[int],
    conv_slot_stride: cutlass.Constexpr[int],
    conv_tap_stride: cutlass.Constexpr[int],
    state_slot_stride: cutlass.Constexpr[int],
    state_stages: cutlass.Constexpr[int],
    input_stages: cutlass.Constexpr[int],
    store_groups: cutlass.Constexpr[int],
    item_claims,
):
    """Store warp: per tile in ring order, wait state_written, bulk-store the tile (its own bulk group), then release
    the stage store_groups groups later once its store has read shared memory; a unit's first bulk group also holds
    its new conv history, and its release frees the unit's input stage. Padding slots store nothing.

    The new q / k history: an item claim's first unit writes it (the CTA is the item's only reader). The R units of
    an item taken one per claim are R readers, ordered by a ticket per (token, qk head) that lane 0 takes once the
    unit's inputs landed (input_full, so this CTA's read of the history is done); the unit that gets R - 1 is the last
    reader and writes it."""
    heads_per_qk = num_heads_v // NUM_HEADS_QK
    head_units = item_claims * heads_per_qk
    lane = cute.arch.lane_idx()
    unit_count = Int32(0)
    cute.arch.mbarrier_wait(barriers.input_full, 0)
    unit = input_unit[0]
    slot = input_slot[0]
    while unit >= 0:
        stage = unit_count % input_stages
        token, head_v = _unit_head(unit, num_heads_v)
        q_channel = (head_v // heads_per_qk) * HEAD_DIM
        live = slot > 0
        ticket = Int32(0)
        if unit >= head_units and live and lane == 0:
            ticket = ticket_inc(
                get_ptr_as_int64(
                    tickets, token * NUM_HEADS_QK + head_v // heads_per_qk
                ),
                Int32(heads_per_qk - 1),
            )
        head_state = (
            ssm_state.iterator
            + Int64(slot if live else 0) * state_slot_stride
            + head_v * HEAD_STATE_ELEMENTS
        )
        for tile in cutlass.range_constexpr(TILES_PER_UNIT):
            tile_count = unit_count * TILES_PER_UNIT + tile
            state_stage = tile_count % state_stages
            cute.arch.mbarrier_wait(
                barriers.state_written + state_stage, (tile_count // state_stages) % 2
            )
            if cutlass.const_expr(tile == 0):
                cute.arch.mbarrier_wait(
                    barriers.input_written + stage, (unit_count // input_stages) % 2
                )
                qk_writer = unit % heads_per_qk == 0
                if unit >= head_units:
                    qk_writer = cute.arch.shuffle_sync(ticket, 0) == heads_per_qk - 1
                    if live and qk_writer:
                        # the other readers' reads of the q / k history precede their tickets, which precede ours
                        cute.arch.fence_proxy("async.global")
                with cute.arch.elect_one():
                    if live:
                        _store_history(
                            conv_state,
                            input_conv_state,
                            stage,
                            slot,
                            2 * KEY_DIM + head_v * HEAD_DIM,
                            2 * HEAD_DIM,
                            conv_layout,
                            conv_slot_stride,
                            conv_tap_stride,
                        )
                        if qk_writer:
                            _store_history(
                                conv_state,
                                input_conv_state,
                                stage,
                                slot,
                                q_channel,
                                0,
                                conv_layout,
                                conv_slot_stride,
                                conv_tap_stride,
                            )
                            _store_history(
                                conv_state,
                                input_conv_state,
                                stage,
                                slot,
                                KEY_DIM + q_channel,
                                HEAD_DIM,
                                conv_layout,
                                conv_slot_stride,
                                conv_tap_stride,
                            )
            if live:
                with cute.arch.elect_one():
                    prims.cp_async_bulk_global_shared_cta(
                        head_state + tile * TILE_ELEMENTS,
                        state_ring[state_stage, None, None].iterator,
                        TILE_BYTES,
                    )
            cute.arch.cp_async_bulk_commit_group()
            if tile_count >= store_groups:
                cute.arch.cp_async_bulk_wait_group(store_groups, read=True)
                released = tile_count - store_groups
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(
                        barriers.state_empty + (released % state_stages)
                    )
                    if released % TILES_PER_UNIT == 0:
                        cute.arch.mbarrier_arrive(
                            barriers.input_empty
                            + ((released // TILES_PER_UNIT) % input_stages)
                        )
        unit_count = unit_count + 1
        stage = unit_count % input_stages
        cute.arch.mbarrier_wait(
            barriers.input_full + stage, (unit_count // input_stages) % 2
        )
        unit = input_unit[stage]
        slot = input_slot[stage]
    cute.arch.cp_async_bulk_wait_group(0, read=True)


# ---------------------------------------------------------------- helpers: conv, gates, norm
@cute.jit
def _unpack_bf16_words(words, values):
    for word in cutlass.range_constexpr(cute.size(words)):
        bits = words[word]
        values[2 * word] = (bits << BF16_BITS).bitcast(Float32)
        values[2 * word + 1] = (bits & Int32(BF16_HIGH_MASK)).bitcast(Float32)


@cute.jit
def _load_coefficients(block_coefficients, block):
    """The 32 BF16 conv coefficients of channel block `block` (64 B, 4 chunks of 16 B), as 16 words in chunk order;
    lane-swizzled chunk order so the 8 lanes of a quarter-warp hit 8 different 16-B bank groups."""
    words = cute.recast_tensor(block_coefficients, Int32)
    swizzle = (block >> 1) & (CONV_WIDTH - 1)
    loaded = cute.make_rmem_tensor(cute.make_layout((4, CONV_WIDTH)), Int32)
    for step in cutlass.range_constexpr(CONV_WIDTH):
        cute.autovec_copy(
            cute.local_tile(words, (4,), (swizzle ^ step,)), loaded[None, step]
        )
    swap_odd = (swizzle & 1) != 0
    swap_pairs = (swizzle & 2) != 0
    partial = cute.make_rmem_tensor(cute.make_layout((4, CONV_WIDTH)), Int32)
    ordered = cute.make_rmem_tensor(cute.make_layout(4 * CONV_WIDTH), Int32)
    for chunk in cutlass.range_constexpr(CONV_WIDTH):
        for word in cutlass.range_constexpr(4):
            partial[word, chunk] = (
                loaded[word, chunk ^ 1] if swap_odd else loaded[word, chunk]
            )
    for chunk in cutlass.range_constexpr(CONV_WIDTH):
        for word in cutlass.range_constexpr(4):
            ordered[chunk * 4 + word] = (
                partial[word, chunk ^ 2] if swap_pairs else partial[word, chunk]
            )
    return ordered


@cute.jit
def _conv_block(
    input_qkv,
    input_conv_state,
    input_conv_weight,
    stage,
    block,
    conv_layout: cutlass.Constexpr[int],
):
    """Helper lane: causal conv1d + SiLU of channel block `block` of the stage. Window [state 0, 1, 2, input]; each
    tap product rounded to BF16, the 4 summed in FP32 in tap order; SiLU = sum / (1 + 2^(-sum log2 e)) with
    ex2.approx and rcp.rn; result rounded to BF16. Writes the new conv state [state 1, 2, input] back in place."""
    inputs = cute.make_rmem_tensor(cute.make_layout(CHANNELS_PER_LANE), BFloat16)
    cute.autovec_copy(input_qkv[stage, block, None], inputs)
    stage_conv = input_conv_state[stage, None]
    old_state = cute.make_rmem_tensor(
        cute.make_layout(CHANNELS_PER_LANE * CONV_STATE_LEN), BFloat16
    )
    if cutlass.const_expr(conv_layout == CONV_DIM_FIRST):
        cute.autovec_copy(
            cute.local_tile(
                stage_conv, (CHANNELS_PER_LANE * CONV_STATE_LEN,), (block,)
            ),
            old_state,
        )
    else:
        for tap in cutlass.range_constexpr(CONV_STATE_LEN):
            tap_values = cute.make_rmem_tensor(
                cute.make_layout(CHANNELS_PER_LANE), BFloat16
            )
            cute.autovec_copy(
                cute.local_tile(
                    stage_conv, (CHANNELS_PER_LANE,), (tap * CHANNEL_BLOCKS + block,)
                ),
                tap_values,
            )
            for channel in cutlass.range_constexpr(CHANNELS_PER_LANE):
                old_state[channel * CONV_STATE_LEN + tap] = tap_values[channel]
    coefficients = cute.recast_tensor(
        _load_coefficients(input_conv_weight[stage, block, None], block), BFloat16
    )
    conv_sum = [Float32(0.0)] * CHANNELS_PER_LANE
    denominator = [Float32(0.0)] * CHANNELS_PER_LANE
    reciprocal = cute.make_rmem_tensor(cute.make_layout(CHANNELS_PER_LANE), Float32)
    out_of_range = Int32(0)
    for channel in cutlass.range_constexpr(CHANNELS_PER_LANE):
        channel_sum = _bf16_round(
            Float32(coefficients[channel * CONV_WIDTH])
            * Float32(old_state[channel * CONV_STATE_LEN])
        )
        for position in cutlass.range_constexpr(1, CONV_STATE_LEN):
            channel_sum = channel_sum + _bf16_round(
                Float32(coefficients[channel * CONV_WIDTH + position])
                * Float32(old_state[channel * CONV_STATE_LEN + position])
            )
        channel_sum = channel_sum + _bf16_round(
            Float32(coefficients[channel * CONV_WIDTH + CONV_STATE_LEN])
            * Float32(inputs[channel])
        )
        conv_sum[channel] = channel_sum
        denominator[channel] = Float32(1.0) + cute.math.exp2(
            -channel_sum * Float32(LOG2_E), approx=True, ftz=True
        )
        reciprocal[channel] = _rcp_rn_fast_path(denominator[channel])
        out_of_range = (
            out_of_range if denominator[channel] < Float32(RCP_FAST_LIMIT) else Int32(1)
        )
    if out_of_range != 0:
        for channel in cutlass.range_constexpr(CHANNELS_PER_LANE):
            reciprocal[channel] = cute.math.rcp(denominator[channel])
    silu = cute.make_rmem_tensor(cute.make_layout(CHANNELS_PER_LANE), Float32)
    new_state = cute.make_rmem_tensor(
        cute.make_layout(CHANNELS_PER_LANE * CONV_STATE_LEN), BFloat16
    )
    for channel in cutlass.range_constexpr(CHANNELS_PER_LANE):
        silu[channel] = conv_sum[channel] * reciprocal[channel]
        new_state[channel * CONV_STATE_LEN] = old_state[channel * CONV_STATE_LEN + 1]
        new_state[channel * CONV_STATE_LEN + 1] = old_state[
            channel * CONV_STATE_LEN + 2
        ]
        new_state[channel * CONV_STATE_LEN + 2] = inputs[channel]
    if cutlass.const_expr(conv_layout == CONV_DIM_FIRST):
        cute.autovec_copy(
            new_state,
            cute.local_tile(
                stage_conv, (CHANNELS_PER_LANE * CONV_STATE_LEN,), (block,)
            ),
        )
    else:
        for tap in cutlass.range_constexpr(CONV_STATE_LEN):
            tap_values = cute.make_rmem_tensor(
                cute.make_layout(CHANNELS_PER_LANE), BFloat16
            )
            for channel in cutlass.range_constexpr(CHANNELS_PER_LANE):
                tap_values[channel] = new_state[channel * CONV_STATE_LEN + tap]
            cute.autovec_copy(
                tap_values,
                cute.local_tile(
                    stage_conv, (CHANNELS_PER_LANE,), (tap * CHANNEL_BLOCKS + block,)
                ),
            )
    conv_out = cute.make_rmem_tensor(cute.make_layout(CHANNELS_PER_LANE), BFloat16)
    conv_out.store(silu.load().to(BFloat16))
    return conv_out


@cute.jit
def _gates(a, b, A_log, dt_bias):
    """alpha = exp(-exp(A_log) softplus(a + dt_bias)) (softplus threshold 20), beta = sigmoid(b)."""
    dt = a + dt_bias
    softplus_value = cute.math.log2(
        Float32(1.0) + cute.math.exp2(dt * Float32(LOG2_E), approx=True, ftz=True),
        approx=True,
        ftz=True,
    ) * Float32(1.0 / LOG2_E)
    softplus_dt = softplus_value if dt <= Float32(SOFTPLUS_THRESHOLD) else dt
    decay = cute.math.exp2(A_log * Float32(LOG2_E), approx=True, ftz=True)
    alpha = cute.math.exp2(
        -decay * softplus_dt * Float32(LOG2_E), approx=True, ftz=True
    )
    beta = cute.math.div(
        Float32(1.0),
        Float32(1.0) + cute.math.exp2(-b * Float32(LOG2_E), approx=True, ftz=True),
        full=True,
    )
    return alpha, beta


@cute.jit
def _gated_norm_fp8(
    gdn_out,
    unit_z,
    norm_weights,
    out,
    out_bf16,
    out_row,
    lane,
    eps,
    scale_reciprocal,
    live,
    write_bf16: cutlass.Constexpr[bool],
):
    """Helper warp: gated RMSNorm of one V head's 128 BF16 core outputs (lane: 4 of them), y = bf16(core inv_rms w
    silu(z)) (zero for padding), FP8 E4M3 of y / scale with saturation; one 4-B store per lane (8 B for BF16 y)."""
    words_per_lane = NORM_OUTPUTS_PER_LANE // 2
    core_words = cute.make_rmem_tensor(cute.make_layout(words_per_lane), Int32)
    z_words = cute.make_rmem_tensor(cute.make_layout(words_per_lane), Int32)
    cute.autovec_copy(
        cute.local_tile(cute.recast_tensor(gdn_out, Int32), (words_per_lane,), (lane,)),
        core_words,
    )
    cute.autovec_copy(
        cute.local_tile(cute.recast_tensor(unit_z, Int32), (words_per_lane,), (lane,)),
        z_words,
    )
    values = cute.make_rmem_tensor(cute.make_layout(NORM_OUTPUTS_PER_LANE), Float32)
    z_values = cute.make_rmem_tensor(cute.make_layout(NORM_OUTPUTS_PER_LANE), Float32)
    _unpack_bf16_words(core_words, values)
    _unpack_bf16_words(z_words, z_values)
    sum_of_squares = cute.math.fma(values[0], values[0], values[1] * values[1])
    for element in cutlass.range_constexpr(2, NORM_OUTPUTS_PER_LANE):
        sum_of_squares = cute.math.fma(values[element], values[element], sum_of_squares)
    for offset in [16, 8, 4, 2, 1]:
        sum_of_squares = sum_of_squares + cute.arch.shuffle_sync_bfly(
            sum_of_squares, offset=offset
        )
    mean_square = cute.math.div(sum_of_squares, Float32(HEAD_DIM), full=True)
    inverse_rms = cute.math.div(
        Float32(1.0),
        cute.math.sqrt(mean_square + eps, approx=True, ftz=True),
        full=True,
    )
    normalized = cute.make_rmem_tensor(cute.make_layout(NORM_OUTPUTS_PER_LANE), Float32)
    for element in cutlass.range_constexpr(NORM_OUTPUTS_PER_LANE):
        z_value = z_values[element]
        silu_z = (
            cute.math.div(
                Float32(1.0),
                cute.math.exp2(z_value * Float32(-LOG2_E), approx=True, ftz=True)
                + Float32(1.0),
                full=True,
            )
            * z_value
        )
        value = inverse_rms * values[element] * Float32(norm_weights[element]) * silu_z
        normalized[element] = value if live else Float32(0.0)
    normalized_bf16 = cute.make_rmem_tensor(
        cute.make_layout(NORM_OUTPUTS_PER_LANE), BFloat16
    )
    normalized_bf16.store(normalized.load().to(BFloat16))
    rounded = cute.make_rmem_tensor(cute.make_layout(NORM_OUTPUTS_PER_LANE), Float32)
    _unpack_bf16_words(cute.recast_tensor(normalized_bf16, Int32), rounded)
    out_fp8 = cute.make_rmem_tensor(
        cute.make_layout(NORM_OUTPUTS_PER_LANE), out.element_type
    )
    out_fp8.store((rounded.load() * scale_reciprocal).to(out.element_type))
    vector = out_row * WARP_THREADS + lane
    cute.autovec_copy(
        out_fp8, cute.local_tile(out, (NORM_OUTPUTS_PER_LANE,), (vector,))
    )
    if cutlass.const_expr(write_bf16):
        cute.autovec_copy(
            normalized_bf16,
            cute.local_tile(out_bf16, (NORM_OUTPUTS_PER_LANE,), (vector,)),
        )


@cute.jit
def _qk_helper_warp(
    input_qkv,
    input_conv_state,
    input_conv_weight,
    input_unit,
    qk_ring,
    barriers: RingBarriers,
    num_heads_v: cutlass.Constexpr[int],
    conv_layout: cutlass.Constexpr[int],
    input_stages: cutlass.Constexpr[int],
    qk_stages: cutlass.Constexpr[int],
    item_claims,
):
    """q/k helper (warp 1), per unit that starts an item in this CTA (an item claim's first unit, every one-unit
    claim): conv + SiLU of the item's q (lanes 0-15) and k (lanes 16-31) channels (new history written back in place),
    L2 norm (q also times 1/sqrt(128)) into the q/k ring."""
    heads_per_qk = num_heads_v // NUM_HEADS_QK
    head_units = item_claims * heads_per_qk
    lane = cute.arch.lane_idx()
    unit_count = Int32(0)
    item_count = Int32(0)
    cute.arch.mbarrier_wait(barriers.input_full, 0)
    unit = input_unit[0]
    while unit >= 0:
        stage = unit_count % input_stages
        if unit < head_units and unit % heads_per_qk != 0:
            cute.arch.mbarrier_arrive(barriers.input_written + stage)
        else:
            qk_stage = item_count % qk_stages
            cute.arch.mbarrier_wait(
                barriers.qk_empty + qk_stage, ((item_count // qk_stages) % 2) ^ 1
            )
            conv_out = _conv_block(
                input_qkv, input_conv_state, input_conv_weight, stage, lane, conv_layout
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.mbarrier_arrive(barriers.input_written + stage)
            _qk_normalize(conv_out, qk_ring, qk_stage, lane)
            cute.arch.mbarrier_arrive(barriers.qk_full + qk_stage)
            item_count = item_count + 1
        unit_count = unit_count + 1
        stage = unit_count % input_stages
        cute.arch.mbarrier_wait(
            barriers.input_full + stage, (unit_count // input_stages) % 2
        )
        unit = input_unit[stage]


@cute.jit
def _qk_normalize(conv_out, qk_ring, qk_stage, lane):
    """q/k helper: L2 norm of the lane's 8 conv outputs over its 16-lane half (q: lanes 0-15, also times
    1/sqrt(128); k: lanes 16-31) into the q/k ring."""
    values = cute.make_rmem_tensor(cute.make_layout(CHANNELS_PER_LANE), Float32)
    _unpack_bf16_words(cute.recast_tensor(conv_out, Int32), values)
    sum_of_squares = Float32(0.0)
    for element in cutlass.range_constexpr(CHANNELS_PER_LANE):
        sum_of_squares += values[element] * values[element]
    for offset in [8, 4, 2, 1]:
        sum_of_squares += cute.arch.shuffle_sync_bfly(sum_of_squares, offset=offset)
    inverse_norm = cute.math.rsqrt(
        sum_of_squares + Float32(L2_NORM_EPS), approx=True, ftz=True
    )
    if lane < 16:
        inverse_norm = inverse_norm * Float32(HEAD_DIM**-0.5)
    for element in cutlass.range_constexpr(CHANNELS_PER_LANE):
        values[element] = values[element] * inverse_norm
    cute.autovec_copy(
        values,
        cute.local_tile(
            qk_ring[qk_stage, lane // 16, None], (CHANNELS_PER_LANE,), (lane % 16,)
        ),
    )


@cute.jit
def _norm_unit(
    unit_count,
    head_ring,
    operand_z,
    operand_unit,
    operand_slot,
    barriers: RingBarriers,
    norm_weights,
    out,
    out_bf16,
    lane,
    eps,
    scale,
    write_bf16: cutlass.Constexpr[bool],
    operand_stages: cutlass.Constexpr[int],
    head_stages: cutlass.Constexpr[int],
):
    """v helper: the gated RMSNorm + FP8 of unit number unit_count, whose 128 core outputs the compute warpgroup
    put in the head ring."""
    head_stage = unit_count % head_stages
    operand_stage = unit_count % operand_stages
    cute.arch.mbarrier_wait(
        barriers.head_full + head_stage, (unit_count // head_stages) % 2
    )
    unit = operand_unit[operand_stage]
    slot = operand_slot[operand_stage]
    _gated_norm_fp8(
        head_ring[head_stage, None],
        operand_z[operand_stage, None],
        norm_weights,
        out,
        out_bf16,
        unit,
        lane,
        eps,
        cute.math.rcp(Float32(scale)),
        slot > 0,
        write_bf16,
    )
    cute.arch.mbarrier_arrive(barriers.head_empty + head_stage)
    cute.arch.mbarrier_arrive(barriers.operand_empty + operand_stage)


@cute.jit
def _v_helper_warp(
    input_qkv,
    input_z,
    input_conv_state,
    input_conv_weight,
    input_ba,
    input_unit,
    input_slot,
    operand_v,
    operand_z,
    operand_gates,
    operand_unit,
    operand_slot,
    head_ring,
    barriers: RingBarriers,
    A_log,
    dt_bias,
    norm_weight,
    out_scale,
    out,
    out_bf16,
    eps,
    num_heads_v: cutlass.Constexpr[int],
    conv_layout: cutlass.Constexpr[int],
    write_bf16: cutlass.Constexpr[bool],
    input_stages: cutlass.Constexpr[int],
    operand_stages: cutlass.Constexpr[int],
    head_stages: cutlass.Constexpr[int],
    ba_input: cutlass.Constexpr[bool],
):
    """v helper (warp 3), per unit: conv + SiLU of the head's v (lanes 0-15, 8 channels each), z, and the gates from
    the BA partials (the ba-input kernel: from the token's row of ba in the input stage) into the operand ring; then
    the gated RMSNorm + FP8 of the previous unit."""
    lane = cute.arch.lane_idx()
    # the parameters are loaded here and converted where they are used: a conversion here would wait for the cold
    # loads before the first unit's v conv
    norm_weights = [
        norm_weight[NORM_OUTPUTS_PER_LANE * lane + e]
        for e in range(NORM_OUTPUTS_PER_LANE)
    ]
    scale = out_scale[0]
    # lane holds A_log / dt_bias of V heads lane and lane + 32
    lane_A_log = [A_log[lane]]
    lane_dt_bias = [dt_bias[lane]]
    if cutlass.const_expr(num_heads_v > WARP_THREADS):
        upper = (
            lane + WARP_THREADS
            if lane + WARP_THREADS < num_heads_v
            else num_heads_v - 1
        )
        lane_A_log.append(A_log[upper])
        lane_dt_bias.append(dt_bias[upper])
    unit_count = Int32(0)
    cute.arch.mbarrier_wait(barriers.input_full, 0)
    unit = input_unit[0]
    while unit >= 0:
        stage = unit_count % input_stages
        input_parity = (unit_count // input_stages) % 2
        slot = input_slot[stage]
        operand_stage = unit_count % operand_stages
        cute.arch.mbarrier_wait(
            barriers.operand_empty + operand_stage,
            ((unit_count // operand_stages) % 2) ^ 1,
        )
        if lane < V_BLOCKS:
            conv_out = _conv_block(
                input_qkv,
                input_conv_state,
                input_conv_weight,
                stage,
                V_FIRST_BLOCK + lane,
                conv_layout,
            )
            cute.autovec_copy(
                conv_out,
                cute.local_tile(
                    operand_v[operand_stage, None], (CHANNELS_PER_LANE,), (lane,)
                ),
            )
            z_values = cute.make_rmem_tensor(
                cute.make_layout(CHANNELS_PER_LANE), BFloat16
            )
            cute.autovec_copy(
                cute.local_tile(input_z[stage, None], (CHANNELS_PER_LANE,), (lane,)),
                z_values,
            )
            cute.autovec_copy(
                z_values,
                cute.local_tile(
                    operand_z[operand_stage, None], (CHANNELS_PER_LANE,), (lane,)
                ),
            )
        _, head_v = _unit_head(unit, num_heads_v)
        head_A_log = cute.arch.shuffle_sync(
            Float32(lane_A_log[0]), head_v % WARP_THREADS
        )
        head_dt_bias = cute.arch.shuffle_sync(
            Float32(lane_dt_bias[0]), head_v % WARP_THREADS
        )
        if cutlass.const_expr(num_heads_v > WARP_THREADS):
            upper_A_log = cute.arch.shuffle_sync(
                Float32(lane_A_log[1]), head_v % WARP_THREADS
            )
            upper_dt_bias = cute.arch.shuffle_sync(
                Float32(lane_dt_bias[1]), head_v % WARP_THREADS
            )
            head_A_log = upper_A_log if head_v >= WARP_THREADS else head_A_log
            head_dt_bias = upper_dt_bias if head_v >= WARP_THREADS else head_dt_bias
        if cutlass.const_expr(ba_input):
            a_value = Float32(input_ba[stage, num_heads_v + head_v])
            b_value = Float32(input_ba[stage, head_v])
        else:
            cute.arch.mbarrier_wait(barriers.ba_full + stage, input_parity)
            b_sum = input_ba[stage, 0, 0]
            a_sum = input_ba[stage, 0, 1]
            for warp in cutlass.range_constexpr(1, BA_WARPS):
                b_sum = b_sum + input_ba[stage, warp, 0]
                a_sum = a_sum + input_ba[stage, warp, 1]
            a_value = _bf16_round(a_sum)
            b_value = _bf16_round(b_sum)
        alpha, beta = _gates(a_value, b_value, head_A_log, head_dt_bias)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.mbarrier_arrive(barriers.input_written + stage)
        if lane == 0:
            operand_gates[operand_stage, 0] = alpha
            operand_gates[operand_stage, 1] = beta
            operand_unit[operand_stage] = unit
            operand_slot[operand_stage] = slot
        cute.arch.mbarrier_arrive(barriers.operand_full + operand_stage)
        if unit_count > 0:
            _norm_unit(
                unit_count - 1,
                head_ring,
                operand_z,
                operand_unit,
                operand_slot,
                barriers,
                norm_weights,
                out,
                out_bf16,
                lane,
                eps,
                scale,
                write_bf16,
                operand_stages,
                head_stages,
            )
        unit_count = unit_count + 1
        stage = unit_count % input_stages
        cute.arch.mbarrier_wait(
            barriers.input_full + stage, (unit_count // input_stages) % 2
        )
        unit = input_unit[stage]
    # end: unit -1 to the compute warpgroup, then the norm of the last unit
    operand_stage = unit_count % operand_stages
    cute.arch.mbarrier_wait(
        barriers.operand_empty + operand_stage, ((unit_count // operand_stages) % 2) ^ 1
    )
    if lane == 0:
        operand_unit[operand_stage] = -1
    cute.arch.mbarrier_arrive(barriers.operand_full + operand_stage)
    if unit_count > 0:
        _norm_unit(
            unit_count - 1,
            head_ring,
            operand_z,
            operand_unit,
            operand_slot,
            barriers,
            norm_weights,
            out,
            out_bf16,
            lane,
            eps,
            scale,
            write_bf16,
            operand_stages,
            head_stages,
        )


# ---------------------------------------------------------------- compute warpgroup
@cute.jit
def _load_quads(vector, lane_in_group):
    """The thread's 4 quads (head_dim_qk 32 j + 4 lane_in_group .. + 3) of a 128-entry FP32 vector: four 16-B loads."""
    quads = cute.make_rmem_tensor(
        cute.make_layout((QUADS, QUAD_ELEMENTS), stride=(QUAD_ELEMENTS, 1)), Float32
    )
    for quad in cutlass.range_constexpr(QUADS):
        cute.autovec_copy(
            cute.local_tile(
                vector, (QUAD_ELEMENTS,), (quad * ROW_GROUP_THREADS + lane_in_group,)
            ),
            quads[quad, None],
        )
    return quads


def _row_group_sum(partials):  # plain Python: the loops below unroll while tracing
    """Full row sums of the row group's rows from partials[held_row][half] (transposed butterfly over the 8 threads);
    returns the sum of held row 0."""
    sums = [
        partials[held_row][0] + partials[held_row][1]
        for held_row in range(len(partials))
    ]
    offset = ROW_GROUP_THREADS // 2
    # the partner at `offset` holds the rows with that permutation bit flipped
    while len(sums) > 1:
        half = len(sums) // 2
        sums = [
            sums[h] + cute.arch.shuffle_sync_bfly(sums[h + half], offset=offset)
            for h in range(half)
        ]
        offset //= 2
    total = sums[0]
    while offset >= 1:  # the partners left hold the same row, other quads
        total = total + cute.arch.shuffle_sync_bfly(total, offset=offset)
        offset //= 2
    return total


def _new_tile_state(rows):
    """[held row][quad][4]: the held rows of one head_dim_qk adjacent (packed FMAs pair held rows 0, 1 and 2, 3)."""
    return cute.make_rmem_tensor(
        cute.make_layout(
            (rows, QUADS, QUAD_ELEMENTS),
            stride=(1, QUAD_ELEMENTS * rows, rows),
        ),
        Float32,
    )


@cute.jit
def _gdn_tile_update(
    tile,
    v_values,
    state,
    tile_in_head,
    row_group,
    lane_in_group,
    row_permutation,
    normalized_k,
    alpha,
    beta,
    rows: cutlass.Constexpr[int],
):
    """The delta rule on one FP32 tile (64 head_dim_v rows), in place: state *= alpha; v_new = (v - state k) beta;
    state += k v_new. Row group row_group owns rows `rows` row_group + (row_permutation ^ held_row)."""
    tile_rows = [rows * row_group + row_permutation]
    for held_row in cutlass.range_constexpr(1, rows):
        tile_rows.append(rows * row_group + (row_permutation ^ held_row))
    for held_row in cutlass.range_constexpr(rows):
        for quad in cutlass.range_constexpr(QUADS):
            loaded = cute.make_rmem_tensor(cute.make_layout(QUAD_ELEMENTS), Float32)
            cute.autovec_copy(
                cute.local_tile(
                    tile[tile_rows[held_row], None],
                    (QUAD_ELEMENTS,),
                    (quad * ROW_GROUP_THREADS + lane_in_group,),
                ),
                loaded,
            )
            for element in cutlass.range_constexpr(QUAD_ELEMENTS):
                state[held_row, quad, element] = loaded[element]
    prediction = [[Float32(0.0)] * 2 for _ in range(rows)]
    for quad in cutlass.range_constexpr(QUADS):
        for element in cutlass.range_constexpr(QUAD_ELEMENTS):
            for held_row in cutlass.range_constexpr(0, rows, 2):
                (state[held_row, quad, element], state[held_row + 1, quad, element]) = (
                    cute.arch.fma_packed_f32x2(
                        src_a=(
                            state[held_row, quad, element],
                            state[held_row + 1, quad, element],
                        ),
                        src_b=(alpha, alpha),
                        src_c=(Float32(0.0), Float32(0.0)),
                    )
                )
                (
                    prediction[held_row][quad // 2],
                    prediction[held_row + 1][quad // 2],
                ) = cute.arch.fma_packed_f32x2(
                    src_a=(
                        state[held_row, quad, element],
                        state[held_row + 1, quad, element],
                    ),
                    src_b=(normalized_k[quad, element], normalized_k[quad, element]),
                    src_c=(
                        prediction[held_row][quad // 2],
                        prediction[held_row + 1][quad // 2],
                    ),
                )
    prediction_0 = _row_group_sum(prediction)
    head_row = tile_in_head * TILE_ROWS + rows * row_group + row_permutation
    v_new_0 = (Float32(v_values[head_row]) - prediction_0) * beta
    v_new = [v_new_0]
    for held_row in cutlass.range_constexpr(1, rows):
        v_new.append(
            cute.arch.shuffle_sync_bfly(
                v_new_0, offset=held_row << permutation_shift(rows)
            )
        )
    for quad in cutlass.range_constexpr(QUADS):
        for element in cutlass.range_constexpr(QUAD_ELEMENTS):
            for held_row in cutlass.range_constexpr(0, rows, 2):
                (state[held_row, quad, element], state[held_row + 1, quad, element]) = (
                    cute.arch.fma_packed_f32x2(
                        src_a=(
                            normalized_k[quad, element],
                            normalized_k[quad, element],
                        ),
                        src_b=(v_new[held_row], v_new[held_row + 1]),
                        src_c=(
                            state[held_row, quad, element],
                            state[held_row + 1, quad, element],
                        ),
                    )
                )
    for held_row in cutlass.range_constexpr(rows):
        for quad in cutlass.range_constexpr(QUADS):
            stored = cute.make_rmem_tensor(cute.make_layout(QUAD_ELEMENTS), Float32)
            for element in cutlass.range_constexpr(QUAD_ELEMENTS):
                stored[element] = state[held_row, quad, element]
            cute.autovec_copy(
                stored,
                cute.local_tile(
                    tile[tile_rows[held_row], None],
                    (QUAD_ELEMENTS,),
                    (quad * ROW_GROUP_THREADS + lane_in_group,),
                ),
            )


@cute.jit
def _gdn_tile_output(
    state,
    gdn_out,
    tile_in_head,
    row_group,
    lane_in_group,
    row_permutation,
    normalized_q,
    rows: cutlass.Constexpr[int],
):
    """core = sum over head_dim_qk of state q for the thread's rows; one thread per row writes held row 0's value
    (BF16)."""
    partial = [[Float32(0.0)] * 2 for _ in range(rows)]
    for quad in cutlass.range_constexpr(QUADS):
        for element in cutlass.range_constexpr(QUAD_ELEMENTS):
            for held_row in cutlass.range_constexpr(0, rows, 2):
                (partial[held_row][quad // 2], partial[held_row + 1][quad // 2]) = (
                    cute.arch.fma_packed_f32x2(
                        src_a=(
                            state[held_row, quad, element],
                            state[held_row + 1, quad, element],
                        ),
                        src_b=(
                            normalized_q[quad, element],
                            normalized_q[quad, element],
                        ),
                        src_c=(
                            partial[held_row][quad // 2],
                            partial[held_row + 1][quad // 2],
                        ),
                    )
                )
    core_0 = _row_group_sum(partial)
    head_row = tile_in_head * TILE_ROWS + rows * row_group + row_permutation
    if (lane_in_group & ((1 << permutation_shift(rows)) - 1)) == 0:
        gdn_out[head_row] = BFloat16(core_0)


@cute.jit
def _compute_warpgroup(
    state_ring,
    operand_v,
    operand_gates,
    operand_unit,
    qk_ring,
    head_ring,
    barriers: RingBarriers,
    warpgroup,
    thread_in_warpgroup,
    num_heads_v: cutlass.Constexpr[int],
    state_stages: cutlass.Constexpr[int],
    operand_stages: cutlass.Constexpr[int],
    qk_stages: cutlass.Constexpr[int],
    head_stages: cutlass.Constexpr[int],
    item_claims,
    compute_warpgroups: cutlass.Constexpr[int],
):
    """Compute warpgroup `warpgroup` of compute_warpgroups: rows 64 / compute_warpgroups warpgroup .. of both tiles of
    every unit: the item's normalized q / k from the q/k ring (one entry per item started in this CTA, see
    _qk_helper_warp), v and gates from the operand ring, tile t from ring slot 2 unit + t, the rows' core outputs into
    the unit's head-ring stage."""
    heads_per_qk = num_heads_v // NUM_HEADS_QK
    head_units = item_claims * heads_per_qk
    rows = rows_per_group(compute_warpgroups)
    # rows `rows` row_group ..
    row_group = warpgroup * ROW_GROUPS + thread_in_warpgroup // ROW_GROUP_THREADS
    lane_in_group = thread_in_warpgroup % ROW_GROUP_THREADS
    row_permutation = (lane_in_group >> permutation_shift(rows)) & (rows - 1)
    unit_count = Int32(0)
    item_count = Int32(-1)
    cute.arch.mbarrier_wait(barriers.operand_full, 0)
    unit = operand_unit[0]
    while unit >= 0:
        operand_stage = unit_count % operand_stages
        if unit >= head_units or unit % heads_per_qk == 0:
            item_count = item_count + 1
        qk_stage = item_count % qk_stages
        cute.arch.mbarrier_wait(
            barriers.qk_full + qk_stage, (item_count // qk_stages) % 2
        )
        normalized_k = _load_quads(qk_ring[qk_stage, 1, None], lane_in_group)
        alpha = operand_gates[operand_stage, 0]
        beta = operand_gates[operand_stage, 1]
        head_stage = unit_count % head_stages
        cute.arch.mbarrier_wait(
            barriers.head_empty + head_stage, ((unit_count // head_stages) % 2) ^ 1
        )
        for tile_in_head in cutlass.range_constexpr(TILES_PER_UNIT):
            tile_count = unit_count * TILES_PER_UNIT + tile_in_head
            state_stage = tile_count % state_stages
            cute.arch.mbarrier_wait(
                barriers.state_full + state_stage, (tile_count // state_stages) % 2
            )
            state = _new_tile_state(rows)
            _gdn_tile_update(
                state_ring[state_stage, None, None],
                operand_v[operand_stage, None],
                state,
                tile_in_head,
                row_group,
                lane_in_group,
                row_permutation,
                normalized_k,
                alpha,
                beta,
                rows,
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.mbarrier_arrive(barriers.state_written + state_stage)
            normalized_q = _load_quads(qk_ring[qk_stage, 0, None], lane_in_group)
            _gdn_tile_output(
                state,
                head_ring[head_stage, None],
                tile_in_head,
                row_group,
                lane_in_group,
                row_permutation,
                normalized_q,
                rows,
            )
        cute.arch.mbarrier_arrive(barriers.head_full + head_stage)
        cute.arch.mbarrier_arrive(barriers.operand_empty + operand_stage)
        if unit >= head_units or unit % heads_per_qk == heads_per_qk - 1:
            cute.arch.mbarrier_arrive(barriers.qk_empty + qk_stage)
        unit_count = unit_count + 1
        operand_stage = unit_count % operand_stages
        cute.arch.mbarrier_wait(
            barriers.operand_full + operand_stage, (unit_count // operand_stages) % 2
        )
        unit = operand_unit[operand_stage]


# ---------------------------------------------------------------- launch
@cute.jit
def run_cutedsl_gdn(
    qkv: cute.Tensor,
    z: cute.Tensor,
    hidden: cute.Tensor,
    ba_weight: cute.Tensor,
    conv_state: cute.Tensor,
    conv_weight: cute.Tensor,
    ssm_state: cute.Tensor,
    indices: cute.Tensor,
    A_log: cute.Tensor,
    dt_bias: cute.Tensor,
    norm_weight: cute.Tensor,
    out_scale: cute.Tensor,
    out: cute.Tensor,
    out_bf16: cute.Tensor,
    tickets: cute.Tensor,
    eps: Float32,
    num_tokens: Int32,
    item_claims: Int32,
    grid_ctas: Int32,
    num_heads_v: cutlass.Constexpr[int],
    d_model: cutlass.Constexpr[int],
    conv_layout: cutlass.Constexpr[int],
    conv_slot_stride: cutlass.Constexpr[int],
    conv_tap_stride: cutlass.Constexpr[int],
    state_slot_stride: cutlass.Constexpr[int],
    write_bf16: cutlass.Constexpr[bool],
    state_stages: cutlass.Constexpr[int],
    input_stages: cutlass.Constexpr[int],
    operand_stages: cutlass.Constexpr[int],
    qk_stages: cutlass.Constexpr[int],
    head_stages: cutlass.Constexpr[int],
    store_groups: cutlass.Constexpr[int],
    resident_ctas: cutlass.Constexpr[int],
    static_units: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    cutedsl_gdn_kernel(
        qkv,
        z,
        hidden,
        ba_weight,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        out_bf16,
        tickets,
        eps,
        num_tokens,
        item_claims,
        num_heads_v,
        d_model,
        conv_layout,
        conv_slot_stride,
        conv_tap_stride,
        state_slot_stride,
        write_bf16,
        state_stages,
        input_stages,
        operand_stages,
        qk_stages,
        head_stages,
        store_groups,
        resident_ctas,
        static_units,
    ).launch(
        grid=(grid_ctas, 1, 1),
        block=(CTA_THREADS, 1, 1),
        stream=stream,
        max_number_threads=[CTA_THREADS, 1, 1],
        min_blocks_per_mp=1,
    )


@cute.jit
def run_cutedsl_gdn_ba_input(
    qkv: cute.Tensor,
    z: cute.Tensor,
    ba: cute.Tensor,
    conv_state: cute.Tensor,
    conv_weight: cute.Tensor,
    ssm_state: cute.Tensor,
    indices: cute.Tensor,
    A_log: cute.Tensor,
    dt_bias: cute.Tensor,
    norm_weight: cute.Tensor,
    out_scale: cute.Tensor,
    out: cute.Tensor,
    out_bf16: cute.Tensor,
    tickets: cute.Tensor,
    eps: Float32,
    num_tokens: Int32,
    item_claims: Int32,
    grid_ctas: Int32,
    num_heads_v: cutlass.Constexpr[int],
    conv_layout: cutlass.Constexpr[int],
    conv_slot_stride: cutlass.Constexpr[int],
    conv_tap_stride: cutlass.Constexpr[int],
    state_slot_stride: cutlass.Constexpr[int],
    write_bf16: cutlass.Constexpr[bool],
    state_stages: cutlass.Constexpr[int],
    input_stages: cutlass.Constexpr[int],
    operand_stages: cutlass.Constexpr[int],
    qk_stages: cutlass.Constexpr[int],
    head_stages: cutlass.Constexpr[int],
    store_groups: cutlass.Constexpr[int],
    resident_ctas: cutlass.Constexpr[int],
    static_units: cutlass.Constexpr[int],
    compute_warpgroups: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    threads = cta_threads(True, compute_warpgroups)
    cutedsl_gdn_ba_input_kernel(
        qkv,
        z,
        ba,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        out_bf16,
        tickets,
        eps,
        num_tokens,
        item_claims,
        num_heads_v,
        conv_layout,
        conv_slot_stride,
        conv_tap_stride,
        state_slot_stride,
        write_bf16,
        state_stages,
        input_stages,
        operand_stages,
        qk_stages,
        head_stages,
        store_groups,
        resident_ctas,
        static_units,
        compute_warpgroups,
    ).launch(
        grid=(grid_ctas, 1, 1),
        block=(threads, 1, 1),
        stream=stream,
        max_number_threads=[threads, 1, 1],
        min_blocks_per_mp=1,
    )


# state_stages 6 x 32 KB and input_stages 3 x 6400 B: about 216 of the 227 KB of shared memory.
DEFAULT_CONFIG = dict(
    state_stages=6,
    input_stages=3,
    operand_stages=2,
    qk_stages=3,
    head_stages=2,
    store_groups=1,
)
DEFAULT_STATIC_UNITS = 4  # static claims per resident CTA, the rest claimed through CLC
# one unit per claim (an item's R units on up to R CTAs, ordered by tickets) while rows x num_heads_v units are at most
# this many per SM; above it item claims (an item's R units in one CTA). With 148 SMs: 27B splits up to 4 rows, 35B
# up to 6 rows (measured)
DEFAULT_SPLIT_UNITS_PER_SM = 1.5
# the ba-input kernel's compute warpgroups: one. Two (each on half the rows of every tile) were no faster at 27B and
# 35B, 1-128 rows, and slower in 3 of 16 cells (+1.2 to +2.1 %); two running one tile each, slower in 7 (up to +7 %)
DEFAULT_COMPUTE_WARPGROUPS = 1


def item_claim_count(
    rows: int,
    num_heads_v: int,
    resident_ctas: int,
    split_units_per_sm: float,
    tail_units: bool = True,
) -> int:
    """How many claims take a whole item: none while the units are few (split_units_per_sm), else every item, except
    that when the items leave a last round of at most half the SMs (items % SMs <= SMs / 2) those items are claimed one
    unit at a time, so the last round spreads over all SMs."""
    items = rows * NUM_HEADS_QK
    if rows * num_heads_v <= split_units_per_sm * resident_ctas:
        return 0
    tail = items % resident_ctas
    return items - tail if tail_units and 0 < tail <= resident_ctas // 2 else items


def grid_ctas(num_claims: int, resident_ctas: int, static_units: int) -> int:
    return min(num_claims, resident_ctas) + max(
        0, num_claims - static_units * resident_ctas
    )


def _flat(t: torch.Tensor, align: int = 16) -> cute.Tensor:
    """A dynamic 1-D view covering a (possibly strided) tensor's whole footprint."""
    n = 1 + sum((d - 1) * s for d, s in zip(t.shape, t.stride(), strict=True))
    return from_dlpack(
        t.detach().as_strided((n,), (1,)), assumed_align=align
    ).mark_layout_dynamic()


def conv_layout_of(conv_state: torch.Tensor) -> Optional[int]:
    """The conv pool's layout code, or None if neither layout (or misaligned for the bulk copies)."""
    slot_stride, channel_stride, tap_stride = conv_state.stride()
    if conv_state.data_ptr() % 16 or slot_stride % 8:
        return None
    if channel_stride == CONV_STATE_LEN and tap_stride == 1:
        return CONV_DIM_FIRST
    if channel_stride == 1 and tap_stride % 8 == 0:
        return CONV_CHANNEL_LAST
    return None


class CuteDslGdn:
    """Host side of the BA-projection kernel for one geometry: compiles per binding (conv / state strides, parameter
    dtypes, BF16 output) and launches on the current stream. ``compile`` and ``__call__`` take the block's operands in
    the block's order, with b and a given as ``hidden, ba_weight``."""

    launcher = staticmethod(run_cutedsl_gdn)

    def __init__(
        self,
        device: torch.device,
        eps: float,
        num_heads_v: int,
        d_model: int,
        config=None,
        static_units: Optional[int] = None,
        split_units_per_sm: Optional[float] = None,
        tail_units: bool = True,
    ):
        self.device = device
        self.eps = float(eps)
        self.num_heads_v = num_heads_v
        self.d_model = d_model
        self.config = dict(DEFAULT_CONFIG, **(config or {}))
        self.static_units = (
            DEFAULT_STATIC_UNITS if static_units is None else static_units
        )
        self.resident_ctas = torch.cuda.get_device_properties(
            device
        ).multi_processor_count
        self.split_units_per_sm = (
            DEFAULT_SPLIT_UNITS_PER_SM
            if split_units_per_sm is None
            else split_units_per_sm
        )
        self.tail_units = tail_units
        self.compiled: dict = {}
        self._dummy_bf16 = None
        # q / k history tickets: 0 between launches (each launch takes exactly R per live (token, qk head))
        self.tickets = torch.zeros(TICKETS, dtype=torch.int32, device=device)

    def item_claims(self, rows: int) -> int:
        return item_claim_count(
            rows,
            self.num_heads_v,
            self.resident_ctas,
            self.split_units_per_sm,
            self.tail_units,
        )

    def key(self, conv_state, ssm_state, A_log, dt_bias, norm_weight, write_bf16: bool):
        return (
            conv_layout_of(conv_state),
            tuple(conv_state.stride()),
            ssm_state.stride(0),
            A_log.dtype,
            dt_bias.dtype,
            norm_weight.dtype,
            bool(write_bf16),
        )

    def _ba_args(self, *ba_operands) -> tuple:
        """The kernel arguments that carry b and a: here hidden and ba_weight."""
        hidden, ba_weight = ba_operands
        return (_flat(hidden), from_dlpack(ba_weight.reshape(-1), assumed_align=16))

    def _leading_constexprs(self) -> tuple:
        return (self.num_heads_v, self.d_model)

    def _trailing_constexprs(self) -> tuple:
        return ()

    def _args(
        self,
        qkv,
        z,
        ba_operands,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        out_bf16,
    ):
        rows = qkv.shape[0]
        hv = self.num_heads_v
        z2 = z.as_strided((rows, hv * HEAD_DIM), (z.stride(0), 1))
        if out_bf16 is None:
            if self._dummy_bf16 is None:
                self._dummy_bf16 = torch.zeros(
                    16, dtype=torch.bfloat16, device=qkv.device
                )
            out_bf16 = self._dummy_bf16
        out_view = from_dlpack(
            out.view(torch.uint8).reshape(-1), assumed_align=16
        ).mark_layout_dynamic()
        out_view.element_type = cutlass.Float8E4M3FN
        return (
            from_dlpack(qkv, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(z2, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            *self._ba_args(*ba_operands),
            _flat(conv_state),
            from_dlpack(conv_weight.reshape(-1), assumed_align=16),
            _flat(ssm_state),
            from_dlpack(indices, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(A_log, assumed_align=4),
            from_dlpack(dt_bias, assumed_align=4),
            from_dlpack(norm_weight, assumed_align=4),
            from_dlpack(out_scale.reshape(1), assumed_align=4),
            out_view,
            _flat(out_bf16.reshape(-1)),
            from_dlpack(self.tickets, assumed_align=16),
        )

    def _constexprs(self, conv_state, ssm_state, write_bf16):
        layout = conv_layout_of(conv_state)
        if layout is None:
            raise NotImplementedError(
                "cutedsl: conv_state must be [num_slots, conv_dim, 3] with stride(1, 2) == (3, 1) or "
                "stride(1) == 1, 16-byte aligned slots and taps; got strides "
                + str(list(conv_state.stride()))
            )
        c = self.config
        return (
            *self._leading_constexprs(),
            layout,
            conv_state.stride(0),
            conv_state.stride(2),
            ssm_state.stride(0),
            bool(write_bf16),
            c["state_stages"],
            c["input_stages"],
            c["operand_stages"],
            c["qk_stages"],
            c["head_stages"],
            c["store_groups"],
            self.resident_ctas,
            self.static_units,
            *self._trailing_constexprs(),
        )

    def _compile(
        self,
        qkv,
        z,
        ba_operands,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        out_bf16,
    ):
        rows = qkv.shape[0]
        key = self.key(
            conv_state, ssm_state, A_log, dt_bias, norm_weight, out_bf16 is not None
        )
        if key in self.compiled:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("cutedsl: compile requested inside CUDA-graph capture")
        args = self._args(
            qkv,
            z,
            ba_operands,
            conv_state,
            conv_weight,
            ssm_state,
            indices,
            A_log,
            dt_bias,
            norm_weight,
            out_scale,
            out,
            out_bf16,
        )
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        self.compiled[key] = cute.compile(
            self.launcher,
            *args,
            Float32(self.eps),
            Int32(rows),
            Int32(0),
            Int32(1),
            *self._constexprs(conv_state, ssm_state, out_bf16 is not None),
            stream,
        )

    def _launch(
        self,
        qkv,
        z,
        ba_operands,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        out_bf16,
    ):
        rows = qkv.shape[0]
        assert rows <= MAX_TOKENS
        key = self.key(
            conv_state, ssm_state, A_log, dt_bias, norm_weight, out_bf16 is not None
        )
        compiled = self.compiled.get(key)
        if compiled is None:
            raise RuntimeError(
                "cutedsl: no kernel compiled for this binding; run it once eagerly first"
            )
        item_claims = self.item_claims(rows)
        num_claims = (
            item_claims
            + rows * self.num_heads_v
            - item_claims * (self.num_heads_v // NUM_HEADS_QK)
        )
        args = self._args(
            qkv,
            z,
            ba_operands,
            conv_state,
            conv_weight,
            ssm_state,
            indices,
            A_log,
            dt_bias,
            norm_weight,
            out_scale,
            out,
            out_bf16,
        )
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled(
            *args,
            Float32(self.eps),
            Int32(rows),
            Int32(item_claims),
            Int32(grid_ctas(num_claims, self.resident_ctas, self.static_units)),
            stream,
        )

    def compile(
        self,
        qkv,
        z,
        hidden,
        ba_weight,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        out_bf16=None,
    ):
        self._compile(
            qkv,
            z,
            (hidden, ba_weight),
            conv_state,
            conv_weight,
            ssm_state,
            indices,
            A_log,
            dt_bias,
            norm_weight,
            out_scale,
            out,
            out_bf16,
        )

    def __call__(
        self,
        qkv,
        z,
        hidden,
        ba_weight,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        out_bf16=None,
    ):
        self._launch(
            qkv,
            z,
            (hidden, ba_weight),
            conv_state,
            conv_weight,
            ssm_state,
            indices,
            A_log,
            dt_bias,
            norm_weight,
            out_scale,
            out,
            out_bf16,
        )


class CuteDslGdnBaInput(CuteDslGdn):
    """Host side of the ba-input kernel: as :class:`CuteDslGdn`, with b and a given as one ``ba`` tensor
    ``[rows, 2 num_heads_v]`` BF16 (columns contiguous, 16-byte-multiple row stride) in place of ``hidden, ba_weight``;
    ``compute_warpgroups``: 1 or 2 (default DEFAULT_COMPUTE_WARPGROUPS)."""

    launcher = staticmethod(run_cutedsl_gdn_ba_input)

    def __init__(
        self,
        device: torch.device,
        eps: float,
        num_heads_v: int,
        compute_warpgroups: Optional[int] = None,
        config=None,
        static_units: Optional[int] = None,
        split_units_per_sm: Optional[float] = None,
        tail_units: bool = True,
    ):
        super().__init__(
            device,
            eps,
            num_heads_v,
            0,
            config,
            static_units,
            split_units_per_sm,
            tail_units,
        )
        self.compute_warpgroups = (
            DEFAULT_COMPUTE_WARPGROUPS
            if compute_warpgroups is None
            else compute_warpgroups
        )
        assert self.compute_warpgroups in (1, 2)

    def _ba_args(self, *ba_operands) -> tuple:
        (ba,) = ba_operands
        return (from_dlpack(ba, assumed_align=16).mark_layout_dynamic(leading_dim=1),)

    def _leading_constexprs(self) -> tuple:
        return (self.num_heads_v,)

    def _trailing_constexprs(self) -> tuple:
        return (self.compute_warpgroups,)

    def compile(  # type: ignore[override]
        self,
        qkv,
        z,
        ba,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        out_bf16=None,
    ):
        self._compile(
            qkv,
            z,
            (ba,),
            conv_state,
            conv_weight,
            ssm_state,
            indices,
            A_log,
            dt_bias,
            norm_weight,
            out_scale,
            out,
            out_bf16,
        )

    def __call__(  # type: ignore[override]
        self,
        qkv,
        z,
        ba,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        out_bf16=None,
    ):
        self._launch(
            qkv,
            z,
            (ba,),
            conv_state,
            conv_weight,
            ssm_state,
            indices,
            A_log,
            dt_bias,
            norm_weight,
            out_scale,
            out,
            out_bf16,
        )
