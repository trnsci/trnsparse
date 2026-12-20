# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.19.1] — 2026-12-20

### Changed

- Device conformance: with the suite's floor at SDK 2.34 (#156), the
  `complex-mv` `DEVICE_KNOWN` category is gone (#130). Complex `aten.mv` works
  on the device on 2.34: all 64 complex spmv cases passed in window 10.5 at
  LNC 2 and 1. The remaining rules match that run case for case (21 xfailed,
  0 XPASS).

### Fixed

- **`segment_sum` / `gather` keep no kernel result in a launch frame's locals
  (#154).** A launch that traces a kernel can keep its frames alive in a
  reference cycle until the cyclic GC runs. On Trn2 with SDK 2.33.1, nki
  0.7.0's tracer context kept the frontend frame that held it. A frame that
  outlives its call keeps its caller's frame, so every frame on that launch's
  stack kept its locals. After the first forced-split 4096-atom `gather`,
  that was 9.5 GB of device tensors, and the next call's 2 GiB blocks failed
  with `NRT_RESOURCE` and were retried (window 10 on #152). 6.6 GB of it was
  held only by trnsparse's own locals: the joined output (`gather` /
  `segment_sum`) and the chunk whose launch did not trace
  (`_kernel_launches`). `nki_segment_op` also held the traced chunks, and the
  register_autograd backwards bound their results the same way. None of
  those locals remain, so these results go at refcount zero. The traced
  launches' own operands and results stay with the op layer's frames until a
  collection: about 2.95 GB at that shape under nki 0.7.0. nki 0.8.0 (the
  `[torchneuron]` floor) resets that frame reference when tracing ends.
  trnsparse itself creates no reference cycle on these paths. A CPU test
  covers both cases: plain launches, and launches whose first call per shape
  leaves the same cycle inside the custom op.

### Added

- `scripts/repro_launch_cycle.py` (#154): a device check of whether kernel
  launches keep device tensors alive until the cyclic GC runs. It covers a
  minimal `@nki.jit` kernel (direct and as an `nki_op`), and trnsparse's
  forced-split `gather` over two consecutive calls. Per call it reports time,
  `NRT_RESOURCE` lines, device memory, the frames kept and the bytes they hold.
  `--tree` runs it on another checkout; `--emulate-trace-cycle` adds nki
  0.7.0's cycle. `--device cpu` checks the plumbing on the host.

## [0.19.0] — 2026-12-11

### Changed

- **`[torchneuron]` requires `nki>=0.8.0`** (Neuron SDK 2.34), validated on Trn2 in
  window 10.5 ([trnsci#205](https://github.com/trnsci/trnsci/issues/205)). SDK 2.33
  (NKI 0.7.0) is no longer supported on the native path. The `[neuron]` extra (the
  PyTorch/XLA lineage, Trn1) is unchanged.
- CI: the `nki-simulator` job runs nki 0.8.0 only; `nki-simulator (nki 0.8.0)` is
  the required check.

## [0.18.1] — 2026-12-09

### Fixed

- **A feature-split `segment_sum` / `gather` no longer joins its chunks
  with one device `torch.cat` past 2^29 bytes (#150).** At LNC=1 on Trn2
  (SDK 2.33.1), device aten `cat` into an output above 2^32 bytes writes to
  wrong places, including its own inputs' memory
  (aws-neuron/aws-neuron-sdk#1502). The forced split
  (`_SEG_MAX_BYTES = 2^31`) of a 4096-atom layer-1 `gather` (229376 x 5120
  fp32, 4.7e9 bytes) was wrong in 63 % of the elements; the one-launch
  result was exact. Default calls split only above 2^34 bytes, so MLIP-sized
  calls were not affected, but a split call that large at LNC=1 could have
  returned wrong values silently. A split call now joins its chunks one row
  block of at most 2^29 bytes at a time: each block is a device `cat` of the
  chunks' rows, copied into a contiguous block of a preallocated output.
  Each launch's input is cut from row blocks too (that cut was also a device
  `cat`, up to 2^34 bytes). The copies move bits, so results are bitwise
  equal to one launch. Peak memory is the output plus every chunk, as
  before. No copy writes a column slice of the output: on Trn2 that pattern
  took 17 s per forced-split 4096-atom `gather`, against 32.8 ms for 0.18.0's
  single `cat`, while the row-block join measured 30 ms (LNC=2) and 38 ms
  (LNC=1) on its own (#152). The row blocks default to 2^29 bytes
  (`_SEG_SLICE_BYTES`, `trnsparse._cat._SLICE_BYTES`), for the input cut and
  the join. With 2^31-byte blocks the forced-split 4096-atom `gather` took
  1.17 s, 36x as long as 0.18.0's 32.2 ms: each call's 2 GiB block
  allocations failed with `NRT_RESOURCE` and were retried, while an earlier
  call's device tensors stayed pinned until the cyclic GC ran (#154). With
  2^29-byte blocks it measured 45 ms, 1.40x 0.18.0, at LNC=2 (63 ms at
  LNC=1), exact with the inputs intact (window 10). On the native path a
  split call now runs through the `torch.autograd.Function` pair, as the XLA
  and simulator routes do, so its backward launches are split the same way.
  The other device `torch.cat` / `torch.stack` calls that can exceed 2^32
  bytes (`from_dense` values, BSR SpMM zero-block padding and complex `[Re | Im]`
  operands, attention head-dim padding, `kernel_matmul` complex operands and
  row-block padding, `sparse_add`, the attention double-backward rows, the
  pairwise-fold padding) go through `trnsparse._cat.cat`. It is `torch.cat`
  up to 2^32 bytes and builds larger outputs the same row-block way.

## [0.18.0] — 2026-11-28

### Fixed

- **PSUM accumulation groups now open with a matmul write
  (trnsci/trnsci#185).** The kernels zeroed their fp32 PSUM accumulators
  with `nl.zeros(..., buffer=nl.psum)` or a PSUM `memset` and then
  accumulated with `nc_matmul(..., accumulate=True)`. The `nc_matmul`
  documentation calls a matmul accumulating onto PSUM that a non-matmul
  instruction initialised undefined behaviour on NeuronCore-v3 (Trn2): the
  first matmul into a PSUM location must use `accumulate=False`. Device
  results have matched references so far, but the pattern could break with a
  compiler or runtime change. Now the first matmul of each group overwrites
  (`accumulate=False`, or `accumulate=k > 0` over a Python `range`) in the
  dense, BSR, screened and pre-transposed SpMM kernels, the screened-tile and
  row-group kernels, and the gather and static attention kernels (forward and
  backward). An accumulator is zeroed only when no matmul writes it (an
  empty padded group). The fused CG / power-iteration matvec tiles hold many
  groups (one per block row, interleaved, overlapping in the spread layout,
  none for an empty row), so a matmul of bf16 zeros (one partition) now
  zeroes each tile instead of the memset, one extra TensorE instruction per
  matvec PSUM tile; the partition-sum dot products, one matmul each, now
  overwrite instead. The GP kernel-matmul (`kernel_matmul`) tiles and
  `segment_sum` already opened their groups with `accumulate=False` and are
  unchanged. Simulator outputs are bitwise equal to the previous ones at
  every simulator test shape. `tests/test_psum_accumulate_lint.py` fails on
  the pattern.

- **`test_feature_chunks_bitwise` no longer depends on the CI host's CPU
  (#146).** The simulator runs `nc_matmul` as `np.matmul`, and OpenBLAS
  picks its sgemm kernel by CPU. On some kernels the fp32 sum order for a
  column changes with the matrix width, so the unaligned 700-column chunks
  (512 + 188-column matmuls) were not bitwise equal to one launch. The test
  then failed on some runners only. The unaligned case now uses integer
  messages, whose fp32 sums are exact in any order. The aligned case still
  uses random messages, since its matmul shapes match one launch's. Library
  code and hardware results are unchanged.

## [0.17.0] — 2026-11-25

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.1, native TorchNeuron) — see trnsci/trnsci#35.

Headline: the graph segment sum and row gather, `segment_sum` / `gather` / `segment_plan`, as deterministic TensorEngine kernels with registered backwards for the MLIP exemplar (#139, #140); they stay on the kernel past 2^31 bytes per call, with a padding mask for compile buckets (#141, #144). `kernel_matmul` / `KernelOperator` make the square operator's diagonal exact (#143), and the fused CG normaliser uses GpSimd rsqrt (trnsci/trnsci#173).

### Added

- **`segment_sum` / `gather`: the MLIP layer-1 width stays on the kernel
  from 4096 atoms up (#141).** #140 sent any operand above 2^31 bytes to
  device aten `index_add_` / `index_select`, which fail on trn2 at the
  4096-atom shape (E = 229376, F = 5120: 4.7e9 bytes). On trn2 one kernel
  launch is correct far past 2^31 bytes: bitwise equal to 2^31-byte chunks at
  4.7e9 bytes, and equal to the fp64 sum at 9.4e9 bytes (8000 atoms). The
  per-launch bound is now 2^34 bytes. Wider calls split the feature axis,
  one launch per chunk (a multiple of the kernel's 2048-column group, or of a
  512-column PSUM bank, when that wide) over the same plan. Columns are
  independent, so a split call is bitwise equal to one launch. Chunks are cut
  from row blocks of at most 2^31 bytes, because device aten copies a column
  slice of a larger view about 170x slower.
- **`segment_plan(idx, N, padding=mask)` (#141).** Edges marked in the mask
  (padding to a compile bucket) take no slots and are skipped by every sum
  over the plan. The slot count and the sums are those of the real edges
  alone, bitwise, wherever the padding points; NaN padding messages are never
  read. Before, padding piled on one segment raised every tile's slot count
  (56 to 72 at 1728 atoms, 2.9x at 8000).

- **`segment_sum(m, idx, N)` / `gather(h, idx)`: the graph segment sum
  (index-add) and row gather, each registered as the other's backward
  (#139).** This is the graph block of the MLIP exemplar
  (trnsci/trnsci#170), with MACE's `scatter_sum` semantics. Indices are
  int64 (or int32), sorted or not. `segment_plan(idx, N)` sorts the edges by
  segment once on the host (stable, int64) and builds the kernel layout. Pass
  it as `plan=` for every call over that neighbour list.
  - pytorch backend (the reference): `index_add_` / `index_select`, bitwise
    equal to the exemplar's reference blocks on the CPU.
  - NKI: two new kernels, `_segment_sum_kernel` and `_gather_rows_kernel`, as
    the `trnsparse::segment_sum_tiles` / `trnsparse::gather_rows` custom ops
    with `register_autograd`. Each 128-row output tile is a TensorEngine
    reduction: a 0/1 incidence tile (an iota compare) times 128 message rows
    gathered by indirect DMA. Products accumulate in fp32 PSUM over 8-slot
    chunks, and the chunks add in fp32 SBUF in order. No atomics and no
    scatter-add. The order is fixed by the plan, and tiles split between the
    physical cores with one writer each, so results are bitwise identical run
    to run and at LNC=1 / LNC=2 (confirmed on trn2, #140).
  - The gather kernel batches its indirect DMAs (a 2-D `vector_offset`):
    each DMA moves up to 32 × 128 rows, and the plan stores the gather index
    table in that block order. Blocks of 32, 16, 8, 4, 2 and 1 columns of 128
    edges cover the padded edge count, with no extra padding. With one DMA per
    128 rows, the gather took about 6.5 ms at the 1728-atom shape (F = 1) on
    trn2, 6× slower than aten `index_select`, because descriptor generation
    bounds it at about 7 µs per DMA. Batched, it takes 0.49 ms, against
    1.07 ms for `index_select` (#140).
  - Index safety (aws-neuron-sdk#1466, #1467, #1468): index arithmetic stays
    on the host in int64. The device sees int32 edge and row ids, moved by
    DMA unconverted, and fp32 row offsets in [-1, 127]. There is no
    flattened E·F or N·F index. Mostly empty tile ranges (such as
    N = 2^24 + 3 with six edges) use a compact layout: only occupied tiles
    are computed, and the rest are zero-filled.
  - Rolled loops: the traced program does not grow with E. The CPU NEFF
    compile takes about 4 s at the 1728-atom shape, the same as at 16 atoms.
  - Not on the host densify path: `spmm` over an incidence matrix densifies
    on the host and is unusable at 1728 atoms.
  - fp64 follows the suite policy (#84). Inputs above 2^31 bytes per launch
    split the feature axis (#141).
  - Tests:
    - CPU (`tests/test_segment.py`): a vendored slice of the exemplar's
      MACE-MP-0b2 capture (`tests/fixtures/mlip_graph_tiny.pt`), fp64
      gradcheck, the plan layout emulated in torch, index values above 2^24
      and E·F above 2^24.
    - Native ops on CPU (`tests/test_native_dispatch.py`).
    - Simulator (`tests/test_nki_segment_sim.py`).
    - MLIR verify and NEFF compile for every exemplar width (trn1, trn2,
      LNC 1 / 2).
    - Conformance cases.
    - Neuron (`tests/test_segment_neuron.py`): the 216- and 1728-atom
      shapes, determinism with an LNC dump / compare, more than 2^24 edges,
      the exemplar checker, and a timing harness against aten `index_add_`
      / `scatter_add_` / `index_select`.

### Fixed

- **`kernel_matmul` / `KernelOperator`: the square operator's diagonal is
  exact, K_ii = s, on every path (#143).** The distance expansion leaves
  D_ii = |x|² + |x|² − 2 x·x at about u·2|x|² instead of 0. Matérn-1/2's
  cusp at r = 0 turned that into sqrt(u·a·2|x|²) relative error in K_ii:
  6.5e-4 relative on the trn2 bench (n = 131072, ℓ = 0.05), and about
  3e-3 on single entries. The PyTorch path, the float64 reference and
  `KernelOperator.rows` now zero D_ii. The NKI kernel adds
  (s − K̃_ii)·V_i to each output row. It recomputes K̃_ii with the main
  loop's instructions, then takes the diagonal with `affine_select`, so the
  off-diagonal entries are unchanged bit for bit. The Matérn-1/2 bench error
  drops to 1.4e-5, and the cost is under 0.5% of throughput. `params`
  column 3 now carries s. Matérn-1/2 square-operator tolerances are
  fp32-class again (2e-5 on the PyTorch path, 5e-6 in the simulator).
- **Fused CG power-iteration normaliser: GpSimd rsqrt instead of ScalarE
  sqrt + reciprocal (trnsci/trnsci#173).** ScalarE sqrt is accurate (8.4e-7)
  only for inputs in [2^-52, 2^52], and reaches 6.2e-3 above 2^92. The
  normaliser's input is a squared norm of any size. GpSimd rsqrt is 1.1e-7
  over the whole fp32 range.
- The Matérn tiles keep ScalarE sqrt (trnsci/trnsci#173, measured on trn2).
  Their arguments sit in its accurate range, so per-entry error is ≤ 8e-6,
  the same as the GpSimd alternatives at the entry level. The alternatives
  cost 12–30% (rsqrt) to 96% (`power`) of the throughput. New probes:
  `benchmarks/probe_kmv_entries_trn2.py` (per-entry kernel accuracy) and
  `benchmarks/probe_scalare_sqrt_range_trn2.py` (sqrt error by input range).

## [0.16.1] — 2026-11-10

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: from_dense on the neuron device returns correct indices and values above 2^24 elements (silent, #134)

### Fixed

- **`from_dense` on the neuron device: wrong column indices and values for
  matrices of more than 2^24 elements** (silent, #134, trnsci/trnsci#135).
  The device `nonzero` / `torch.where` / `A[mask]` round the flat index
  `row * n + col` through fp32 above 2^24: on Trn2 a (2100, 8100) matrix
  with 4002 nonzeros came back with 19 wrong column indices. The indices now
  come from a host `nonzero` of the mask, and the values are gathered on the
  device in row blocks whose flat indices stay below 2^23 (a device
  `index_select` at indices above 2^24 is rounded as well).
  `BSRMatrix.from_dense` takes its block indices from the host mask too.
### Added

- Tests: device conformance runs are signal-only (trnsci/trnsci#35). Under
  `--backend nki --conformance-device neuron`, the four known device
  categories are marked `xfail(strict=False)` at run time by rule, each with
  its tracking issue: complex `aten.mv` unsupported on device (#130, 64
  cases), device float64 at fp32 precision (#137, 12), `test_cg_bsr`
  `dense_inverse` host `M` with a device `b` (#131, 8, test-side) and the fp16
  `screened_spmm` mask ulp flip (#132, 1, test-side). CPU runs are unmarked.
  A case that starts passing shows as XPASS. A device run prints passed,
  xfailed / XPASS by category and NEW failures; `--conformance-json PATH`
  writes the summary, and `scripts/conformance_expect.py` merges chunked
  runs (exit 1 on NEW failures). `tests/test_device_known.py` checks the rules
  on CPU.

## [0.16.0] — 2026-11-10

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: `cg_bsr(..., reduction=)` for LNC-invariant inner products and norms (opt-in, trnsci/trnsolver#128), and two silent fixes: `kernel_matmul` with a complex V dropped its imaginary part (#120), and the fused BSR CG / power kernels misread A at 65,536 fp32 blocks or more (#121, aws-neuron-sdk#1457).

### Added

- **`cg_bsr(..., reduction=None)`: LNC-invariant inner products and norms
  (trnsci/trnsolver#128).** `"pairwise"` folds the elementwise products with
  a fixed pairwise tree of device adds and finishes in float64 on the host
  (the same tree as `trnsolver.cg_block`, kept local in
  `trnsparse/_reduce.py`, so there is no trnsolver dependency). `"host64"`
  sums the product on the host in float64. `"device"` (the default, the
  previous behaviour) uses `torch.dot` / `torch.linalg.norm`. `None` reads
  `TRNSPARSE_CG_REDUCTION`. The folded modes are opt-in because a BSR
  matvec is cheap. Trn2, LNC=2, N = 100352 block-tridiagonal: 3.46 ms per
  iteration with `"device"`, 6.57 ms with `"pairwise"` (+90%) and 3.90 ms
  with `"host64"` (+13%).

### Fixed

- **`kernel_matmul` / `KernelOperator` with a complex V dropped its imaginary
  part** (silent, #120). 0.14.0 through 0.15.0 cast V to the real working
  dtype and returned `K @ Re(V)` as a real tensor, with no error (relative
  error 0.90 at n = 40). The kernel is real, so a complex V now runs as one
  real product on `[Re V, Im V]` (one launch on the NKI route, as `bsr_spmm`
  does, #78) and returns V's complex dtype. complex128 V follows the float64
  policy. Complex points `X` / `Y` (which lost their imaginary part the same
  way) raise `TypeError`, also in `kernel_matmul_reference`, whose complex V
  is now split the same way.
- **`cg_bsr_fused` / `power_iteration_bsr_fused` read A's blocks over 128
  partitions at a 32 MiB partition step once fp32 A stores 65,536 blocks or
  more** (#121, aws-neuron-sdk#1457). The kernels keep A's blocks side by side
  in one `(128, n_blocks * 128)` operand; with 65,536 or more fp32 (or
  bf16x2) blocks, or 131,072 or more bf16 ones, its memory rows are 32 MiB or
  more, the layout whose device reads are misdirected on Trn2 (the
  trnsci/trnblas#112 / trnsci/trntensor#123 rule, min(rows, 128) * row_bytes
  >= 2**32). Such reads are now DMAs of row blocks of at most 64 partitions
  (views of the same operand, no copies), each spanning at most 2 GiB + 1 MiB
  (`nki.kernels.dma_row_block`). Below the rule every read is the one
  full-partition DMA it was. On Trn2 at T = 256 dense (65,536 blocks), 0.11.0
  through 0.15.0 ran CG to its iteration cap with no error and returned x
  with true residual 3.9e6 (column matvec) / 1.7e7 (row); now 9 iterations,
  5e-7. A probe DMA of such an operand read partitions 64-127 wrong (max abs
  error 11); 64-row reads were bit-exact.

## [0.15.0] — 2026-11-04

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: `kernel_matmul` auto loop body up to 32 Y tiles at m >= 131072 (#108, #111): rbf R = 128 runs 18% faster, and fp32 error drops from 7.0e-7 to 5.3e-7 at m = 524288. A 2-slot SBUF scratch ring keeps the Matern kernels on NKI allocation at 32 tiles.

### Performance

- **`kernel_matmul`: the default loop body grows to 32 Y tiles at
  m >= 131072** (`_KMV_AUTO_GROUP_MAX` 16 -> 32, #108). Trn2, one logical
  core, n = m = 131072 and 524288, `rbf`: R = 128 goes from 4.3e10 to
  5.1e10 kernel entries/s (+18%, also at LNC=1), R = 768 +19%, R = 33
  +15% to +55% (it varies between runs), R = 1 +2%. Matern-5/2 gains
  12%, Matern-3/2 4-6%; Matern-1/2 loses 3% at R = 1 and gains 4% at
  R = 128 (both groups with the scratch ring below). The fp32 error falls
  with it, as the g + m/(128 g) model predicts: 7.0e-7 -> 5.3e-7 against
  float64 at m = 524288 (summation-bound case, positive V, lengthscale
  0.5). `kmv_group(m)` is still about sqrt(m / 128); smaller m and
  `TRNSPARSE_KMV_GROUP` are unchanged.
- **`kernel_matmul`: Matern intermediates share a 2-slot SBUF ring per
  loop body** (#108). NKI allocations live for their enclosing region, so
  the per-Y-tile temporaries of the Matern kernels (one to three 2 KiB
  tiles each) piled up across a body. Bodies of 24 Matern-5/2 tiles (20 at
  R >= 384), 32 Matern-3/2 tiles (24 at R >= 512) and 32 Matern-1/2 tiles
  at R >= 512 overflowed SBUF and silently fell back to neuronx-cc
  allocation (correct, but without NKI scheduling). Now every kernel keeps
  NKI's allocation at 32 tiles for every R checked (1 to 1500, rbf to
  3000) at LNC=1 and LNC=2. The
  instructions are the same, so the results are bit-identical at a given
  group, and at group 16 Matern-1/2 and Matern-3/2 run 23% and 14% faster
  (2.83e10 -> 3.49e10 and 2.78e10 -> 3.16e10 entries/s at n = 131072).

## [0.14.0] — 2026-11-04

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: `kernel_matmul` / `KernelOperator`, a fused kernel-matrix product for matrix-free GP and kernel methods (#93, #102, #103), cached eager NKI handles, and the trnsci float64 policy with a dtype guard at the kernel boundary; `cg_bsr` and `power_iteration_bsr` gradients and `from_scipy` dtypes fixed.

### Performance

- **Eager NKI kernel calls skip the per-call handle rebuild and the custom-op
  layer (same fix as trnblas#92).** On the native path a `trnsparse::`
  custom-op call cost about 0.1 ms of host time before the kernel was queued,
  against 0.016 ms for aten. Most of it went to nki's `Kernel.__call__`,
  which rebuilds the torch handle on every call, plus the `torch.library`
  layer. `dispatch._run` / `_launch` and the direct keyed-op calls (keyed
  `bsr_spmm`, attention forward and backward, fused CG and power iteration,
  `ShardedBSR` / `ShardedAttention`) now call a `torch_neuronx.wrap_nki`
  handle built once per kernel, with the op body's `int()` / `tuple()` /
  `float()` conversions of the static arguments. On trn2 (LNC=2), a
  256x256x128 `spmm_dense` launch drops from 0.126 to 0.036 ms of issue time
  (e2e 0.201 to 0.124 ms), a keyed `bsr_spmm` from 0.255 to 0.157 ms e2e, and
  `cg_bsr_fused` n=256 from 1.36 to 1.19 ms. Results are bit-identical.
  `torch.compile`, requires-grad, int64 and tensor-subclass inputs, and the
  composite `bsr_attn` / `bsr_attn_bwd` ops keep the custom op, as does
  the screened-tile op (`screened_tiles_keyed`, #61) for now. This is the
  same handle cache that `kernel_matmul` launches use (keyed there by
  operand shapes, one handle shared by every row block and core), so
  `TRNSPARSE_NKI_EAGER_HANDLE=0` turns both off;
  `scripts/bench_eager_handle.py` measures it.

### Added

- **`kernel_matmul` / `KernelOperator`: fused kernel-matrix product
  K(X, Y) @ V that never forms K** (#93, for trnsci/trnsci#109). RBF and
  Matern-1/2, 3/2, 5/2; per-dimension lengthscales; `noise * V` on the
  square operator. One NKI launch per application: squared distances as a
  TensorEngine matmul on augmented coordinates into PSUM, the kernel
  function on ScalarE straight from PSUM, the product with V on the
  TensorEngine. Coordinates are augmented and transposed on chip
  (`nl.load` + `nisa.nc_transpose`); tile loops are rolled
  (`nl.fori_loop`), so trace and compile time do not grow with n; ragged
  n, m and R are handled in the kernel. Both physical cores at LNC=2 with
  the same control flow on each, and bit-identical results at LNC=1 and
  LNC=2. Hyperparameters are a tensor argument (aws-neuron-sdk#1454).
  Eager launches use a cached `torch_neuronx.wrap_nki` handle (the
  trnblas#92 pattern). CPU tests: PyTorch path against float64
  `torch.cdist`; `nki.simulate` at LNC=1/2, MLIR verify and (with
  neuronx-cc) NEFF compile with NKI allocation at LNC=1/2.
  `benchmarks/bench_kernel_matmul_trn2.py` measures kernel entries/s
  against aten on the device and the host CPU at 2 threads and all vCPUs.
  `tile_mask` is reserved and raises for now.
- **`kernel_matmul`: row blocks spread across all visible logical
  NeuronCores** (#102). On trn2.3xlarge at LNC=2 (`neuron:0..3`, with
  `NEURON_RT_VISIBLE_CORES=0-3`) a row-blocked product issues its blocks
  round-robin over the cores. The block count rounds up to a multiple of
  the core count (`kmv_block_rows(..., parts=k)`; 20 blocks of 53248 rows
  on 4 cores at n = m = 2^20), so each core gets the same number. Y, V and
  params are staged through the host once and placed on each core before
  any kernel is queued. Launches are issued asynchronously from the calling
  thread (NKI tracing stays on one thread, aws-neuron-sdk#1453) and
  gathered in row order on the operands' device, bit-identical to one
  core. `TRNSPARSE_KMV_CORES`: `auto` (default: every visible core when
  `n * m` exceeds the 6e10-entry block budget, else one), `all`, or an
  int. `TRNSPARSE_KMV_THREADS=1` is a fallback that issues each core's
  blocks from a worker thread, after the first block per core has been
  launched on the calling thread. Target: n = 2^20 from about 42 s to about
  11 s per apply on 4 cores. CPU stand-in tests cover block-to-core
  assignment, per-core placement and the gather (bitwise against single
  core). A neuron test compares multi-core with single-core bitwise and
  skips below 2 visible cores.

### Changed

- **`kernel_matmul`: about 70% fewer instructions per launch** (#103). The
  Trn2 profile on #93 showed the kernel issue-bound: 41% of a launch with
  no engine active. The @V product now takes V's tile as the stationary
  operand and the kernel tile as the moving one. That makes one
  `nc_matmul` per 128 columns of V over all 512 X points of a tile, where
  it was four (one per 128-row chunk, kernel tile stationary). The
  accumulator, out^T, is now one PSUM bank per 128 columns, against four,
  and is transposed back (`nisa.nc_transpose`) once per output block.
  The freed PSUM holds a ring of distance tiles, so a loop body is no
  longer capped at 4 Y tiles. Each body loads its V rows in one DMA,
  against one per Y tile. The body size now defaults to `kmv_group(m)`:
  about sqrt(m / 128) Y tiles, from 4 to 16 (`TRNSPARSE_KMV_GROUP` still
  overrides it, 1 to 32).
  - Instructions per launch, n = 131072, LNC=2, both physical cores,
    counted from the compiled NEFF: **11.5M before, 3.5M now** at group
    16; 6.2M with the old body of 4. That is 44 against 13 instructions per
    128 x 512 tile per core.
  - **Summation order:** with a body of 4 Y tiles (m < 3200 by default,
    or `TRNSPARSE_KMV_GROUP=4`) the summation order matches 0.13.0.
    That holds in the simulator, with its matmul summed in contraction
    order like the TensorEngine. On Trn2 hardware it does not: group 4
    differs from 0.13.0 by up to about 1.5e-5, with unchanged error against
    float64 (#107). Larger bodies change where the PSUM partial sums are
    split, so the bits change.
  - **Error against float64** goes from about g + m/(128 g) fp32 roundings
    to its minimum: at m = 131072 the max relative error drops from
    9.0e-7 to 5.2e-7 (simulator, rbf and Matern-5/2, R = 1 and 33).
  - Bit-identical at LNC=1 and LNC=2, across row blocks and across cores,
    as before: the body size depends on m only.
  - The simulator tests now run `nc_matmul` as a sum in contraction order
    (numpy's BLAS rounds a column differently with the moving operand's
    width). So the LNC=1 against LNC=2 and row-blocked checks are bitwise
    at every d and every ragged tail. The ragged tails were tolerance-only
    before.
  - `benchmarks/bench_kernel_matmul_trn2.py --dump DIR` saves the results,
    to compare two checkouts with `--compare`.
- **float64 under `auto` now computes in torch at float64 accuracy
  (previously cast to fp32 on the NKI path)** — the trnsci suite fp64
  policy (#84). Trainium computes float64 at fp32 precision, so no kernel
  can give a float64-accurate result. For `spmm`, `bsr_spmm`,
  `screened_spmm`, `block_sparse_attention_tiled` (forward and backward),
  `cg_bsr` (through `bsr_spmm`), `cg_bsr_fused` and
  `power_iteration_bsr_fused`, a float64 value operand (and complex128 in
  `bsr_spmm`, whose complex path runs as real kernel launches):
  - under `set_backend("auto")` (the default) takes the PyTorch path that
    `set_backend("pytorch")` takes, at float64 accuracy, and no kernel runs
    (the fused solvers take their host path);
  - under an explicit `set_backend("nki")` is cast to fp32 (complex64) for
    the kernel as before, now with a one-time `UserWarning` per op saying
    precision is reduced to fp32;
  - under `TRNSPARSE_REQUIRE_NKI=1` raises `NotImplementedError` (on either
    backend; this takes precedence over the explicit-nki cast).

  The result dtype always equals the pytorch backend's for the same inputs,
  including bf16 / fp16 and mixed-dtype promotion; a kernel result computed
  in fp32 is cast to that dtype. Callers of 0.2.0 through 0.13.0 who
  relied on float64 inputs running on the kernels under `auto` now get
  torch (more precise; on the host or device aten instead of the kernel):
  pass float32 operands, or select `set_backend("nki")`, to keep the
  kernel. float64 validation runs under REQUIRE_NKI must pass fp32 operands
  (or call the autograd Functions directly, as the hardware gradchecks do).
  Lands in 0.14.0. `screened_spmm` decides on `A` and `B`; a float64 bound
  vector `diag_integrals` alone does not change the route. See
  docs/architecture.md, "Precision and dtypes".

  **float64 on the `neuron` device runs on the host under `auto`.** Device
  aten computes float64 at fp32 precision as well (measured on Trn2), so
  the torch path alone does not give float64 accuracy for device-resident
  data. When a float64 / complex128 operand of `spmv`, `spmm`,
  `spmv_symmetric`, `bsr_spmm`, `screened_spmm`,
  `block_sparse_attention_tiled` (forward and backward), `cg_bsr`,
  `chebyshev_bsr`, `richardson_bsr`, `power_iteration_bsr` or the
  `jacobi_preconditioner_bsr` preconditioner lives on a `neuron` device
  (dense, or a CSR / COO / BSR matrix's values), the operands are copied to
  the host, host torch computes at float64, and the result returns to the
  dense operand's device in float64, with one `UserWarning` per op ("float64
  on the neuron device is computed on the host for float64 accuracy (device
  arithmetic is fp32); pass float32 to stay on device").
  `TRNSPARSE_FP64_ON_DEVICE=1` keeps device aten (fp32 precision, no
  copies). Host-resident float64, explicit `nki` and the pytorch backend
  are unchanged; the fused solvers already ran float64 on the host.
  **`TRNSPARSE_REQUIRE_NKI=1` raises for float64 / complex128 on the neuron
  device** at every public op (backends `auto` and `nki`, also with
  `TRNSPARSE_FP64_ON_DEVICE=1`), before any host copy or kernel. Before, the
  routes with no kernel (CSR `spmv`, `spmv_symmetric`, `spmm`, the Jacobi
  preconditioner) ran device aten at fp32 precision with no error under
  REQUIRE_NKI and `auto` (Trn2 conformance: `test_spmv[float64-*]` rel err
  1e-8..2e-7 against the 1e-10 tolerance).

  `kernel_matmul` / `KernelOperator` (#93, new in this release) follow the
  same rules through `dispatch._fp64_route`: under REQUIRE_NKI float64 now
  raises `NotImplementedError` (it raised `TypeError`), and the explicit-nki
  fp32 warning fires once per op (it fired on every call). Integer, bool and
  complex inputs on the NKI path take the PyTorch path, as the pytorch
  backend does (they raised `TypeError`), or raise `NotImplementedError`
  under REQUIRE_NKI. Device-resident float64 under `auto`: `kernel_matmul`
  is guarded like the other ops, and a float64 `KernelOperator` bound for
  the neuron device is built and applied on the host (one `UserWarning`),
  returning each product on V's device.

### Fixed

- **No NKI kernel is reached with an operand dtype it does not take** (one
  guard at the kernel boundary; trnsci/trnsci#35, the class of #78 and #79).
  At each entry (`spmm`, `bsr_spmm`, `screened_spmm`,
  `block_sparse_attention_tiled` forward and backward), integer and bool
  values, and complex values except in `bsr_spmm` (real kernel launches,
  #78), now take the PyTorch path that `set_backend("pytorch")` takes, or
  raise `NotImplementedError` under `TRNSPARSE_REQUIRE_NKI`. Before, they went
  into the fp32/bf16 kernels on the NKI and auto backends: complex operands of
  `spmm` / `screened_spmm` reached the kernel unchanged, the static attention
  kernels cast complex Q/K/V to fp32 (imaginary part dropped), the static
  `bsr_spmm` and attention kernels cast integers to fp32 and back, and
  REQUIRE_NKI failed with whatever error the kernel raised. float64 follows
  the fp64 policy below (#84); fp32, bf16 and fp16 are unchanged. Every
  launch now also checks a per-kernel, per-operand dtype table itself
  (`_KERNEL_OPERAND_DTYPES`: the native op table, `_run` on the XLA path and
  the simulator) and raises `TypeError` naming the op and dtypes, so a future
  wrapper without the entry check cannot hand a kernel an unsupported dtype.
  The eager-handle fast path (`_native_call`, and `_kmv_launch` for
  `kernel_matmul`, whose kernels `kmv_self` / `kmv_cross` / `kmv_selfblk`
  are now in the table as fp32-only) skips the guarded op body, so it checks
  the table itself before the launch.
  Affects every release with NKI kernels, through 0.13.0.

- **`spmm` with a 1-D `B` raised on the NKI path (#105).** Affected
  0.2.0–0.13.0: under `set_backend("nki")` / `"auto"` on a Neuron host,
  `spmm(A, b)` with a vector `b` failed in the NKI GEMM wrapper with
  `ValueError: not enough values to unpack (expected 2, got 1)`, while the
  pytorch backend returns `A @ b` of shape `(m,)`. The vector now goes to the
  kernel as one column and the result is squeezed back. Matrix `B` is
  unchanged.

- **`kernel_matmul` no longer hits the Neuron runtime's 30 s execution
  timeout at n >= 1e6** (#100). One launch at n = 2^20, R = 33 takes about
  40 s at LNC=2 and 80 s at LNC=1 on Trn2 and failed with `NRT status 5`.
  Products above 6e10 kernel entries (`n * m`; the rate is flat in R, so
  the budget is not weighted by d + R) now run as host-side row blocks of
  X: the fewest launches the budget allows, split into equal blocks of a
  multiple of 1024 rows (19 launches of 55296 rows at n = m = 2^20, about
  2.2 s each at LNC=2 and 4.5 s at LNC=1), R kept whole. Large blocks keep
  the fixed per-launch cost (~75 ms, staging Y) near 1% of the run; Y, V
  and params are placed on the device once for all blocks. The ragged last
  block is zero-padded (less than 1024 rows per block), so every launch has
  one shape, one compile and one cached `wrap_nki` handle (now keyed per
  kernel and shape). Blocks of the square operator use a new
  `_kmv_selfblk_kernel` (custom op `trnsparse::kmv_selfblk`) that adds
  `noise * V` for the block's rows in the same fused epilogue, so blocked
  results are bit-identical to one launch. Below the budget nothing
  changes. `TRNSPARSE_KMV_BLOCK_WORK` overrides the budget.

- **`cg_bsr` raised `UnboundLocalError` with `max_iter=0` or on a first-step
  breakdown, and reported `iters=max_iter` on any breakdown** (#71, #86).
  `r_norm` was only assigned inside the loop, so `max_iter=0`, `A p = 0`
  (e.g. a zero matrix) or `p . A p = 0` at k=0 (an exact `x0` with `tol=0`)
  raised. A later breakdown (`|p . A p| < 1e-30`, e.g. after exact
  convergence with `tol=0`) returned `iters = max_iter` (500 or 1000 for a
  1-2 step solve). `cg_bsr` now returns the number of steps actually taken
  and the residual of the returned `x`; `max_iter=0` gives
  `(x0, 0, ||b - A x0|| / ||b||)`. Solutions are unchanged. Affects 0.3.2
  through 0.13.0.
- **`power_iteration_bsr` gave silently wrong gradients** (#96), as
  `cg_bsr` did (#70). The norms were taken with `.item()`, so autograd
  differentiated the iterations with frozen normalisation instead of the
  eigenvector, and `v0` received a spurious gradient. The eigenvector now
  differentiates as the exact unit eigenvector of `A` (implicit
  differentiation of `A v = lam v`, `||v|| = 1`): backward solves a dense
  bordered `(N+1) x (N+1)` system, so it costs O(N^3), and gives
  `grad_A = -w v^T` on the stored blocks. `v0` gets no gradient, the
  eigenvalue stays a Python float, and backward raises `NotImplementedError`
  for complex `A`. Forward values are unchanged. Affects 0.3.2 through 0.13.0.
- **`from_scipy` downcast float64 and integer matrices to float32** (silent,
  #69). Every real scipy matrix was stored as float32 (float64 rounded to
  ~3e-8 relative error; int64 exact only up to 2^24) and complex128 as
  complex64, which contradicted the "zero-copy" description in
  docs/migration_scipy.md. The values now keep the scipy dtype, and for CSR
  input share memory with `sp_matrix.data`. Affects 0.1.1 through 0.13.0.
  **Behaviour change:** float64 scipy input now gives a float64 matrix, so
  mixing it with float32 vectors (`spmv(from_scipy(M64), x32)`) raises the
  usual torch dtype-mismatch error; cast one side (`M.astype(np.float32)`).
  docs/migration_scipy.md no longer refers to a nonexistent `.to_scipy()`.
- **`cg_bsr` gave silently wrong gradients** (#70). The CG step sizes were
  taken with `.item()`, so autograd differentiated a frozen-coefficient
  polynomial in `A` applied to `b`, not the solve: with `b` along an
  eigenvector (one-step convergence) `b.grad` was ~20% off `A^{-1} g`, and
  `A.blocks.grad` had the same problem. `cg_bsr` now differentiates as the
  exact solve (implicit differentiation, like `torch.linalg.solve`):
  backward runs a second CG solve `A lam = grad_x` with the same
  `tol` / `max_iter` / `M`, giving `grad_b = lam` and
  `grad_A = -lam x^H` on the stored blocks. `x0` and `M` no longer receive
  gradients. Forward values are unchanged. Affects 0.3.2 through 0.13.0.
- **`cg_bsr_fused` / `power_iteration_bsr_fused` gave wrong results for
  complex, integer and bool inputs** (silent, #85). Both pack A and the
  vectors into real float tiles, so on every backend (including
  `set_backend("pytorch")`) a complex A or b lost its imaginary part, and an
  integer or bool b gave a truncated x of b's dtype. They (and
  `prepare_cg_bsr`) now raise `TypeError` for a non-real-float `A.blocks`,
  `b`, `x0` or `v0`, before any backend runs. Affects 0.11.0 through 0.13.0.

## [0.13.0] — 2026-11-02

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: **correctness fixes — upgrade recommended.** `COOMatrix.to_dense` dropped duplicate entries (#56); `from_scipy` dropped the imaginary part (#58); attention second derivatives were wrong (#65); `spmv`/`spmm` accepted a broadcasting y/C (#67); `chebyshev_coeffs` was not the Chebyshev polynomial for K ≥ 2 (#73); `bsr_diagonal` padded tall matrices (#74); on device, complex `bsr_spmm` dropped the imaginary part (#78), integer `spmv`/`spmm` returned float32 (#79), and an undersized attention mask was accepted (#82). New: bf16 and head_dim > 128 gather attention (#49), and Schwarz-screened tile skipping that beats dense aten for large screened products (#89).

### Added

- **`screened_spmm` skips screened-out tiles (#61).** On the native
  TorchNeuron path the host classifies each 128 x 128 tile of `A` from the
  Schwarz bounds alone (skip / full / partial, exact in fp32) and one keyed
  kernel loads, transposes and multiplies only the kept tiles; partial
  tiles get the element mask on chip. `A` stays dense on the device and
  nothing is gathered. The plan (classification, key, device bounds) is
  cached while the same bound tensor is reused. New keyword
  `symmetric=True` (for `A == A.T`, as for the pair-index ERI matrix) skips
  the Tensor Engine transposes. On Trn2 (LNC=2) at n = 8192, N = 512 it is
  faster than dense aten `A @ B` up to 80% of tiles kept in fp32 (5.9x at
  5%) and up to ~65% in bf16; at n = 4096 up to ~75% (fp32) / not in bf16;
  at n <= 2048 the ~0.25 ms launch floor loses to aten. It beats
  `(A * mask) @ B` and the previous fused kernel at every density for
  n >= 4096. Results are in
  docs/benchmarks.md. `TRNSPARSE_SCREEN_SKIP_TILES=0` restores the
  all-tiles fused kernel. `trnsparse.nki.dispatch.screened_tile_structure`
  exposes the classification.

- **Guard against the NKI trace-cache closure bug ([aws-neuron/aws-neuron-sdk#1454](https://github.com/aws-neuron/aws-neuron-sdk/issues/1454),
  trnsci/trnsci#35).** `tests/test_trace_cache_safety.py` (CPU) finds every
  `@nki.jit` kernel and fails if its body, or a helper it calls, reads a
  closure variable or a module global that is not a constant expression
  (reviewed exceptions are allow-listed with a reason), and checks each
  kernel's `__closure__` at runtime against a stub `nki`.
- Tests: `conftest.py` no longer turns the NKI trace cache off. Neuron tests
  run with it on, as under `import torch_neuronx`, with a fresh
  `NKI_TRACE_CACHE_URL` directory per session (no stale editable-install
  traces). `NKI_ENABLE_TRACE_CACHE=0` still turns it off.
- README: known platform issue note for #1454.

### Fixed

- `screened_spmm` with a 1-D `B` on the NKI backend raised `ValueError`
  (pre-existing on main; found by the conformance suite on Trn2 during #61).

- **`bsr_spmm` dropped the imaginary part of complex operands on the NKI
  backend** (silent, #78). The static-structure kernel path cast complex
  blocks and `B` to fp32 and the result back to complex, so the imaginary
  part was zero and the value was wrong. Affects 0.8.0 through 0.12.1 on
  Trainium with `block_size=128`. Complex operands now run as real kernel
  launches: one per real part of A, against `[Re B | Im B]`. Autograd works
  through them. Found by the conformance suite on Trn2 (trnsci/trnsci#35).
- **`spmv` / `spmm` returned float32 for integer operands on the device**
  (silent dtype change, #79). The default `alpha=1.0` (and `beta=1.0`) were
  applied as `alpha * product`. A Python float times an integer tensor
  promotes, so int32/int64 products on a `neuron` operand came back float32.
  Affects every release with the device dense CSR path, through 0.12.1. A
  scale of 1 is now skipped. Found by the conformance suite on Trn2
- **`block_sparse_attention_tiled` accepted a mask smaller than `seq_len` on
  the NKI path** (silent, #82). With a `(256, 256)` mask and `seq_len = 384`,
  the native `bsr_attn` op returned output rows 256..383 that no mask block
  covers (garbage values, no error). The PyTorch path raised an opaque
  `IndexError`. Every backend now raises `ValueError` unless
  `mask_bsr.shape == (Q rows, K rows)` and K and V have the same length.
  Affects 0.10.0 through 0.12.1. Found by the round-3 device harness on Trn2
  (trnsci/trnsci#35).
- **`bsr_diagonal` returned length m for a tall matrix** (silent; every
  release 0.3.2–0.12.1, every backend). For a rectangular (m, n) BSR matrix
  with m > n the result was zero-padded to length m; it now has length
  min(m, n), as `torch.diagonal` and scipy do. Square and wide matrices are
  unchanged (#74).
- **`COOMatrix.to_dense` dropped duplicate entries** (silent; every release
  0.1.1–0.12.1, backend-independent). Repeated `(row, col)` entries were
  assigned rather than summed, so all but one was lost, while `to_csr()`,
  `torch.sparse_coo_tensor` and `scipy.sparse` sum them. This also affected
  `CSRMatrix.to_coo().to_dense()` for a CSR with a repeated column in a row.
  Duplicates are now summed; matrices without duplicates are unchanged (#56).
- **`chebyshev_coeffs` / `chebyshev_bsr` did not produce the Chebyshev
  polynomial for K >= 2** (silent; every release 0.4.3–0.12.1, every
  backend, host-side coefficients). The conversion from the Templates
  listing used beta_1 = (c alpha_0 / 2)^2 instead of the special-case
  ½(c alpha_0)^2, and every later coefficient inherited the error, so the
  worst-case residual after K steps was up to ~3x the Chebyshev bound
  (K = 7). The coefficients now follow Saad's three-term recurrence
  (Alg. 12.1) and the residual is T_K((d - lam)/c) / T_K(d/c) (#73).

- **`from_scipy` discarded the imaginary part of complex matrices** (silent;
  every release 0.1.1–0.12.1). Values were always cast to float32, so a
  complex scipy matrix became its real part (one C++ `UserWarning`, no
  error). Complex input now gives `complex64` values; real input is
  unchanged (float32) (#58).

- **Second derivatives of `block_sparse_attention_tiled` were wrong**
  (silent; 0.6.0–0.12.1, the releases with attention autograd, on the
  PyTorch backend and the PyTorch/XLA / simulator paths). The backward
  reused the forward's softmax statistics as constants, so differentiating
  it (`create_graph=True`: `gradgradcheck`, gradient penalties, Hessian-
  vector products) dropped their dependence on Q and K, with no error.
  Double backward now differentiates a graph-carrying recomputation; first-
  order gradients are unchanged (#65).

- **`spmv` / `spmm` accepted a `y` / `C` that enlarged the output** (silent;
  every release 0.1.1–0.12.1, all backends). `beta * y` was added with plain
  broadcasting, so a `(m, 1)` `y` turned the `(m,)` product into `(m, m)`
  with no error, where `torch.addmv` / `addmm` raise. Such shapes now raise
  `ValueError`; every `y` / `C` that broadcasts to the product's shape works
  as before (#67).


- **bf16 Q / K / V raised on the gather attention kernels** (loud; #49).
  Affects released versions **0.4.4 through 0.12.1** with `backend="nki"`
  (or `"auto"` on Neuron): every bf16 call that took the gather kernels,
  i.e. `head_dim > 128` (K-tiled, since 0.6.0), the XLA path, or the native
  path with the static structure off. The weights @ V, dS @ K, dSᵀ @ Q and
  Pᵀ @ dO matmuls paired fp32 P / dS with bf16 operands, and NKI rejects
  mixed fp32 / bf16 `nc_matmul` operands ("if one input is tfloat32/float32,
  both must be"). With `TRNSPARSE_REQUIRE_NKI=1` the call raised. Without it,
  the call fell back to the PyTorch path, which gives correct results but
  runs off the NKI path. The gather kernels now handle precision like the
  static kernels: one operand dtype per call (bf16 when Q, K, V (and dO) are
  all bf16, else fp32); fp32 scores, softmax statistics, D and PSUM; and P /
  dS rounded to the operand dtype before their matmul. The scale and D are
  computed on the host in fp32. fp32 and fp64 inputs give the same values as
  before.
- **`head_dim` above 128 that is not a multiple of 128 (e.g. 192) raised on
  the NKI attention path** (`AssertionError` in the gather, released 0.6.0
  through 0.12.1). It is now zero-padded to the next multiple of 128 for the
  K-tiled kernels and sliced back; zero columns change no score and no
  gradient (#49).

## [0.12.1] — 2026-11-01

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: **correctness fix:** in every release through 0.12.0, `spmv_symmetric` ignored `uplo`, so a fully stored symmetric matrix gave `A@x + strict(A)ᵀ@x` (rel. err 0.85–1.9). Now only the `uplo` triangle is referenced, as in BLAS `symv`. A matrix storing only the opposite triangle still gives the old (correct) result with a `DeprecationWarning` (#53, #52).

## [0.12.0] — 2026-11-01

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: **correctness fix — upgrade recommended if you pass `scale` to block-sparse attention.** In 0.6.0–0.11.0 a custom `scale` passed to `block_sparse_attention_tiled` was silently ignored on the NKI paths (forward and dQ/dK/dV; 29–99% relative error at scale 0.1–2.0). The native `trnsparse::bsr_attn` op was affected from 0.9.0. The PyTorch backend and `ShardedAttention` were correct, and the default `scale=None` was unaffected (#50, #47). Also: BSR block sizes other than 128 go straight to the torch path instead of paying a failed NKI compile on every call (7–41 s first call, 6.7–8.3× steady), which covers `bsr_spmm`, attention and the iterative solvers (#48, #46).

### Fixed

- **`spmv_symmetric` ignored `uplo`** (silent). Affects **every release through
  0.11.0**, on every backend. Every stored entry was used, so a fully stored
  symmetric matrix (or any entry outside the intended triangle) gave
  `A @ x + strict(A)ᵀ @ x` with no error (rel. err 0.85–1.9 on a 20×20 test).
  When both triangles hold entries, only the `uplo` triangle is now
  referenced, as in BLAS `symv`, on the host and device paths. Other `uplo`
  values raise. Callers that store one triangle get the same results as
  before, including those whose `uplo` names the *other* triangle (the old
  code ignored it): that triangle is still used, now with a
  `DeprecationWarning` asking for the matching `uplo` (#52).

- **`block_sparse_attention_tiled` silently ignored a custom `scale` on the
  NKI paths** (released 0.6.0 through 0.11.0; #47). With `backend="nki"` or
  `"auto"` on Neuron, the forward and all three gradients always used
  `head_dim ** -0.5`, and no error was raised. On Trn2 (seq 384, head_dim 64,
  relative error against dense fp64 attention) the forward was off by 29%
  (`scale=0.1`), 93% (`1.0`) and 95% (`2.0`), and dQ / dK by up to 99%. The
  XLA / simulator path (`_AttnTiledFunction` and the no-grad call) was
  affected from 0.6.0, and the native TorchNeuron `trnsparse::bsr_attn` op
  from 0.9.0. The PyTorch backend was always correct. `scale` now reaches
  `nki_bsr_attn_tiled`, `nki_bsr_attn_bwd` and the `bsr_attn` /
  `bsr_attn_bwd` ops, each of which takes a new optional `scale` argument
  (default `head_dim ** -0.5`). The kernels are unchanged: they already take
  `Q * scale`, and the static backward takes `scale` as a kernel argument.
  With the default `scale=None`, outputs and gradients are bit-identical to
  0.11.0 on Trn2. `ShardedAttention.shard_rows(Q, scale)` was not affected.
- `bsr_spmm` and `block_sparse_attention_tiled` with a `block_size` other than
  128 (16, 32 and 64 in the audit) no longer try an NKI kernel first. The
  kernels take 128x128 blocks only, so that trace always failed, and the call
  fell back to torch only after paying for it: 7-9 s on the first `bsr_spmm`
  call and 27-41 s on the first attention call on Trn2. These block sizes now
  go straight to the PyTorch path under `auto` (and under `nki` when
  `TRNSPARSE_REQUIRE_NKI` is not set). Under `TRNSPARSE_REQUIRE_NKI` they raise
  `NotImplementedError` naming the supported block size. The unfused
  iterative solvers (`cg_bsr`, `power_iteration_bsr`, `chebyshev_bsr`,
  `richardson_bsr`) also benefit, because they call `bsr_spmm` on every
  iteration (#46).

## [0.11.0] — 2026-11-01

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: fused CG/PCG (`cg_bsr_fused`) with a column matvec is 5–56× faster than CPU, and the fixed per-iteration cost is halved (#41, #43); fused power iteration (#41). **Fix:** in 0.6.0–0.10.0, `block_sparse_attention_tiled` silently returned zero rows for a partial last block on the PyTorch path; it now raises (#44). A host `BSRMatrix` with device `b` in `cg_bsr_fused` now works (#42).

### Fixed

- **`block_sparse_attention_tiled` silently returned zero rows for a partial
  last block** (released 0.6.0 through 0.10.0, PyTorch path). With
  `seq_len % block_size != 0` the query rows past the last whole block were
  left at 0 (seq_len 200, block 128: rows 128-199 zero, max error 0.79). It now
  raises `ValueError` on every backend; partial blocks need -inf key masking,
  not zero padding. `ShardedAttention` raises the same error.
- `ShardedBSR.gather` (0.10.0) raised a `RuntimeError` from `view` when the row
  count was not a multiple of 128. It now gathers at the padded row count and
  slices back.

### Added

- `tests/test_nki_tail_audit.py`: every NKI kernel (CSR and BSR SpMM, screened
  SpMM, attention, fused CG and power iteration) at awkward sizes (1, 127, 129,
  200, 1000, 4097; odd N; free dims not a multiple of 512) against fp64
  references (trnsci/trnsci#35).

#### Fused SBUF-resident CG (#22)

- `cg_bsr_fused(A, b, ...)` and `prepare_cg_bsr(A, preconditioner=None |
  "block_jacobi", device=...)` (a reusable `FusedCGOperator`): the whole
  CG or block-Jacobi PCG solve runs in one NKI launch
  (`trnsparse::cg_bsr_keyed`). A's blocks are loaded into SBUF once
  (`TRNSPARSE_CG_SBUF_KIB`, default 160 KiB per partition; any overflow
  streams from HBM inside the loop). Vectors stay in SBUF, dot products
  reduce through PSUM, and an `nl.while_loop` checks convergence on the
  device every `check_every` steps, with masked steps so the iteration
  count is exact. At LNC=2 the two physical cores split the block rows
  and exchange partial dots and halves of p with `sendrecv`. `b` may be
  `(n, R)`: R independent solves share each matmul.
- Host fallback with the same algorithm (fp64 stays fp64), CPU tests,
  MLIR verify and NEFF compile at LNC=1/2, and hardware tests
  (`tests/test_nki_cg_fused.py`).
- `benchmarks/bench_cg_fused_trn2.py`: time to tolerance against a
  host-driven loop over the BSR SpMM op, `cg_bsr`, dense aten CG on the
  device, scipy and torch on the CPU, on synthetic block-screened
  Gaussian-overlap matrices.

#### Fused CG follow-ups (#22): column matvec, bf16 A, fused power iteration

- `cg_bsr_fused(..., matvec="auto" | "row" | "column")`: the
  **vector-stationary ("column") matvec** is the new default for up to 32
  right-hand sides. The vector is the TensorE stationary operand, the
  stored block streams through as the moving operand, and four 32-column
  PE tiles work in turn. Each 16 block rows are then transposed back to
  the column layout on TensorE (bit-exact). That is about 50 ns per
  resident fp32 block against 425 ns for the row form, with the same
  fp32 arithmetic in a different summation order. It needs no relayout
  of the stored blocks. More than 32 right-hand sides keep `"row"`.
- Two `sendrecv` exchanges per CG step at LNC=2 instead of three. The
  cores swap their rows of r (and z) and then compute r.z, r.r and
  p = z + beta p over the full width, bit-identically on both cores.
  This replaces separate exchanges of the partial dots and of p.
- `precision="bf16" | "bf16x2"` (opt-in, column matvec, R <= 16): bf16 A,
  or bf16 hi + lo A, with fp32 vectors (split into bf16 hi + lo on the
  device) and fp32 accumulation. The host path emulates both.
- `power_iteration_bsr_fused(A, v0, max_iter, tol, ...)`
  (`trnsparse::power_bsr_keyed`): power iteration in one launch on the
  same kernel (Rayleigh quotient, device-side stop on |Δλ| < tol, LNC=2
  row split).
- `benchmarks/bench_cg_fused_trn2.py --matvec row,column,column:bf16,...`
  and `benchmarks/bench_power_fused_trn2.py`.

#### Fused CG: fixed per-iteration cost (#22)

- Plain CG at LNC=2 exchanges **once per step**: the cores swap their rows
  of q = A p and then compute p.q, r, r.r and p over the full width,
  bit-identically. PCG still exchanges twice, but the second exchange
  carries z with the partial r.z and r.r. Full-width vectors use a
  segment layout (each core's rows contiguous), so every exchange is one
  `sendrecv` with no copies, and exchanges up to 1 KiB per partition use
  GpSimd's SBUF-to-SBUF DMA (about 0.9 µs against 2.4 µs).
- Column matvec: "spread" source vectors (each block column after
  (G - 1) R zero columns) put up to 4 G block rows into one PSUM slot, so
  a chunk takes one PSUM-to-SBUF copy and one TensorE transpose instead of
  one of each per four rows (fp32 A, R in 1, 2, 4, 8).
- `cg_row_order`: each core's block rows are reordered so the four
  concurrent TensorE column groups carry about the same number of blocks
  (b, x0 and x are permuted by DMA in the kernel).
- Shorter step-size chain (no `max` before the reciprocal of p.Ap; r.z x
  act formed off the critical path), the x update deferred into the next
  matvec, the all-ones reduction matmul flagged `is_stationary_onezero`.
- PSUM tiles are allocated once per trip of the device loop and re-zeroed,
  so NKI's allocator no longer falls back to neuronx-cc allocation and
  scheduling.
- `cg_bsr_fused(..., recurrence="chronopoulos_gear")` (opt-in, plain CG):
  the Chronopoulos–Gear recurrence, one reduction phase per step. The host
  path runs the same recurrence.
- Measured on Trn2 (#22, `docs/benchmarks.md`): the fixed cost per plain
  CG iteration falls from about 11 µs to about 4 µs at LNC=2 and from about
  8 µs to about 3.5 µs at LNC=1.

### Fixed

- `cg_bsr_fused` / `power_iteration_bsr_fused` with a host `BSRMatrix` and
  `b` (or `v0`) on the `neuron` device raised `ModuleNotFoundError:
  torch_neuronx.pyhlo`: the kernel got host tensors and NKI fell back to
  its torch-xla framework (#42). A `BSRMatrix` is now prepared on b's
  device, and the fused kernel runs only for an operator on a `neuron`
  device (a host operator takes the host path).

## [0.10.0] — 2026-10-31

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: pre-transposed static BSR SpMM beats dense aten up to ~82–98% block density on one core (was 26–49%), plus `ShardedBSR`/`ShardedAttention` across logical NeuronCores (#38).

### Added

#### Static BSR SpMM and block-sparse attention across logical NeuronCores (#30)

- `trnsparse.multicore`: `ShardedBSR` (block rows split across the logical
  cores of a Trn2 chip, balanced by stored blocks), `ShardedAttention`
  (single-head attention forward split by query block rows),
  `partition_block_rows` and `logical_cores`. Per-core operands are built
  on the host and stay resident; one kernel launch per core, issued
  without waiting.
- Pre-transposed BSR kernel (`bsr_spmm_t_keyed`, the `ShardedBSR`
  default). The blocks are stored transposed, side by side, so the kernel
  needs no in-kernel `load_transpose2d`. It loads up to 16 of a row's
  blocks per DMA, reads PSUM out with one copy, and shares each B tile
  across groups of up to 8 block rows, one PSUM bank each
  (`TRNSPARSE_ROW_GROUP`). The kernel has autograd.
- `benchmarks/bench_multicore_trn2.py` (1, 2 and 4 logical cores, against
  dense aten on 1 core and split across cores) and
  `benchmarks/bench_multiproc_trn2.py` (one process per core).

### Changed

- The static kernels take their structure as a registered key, a content
  hash (`kernels.register_structure`), instead of int lists. The key
  crosses the custom-op boundary as one int, so the host cost of a launch
  no longer grows with the stored-block count: on Trn2 it was 0.13 ms at
  41 blocks and 0.67 ms at 2048, and is now about 0.12 ms at any size. The
  public `bsr_spmm` and attention-forward paths use the keyed ops.
- Native kernels run on the logical core that holds their operands
  (`neuron:k`) instead of always on the default `neuron` device. Operands
  spread over two cores raise an error. TorchNeuron does not copy between
  logical cores: `.to()` returns the tensor still on its old core.
- Kernel docstrings now give the measured `nl.reciprocal` behaviour:
  about 1.5e-6 relative error in range, but it silently returns 1e7 or 0
  outside roughly |x| in [2^-42, 2^41].

## [0.9.0] — 2026-10-30

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron; LNC=1 and LNC=2) — see trnsci/trnsci#35.

Headline performance: static BSR SpMM and block-sparse attention split across both LNC=2 cores, with bf16 operands on fp32 PSUM; the fp32 BSR crossover against dense aten at n=8192, width 512 rises from ~27% to ~49% block density, and at seq 8192 attention forward plus backward beats unmasked dense SDPA for all three masks (#36).

### Changed

#### Native path: static kernels on both LNC=2 cores, bf16 operands (#30)

- `bsr_spmm_static`, `attn_fwd_static` and `attn_bwd_static` split their
  output tiles between the two physical cores of an LNC=2 logical core
  (`program_id`), balanced by stored blocks; each output tile has one
  writer. `TRNSPARSE_CORE_SPLIT=0` turns the split off.
- bf16 inputs (all operands bf16) run bf16 matmuls with fp32 PSUM
  accumulation; scores and softmax statistics stay fp32, and the attention
  statistics returned by `trnsparse::bsr_attn` are fp32 for bf16 / fp16 Q.
  Mixed fp32/bf16 operands run in fp32.
- `benchmarks/bench_native_trn2.py`: `--dtype bf16` (matched-precision
  dense aten baselines) and `--fast` (device columns only).

## [0.8.0] — 2026-10-30

Native TorchNeuron dispatch (Trn2/Trn3) alongside the PyTorch/XLA path (Trn1, maintenance); validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0) — see trnsci/trnsci#35.

Headline performance: static-structure BSR SpMM, 6.8× faster than dense aten `matmul` at 1% block density, n=8192 (#34).

### Changed

#### Native path: static-structure kernels (#30)

On TorchNeuron the sparse structure is host-resident, so the native path now
hands it to the kernels as compile-time constants (`int[]` op arguments,
tuples inside the kernel) instead of padded, gathered device tensors.
Measured on Trn2 (`benchmarks/bench_native_trn2.py`; tables on #30):

- `bsr_spmm` → `trnsparse::bsr_spmm_static`: walks exactly the stored
  blocks and addresses B by block column; no `(M_tiles, K_max)` padding and
  no device-side gather. 8192×8192 @ 8192×512: 3.1–12.5 ms → 0.7–3.9 ms;
  beats dense aten `matmul` on the device up to ~13% (width 128) to ~34%
  (width 512) block density at n = 8192.
- Block-sparse attention forward → `trnsparse::attn_fwd_static`: one launch,
  two passes with the softmax statistics on chip; no K/V gather, no host
  reduction, no per-block score round trip through HBM. Backward →
  `trnsparse::attn_bwd_static`: one launch for dQ (row-first) and dK/dV
  (column-first). seq 8192 global mask, fwd+bwd: 127–195 ms → ~4 ms.
- Screened SpMM masks each tile in the transposed frame, so the masked tile
  is directly the stationary operand (no HBM round trip per tile).
- `spmm` with host CSR scatters the nnz triplets on the device when that is
  cheaper than copying a host-built dense matrix.

One compile per distinct structure (seconds; cached in-process by the
structure). `TRNSPARSE_STATIC_STRUCTURE=0` restores the gather path;
structures above `TRNSPARSE_STATIC_MAX_UNROLL` (default 16384 unrolled
block matmuls) use it automatically.

### Added

- `benchmarks/bench_native_trn2.py`: warm-latency benchmark for the native
  path against dense aten on the device, CPU, and `torch.sparse` on CPU.

#### Native PyTorch dispatch on TorchNeuron (#29, #30)

On TorchNeuron (Neuron SDK 2.33+, `torch-neuronx` 2.14, PyTorch 2.14,
Trn2/Trn3), every NKI kernel is now registered as a PyTorch custom op with
`torch_neuronx.nki_op` and dispatched on `device="neuron"`, with no
`torch_xla` import. Ops: `trnsparse::spmm_dense`, `bsr_spmm`,
`screened_spmm`, `attn_stats`, `attn_out`, `attn_bwd_dq`, `attn_bwd_dkdv`,
plus the composite `trnsparse::bsr_attn` / `bsr_attn_bwd`. Kernel bodies
are unchanged.

- Autograd on the native path uses `register_autograd` on the ops instead
  of `torch.autograd.Function`: `spmm_dense`, `bsr_spmm` and
  `screened_spmm` carry their analytic adjoints, and `bsr_attn` carries the
  NKI dQ / dK-dV backward (via `bsr_attn_bwd`). Gradients reach
  `CSRMatrix.values`, `BSRMatrix.blocks` and the dense operands through the
  host-side densify / pad / gather. `_SpMMFunction`, `_BSRSpMMFunction`,
  `_ScreenedSpMMFunction` and `_AttnTiledFunction` remain for the XLA path,
  the simulator and the PyTorch backend. The native BSR backward has no
  per-block Python loop.
- Placement (#30): the `neuron` device has no sparse CSR tensors
  (aws-neuron-sdk#1442), so sparse structure stays on the host and only
  dense data moves. `spmm`, `spmv`, `spmv_symmetric`, `bsr_spmm`,
  `screened_spmm`, `block_sparse_attention_tiled`, `cg_bsr` and
  `jacobi_preconditioner_bsr` accept host CSR/BSR structure with dense
  operands (and BSR `blocks`) on `neuron`, and return results on the dense
  operand's device. A host CSR against a device operand is densified on the
  host without a torch sparse tensor (`formats._csr_to_dense_host`, static
  shapes), so `spmm` with host-CSR structure traces under
  `torch.compile(..., fullgraph=True)`. Index tensors found on a device are
  read through host copies. Documented in `docs/installation.md` and the
  format and op docstrings.
- The dispatch path is detected on the first kernel launch: native when
  `torch_neuronx` exports `nki_op` and a `neuron` device is available, XLA
  when `torch_xla` is installed, otherwise none. The XLA path (Trn1) is
  unchanged, as are the PyTorch fallback and the `TRNSPARSE_USE_SIMULATOR`
  path. All kernel launches share one helper (`dispatch._launch`, or its
  halves `_to_device` / `_run` where several attention kernels share
  operands).
- Custom ops are registered lazily (`trnsparse/nki/_native.py` and
  `_native_attn.py` are imported only when the native path is selected).
- `TRNSCI_NKI_DISPATCH=auto|native|xla|cpu` forces the dispatch path (a
  suite-wide variable). Forcing an unavailable path raises instead of
  falling back. `TRNSCI_XLA_DEPRECATION=1` makes the XLA path emit a
  one-time `DeprecationWarning` (off by default).
- New `[torchneuron]` extra (`torch>=2.14`, `torch-neuronx>=2.14`,
  `nki>=0.6`); `[neuron]` stays the PyTorch/XLA lineage.
- Tests: `conftest.py` sets `NKI_ENABLE_TRACE_CACHE=0` by default.
  `tests/test_native_dispatch.py` (CPU) covers path selection, launch
  routing, lazy registration, op schemas and fake shapes, the registered
  backward formulas, the native wrappers end to end on CPU with real custom
  ops, and a CPU `fullgraph=True` trace of host-CSR `spmm`.
  `tests/test_nki_native.py` (`@pytest.mark.neuron`, native only) covers
  host-structure / device-operand calls, gradients, and
  `torch.compile(backend="neuron", fullgraph=True)` of `spmm` with
  host-CSR structure. Not yet run on hardware.

## [0.7.0] — 2026-10-28

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron device) — see trnsci/trnsci#35.

### Fixed

- PyTorch reference attention (`_block_sparse_attn_pytorch` and the
  recompute branch of `_block_sparse_attn_backward`) allocates on Q's
  device instead of the default device.

- **NKI 0.7.0 / neuronx-cc 2.28 kernel compatibility (#29).** Kernels that
  passed `nki.simulate` failed to compile on Trn2 (Neuron SDK 2.33):
  - `_attn_out_kernel`, `_attn_bwd_dq_kernel`, `_attn_bwd_dkdv_kernel`:
    softmax normalisation `nl.divide(exp, row_denom)` by a `(128, 1)`
    denominator lowered to `tensor_scalar_arith`, which no longer supports
    `divide`. Now multiplies by `nl.reciprocal(row_denom)` (hoisted per
    block-row in the forward and dQ kernels).
  - `_screened_spmm_kernel`: the `(128, 1) * (1, 128)` Schwarz outer product
    and the `(1, 1)` threshold subtract produced partition-count mismatches
    (`operand0 partition total elements 128 != dst partition total elements
    1`). `q_k` is now `nl.broadcast_to` `(128, 128)` and the threshold is
    loaded once and broadcast to `(128, 1)`. The soft-mask tensor-tensor
    divide (fails ISA validation `s3s3d3_tt_valid_op`) is now a reciprocal
    multiply.
  - `nki_bsr_attn_bwd`: the host-side `(..., b) → (..., b, 1)` unsqueeze
    for per-row stats matched `q_scaled` / `k_blocks` / `v_blocks` by shape
    whenever `head_dim == 128` (and in the simulator's padded path), feeding
    the kernels a 4-D tensor. Stats are now selected by name.
  - Dispatch: kernels always receive fp32 (Trainium has no fp64 datapath;
    the native device downcast fp64 silently) and results are cast back to
    the caller's dtype. Fixes `expected m1 and m2 to have the same dtype,
    but got: float != double` in the PyTorch-level backward under fp64
    gradcheck. The hardware gradcheck tests now use `eps=1e-2,
    atol=rtol=1e-2`, sized for an fp32 forward (the ops are linear in each
    input, so the larger eps adds no truncation error).

- **Block-sparse attention: two host-side gather bugs** (pre-existing, masked
  on Trn2 by the compile failures above; found with neuronx-cc BIRSim):
  - Rows with fewer than `K_max` blocks were padded with sentinel k-slots that
    gathered column block 0, so block 0 was counted again in the softmax and
    in `weights @ V` (local-window masks: ~49% of outputs wrong). Padded slots
    now have K/V (forward, dQ) or Q/dO (dK/dV) zeroed, and their stats are
    dropped in `_attn_host_reduction`.
  - `_attn_bwd_gather` gathered `dO` by column block instead of the row block
    `dO_m`, breaking dQ whenever a row attends to a block other than itself
    (~99% of dQ wrong). The two simulator xfails attributed to a "PSUM
    accumulate bug" (`test_bwd_dq_parity_kmax2`, `test_backward_head_dim_256`)
    were this bug and now pass.

### Added

- `tests/test_attn_gather.py`: CPU regression tests for both gather bugs.
- `tests/test_nki_compile.py` (`nki_simulator` marker): CPU MLIR
  verification (`source_to_mlir(...).verify()`) of every kernel for trn1
  and trn2, attention kernels at head_dim 64, 128 and 256; plus a full NEFF
  compile per kernel/target when `neuronx-cc` is on PATH.

## [0.6.0] — 2026-04-17

### Added

- **K-tiling for head_dim > 128** — NKI attention kernels now support
  `head_dim=256` and `head_dim=512` via an inner K-tile loop that splits
  the `Q @ K.T` score computation across `TILE_K=128`-sized chunks of
  `head_dim`, accumulating each into the existing PSUM.
  - All 4 NKI kernels updated: `_attn_stats_kernel`, `_attn_out_kernel`,
    `_attn_bwd_dq_kernel`, `_attn_bwd_dkdv_kernel`.
  - For `head_dim ≤ 128`: single-tile path preserved unchanged — Q is
    loaded once per block-row as a stationary tile (no regression).
  - For `head_dim > 128`: K-tile inner loop (`affine_range(head_dim //
    128)`). `head_dim` must be a multiple of 128 (covers 256, 512).
  - `weights @ V` and all dK/dV accumulation matmuls are unchanged (K=128
    block dimension, unaffected by head_dim growth).
- `tests/test_attention.py`: `test_head_dim_256_parity`,
  `test_head_dim_256_dilated_parity`, `test_gradcheck_head_dim_256`,
  `test_backward_shapes_head_dim_256` in PyTorch path.
- `tests/test_nki_sim.py`: `TestAttnKTilingSimulator` — simulator parity
  tests for forward and backward at head_dim=256.
- `tests/test_nki_attn.py`: `TestAttnHardwareLargeDim` — hardware parity
  tests at seq_len=512, head_dim=256.

### Changed

- `_attn_gather` assertion relaxed from `head_dim ≤ 128` to `head_dim ≤ 128
  or head_dim % 128 == 0`.
- `block_sparse_attention_tiled` and `nki_bsr_attn_tiled` docstrings updated
  to document K-tiling support.

## [0.5.1] — 2026-04-16

### Added

- **NKI backward kernel pair** (`_attn_bwd_dq_kernel` + `_attn_bwd_dkdv_kernel`)
  in `trnsparse/nki/kernels.py`. When the `nki` backend is active,
  `_AttnTiledFunction.backward` now dispatches to these kernels instead of
  the Python-loop backward.
  - `_attn_bwd_dq_kernel`: row-first traversal, mirrors `_attn_out_kernel`.
    Accumulates `dQ_m += dS @ K_ki * scale` in a PSUM tile per block-row.
  - `_attn_bwd_dkdv_kernel`: column-first traversal (BSC view built on host).
    For each column block ki, iterates over all block-rows m that attend to ki,
    accumulating `dK_ki += dS.T @ Q_m * scale` and `dV_ki += P.T @ dO_m`.
  - No atomic scatter required — column-first gather on host eliminates NKI's
    lack of cross-block accumulation primitives.
- **Stats saving in forward** — `_AttnTiledFunction.forward` now saves
  `(Q, K, V, O, row_max, row_denom)` in ctx (6 tensors vs 4). Backward
  receives the pre-computed row stats and skips the two recomputation passes.
  Applies to both PyTorch and NKI paths.
- `_attn_bwd_gather` and `nki_bsr_attn_bwd` in `trnsparse/nki/dispatch.py`
  — host-side BSC construction and NKI backward orchestration.
- `tests/test_nki_sim.py`: `TestAttnBwdSimulator` — simulator correctness tests
  for dQ/dK/dV against PyTorch backward (local window + dilated patterns).
- `tests/test_nki_attn.py`: `TestAttnBwdHardware` — hardware parity tests
  at seq_len=512, head_dim=64.

### Changed

- `nki_bsr_attn_tiled` accepts `return_stats=True` kwarg (default False) to
  return `(out, row_max, row_denom)`.
- `_block_sparse_attn_pytorch` accepts `return_stats=True` kwarg similarly.
- `_block_sparse_attn_backward` accepts optional `row_max` / `row_denom`
  kwargs; when provided, skips the two recomputation BSR passes.

## [0.5.0] — 2026-04-16

### Added

- **Block-sparse attention autograd** — `block_sparse_attention_tiled` is now
  differentiable. When any of Q/K/V has `requires_grad=True`, the call routes
  through `_AttnTiledFunction`, which provides a tiled backward using the Flash
  Attention delta identity (`D_i = dO_i · O_i`).
- **`_block_sparse_attn_backward(Q, K, V, O, dO, mask_bsr, scale)`** — internal
  backward function. Single pass over nonzero BSR blocks; no O(seq_len²)
  intermediate. Row stats (row_max/row_denom) are recomputed in backward.
- `gradcheck` passes at `atol=1e-3` for local-window and dilated patterns
  (float64, seq_len=256, head_dim=32). See `tests/test_attention.py::TestAttnTiledGrad`.

### Notes

- NKI backward kernel is a follow-up (v0.5.x). The current backward runs
  on PyTorch even when the NKI forward path is active.
- Row stats (row_max/row_denom) are recomputed in backward rather than saved
  from forward — avoids O(n_blocks × b) storage in the autograd graph at the
  cost of two extra BSR passes.

## [0.4.4] — 2026-04-16

### Added

- **NKI attention kernel pair** (`_attn_stats_kernel` + `_attn_out_kernel`,
  closes [#25](https://github.com/trnsci/trnsparse/issues/25)). Two-pass
  block-sparse attention now runs on the Tensor Engine via these kernels when
  the `nki` backend is active. The `pytorch` backend retains the Python-loop
  reference path from v0.4.3.
  - Pass 1 (`_attn_stats_kernel`): each `(m, ki)` block pair computed
    independently via `nc_matmul`; `nl.max` / `nl.sum` within-tile reductions
    produce `(tile_max, tile_sumexp)` with no carry between iterations.
  - Pass 2 (`_attn_out_kernel`): recomputes scores, applies stable softmax
    using `row_max` / `row_denom` loaded per block-row (static HBM offset),
    accumulates `weights @ V` into a PSUM tile spanning all ki blocks.
  - **Constraint:** `head_dim ≤ 128` (`nc_matmul` partition limit). `head_dim=256`
    requires K-tiling and is a follow-up.
- `_attn_gather`, `_attn_host_reduction`, `nki_bsr_attn_tiled` in
  `trnsparse/nki/dispatch.py` — host-side gather and orchestration for the kernel
  pair, mirroring the `_bsr_pad_and_gather` pattern.
- `tests/test_nki_sim.py`: `TestAttnTiledSimulator` — simulator correctness
  tests (local window, dilated; seq_len=256, head_dim=32).
- `tests/test_nki_attn.py`: hardware tests for local window, dilated, and
  global-token patterns at seq_len=512, head_dim=64.

### Notes

No autograd wrapping in v0.4.4 — forward-only, matching the existing PyTorch
path. Attention backward (block-sparse) is a follow-up.

## [0.4.3] — 2026-04-16

### Added

- **`chebyshev_bsr(A, b, lam_min, lam_max, K)`** — fixed-K Chebyshev
  semi-iteration. Pre-computes all step coefficients from eigenvalue bounds
  before the loop; no inner products during iteration. Same convergence rate
  as CG without the adaptive coefficient computation that blocks NKI fusion.
  Returns `(x, K, rel_residual)` matching the `cg_bsr` signature.
- **`chebyshev_coeffs(lam_min, lam_max, K)`** — returns the `(alpha, beta)`
  coefficient tensors for the momentum update `x_{k+1} = x_k + α_k r_k +
  β_k (x_k - x_{k-1})`. Useful for inspecting or caching coefficients across
  solves with the same matrix spectrum.
- **`richardson_bsr(A, b, omega, K)`** — fixed-K Richardson iteration; the
  simplest fixed-point iteration with no coefficient computation at all.
  Optimal omega = `2 / (lam_min + lam_max)`. Baseline comparator for Chebyshev.
- **`block_sparse_attention_tiled(Q, K, V, mask_bsr)`** — two-pass sparse
  attention that avoids the O(seq_len²) score intermediate. Pass 1 computes
  per-block `(tile_max, tile_sumexp)` statistics over nonzero blocks only
  (O(n_blocks × block_size) stats array, e.g. 5 KB at seq_len=512 vs 1 MB
  dense). Pass 2 recomputes scores, applies stable softmax using host-reduced
  row statistics, and accumulates V. PyTorch reference for the NKI kernel pair
  documented in [#25](https://github.com/trnsci/trnsparse/issues/25).
- **`docs/sparse_attention.md`**: new "Tiled two-pass path" section explaining
  the algorithm, memory trade-offs, and the NKI kernel follow-up path.
- **`docs/architecture.md`**: "Known limits" updated — #22 and #25 now have
  v0.4.3 PyTorch references with clear notes on remaining NKI gate conditions.

### Notes

Addresses the architecture-friendly workarounds identified in the analysis of
parked NKI-capability-gated issues (#22, #25). Both solvers and the tiled
attention path share the structural property of fixed-iteration loops with
statically-determined coefficients — the pattern that maps to `nl.affine_range`
without scalar carry.

## [0.4.2] — 2026-04-15

### Added

- **`examples/block_sparse_attention.py`** — block-sparse attention
  reference using `BSRMatrix` + `bsr_spmm`. Three mask patterns
  (local window, dilated, global tokens); verifies against a dense
  reference; reports block density and timing for the `bsr_spmm` step.
  Closes [#21](https://github.com/trnsci/trnsparse/issues/21).
- **`docs/sparse_attention.md`** — writeup: how BSR-128 maps to
  Longformer/BigBird-style attention masks, block density arithmetic,
  pattern construction helpers, and the fused-tile follow-up.
- **`docs/iterative_solvers.md`** now linked in `mkdocs.yml` nav
  (was present but missing from navigation).
- **`tests/test_attention.py`** — 8 CPU tests: mask shape/symmetry
  checks + parity against dense reference at `atol=1e-4` for all three
  patterns and the full-attention edge case.

### Notes

No API changes, no kernel changes. The claim in #21 is: `bsr_spmm` is
the block-sparse attention primitive; `BSRMatrix` captures the mask.
The example and docs make that explicit.

## [0.4.1] — 2026-04-14

### Added

- **`examples/sparse_fock.py`** rewritten around v0.4.0's
  `screened_spmm`. Three paths side-by-side on the same inputs:
  (1) v0.1.x unfused `schwarz_bounds → screen → from_dense → spmm`;
  (2) v0.4.0 fused `screened_spmm` (one call);
  (3) full Fock build — the coulomb from path 2 contracted against MO
  coefficients via `trnblas.gemm` for `F_MO = C.T @ J @ C` (falls
  back to `torch.matmul` if trnblas isn't installed). On a 50-basis
  synthetic system, the fused path is ~130× faster than the unfused
  (dominated by eliminating the Python `from_dense` CSR construction).
  Closes #6.
- **`examples/pyscf_bridge.py`** (new) — optional PySCF-driven demo.
  Builds H2O (or benzene, or H2), pulls real AO ERIs via
  `mol.intor("int2e")`, feeds the `(μμ|μμ)` diagonal into
  `schwarz_bounds` + `screened_spmm` against a mock density matrix.
  Reports realistic sparsity at `threshold=1e-8`. Requires
  `pip install pyscf`; tests skip cleanly if not available.
  Closes #13.
- **`tests/test_examples.py`** — 2 CPU smoke tests plus a
  PySCF-gated test. Exercises the `sparse_fock` unfused + fused
  paths end-to-end and asserts parity (`atol=1e-6`).

### Notes

No API changes, no kernel changes — pure integration demo release.
Users already on v0.4.0 can stay there; upgrade to v0.4.1 only to
pick up the new examples.

## [0.4.0] — 2026-04-14

### Added

- **`screened_spmm(A, diag_integrals, B, threshold)`** — fused Schwarz-
  screened dense matmul. One NKI kernel fuses the full pipeline —
  outer-product pair bound → threshold → mask-apply → `nc_matmul` —
  into a single dispatch. Saves ~30–50% end-to-end vs the unfused
  `density_screen + from_dense + spmm` flow on Fock-build-sized inputs.
  Closes #19.
- **`_screened_spmm_kernel`** — new `@nki.jit` kernel in
  `trnsparse/nki/kernels.py`. Stationary-A-tile-reuse GEMM extended with
  a per-tile pair-bound mask built from the 1-D Schwarz-bound vector.
- **`_ScreenedSpMMFunction`** — `torch.autograd.Function` wrapper.
  Third differentiable NKI kernel in the trnsci suite (after v0.2.0
  CSR SpMM and v0.3.0 BSR SpMM). `torch.autograd.gradcheck` passes at
  `atol=1e-4` on hardware. Mask is non-differentiable (discrete gate);
  gradients flow to `A` (masked) and `B` (transposed masked A) only.
- **Tests**: 4 CPU (`TestScreenedSpmm`), 2 simulator
  (`TestScreenedSpmmSimulator`), 7 hardware
  (`TestNkiScreenedSpmmParity` + `TestNkiScreenedSpmmDifferentiability`).
  All green on `trn1.2xlarge`.
- **`docs/architecture.md`** — new "Fused screened SpMM" section.

### Closed

- [#24](https://github.com/trnsci/trnsparse/issues/24) — fused-CG NKI
  kernel was not buildable under NKI 2.24/0.3.0 constraints (no break,
  no iteration-carried scalar state across `affine_range`, no nested
  kernels). Per-iteration `_cg_step_kernel` reframe evaluated and
  found to save only 5–20% — not worth the authoring cost relative to
  #19's genuine 30–50% savings. See #24 close comment for the audit.

### Known limits

- Restricted to square `A` (`M == K`) with 1-D `diag_integrals`.
  Rectangular / asymmetric-bounds extension is a follow-up if asked for.

## [0.3.2] — 2026-04-14

### Added

- **`cg_bsr`** and **`power_iteration_bsr`** — Conjugate Gradient and
  power iteration on block-sparse row matrices. Plumbing on top of
  `bsr_spmm` (one kernel dispatch per iteration). Closes Phase 1 of
  #22 on-chip iterative solvers.
- **`jacobi_preconditioner_bsr(A)`** — builds a diagonal preconditioner
  for `cg_bsr`'s `M=` argument.
- **`bsr_diagonal(A)`** — extracts the main diagonal from a BSR matrix.
- **`docs/iterative_solvers.md`** — design note covering the v0.3.2
  plumbing and the v0.4.0 fused-kernel goal (#24). Explains the
  architectural win Trainium offers (A SBUF-resident across iterations)
  vs the current per-iteration HBM round-trip.
- **`tests/test_iterative.py`** — 8 CPU tests including scipy parity at
  `atol=1e-4` on a 128×128 SPD system.
- **`benchmarks/bench_iterative.py`** — cg_bsr vs scipy.sparse.linalg.cg.
  At 128×128 SPD: scipy 310 μs, trnsparse 369 μs (1.19×).

### Notes

- Algorithm body for CG is a local copy of `trnsolver.iterative.cg`;
  kept local to avoid a cross-repo runtime dependency for one function.
- v0.4.0 will layer the fused CG/power-iteration NKI kernel on top —
  tracked in #24. The API stays stable across the transition; users
  upgrading from v0.3.2 get the fused-kernel speedup automatically
  when the fused path is available.

## [0.3.1] — 2026-04-14

### Changed

- **Migrated NKI imports to the `nki.*` namespace** (NKI 0.3.0 Stable,
  Neuron SDK 2.29, April 2026). Legacy `neuronxcc.nki.*` shim is no
  longer used. `pyproject.toml` `[neuron]` extra gains `nki>=0.3.0`
  alongside the existing `neuronxcc>=2.24` and `torch-neuronx>=2.9`.
  Hosts without an `nki` wheel (macOS, non-Linux archs) still hit
  `HAS_NKI=False` and get the torch fallback. Kernel bodies unchanged —
  the trnblas audit confirmed the positional `nisa.nc_matmul` +
  `nl.copy(psum, ...)` pattern complies with NKI 0.3.0.
- `test` CI job now filters `-m "not neuron and not nki_simulator"` so
  each test runs in exactly one job.

### Added

- **`TRNSPARSE_USE_SIMULATOR=1` dispatch branch** through
  `nki.simulate(kernel)(np_args)`. Bypasses torch_xla + NEFF compile;
  kernels run on CPU for correctness iteration. Hardware still owns
  perf numbers.
- **`nki-simulator` CI job on `ubuntu-latest`** — installs `nki>=0.3.0`
  from the AWS pip index and runs the simulator suite on every push/PR.
  Kernel correctness gate without AWS cost. Catches Python-trace-level
  errors (bad kwargs, dropped ops, shape mismatches); MLIR verifier
  errors remain hardware-only (NKI 0.3.0 has no documented device-free
  NEFF compile API).
- `tests/test_nki_sim.py` — curated simulator suite (4 tests: CSR
  aligned + rectangular, BSR block-dense + block-diagonal). Skips
  cleanly off-hardware.
- `scripts/run_simulator_tests.sh` — SSM runner mirroring
  `run_neuron_tests.sh` with `TRNSPARSE_USE_SIMULATOR=1` in the env.
- `tests/conftest.py` — registers the `nki_simulator` pytest marker.

Addresses [trnsci/trnsparse#23](https://github.com/trnsci/trnsparse/issues/23).
Follows the trnblas reference commits `c693561`, `f24993b`, `77eeb82`
(suite-wide coordination in `trnsci/trnsci#5`).

## [0.3.0] — 2026-04-13

### Added

- **`BSRMatrix`** — block-sparse row format at 128×128 (the Tensor-Engine
  tile size). Every nonzero block is already a dense tile that maps
  one-to-one to `nisa.nc_matmul`. Conversions from `CSRMatrix` and dense
  plus back. See `docs/architecture.md` for why BSR is the Trainium-native
  sparse representation.
- **`bsr_spmm(A_bsr, B)`** with NKI + PyTorch dispatch. On NKI, routes
  through `_BSRSpMMFunction` (suite-second `torch.autograd.Function`-
  wrapped kernel after v0.2.0's CSR SpMM). Per-block `nc_matmul` with
  zero gather overhead — uniform K_max per block-row via host-side
  zero-padding.
- **`tests/test_bsr.py`** — 9 CPU tests (format roundtrips, SpMM parity
  across block densities + rectangular shapes).
- **`tests/test_nki_bsr.py`** — 7 `@pytest.mark.neuron` tests including
  `torch.autograd.gradcheck` at `atol=1e-4`. Validated on
  `trn1.2xlarge`.
- **`benchmarks/bench_bsr_spmm.py`** — BSR PyTorch + BSR NKI + dense
  GEMM ceiling across `(m_blocks, n_blocks, block_density, N)`.
- **`docs/benchmarks.md`** BSR section with real hardware numbers + an
  honest reading of why v0.3.0 BSR NKI doesn't beat CPU at small sizes
  (kernel dispatch overhead dominates; architectural wins are in
  follow-up issues #19, #20, #21).
- **`docs/architecture.md`** lede rewritten around "why BSR is
  Trainium-native."
- **`sparse_add`** no longer materializes an `N×N` dense intermediate —
  uses `torch.sparse_coo_tensor.coalesce()` for pattern union. Closes #8.
- **`density_screen`** test coverage (false-negative check + degenerate
  thresholds). Closes #10.

### Changed

- Issue #15 (row-bucketing CSR) demoted to backlog. Under the
  architectural frame, the CSR path is served by the PyTorch fallback
  (v0.1.3) and BSR is the NKI-side story. Row-bucketing would only help
  if NKI 2.24 exposed an indirect-DMA primitive, which it doesn't.

### Closed

- #8 sparse_add pattern union
- #9 density_screen bound clarification (current 2D bound is already tight)
- #10 density_screen test coverage
- #12 scipy migration guide
- #18 BSR format + NKI block-sparse SpMM

### New (architectural roadmap)

- #19 Fused screen + matmul NKI kernel
- #20 On-chip iterative solvers over BSR (SBUF-resident A)
- #21 Block-sparse attention primitive

## [0.2.0] — 2026-04-13

### Added

- **NKI SpMM kernel** validated on `trn1.2xlarge`. `set_backend("nki")`
  routes `spmm` through `trnsparse.nki.kernels._spmm_dense_kernel`,
  which runs stationary-tile-reuse GEMM on the Tensor Engine.
- **`torch.autograd.Function` wrapping** (`_SpMMFunction`) with analytic
  backward — the first differentiable NKI kernel in the trnsci suite.
  Satisfies [`trnsci/trnsci#3`](https://github.com/trnsci/trnsci/issues/3);
  validated via `torch.autograd.gradcheck` at `atol=1e-4`.
- `tests/test_nki_spmm.py` — hardware-gated parity + gradcheck coverage
  for tile-aligned, unaligned, and low-density inputs.
- `benchmarks/bench_spmm.py` — four-backend SpMM table
  (scipy / torch.sparse / trnsparse pytorch / trnsparse nki) in one
  pytest pass.
- `docs/benchmarks.md` populated with real `trn1.2xlarge` numbers.

### Changed

- `docs/architecture.md` describes the v0.2.0 SpMM dispatch path end to
  end (materialize → pad → NKI GEMM → slice) and documents the known
  dense-materialization cost that lands for row-bucketing (#15) in v0.3.0.

### Known limits

- SpMM NKI is slower than CPU backends in v0.2.0 — the dense materialization
  removes the sparsity advantage. This is Phase 1 (correctness). Row-
  bucketing in Phase 3 (#15) is where sparse speedups live.
- SpMV stays on the PyTorch path — single-output-column NKI dispatch
  doesn't amortize compile + HBM round-trip cost.

Closes #14 (Phase 1). Addresses #4 (NKI column populated). Unblocks #15
(Phase 3 perf).

## [0.1.3] — 2026-04-12

### Changed

- `spmv`, `spmm`, `spmv_symmetric`, and `CSRMatrix.to_dense` now lower
  to `torch.sparse_csr_tensor` operations instead of per-row Python loops.
- Measured on CPU (256×256, density 0.01) the change is 26× faster for
  SpMV (958 μs → 37 μs) and 52–88× faster for SpMM (1.2 ms → 13–24 μs
  depending on RHS width), putting trnsparse's PyTorch fallback within
  2× of `torch.sparse`.

Does not affect public API or numeric outputs — existing tests pass
unchanged. NKI backend remains scaffolded (routing lands in v0.2.0).

### Added

- `benchmarks/` directory (`conftest.py`, `bench_spmv.py`, `bench_spmm.py`,
  `bench_screening.py`) running trnsparse vs `scipy.sparse` vs
  `torch.sparse` on the same numeric inputs. Closes #11; partial #4.

## [0.1.2] — 2026-04-12

### Changed

- Sync `trnsparse.__version__` with `pyproject.toml` (both now `0.1.2`).
  Previously `__init__.py` reported `0.1.0` while the package version was `0.1.1`.
- Docs badge in `README.md` and `site_url` in `mkdocs.yml` point at
  `trnsci.dev/trnsparse/` instead of `trnsci.github.io/trnsparse/`. Per-repo
  GitHub Pages is superseded by the centralized trnsci.dev site.
- `docs/architecture.md` clarifies that the NKI backend is scaffolded only —
  the PyTorch path runs regardless of `set_backend` in v0.1.x. Routing +
  on-hardware validation land in v0.2.0.

## [0.1.1] — 2026-04-12

### Added

- mkdocs site with `index`, `installation`, `quickstart`, `api`, `architecture`, `aws_setup`
- `infra/terraform/` for on-hardware CI instance provisioning
- `scripts/run_neuron_tests.sh` and benchmark helpers
- GitHub Actions `ci.yml` for CPU-only pytest matrix
- `Issues` URL in pyproject.toml

### Changed

- Bumped `neuronxcc` floor from `>=2.15` to `>=2.24` to unify with the
  rest of the trnsci suite. `torch-neuronx` floor bumped to `>=2.9`.

## [0.1.0] — 2026-04-12

### Added

- Initial scaffold: CSRMatrix / COOMatrix, SpMV / SpMM, Schwarz screening
- NKI dispatch with gather-matmul-scatter kernel stub
- `examples/sparse_fock.py` — screened Fock build demo
