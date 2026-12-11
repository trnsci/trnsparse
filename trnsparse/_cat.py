"""``torch.cat`` without one device concatenation past 2^32 bytes (#150).

On Trn2 at LNC=1 (Neuron SDK 2.33.1), device aten ``cat`` into an output
above 2^32 bytes writes to wrong places, including its own inputs' memory
(aws-neuron/aws-neuron-sdk#1502; the same class as #1457, offsets past 2^32
bytes). At LNC=2, or below 2^32 bytes, it is exact.

`cat` is ``torch.cat`` up to `_CAT_MAX_BYTES`. Above that it preallocates the
output once and fills it one row block (at most `_SLICE_BYTES` of the output,
`row_blocks`) at a time, each block written by one copy into one contiguous
block of the output (`cat_into`):

- along dim 0, each input's rows are contiguous blocks of the output, so each
  copy is a row block of one input;
- along any other dim, each block is a ``torch.cat`` of the inputs' rows
  ``r0:r1`` into a new tensor of at most `_SLICE_BYTES`, then copied into
  ``out[r0:r1]``.

No copy writes a column slice of the output. On trn2 that is the slow
pattern even when each view spans at most 2^31 bytes: joining (E, 2048) +
(E, 2048) + (E, 1024) fp32 into (E, 5120), E = 229376, took 16.6 s as nine
column-block writes (about 1.9 s each) and 30 ms (LNC=2) / 38 ms (LNC=1) as
row-block cats, bitwise exact with the inputs intact (trnsparse#152,
window 9; #141). The values are the inputs' bits either way. The backward
hands each input its slice of the cotangent, as ``torch.cat``'s does.

The blocks are 2^29 bytes. With 2^31-byte blocks the forced-split 4096-atom
``gather`` took 36x as long as 0.18.0's on trn2: each call's 2 GiB block
allocations failed with NRT_RESOURCE and were retried, about 1.1 s per call,
while an earlier call's device tensors stayed pinned until the cyclic GC ran
(#154). With 2^29-byte blocks it is 1.40x (45 ms against 32 ms at LNC=2,
window 10 on #152).
"""

from __future__ import annotations

import functools

import torch

# Largest output (bytes) built with one `torch.cat`.
_CAT_MAX_BYTES = 2**32
# Largest block (bytes of the output's rows) one copy writes or one cat builds
# (2^29, not 2^31: see the module docstring and #154).
_SLICE_BYTES = 2**29


def row_blocks(rows: int, row_bytes: int, limit: int | None = None) -> list[tuple[int, int]]:
    """``[(r0, r1), ...]`` covering ``range(rows)``, each block at most `limit`
    bytes (default `_SLICE_BYTES`) of rows ``row_bytes`` wide, and at least one row."""
    step = max(1, (_SLICE_BYTES if limit is None else limit) // max(row_bytes, 1))
    return [(r0, min(r0 + step, rows)) for r0 in range(0, rows, step)]


def cat_into(out: torch.Tensor, tensors, dim: int, limit: int | None = None) -> torch.Tensor:
    """Fill the preallocated, contiguous `out` with ``torch.cat(tensors, dim)``
    (``dim >= 0``), one row block of at most `limit` bytes (default
    `_SLICE_BYTES`) at a time; returns `out`.

    Every copy writes one contiguous block of `out`, and every ``torch.cat``
    it runs builds a new tensor of at most `limit` bytes (see the module
    docstring). A row wider than `limit` is filled as its own cat along
    ``dim - 1``."""
    limit = _SLICE_BYTES if limit is None else limit
    if out.numel() == 0:
        return out
    row_bytes = out.element_size() * (out.numel() // out.shape[0])
    if dim == 0:  # each input's rows are contiguous blocks of the output
        off = 0
        for t in tensors:
            k = int(t.shape[0])
            for r0, r1 in row_blocks(k, row_bytes, limit):
                out[off + r0 : off + r1].copy_(t[r0:r1])
            off += k
    elif row_bytes > limit:
        for r in range(out.shape[0]):
            cat_into(out[r], [t[r] for t in tensors], dim - 1, limit)
    else:
        for r0, r1 in row_blocks(out.shape[0], row_bytes, limit):
            out[r0:r1].copy_(torch.cat([t[r0:r1] for t in tensors], dim))
    return out


def _out_shape(tensors, dim: int) -> list[int]:
    shape = list(tensors[0].shape)
    for t in tensors[1:]:
        if t.dim() != len(shape) or any(
            a != b for d, (a, b) in enumerate(zip(t.shape, shape, strict=True)) if d != dim
        ):
            raise RuntimeError(
                f"trnsparse cat: shapes {[tuple(x.shape) for x in tensors]} do not match "
                f"outside dim {dim}"
            )
    shape[dim] = sum(int(t.shape[dim]) for t in tensors)
    return shape


class _BlockCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dim, shape, dtype, *tensors):
        ctx.dim = dim
        ctx.sizes = [int(t.shape[dim]) for t in tensors]
        ctx.dtypes = [t.dtype for t in tensors]
        return cat_into(tensors[0].new_empty(shape, dtype=dtype), tensors, dim)

    @staticmethod
    def backward(ctx, grad):
        grads, off = [], 0
        for k, dt in zip(ctx.sizes, ctx.dtypes, strict=True):
            grads.append(grad.narrow(ctx.dim, off, k).to(dt))
            off += k
        return (None, None, None, *grads)


def cat(tensors, dim: int = 0) -> torch.Tensor:
    """``torch.cat(tensors, dim)``, with no single device ``cat`` past
    `_CAT_MAX_BYTES` (see the module docstring). Same values, dtype and
    gradients."""
    tensors = list(tensors)
    if not tensors:
        return torch.cat(tensors, dim)
    dtype = functools.reduce(torch.promote_types, (t.dtype for t in tensors))
    nbytes = sum(t.numel() for t in tensors) * dtype.itemsize
    if nbytes <= _CAT_MAX_BYTES:
        return torch.cat(tensors, dim)
    dim = dim % tensors[0].dim()
    return _BlockCat.apply(dim, _out_shape(tensors, dim), dtype, *tensors)


def stack(tensors, dim: int = 0) -> torch.Tensor:
    """``torch.stack(tensors, dim)`` through `cat`."""
    tensors = list(tensors)
    if not tensors:
        return torch.stack(tensors, dim)
    dim = dim % (tensors[0].dim() + 1)
    return cat([t.unsqueeze(dim) for t in tensors], dim)
