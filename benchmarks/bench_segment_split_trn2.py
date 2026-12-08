"""Feature-split segment_sum / gather timing at the 4096-atom layer-1 shape (#150, #152).

A standalone script (not pytest). Every row is printed as one JSON line (and
appended to ``--out``). The shape is the MLIP exemplar's layer 1 at 4096
atoms: N = 4096, E = 229376 (its padded edge bucket), F = 5120 fp32, so each
edge operand is 4.7e9 bytes.

``--section ops`` (default) times the public calls, forward only:

- ``one``: the default bound, one kernel launch per call;
- ``split``: ``_SEG_MAX_BYTES = 2^31``, so each call is 2048 + 2048 + 1024
  column launches joined on the feature axis.

Each row is the median of ``--reps`` warm calls in ms, after ``--warmup``
calls (the first one compiles), with a device sync after every call. Each
call's output is freed before the next one runs. After timing, one more call
is checked: ``gather`` bitwise against the host ``h[rcv]``, ``segment_sum``
bitwise against the one-launch result, and the device input re-read
unchanged.

``--tree`` imports trnsparse from another checkout, so the same script times
a release next to the PR:

    git worktree add ../trnsparse-0.18.0 v0.18.0
    python benchmarks/bench_segment_split_trn2.py --tree ../trnsparse-0.18.0

A tree from before #150 (0.18.0 and earlier) joins a split gather with one
device ``torch.cat`` of 4.7e9 bytes. At LNC=1 that cat is wrong and
overwrites its inputs (aws-neuron/aws-neuron-sdk#1502), so the script does
not run that row at LNC=1.

``--section join`` is an aten-only probe of the join itself, next to the
#1502 repro: three device chunks (E, 2048) + (E, 2048) + (E, 1024) joined
into (E, 5120), each method checked bitwise against the host join with the
chunks re-read afterwards (``--methods``):

- ``catblock``: ``out[r0:r1].copy_(torch.cat([p[r0:r1] ...], 1))`` per row
  block of at most the tree's ``_SEG_SLICE_BYTES`` (2^29 bytes on the PR; the
  PR's join, ``trnsparse._cat.cat_into``; ``--slice-bytes`` sets the block);
- ``catblock_out``: ``torch.cat([p[r0:r1] ...], 1, out=out[r0:r1])``, the
  same blocks with no intermediate tensor (one pass less, unmeasured);
- ``fullcat``: ``torch.cat(parts, 1)`` (0.18.0's join; not run at LNC=1,
  where it is #1502).

``--slice-bytes`` sets the tree's ``_SEG_SLICE_BYTES`` (row blocks of the
input cut and, on the PR, of the join) for the ops section. The PR's default
is 2^29 bytes: at 2^31 the split ``gather`` was 36x slower than 0.18.0's
(window 10 on #152, #154).

``--device cpu`` with small ``--atoms`` / ``--edges`` is a plumbing check
off the device (the CPU route has no feature split).
"""

# ruff: noqa: E402  (trnsparse is imported from --tree, after argument parsing)
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

SPLIT_BYTES = 2**31
F = 5120
CHUNKS = (2048, 2048, 1024)


def _args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tree", default=str(Path(__file__).resolve().parent.parent))
    p.add_argument("--section", choices=("ops", "join"), default="ops")
    p.add_argument("--ops", default="gather,segment_sum")
    p.add_argument("--methods", default="catblock,catblock_out,fullcat")
    p.add_argument("--atoms", type=int, default=4096)
    p.add_argument("--edges", type=int, default=229376)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--slice-bytes", type=int)
    p.add_argument("--device", default="neuron")
    p.add_argument("--out")
    return p.parse_args()


ARGS = _args()
TREE = Path(ARGS.tree).resolve()
sys.path.insert(0, str(TREE))

import torch

import trnsparse
from trnsparse import segment as seg
from trnsparse.nki import dispatch as _d

DEV = ARGS.device
if ARGS.slice_bytes:
    seg._SEG_SLICE_BYTES = ARGS.slice_bytes
SLICE = seg._SEG_SLICE_BYTES
LNC = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "default")


def _sync():
    if DEV == "cpu":
        return
    import torch_neuronx

    torch_neuronx.synchronize()


def _sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(TREE), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 - a tree without git is still a tree
        return "unknown"


BASE = {
    "tree": str(TREE),
    "sha": _sha(),
    "version": trnsparse.__version__,
    "trnsparse_file": trnsparse.__file__,
    "lnc": LNC,
    "visible_cores": os.environ.get("NEURON_RT_VISIBLE_CORES", ""),
    "N": ARGS.atoms,
    "E": ARGS.edges,
    "F": F,
    "seg_slice_bytes": seg._SEG_SLICE_BYTES,
}


def emit(row):
    line = json.dumps({**BASE, **row})
    print(line, flush=True)
    if ARGS.out:
        with open(ARGS.out, "a") as f:
            f.write(line + "\n")


def _time(fn):
    """(first-call ms, [warm per-call ms]); each output is freed before the next call."""
    t0 = time.perf_counter()
    r = fn()
    _sync()
    first = time.perf_counter() - t0
    del r
    for _ in range(ARGS.warmup - 1):
        r = fn()
        _sync()
        del r
    ts = []
    for _ in range(ARGS.reps):
        t0 = time.perf_counter()
        r = fn()
        _sync()
        ts.append(time.perf_counter() - t0)
        del r
    return 1e3 * first, [1e3 * t for t in ts]


def _timed_row(row, fn):
    first, ms = _time(fn)
    row.update(first_ms=round(first, 2), median_ms=round(statistics.median(ms), 2))
    row["ms"] = [round(t, 2) for t in ms]


def section_ops():
    n, e = ARGS.atoms, ARGS.edges
    g = torch.Generator().manual_seed(4096)
    rcv = torch.randint(0, n, (e,), generator=g)
    rcv_d = rcv.to(DEV)
    plan = trnsparse.segment_plan(rcv, n).to(DEV)
    pre_150 = not hasattr(seg, "_column_block")
    launches = []
    real = _d.nki_segment_op

    def record(op_name, x, p):
        launches.append(int(x.shape[1]))
        return real(op_name, x, p)

    _d.nki_segment_op = record
    default_max = seg._SEG_MAX_BYTES
    for op in ARGS.ops.split(","):
        if op == "gather":
            host = torch.randn(n, F, generator=g)
            ref = host[rcv]
        elif op == "segment_sum":
            host = torch.randn(e, F, generator=g)
            ref = None  # the one-launch result
        else:
            raise SystemExit(f"unknown op {op!r}")
        xd = host.to(DEV)
        if op == "gather":

            def fn(xd=xd):
                return trnsparse.gather(xd, rcv_d, plan=plan)
        else:

            def fn(xd=xd):
                return trnsparse.segment_sum(xd, rcv_d, n, plan=plan)

        for mode in ("one", "split"):
            row = {"section": "ops", "op": op, "mode": mode}
            if mode == "split" and op == "gather" and pre_150 and LNC == "1":
                row["note"] = "not run: this tree's split is one device cat (#1502 at LNC=1)"
                emit(row)
                continue
            seg._SEG_MAX_BYTES = SPLIT_BYTES if mode == "split" else default_max
            try:
                _timed_row(row, fn)
                launches.clear()
                r = fn()
                _sync()
                res = r.cpu()
                del r
                row["launches"] = list(launches)
                if op == "segment_sum" and mode == "one":
                    ref = res
                key = "exact_vs_host" if op == "gather" else "bitwise_vs_one_launch"
                row[key] = None if ref is None else bool(torch.equal(res, ref))
                row["input_intact"] = bool(torch.equal(xd.cpu(), host))
                del res
            except Exception as exc:  # noqa: BLE001 - a device failure is a result
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            finally:
                seg._SEG_MAX_BYTES = default_max
            gc.collect()
            emit(row)
        del xd, host, ref, fn
        gc.collect()
    _d.nki_segment_op = real


def section_join():
    e = ARGS.edges
    g = torch.Generator().manual_seed(1502)
    host = [torch.randn(e, w, generator=g) for w in CHUNKS]
    ref = torch.cat(host, 1)
    parts = [p.to(DEV) for p in host]
    step = max(1, SLICE // (F * 4))
    blocks = [(r0, min(r0 + step, e)) for r0 in range(0, e, step)]

    def catblock():
        out = torch.empty(e, F, device=DEV)
        for r0, r1 in blocks:
            out[r0:r1].copy_(torch.cat([p[r0:r1] for p in parts], 1))
        return out

    def catblock_out():
        out = torch.empty(e, F, device=DEV)
        for r0, r1 in blocks:
            torch.cat([p[r0:r1] for p in parts], 1, out=out[r0:r1])
        return out

    def fullcat():
        return torch.cat(parts, 1)

    methods = {"catblock": catblock, "catblock_out": catblock_out, "fullcat": fullcat}
    for name in ARGS.methods.split(","):
        row = {"section": "join", "method": name, "row_blocks": len(blocks)}
        if name == "fullcat" and LNC == "1":
            row["note"] = "not run at LNC=1: aws-neuron/aws-neuron-sdk#1502"
            emit(row)
            continue
        try:
            fn = methods[name]
            _timed_row(row, fn)
            r = fn()
            _sync()
            row["exact"] = bool(torch.equal(r.cpu(), ref))
            del r
            row["inputs_intact"] = all(
                bool(torch.equal(p.cpu(), h)) for p, h in zip(parts, host, strict=True)
            )
        except Exception as exc:  # noqa: BLE001 - a device failure is a result
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        gc.collect()
        emit(row)


if __name__ == "__main__":
    if DEV != "cpu":
        trnsparse.set_backend("nki")
    if ARGS.section == "ops":
        section_ops()
    else:
        section_join()
