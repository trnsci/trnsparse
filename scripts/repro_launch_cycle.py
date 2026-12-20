"""Do NKI kernel launches keep device tensors alive until the cyclic GC runs? (#154)

A standalone device script (not pytest). Each row is printed as one JSON line
and appended to ``--out``. Everything runs under ``gc.disable()``, so a
tensor that is still alive after its last reference is dropped is held by a
reference cycle, or by something a cycle keeps alive.

Background. On trn2 with SDK 2.33.1 (nki 0.7.0, torch-neuronx 2.14.3),
about 9.5 GB of the first split 4096-atom ``trnsparse.gather``'s device
tensors stayed alive until a ``gc.collect()``. The collected garbage held
the first call's kernel-trace frames (nki frontend and driver, the
torch-neuronx lowering, the custom-op layer, trnsparse's launch frames), and
nki's tracer context objects (window 10 on trnsparse#152). A frame that
outlives its call keeps its caller's frame (``f_back``), so one frame kept
by a cycle keeps every frame below it on that launch's stack, with their
locals.

``--section kernel`` checks the toolchain without trnsparse. It uses a
minimal ``@nki.jit`` kernel that copies the first (128, 512) tile of its
input into an output of the input's shape, and launches it on a
``--rows`` x ``--cols`` fp32 device tensor (default 229376 x 2048, 1.9e9
bytes) twice on each of two routes:

- ``direct``: ``kernel(x)``, nki's torch path;
- ``op``: the same kernel as a ``torch_neuronx.nki_op`` custom op, the way
  trnsparse registers its kernels.

Each route has its own kernel object, so its first call traces. Every launch
runs from a caller frame that binds the result to a local, as library code
does. For each call the script then drops its own references and reports:

- whether the input and the output are still alive;
- what holds them (``function.local`` for the frames);
- device ``memory_allocated`` / ``memory_reserved``;
- every finished frame still alive, as chains from the innermost frame
  outwards (module.function:line);
- what refers to each innermost frame: type names, and for an attribute dict
  the owner's type and the attribute.

After both calls of a route it runs ``gc.collect()`` and reports the same
things again.

If frames are kept, that output is what an upstream report needs.

``--section gather`` runs ``trnsparse.gather`` at the MLIP exemplar's
4096-atom layer-1 shape: N = 4096, E = 229376 and F = 5120 fp32. The
sequence is the one ``benchmarks/bench_segment_split_trn2.py`` ran in window
10:

- ``--one-launch-first`` one-launch calls (default 1) at the default bound,
  then ``gc.collect()``;
- ``--calls`` consecutive split calls (default 2) under ``gc.disable()``.
  ``--max-bytes 2147483648`` (the default) forces the split: 2048 + 2048 +
  1024 columns, joined in ``--slice-bytes`` row blocks (by default the
  tree's own bound).

For each split call it reports:

- the wall time in ms;
- the ``NRT_RESOURCE`` and ``Failed to allocate`` lines the runtime printed
  during the call (fds 1 and 2 are captured, then replayed to stderr);
- ``memory_allocated`` and ``memory_reserved`` after the output is dropped;
- whether the output is still alive;
- the bytes of tensors held in the locals of finished frames, per function
  (each storage counted once);
- the launch widths.

Two options shape the gather section:

- ``--tree`` imports trnsparse from another checkout, so the same script
  runs with the fix (this branch) and without it (``main``).
- ``--emulate-trace-cycle`` adds nki 0.7.0's trace cycle to trnsparse's two
  segment kernels, inside their custom ops: the first call per operand shape
  leaves a frame alive in a cycle before the kernel runs. That measures
  trnsparse's side on a toolchain whose nki no longer has the cycle. nki
  0.8.0 resets the tracer context's frame reference when tracing ends.

``--device cpu`` is an off-device plumbing check of the gather section. It
replaces ``torch_neuronx`` with a stand-in whose ``nki_op`` is
``torch.library.custom_op`` and the gather kernel with a torch reference
(the CPU tests' ``cpu_native`` setup), so trnsparse's native launch path
runs on the host. Use it with ``--emulate-trace-cycle`` and a small shape,
for example ``--atoms 216 --edges 3000 --max-bytes 36864000 --slice-bytes
14336000``.

Usage on the device (one process per run; the acceptance steps are on
trnsparse#154 and its PR):

    python scripts/repro_launch_cycle.py --section kernel --out $W/cycle.jsonl
    python scripts/repro_launch_cycle.py --section gather --out $W/cycle.jsonl
    python scripts/repro_launch_cycle.py --section gather --tree ../trnsparse-main \\
        --out $W/cycle.jsonl
    python scripts/repro_launch_cycle.py --summary $W/cycle.jsonl
"""

# ruff: noqa: E402  (trnsparse is imported from --tree, after argument parsing)
# No `from __future__ import annotations`: `torch_neuronx.nki_op` builds the
# op schema from the live annotation objects.

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import weakref
from pathlib import Path


def _args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--section", choices=("kernel", "gather", "all"), default="all")
    p.add_argument("--tree", default=str(Path(__file__).resolve().parent.parent))
    p.add_argument("--device", default="neuron")
    p.add_argument("--rows", type=int, default=229376)
    p.add_argument("--cols", type=int, default=2048)
    p.add_argument("--atoms", type=int, default=4096)
    p.add_argument("--edges", type=int, default=229376)
    p.add_argument("--features", type=int, default=5120)
    p.add_argument("--max-bytes", type=int, default=2**31)
    p.add_argument("--slice-bytes", type=int)
    p.add_argument("--calls", type=int, default=2)
    p.add_argument("--one-launch-first", type=int, default=1)
    p.add_argument("--emulate-trace-cycle", action="store_true")
    p.add_argument("--out")
    p.add_argument("--summary", metavar="JSONL", help="print one line per row of a results file")
    return p.parse_args()


def summarize(path: str) -> None:
    """One line per row of `path` (a ``--out`` file)."""

    def gb(b):
        return None if b is None else round(b / 1e9, 2)

    with open(path) as f:
        rows = [json.loads(line) for line in f]
    for r in rows:
        sec, lnc = r["section"], f"LNC={r.get('lnc')}"
        if sec == "versions":
            print(lnc, {k: r.get(k) for k in ("python", "torch", "torch-neuronx", "nki")})
        elif "note" in r:
            print(lnc, sec, r["note"])
        elif sec == "kernel":
            alive = {k[: -len("_alive")]: v for k, v in r.items() if k.endswith("_alive")}
            step = f"call {r['call']} {r['ms']} ms" if "call" in r else "after gc.collect"
            print(
                f"{lnc} kernel {r['route']:6s} {step}: alive {alive}, "
                f"{r['finished_frames']} frames kept, {gb(r['held_bytes'])} GB in their "
                f"locals, allocated {gb(r['allocated'])} GB"
            )
        elif "error" in r:
            print(
                lnc,
                sec,
                r.get("sha"),
                f"call {r.get('call', r.get('one_launch_call'))}:",
                r["error"],
            )
        elif "one_launch_call" in r:
            print(
                f"{lnc} gather {r['sha']} one launch: {r['ms']} ms, "
                f"NRT_RESOURCE lines {r['nrt_resource_lines']}, reserved {gb(r['reserved'])} GB"
            )
        else:
            tag = (
                f"{lnc} gather {r['sha']} slice {r['seg_slice_bytes']}"
                f"{' emulated-cycle' if r['emulate_trace_cycle'] else ''}"
            )
            if "call" in r:
                alive = r[f"output{r['call']}_alive"]
                print(
                    f"{tag} call {r['call']}: {r['ms']} ms {r['launches']}, NRT_RESOURCE "
                    f"lines {r['nrt_resource_lines']}, allocated {gb(r['allocated'])} / "
                    f"reserved {gb(r['reserved'])} GB, output alive {alive}, "
                    f"{r['finished_frames']} frames kept, {gb(r['held_bytes'])} GB in their locals"
                )
            else:
                print(
                    f"{tag} after gc.collect ({r['collected']} objects): "
                    f"allocated {gb(r['allocated'])} / reserved {gb(r['reserved'])} GB"
                )


ARGS = _args()
if ARGS.summary:
    summarize(ARGS.summary)
    sys.exit(0)
TREE = Path(ARGS.tree).resolve()
DEV = ARGS.device
LNC = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "default")

import torch

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    HAS_NKI = True
except ImportError:
    HAS_NKI = False

_P, _W = 128, 512


def _copy_first_tile(x):
    """The kernels' body: an output of x's shape, its first (128, 512) tile
    copied from x's (the rest is left unwritten)."""
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    t = nl.ndarray((_P, _W), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x[0:_P, 0:_W])
    nisa.dma_copy(dst=out[0:_P, 0:_W], src=t)
    return out


if HAS_NKI:
    # One kernel object per route, so each route's first call traces.

    @nki.jit
    def first_tile_direct(x):
        return _copy_first_tile(x)

    @nki.jit
    def first_tile_kernel(x):
        return _copy_first_tile(x)


def _sha(path: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 - a tree without git is still a tree
        return "unknown"


def _versions() -> dict:
    from importlib import metadata

    out = {"python": sys.version.split()[0]}
    for dist in ("torch", "torch-neuronx", "neuronx-cc", "nki"):
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[dist] = None
    return out


BASE = {"lnc": LNC, "visible_cores": os.environ.get("NEURON_RT_VISIBLE_CORES", ""), "device": DEV}


def emit(row):
    line = json.dumps({**BASE, **row}, default=str)
    print(line, flush=True)
    if ARGS.out:
        with open(ARGS.out, "a") as f:
            f.write(line + "\n")


# ── device helpers ───────────────────────────────────────────────────────────


def _sync():
    if DEV != "cpu":
        import torch_neuronx

        torch_neuronx.synchronize()


def _mem() -> tuple:
    """(memory_allocated, memory_reserved) of the device in bytes, or Nones."""
    if DEV == "cpu":
        return None, None
    import torch_neuronx

    for mod in (torch_neuronx, getattr(torch, "neuron", None)):
        alloc = getattr(mod, "memory_allocated", None)
        if alloc is not None:
            reserved = getattr(mod, "memory_reserved", None)
            return int(alloc()), (int(reserved()) if reserved is not None else None)
    return None, None


class _Captured:
    """Captures fds 1 and 2 (where the runtime prints its own log lines) while
    active, then replays the text to stderr."""

    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self._file = tempfile.TemporaryFile()
        self._saved = (os.dup(1), os.dup(2))
        os.dup2(self._file.fileno(), 1)
        os.dup2(self._file.fileno(), 2)
        return self

    def __exit__(self, *exc):
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self._saved[0], 1)
        os.dup2(self._saved[1], 2)
        for fd in self._saved:
            os.close(fd)
        self._file.seek(0)
        self.text = self._file.read().decode(errors="replace")
        self._file.close()
        sys.stderr.write(self.text)
        sys.stderr.flush()
        return False

    def lines(self, needle: str) -> int:
        return sum(needle in line for line in self.text.splitlines())


# ── frame analysis ───────────────────────────────────────────────────────────


def _where(f) -> str:
    name = getattr(f.f_code, "co_qualname", f.f_code.co_name)
    return f"{f.f_globals.get('__name__', '?')}.{name}:{f.f_lineno}"


def _stack_ids() -> set:
    ids, f = set(), sys._getframe(1)
    while f is not None:
        ids.add(id(f))
        f = f.f_back
    return ids


def _finished_frames(before=frozenset()) -> list:
    """Frame objects that outlived their calls: gc-tracked frames that are not
    on this thread's stack, and not in `before` (ids of those already there)."""
    skip = _stack_ids() | set(before)
    return [o for o in gc.get_objects() if type(o) is types.FrameType and id(o) not in skip]


def _frame_ids() -> set:
    return {id(f) for f in _finished_frames()}


def _chains(frames) -> list[list[str]]:
    """The finished frames as f_back chains, each from an innermost frame
    (one that no other finished frame has as its f_back) outwards."""
    ids = {id(f) for f in frames}
    backs = {id(f.f_back) for f in frames if f.f_back is not None}
    out = []
    for f in frames:
        if id(f) in backs:
            continue
        chain, g = [], f
        while g is not None and id(g) in ids:
            chain.append(_where(g))
            g = g.f_back
        out.append(chain)
    return out


def _describe_referrer(r, obj, stack) -> str:
    if type(r) is types.FrameType:
        if id(r) in stack:
            return "this script's stack"
        if r.f_back is obj:
            return f"frame {_where(r)} (f_back)"
        names = [k for k, v in r.f_locals.items() if v is obj]
        return f"frame {_where(r)} (local {', '.join(names) or '?'})"
    if type(r) is dict:
        keys = [k for k, v in r.items() if v is obj]
        owners = [
            type(o).__module__ + "." + type(o).__qualname__
            for o in gc.get_referrers(r)
            if getattr(o, "__dict__", None) is r
        ]
        if owners:
            return f"attribute {', '.join(map(str, keys))} of {', '.join(owners)}"
        return f"dict (key {', '.join(map(str, keys)) or '?'})"
    return f"{type(r).__module__}.{type(r).__qualname__}"


def _innermost_referrers(frames) -> dict:
    """{innermost frame: [what refers to it]} (the cycle's way in)."""
    stack = _stack_ids()
    backs = {id(f.f_back) for f in frames if f.f_back is not None}
    out = {}
    for f in frames:
        if id(f) in backs:
            continue
        refs = [r for r in gc.get_referrers(f) if r is not frames]
        out[_where(f)] = [_describe_referrer(r, f, stack) for r in refs]
    return out


def _tensors_in(v, depth=2):
    if isinstance(v, torch.Tensor):
        yield v
    elif depth and type(v) in (list, tuple):
        for x in v:
            yield from _tensors_in(x, depth - 1)
    elif depth and type(v) is dict:
        for x in v.values():
            yield from _tensors_in(x, depth - 1)


def _storage_key(t):
    try:
        s = t.untyped_storage()
        return (str(t.device), s.data_ptr()), s.nbytes()
    except Exception:  # noqa: BLE001 - a tensor without a plain storage
        return ("id", id(t)), t.numel() * t.element_size()


def _held_bytes(frames) -> tuple[int, dict]:
    """Bytes of tensors in the locals of `frames` (each storage once), total and
    per function.local."""
    seen, per = set(), {}
    for f in frames:
        for name, v in f.f_locals.items():
            for t in _tensors_in(v):
                key, nbytes = _storage_key(t)
                if key in seen:
                    continue
                seen.add(key)
                label = f"{getattr(f.f_code, 'co_qualname', f.f_code.co_name)}.{name}"
                per[label] = per.get(label, 0) + nbytes
    return sum(per.values()), dict(sorted(per.items(), key=lambda kv: -kv[1]))


def _holders(t) -> list[str]:
    """`function.local` (and containers) holding tensor `t` or a view of it."""
    stack = _stack_ids()
    out = []
    for r in gc.get_referrers(t):
        if type(r) is types.FrameType and id(r) not in stack:
            out += [f"{_where(r)}.{k}" for k, v in r.f_locals.items() if v is t]
        elif type(r) in (list, tuple, dict):
            for rr in gc.get_referrers(r):
                if type(rr) is types.FrameType and id(rr) not in stack:
                    out += [f"{_where(rr)}.{k}[...]" for k, v in rr.f_locals.items() if v is r]
    return sorted(set(out))


def _report(refs: dict, before) -> dict:
    """Alive / holders for each weak reference in `refs`, plus the frames that
    outlived their calls since `before`, what they hold, and device memory."""
    row = {}
    for name, w in refs.items():
        t = w()
        row[f"{name}_alive"] = t is not None
        if t is not None:
            row[f"{name}_held_by"] = _holders(t)
        del t
    frames = _finished_frames(before)
    row["finished_frames"] = len(frames)
    row["held_bytes"], row["held_by_function"] = _held_bytes(frames)
    row["frame_chains"] = _chains(frames)
    row["innermost_referrers"] = _innermost_referrers(frames)
    del frames
    row["allocated"], row["reserved"] = _mem()
    return row


# ── the nki 0.7.0 trace cycle, emulated (--emulate-trace-cycle) ─────────────


class _TraceContext:
    """Stands in for nki 0.7.0's per-core tracing context."""


def _trace_with_cycle():
    # As nki 0.7.0's frontend: the context keeps this frame, which keeps the
    # context (a local), so both outlive the call until the cyclic GC runs.
    ctx = _TraceContext()
    ctx.invocation_frame = sys._getframe()


def _first_call_traces(kernel):
    """`kernel` behind a first call per operand shape that traces with
    `_trace_with_cycle`. Installed where trnsparse's op bodies look their
    kernels up (`trnsparse.nki.kernels`), so the cycle sits inside the custom
    op, as nki's trace does."""
    shapes = set()

    def traced_kernel(*args):
        key = tuple(tuple(a.shape) for a in args if isinstance(a, torch.Tensor))
        if key not in shapes:
            shapes.add(key)
            _trace_with_cycle()
        return kernel(*args)

    return traced_kernel


# ── --section kernel ─────────────────────────────────────────────────────────


def _caller(launch, x):
    """A library-style frame on the launch stack: it binds the result."""
    out = launch(x)
    return out


def section_kernel():
    if DEV == "cpu" or not HAS_NKI:
        emit({"section": "kernel", "note": "needs nki and a neuron device"})
        return
    import torch_neuronx

    def _fake_first_tile(x):
        return x.new_empty(x.shape)

    @torch_neuronx.nki_op("repro154::first_tile", mutates_args={}, fake_fn=_fake_first_tile)
    def first_tile_op(x: torch.Tensor) -> torch.Tensor:
        return first_tile_kernel(x)

    for route, launch in (("direct", first_tile_direct), ("op", first_tile_op)):
        gc.collect()
        gc.disable()
        try:
            before = _frame_ids()
            refs = {}
            for call in (1, 2):
                a0, r0 = _mem()
                x = torch.empty(ARGS.rows, ARGS.cols, device=DEV)
                refs[f"input{call}"] = weakref.ref(x)
                t0 = time.perf_counter()
                y = _caller(launch, x)
                _sync()
                ms = 1e3 * (time.perf_counter() - t0)
                refs[f"output{call}"] = weakref.ref(y)
                del x, y
                row = {"section": "kernel", "route": route, "call": call, "ms": round(ms, 2)}
                row["shape"] = [ARGS.rows, ARGS.cols]
                row["allocated_before"], row["reserved_before"] = a0, r0
                row.update(
                    _report({k: v for k, v in refs.items() if k.endswith(str(call))}, before)
                )
                emit(row)
        finally:
            gc.enable()
        collected = gc.collect()
        row = {"section": "kernel", "route": route, "after": "gc.collect", "collected": collected}
        row.update(_report(refs, before))
        emit(row)


# ── --section gather ─────────────────────────────────────────────────────────


def _cpu_native(_d, kernels):
    """The CPU tests' `cpu_native` setup: trnsparse's native launch path on the
    host, with a stand-in torch_neuronx and a torch reference gather kernel."""
    mod = types.ModuleType("torch_neuronx")

    def nki_op(name, fn=None, mutates_args={}, fake_fn=None):  # noqa: B006
        def dec(f):
            op = torch.library.custom_op("repro154::" + name.split("::")[1], f, mutates_args=())
            op.register_fake(fake_fn if fake_fn is not None else f)
            return op

        return dec if fn is None else dec(fn)

    mod.nki_op = nki_op
    mod.device_count = lambda: 1
    sys.modules["torch_neuronx"] = mod

    from trnsparse.segment import _gather_natural

    def gather_rows(h, gidx):
        return h[_gather_natural(gidx)[:, 0].long()]

    def segment_sum(*a):
        raise NotImplementedError("the CPU plumbing check runs gather only")

    kernels._gather_rows_kernel = gather_rows
    kernels._segment_sum_kernel = segment_sum
    _d.HAS_NKI = True
    _d._USE_SIMULATOR = False
    _d._backend = "nki"
    _d._dispatch_path = "native"
    _d._NEURON_DEVICE = "cpu"


def section_gather():
    sys.path.insert(0, str(TREE))
    import trnsparse
    from trnsparse import segment as seg
    from trnsparse.nki import dispatch as _d
    from trnsparse.nki import kernels

    if DEV == "cpu":
        _cpu_native(_d, kernels)
    else:
        trnsparse.set_backend("nki")
    if ARGS.slice_bytes:
        seg._SEG_SLICE_BYTES = ARGS.slice_bytes
    default_max = seg._SEG_MAX_BYTES
    if ARGS.emulate_trace_cycle:
        for name in ("_gather_rows_kernel", "_segment_sum_kernel"):
            setattr(kernels, name, _first_call_traces(getattr(kernels, name)))
    launches = []
    real = _d.nki_segment_op

    def record(op_name, x, p):
        launches.append(int(x.shape[1]))
        return real(op_name, x, p)  # not bound: this frame is on the launch stack

    _d.nki_segment_op = record
    n, e, f = ARGS.atoms, ARGS.edges, ARGS.features
    g = torch.Generator().manual_seed(4096)
    rcv = torch.randint(0, n, (e,), generator=g)
    plan = trnsparse.segment_plan(rcv, n).to(DEV)
    rcv_d = rcv.to(DEV)
    xd = torch.randn(n, f, generator=g).to(DEV)
    base = {
        "section": "gather",
        "tree": str(TREE),
        "sha": _sha(TREE),
        "version": trnsparse.__version__,
        "trnsparse_file": trnsparse.__file__,
        "N": n,
        "E": e,
        "F": f,
        "seg_max_bytes": ARGS.max_bytes,
        "seg_slice_bytes": seg._SEG_SLICE_BYTES,
        "emulate_trace_cycle": ARGS.emulate_trace_cycle,
    }

    def timed_call(row, refs=None, key=None):
        launches.clear()
        with _Captured() as cap:
            t0 = time.perf_counter()
            out = trnsparse.gather(xd, rcv_d, plan=plan)
            _sync()
            ms = 1e3 * (time.perf_counter() - t0)
        if refs is not None:
            refs[key] = weakref.ref(out if out._base is None else out._base)
        del out
        row.update(ms=round(ms, 2), launches=list(launches))
        row["nrt_resource_lines"] = cap.lines("NRT_RESOURCE")
        row["failed_alloc_lines"] = cap.lines("Failed to allocate")
        return row

    _sync()
    # As in bench_segment_split_trn2.py: one-launch calls first (the default
    # bound), then a collection. Their cached allocator segments are part of
    # the window-10 retry condition.
    for call in range(1, ARGS.one_launch_first + 1):
        seg._SEG_MAX_BYTES = default_max
        row = {**base, "seg_max_bytes": default_max, "one_launch_call": call}
        try:
            timed_call(row)
        except Exception as exc:  # noqa: BLE001 - a device failure is a result
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        gc.collect()
        row["allocated"], row["reserved"] = _mem()
        emit(row)
    seg._SEG_MAX_BYTES = ARGS.max_bytes
    gc.collect()
    gc.disable()
    before = _frame_ids()
    refs = {}
    try:
        for call in range(1, ARGS.calls + 1):
            row = {**base, "call": call}
            try:
                timed_call(row, refs, f"output{call}")
            except Exception as exc:  # noqa: BLE001 - a device failure is a result
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                emit(row)
                break
            row.update(_report({f"output{call}": refs[f"output{call}"]}, before))
            emit(row)
    finally:
        gc.enable()
        seg._SEG_MAX_BYTES = default_max
    collected = gc.collect()
    row = {**base, "after": "gc.collect", "collected": collected}
    row.update(_report(refs, before))
    emit(row)
    _d.nki_segment_op = real


if __name__ == "__main__":
    emit({"section": "versions", **_versions()})
    if ARGS.section in ("kernel", "all"):
        section_kernel()
    if ARGS.section in ("gather", "all"):
        section_gather()
