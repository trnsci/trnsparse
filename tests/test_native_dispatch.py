"""
Dispatch-path selection (native TorchNeuron vs XLA vs CPU), lazy
registration of the `trnsparse::` custom ops, their `register_autograd`
backward formulas, and host-structure / device-operand placement.

CPU-only: `torch_neuronx` and `torch_xla` are replaced with stand-ins via
`sys.modules` / `find_spec` monkeypatching, and the "neuron" device with
the CPU, so these run in the default `pytest -m "not neuron"` job on any
host.
"""

import gc
import importlib.util
import itertools
import os
import re
import subprocess
import sys
import types
import warnings
import weakref

import pytest
import torch

import trnsparse
import trnsparse.nki
from trnsparse.nki import dispatch, kernels

_REAL_FIND_SPEC = importlib.util.find_spec
_HAS_CUSTOM_OP = hasattr(torch.library, "custom_op")

needs_custom_op = pytest.mark.skipif(
    not _HAS_CUSTOM_OP, reason="torch.library.custom_op needs torch >= 2.4"
)

KERNEL_OPS = {
    "spmm_dense",
    "bsr_spmm",
    "screened_spmm",
    "attn_stats",
    "attn_out",
    "attn_bwd_dq",
    "attn_bwd_dkdv",
}
# Static-structure kernel ops: structure passed as int lists (compile-time
# constants), launched directly rather than through `_launch` / `_run`.
STATIC_OPS = {"bsr_spmm_static", "attn_fwd_static", "attn_bwd_static", "bsr_spmm_static_t"}
# Keyed variants: the structure is one registered int key (kernels.register_structure).
KEYED_OPS = {
    "bsr_spmm_keyed",
    "bsr_spmm_t_keyed",
    "attn_fwd_keyed",
    "cg_bsr_keyed",
    "power_bsr_keyed",
    "screened_tiles_keyed",
}
STATIC_OPS |= KEYED_OPS
AUTOGRAD_OPS = {
    "spmm_dense",
    "bsr_spmm",
    "screened_spmm",
    "bsr_spmm_static",
    "bsr_spmm_keyed",
    "bsr_spmm_t_keyed",
    "screened_tiles_keyed",
}
COMPOSITE_OPS = {"bsr_attn", "bsr_attn_bwd"}
# Fused kernel-matrix product (#93): tensors plus static `kind` / `group` ints.
KMV_OPS = {"kmv_self", "kmv_cross", "kmv_selfblk"}
STATIC_OPS |= KMV_OPS
# Graph segment sum / gather (#139): value + plan tables, static rows_out / nz,
# each registered as the other's backward.
SEGMENT_OPS = {"segment_sum_tiles", "gather_rows"}
STATIC_OPS |= SEGMENT_OPS
AUTOGRAD_OPS |= SEGMENT_OPS
P = 128


@pytest.fixture(autouse=True)
def reset_dispatch_state(monkeypatch):
    """Each test sees an undetected path and an unregistered op table."""
    monkeypatch.setattr(dispatch, "_dispatch_path", None)
    monkeypatch.setattr(dispatch, "_native_ops", None)
    monkeypatch.setattr(dispatch, "_xla_deprecation_warned", False)
    monkeypatch.delenv("TRNSCI_NKI_DISPATCH", raising=False)
    monkeypatch.delenv("TRNSCI_XLA_DEPRECATION", raising=False)
    # Drop any `_native` left by an earlier test so registration re-runs.
    # (`_native_attn` registers real ops once per process and stays.)
    monkeypatch.delitem(sys.modules, "trnsparse.nki._native", raising=False)
    monkeypatch.delattr(trnsparse.nki, "_native", raising=False)
    yield


class _RecordedOp:
    """What the stand-in `nki_op` returns: callable, records register_autograd."""

    def __init__(self, fn, recorded, name):
        self._fn = fn
        self._recorded = recorded
        self._name = name

    def __call__(self, *args):
        return self._fn(*args)

    def register_autograd(self, backward, setup_context=None):
        self._recorded[self._name]["autograd"] = (backward, setup_context)


def _fake_native_torch_neuronx(device_count=1, recorded=None):
    """Stand-in for the TorchNeuron `torch_neuronx` (exports `nki_op`)."""
    mod = types.ModuleType("torch_neuronx")
    rec = {} if recorded is None else recorded

    def nki_op(name, fn=None, mutates_args={}, fake_fn=None):  # noqa: B006
        def dec(f):
            rec[name] = {"fn": f, "mutates": mutates_args, "fake": fake_fn, "autograd": None}
            return _RecordedOp(f, rec, name)

        return dec if fn is None else dec(fn)

    mod.nki_op = nki_op
    mod.device_count = lambda: device_count
    return mod


_NS = itertools.count()


def _real_custom_op_torch_neuronx():
    """Stand-in whose `nki_op` registers a real custom op (fresh namespace).

    Mirrors torch_neuronx.nki_op: `torch.library.custom_op` with an inferred
    schema plus `register_fake`, returning the CustomOpDef.
    """
    mod = types.ModuleType("torch_neuronx")
    ns = f"trnsparse_t{next(_NS)}"

    def nki_op(name, fn=None, mutates_args={}, fake_fn=None):  # noqa: B006
        def dec(f):
            op = torch.library.custom_op(ns + "::" + name.split("::")[1], f, mutates_args=())
            op.register_fake(fake_fn if fake_fn is not None else f)
            return op

        return dec if fn is None else dec(fn)

    mod.nki_op = nki_op
    mod.device_count = lambda: 1
    return mod


def _xla_torch_neuronx():
    """Stand-in for the XLA-lineage `torch_neuronx` (no `nki_op`)."""
    mod = types.ModuleType("torch_neuronx")
    mod.trace = lambda *a, **k: None
    return mod


def _set_torch_xla_present(monkeypatch, present: bool):
    def find_spec(name, *args, **kwargs):
        if name == "torch_xla":
            return object() if present else None
        return _REAL_FIND_SPEC(name, *args, **kwargs)

    monkeypatch.setattr(dispatch.importlib.util, "find_spec", find_spec)


def _accept_neuron_device(monkeypatch):
    # Off-hardware, "neuron" is not a registered torch device type.
    real_device = torch.device

    def device(spec, *args, **kwargs):
        if spec == dispatch._NEURON_DEVICE:
            return real_device("cpu")
        return real_device(spec, *args, **kwargs)

    monkeypatch.setattr(dispatch.torch, "device", device)


# Torch references for the kernels, used when a test runs the native path
# on CPU with real (test-namespace) custom ops.
def _ref_spmm_dense(a, b):
    return a @ b


def _ref_bsr_spmm(blocks_pad, b_gathered):
    M_tiles = blocks_pad.shape[0]
    out = torch.einsum("mkij,mkjn->min", blocks_pad, b_gathered)
    return out.reshape(M_tiles * blocks_pad.shape[2], b_gathered.shape[-1])


def _ref_bsr_spmm_static(blocks, b, row_ptrs, cols):
    bs = blocks.shape[-1]
    out = b.new_zeros(((len(row_ptrs) - 1) * bs, b.shape[1]))
    for m in range(len(row_ptrs) - 1):
        for idx in range(row_ptrs[m], row_ptrs[m + 1]):
            j = cols[idx]
            out[m * bs : (m + 1) * bs] += blocks[idx] @ b[j * bs : (j + 1) * bs]
    return out


def _ref_attn_fwd_static(q_t, k_t, v, row_ptrs, cols):
    seq = v.shape[0]
    out = v.new_zeros(v.shape)
    rmax = v.new_zeros((seq, 1))
    rden = v.new_ones((seq, 1))
    for m in range(len(row_ptrs) - 1):
        js = cols[row_ptrs[m] : row_ptrs[m + 1]]
        if not js:
            continue
        rows = slice(m * P, (m + 1) * P)
        kidx = torch.cat([torch.arange(j * P, (j + 1) * P) for j in js])
        s = q_t[:, rows].T @ k_t[:, kidx]
        mx = s.max(dim=1, keepdim=True).values
        e = torch.exp(s - mx)
        den = e.sum(dim=1, keepdim=True)
        out[rows] = (e @ v[kidx]) / den
        rmax[rows], rden[rows] = mx, den
    return out, rmax, rden


def _ref_bsr_spmm_static_t(blocks_t, b, row_ptrs, cols):
    bs = blocks_t.shape[0]
    blocks = blocks_t.reshape(bs, -1, bs).permute(1, 2, 0)  # back to (n_blocks, bs, bs)
    return _ref_bsr_spmm_static(blocks, b, row_ptrs, cols)


def _ref_bsr_spmm_keyed(blocks, b, key):
    return _ref_bsr_spmm_static(blocks, b, *kernels._STRUCTURES[key])


def _ref_bsr_spmm_t_keyed(blocks_t, b, key):
    return _ref_bsr_spmm_static_t(blocks_t, b, *kernels._STRUCTURES[key])


def _ref_attn_fwd_keyed(q_t, k_t, v, key):
    return _ref_attn_fwd_static(q_t, k_t, v, *kernels._STRUCTURES[key])


def _ref_attn_bwd_static(
    q_t, k_t, v_t, do_t, q_s, k, do, rm_col, rinv_col, d_col, rm_row, rinv_row, d_row,
    row_ptrs, cols, col_ptrs, rows, scale,
):  # fmt: skip
    dQ, dK, dV = torch.zeros_like(q_s), torch.zeros_like(q_s), torch.zeros_like(q_s)
    for m in range(len(row_ptrs) - 1):
        r = slice(m * P, (m + 1) * P)
        for idx in range(row_ptrs[m], row_ptrs[m + 1]):
            c = slice(cols[idx] * P, (cols[idx] + 1) * P)
            p = torch.exp(q_s[r] @ k[c].T - rm_col[r]) * rinv_col[r]
            ds = p * (do[r] @ v_t[:, c] - d_col[r])
            dQ[r] += scale * ds @ k[c]
            dK[c] += ds.T @ q_s[r]
            dV[c] += p.T @ do[r]
    return dQ, dK, dV


def _ref_screened_spmm(a, q, threshold_sqrt, b):
    mask = (q * q.reshape(1, -1)) > threshold_sqrt.reshape(1, 1)
    return (a * mask.to(a.dtype)) @ b


def _ref_screened_tiles_keyed(a, q_col, q_row, thr, b, key):
    """Kept tiles only (the structure must cover every unscreened element)."""
    row_ptrs, cols, partial = kernels._STRUCTURES[key][:3]
    mask = ((q_col * q_row) > thr[:1, :1]).to(a.dtype)
    out = torch.zeros(a.shape[0], b.shape[1], dtype=b.dtype)
    for m in range(len(row_ptrs) - 1):
        r = slice(m * P, (m + 1) * P)
        for idx in range(row_ptrs[m], row_ptrs[m + 1]):
            c = slice(cols[idx] * P, (cols[idx] + 1) * P)
            t = a[r, c] * mask[r, c] if partial[idx] else a[r, c]
            out[r] += t @ b[c]
    return out


def _ref_segment_sum_kernel(m, src, local, orow, zrow, rows_out, nz):
    """`_segment_sum_kernel` semantics in torch, on the plan's tables."""
    K = orow.shape[0] // P
    nc = src.shape[0] // (K * P)
    out = torch.full((rows_out, m.shape[1]), float("nan"), dtype=m.dtype)
    iota = torch.arange(P, dtype=torch.float32)
    for k in range(K):
        acc = torch.zeros(P, m.shape[1], dtype=m.dtype)
        for c in range(nc):
            r0 = (k * nc + c) * P
            for j in range(src.shape[1]):
                oh = (local[r0 : r0 + P, j : j + 1] == iota).to(m.dtype)
                acc = acc + oh.T @ m[src[r0 : r0 + P, j].long()]
        out[orow[k * P : (k + 1) * P, 0].long()] = acc
    for z in range(nz):
        out[zrow[z * P : (z + 1) * P, 0].long()] = 0.0
    return out


def _ref_gather_rows_kernel(h, gidx):
    from trnsparse.segment import _gather_natural

    return h[_gather_natural(gidx)[:, 0].long()]


@pytest.fixture
def cpu_native(monkeypatch):
    """Run the native path on CPU: real custom ops backed by torch references."""
    if not _HAS_CUSTOM_OP:
        pytest.skip("torch.library.custom_op needs torch >= 2.4")
    monkeypatch.setitem(sys.modules, "torch_neuronx", _real_custom_op_torch_neuronx())
    monkeypatch.setattr(dispatch, "HAS_NKI", True)
    monkeypatch.setattr(dispatch, "_USE_SIMULATOR", False)
    monkeypatch.setattr(dispatch, "_REQUIRE_NKI", True)
    monkeypatch.setattr(dispatch, "_backend", "nki")
    monkeypatch.setattr(dispatch, "_dispatch_path", "native")
    monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
    monkeypatch.setattr(dispatch, "_to_xla", _no_xla)
    for name, fn in (
        ("_spmm_dense_kernel", _ref_spmm_dense),
        ("_bsr_spmm_kernel", _ref_bsr_spmm),
        ("_screened_spmm_kernel", _ref_screened_spmm),
        ("_bsr_spmm_static_kernel", _ref_bsr_spmm_static),
        ("_attn_fwd_static_kernel", _ref_attn_fwd_static),
        ("_attn_bwd_static_kernel", _ref_attn_bwd_static),
        ("_bsr_spmm_static_t_kernel", _ref_bsr_spmm_static_t),
        ("_bsr_spmm_keyed_kernel", _ref_bsr_spmm_keyed),
        ("_bsr_spmm_t_keyed_kernel", _ref_bsr_spmm_t_keyed),
        ("_attn_fwd_keyed_kernel", _ref_attn_fwd_keyed),
        ("_screened_tiles_keyed_kernel", _ref_screened_tiles_keyed),
        ("_segment_sum_kernel", _ref_segment_sum_kernel),
        ("_gather_rows_kernel", _ref_gather_rows_kernel),
    ):
        # `kernels` for the op bodies; `dispatch` because the host wrappers
        # name the kernel (only imported there when nki is installed).
        monkeypatch.setattr(kernels, name, fn, raising=False)
        monkeypatch.setattr(dispatch, name, fn, raising=False)
    yield


def _no_xla(*t):
    raise AssertionError("_to_xla must not run on the native path")


class TestDispatchPathSelection:
    def test_native_when_nki_op_and_device(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, True)
        assert dispatch._get_dispatch_path() == "native"

    def test_native_probe_does_not_touch_torch_xla(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        monkeypatch.setitem(sys.modules, "torch_xla", None)

        def find_spec(name, *args, **kwargs):
            assert name != "torch_xla", "native probe must not look up torch_xla"
            return _REAL_FIND_SPEC(name, *args, **kwargs)

        monkeypatch.setattr(dispatch.importlib.util, "find_spec", find_spec)
        assert dispatch._get_dispatch_path() == "native"

    def test_xla_when_torch_neuronx_has_no_nki_op(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _xla_torch_neuronx())
        _set_torch_xla_present(monkeypatch, True)
        assert dispatch._get_dispatch_path() == "xla"

    def test_xla_when_native_has_no_device(self, monkeypatch):
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(device_count=0)
        )
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, True)
        assert dispatch._get_dispatch_path() == "xla"

    def test_not_native_when_neuron_device_type_unregistered(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _set_torch_xla_present(monkeypatch, False)
        assert dispatch._get_dispatch_path() == "cpu"

    def test_not_native_when_device_count_raises(self, monkeypatch):
        mod = _fake_native_torch_neuronx()

        def boom():
            raise RuntimeError("no runtime")

        mod.device_count = boom
        monkeypatch.setitem(sys.modules, "torch_neuronx", mod)
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, False)
        assert dispatch._get_dispatch_path() == "cpu"

    def test_cpu_when_nothing_installed(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", None)  # import raises
        _set_torch_xla_present(monkeypatch, False)
        assert dispatch._get_dispatch_path() == "cpu"

    def test_detection_is_cached(self, monkeypatch):
        calls = []

        def detect():
            calls.append(1)
            return "cpu"

        monkeypatch.setattr(dispatch, "_detect_dispatch_path", detect)
        assert dispatch._get_dispatch_path() == "cpu"
        assert dispatch._get_dispatch_path() == "cpu"
        assert len(calls) == 1

    def test_detection_is_lazy(self):
        # Fresh interpreter: importing trnsparse must not run detection.
        code = (
            "import trnsparse; from trnsparse.nki import dispatch; "
            "assert dispatch._dispatch_path is None"
        )
        subprocess.run([sys.executable, "-c", code], check=True)


class TestDispatchOverride:
    """TRNSCI_NKI_DISPATCH=auto|native|xla|cpu (suite-wide) pins the path."""

    def _both_lineages(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, True)

    def test_auto_prefers_native(self, monkeypatch):
        self._both_lineages(monkeypatch)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "auto")
        assert dispatch._get_dispatch_path() == "native"

    def test_force_xla_when_both_available(self, monkeypatch):
        self._both_lineages(monkeypatch)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "XLA")
        assert dispatch._get_dispatch_path() == "xla"

    def test_force_cpu_when_both_available(self, monkeypatch):
        self._both_lineages(monkeypatch)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "cpu")
        assert dispatch._get_dispatch_path() == "cpu"

    def test_force_native_without_backend_raises(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _xla_torch_neuronx())
        _set_torch_xla_present(monkeypatch, True)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "native")
        with pytest.raises(RuntimeError, match="TRNSCI_NKI_DISPATCH=native"):
            dispatch._get_dispatch_path()

    def test_force_xla_without_torch_xla_raises(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, False)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "xla")
        with pytest.raises(RuntimeError, match="TRNSCI_NKI_DISPATCH=xla"):
            dispatch._get_dispatch_path()

    def test_unknown_value_raises(self, monkeypatch):
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "cuda")
        with pytest.raises(ValueError, match="auto, native, xla, or cpu"):
            dispatch._get_dispatch_path()


class TestXlaDeprecationHook:
    def _xla(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _xla_torch_neuronx())
        _set_torch_xla_present(monkeypatch, True)

    def test_off_by_default(self, monkeypatch):
        self._xla(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert dispatch._get_dispatch_path() == "xla"
            assert dispatch._get_dispatch_path() == "xla"

    def test_fires_once_when_enabled(self, monkeypatch):
        self._xla(monkeypatch)
        monkeypatch.setenv("TRNSCI_XLA_DEPRECATION", "1")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dispatch._get_dispatch_path()
            dispatch._get_dispatch_path()
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert len(dep) == 1
        assert str(dep[0].message) == (
            "the PyTorch/XLA path is deprecated on Trn2/Trn3; use TorchNeuron (native). "
            "Trn1/Inf2 remain supported in maintenance mode."
        )

    def test_silent_on_native_path(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        monkeypatch.setenv("TRNSCI_XLA_DEPRECATION", "1")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert dispatch._get_dispatch_path() == "native"


class TestLaunchRouting:
    def test_native_launch_uses_custom_op_not_xla(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
        seen = {}

        def op(a, b):
            seen["args"] = (a, b)
            return a + b

        monkeypatch.setattr(dispatch, "_native_ops", {"fake": op})
        monkeypatch.setattr(dispatch, "_to_xla", _no_xla)

        def no_kernel(*t):
            raise AssertionError("raw kernel must not be called on the native path")

        out = dispatch._launch(no_kernel, "fake", torch.ones(2, 1), torch.ones(2, 1))
        assert torch.equal(out, torch.full((2, 1), 2.0))
        assert out.device.type == "cpu"

    def test_native_launch_returns_tuple_outputs(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
        monkeypatch.setattr(dispatch, "_native_ops", {"pair": lambda a: (a * 2, a * 3)})
        monkeypatch.setattr(dispatch, "_to_xla", _no_xla)
        out = dispatch._launch(None, "pair", torch.ones(3, 1))
        assert isinstance(out, tuple) and len(out) == 2
        assert torch.equal(out[1], torch.full((3, 1), 3.0))

    def test_xla_launch_calls_kernel_via_to_xla(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        moved = []

        def fake_to_xla(*tensors):
            moved.append(len(tensors))
            return list(tensors), tensors[0].device

        monkeypatch.setattr(dispatch, "_to_xla", fake_to_xla)

        def no_ops():
            raise AssertionError("native ops must not load on the XLA path")

        monkeypatch.setattr(dispatch, "_get_native_ops", no_ops)
        # A real op name: the XLA launch checks its operand dtype table too.
        out = dispatch._launch(lambda x, y: x * 3, "spmm_dense", torch.ones(4, 1), torch.ones(1, 1))
        assert moved == [2]
        assert torch.equal(out, torch.full((4, 1), 3.0))

    def test_cpu_launch_keeps_pre_native_behaviour(self, monkeypatch):
        # No device path: the launch goes through `_to_xla`, which raises
        # when torch_xla is absent — the same failure as before.
        monkeypatch.setattr(dispatch, "_dispatch_path", "cpu")
        monkeypatch.setitem(sys.modules, "torch_xla", None)
        with pytest.raises(ImportError):
            dispatch._launch(lambda x: x, "unused", torch.ones(1, 1))

    def test_every_kernel_launch_site_uses_a_registered_op_name(self):
        # Each `_launch` / `_run` call in dispatch.py names an op in KERNEL_OPS.
        import inspect
        import re

        src = inspect.getsource(dispatch)
        names = set(re.findall(r'(?:_launch|_run)\(\s*_\w+_kernel,\s*"(\w+)"', src))
        assert names == KERNEL_OPS


_EAGER_CALL_OK = dispatch._eager_call_ok  # before any test patches it


class _FakeKernel:
    """Stands in for an `@nki.jit` kernel (has `.func`)."""

    func = None


_REAL_CHECK = dispatch._check_kernel_operands


class TestEagerHandle:
    """Eager native calls go through a cached handle, not the custom op."""

    @pytest.fixture
    def eager(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
        monkeypatch.setattr(dispatch, "_eager_handles", {})
        monkeypatch.setattr(dispatch, "_eager_call_ok", lambda tensors: True)
        built = []

        def wrap(kernel):
            built.append(kernel)
            return lambda *t, **kw: ("handle", t, kw)

        monkeypatch.setattr(dispatch, "_wrap_nki", wrap)

        def op(*t, **kw):
            return ("op", t, kw)

        ops = {"k": op, "k2": op, "conv": op, "composite": op}
        monkeypatch.setattr(dispatch, "_native_ops", ops)
        kernels = {"k": _FakeKernel(), "k2": _FakeKernel(), "conv": _FakeKernel()}
        entries = {"k": (kernels["k"], ()), "k2": (kernels["k2"], ())}
        entries["conv"] = (kernels["conv"], (None, int, tuple))
        monkeypatch.setattr(dispatch, "_native_kernel", entries.get)
        # The fake ops are not in the kernel dtype table; the handle path's
        # dtype check has its own test below.
        monkeypatch.setattr(dispatch, "_check_kernel_operands", lambda name, args: None)
        return built, kernels

    def test_handle_path_checks_operand_dtypes(self, eager, monkeypatch):
        """The handle skips the guarded op body, so `_native_call` checks the
        operands against the dtype table first (trnsci/trnsci#35)."""
        built, kernels = eager
        monkeypatch.setattr(dispatch, "_check_kernel_operands", _REAL_CHECK)
        monkeypatch.setattr(dispatch, "_native_kernel", lambda name: (kernels["k"], ()))
        a = torch.ones(2, 2, dtype=torch.float64)
        with pytest.raises(TypeError, match="spmm_dense"):
            dispatch._native_call("spmm_dense", [a, a])
        self._kmv(monkeypatch)
        x, v, p = torch.ones(4, 3, dtype=torch.float64), torch.ones(4, 2), torch.ones(128, 4)
        with pytest.raises(TypeError, match="kmv_self"):
            dispatch._kmv_launch(x, None, v, None, p, 0, 1, sim=False)
        assert built == []
        assert dispatch._native_call("spmm_dense", [a.float(), a.float()])[0] == "handle"

    def test_handle_built_once_and_skips_op(self, eager):
        built, kernels = eager
        x = torch.ones(1)
        for _ in range(3):
            assert dispatch._native_call("k", [x])[0] == "handle"
        assert built == [kernels["k"]]

    def test_one_handle_per_kernel(self, eager):
        built, kernels = eager
        for name in ("k", "k2", "k"):
            dispatch._native_call(name, [torch.ones(1)])
        assert built == [kernels["k"], kernels["k2"]]

    def test_static_args_pass_through_unchanged(self, eager):
        x = torch.ones(1)
        path, args, kw = dispatch._native_call("k", [x, 16, 3])
        assert path == "handle"
        assert args[0] is x and args[1:] == (16, 3) and kw == {}

    def test_body_conversions_applied(self, eager):
        x = torch.ones(1)
        path, args, _ = dispatch._native_call("conv", [x, True, [0, 1], 2.5])
        assert path == "handle"
        assert args[0] is x and args[1:] == (1, (0, 1), 2.5)
        assert type(args[1]) is int

    def test_composite_op_uses_op(self, eager):
        built, _ = eager
        assert dispatch._native_call("composite", [torch.ones(1)])[0] == "op"
        assert built == []

    def test_non_jit_callable_uses_op(self, eager, monkeypatch):
        built, _ = eager
        monkeypatch.setattr(dispatch, "_native_kernel", lambda name: ((lambda x: x), ()))
        assert dispatch._native_call("k", [torch.ones(1)])[0] == "op"
        assert built == []

    def test_no_handle_api_uses_op(self, eager, monkeypatch):
        monkeypatch.setattr(dispatch, "_wrap_nki", False)
        assert dispatch._native_call("k", [torch.ones(1)])[0] == "op"

    def test_launch_goes_through_handle(self, eager, monkeypatch):
        seen = []

        def handle(*args):
            seen.append(args)
            return args[0] + args[1]

        monkeypatch.setattr(dispatch, "_wrap_nki", lambda kernel: handle)
        a, b = torch.ones(2, 2), torch.ones(2, 2)
        out = dispatch._launch(None, "k", a, b)
        assert len(seen) == 1
        assert torch.equal(out, a + b)

    def _kmv(self, monkeypatch):
        """Fake kmv kernels (absent without nki) and a recording custom op."""
        fakes = {n: _FakeKernel() for n in ("kmv_self", "kmv_cross")}
        for n, k in fakes.items():
            monkeypatch.setattr(kernels, f"_{n}_kernel", k, raising=False)
        dispatch._native_ops["kmv_self"] = lambda *t: ("op", t, {})
        return fakes

    def test_kmv_launch_shares_the_cache_keyed_by_shape(self, eager, monkeypatch):
        """kernel_matmul launches use the same cache as `_native_call`: one
        handle per (kernel, operand shapes), reused for repeated launches
        (every row block and core of a product has one shape, #100 / #102)."""
        built, _ = eager
        fakes = self._kmv(monkeypatch)
        p = torch.ones(128, 4)
        small = (torch.ones(4, 3), torch.ones(4, 2))
        big = (torch.ones(8, 3), torch.ones(8, 2))
        for x, v in (small, small, big, small):
            out = dispatch._kmv_launch(x, None, v, None, p, 0, 1, sim=False)
            assert out[0] == "handle" and out[1][-2:] == (0, 1)
        assert built == [fakes["kmv_self"]] * 2

        def key(x, v):
            return (id(fakes["kmv_self"]), (tuple(x.shape), tuple(v.shape), tuple(p.shape)))

        assert set(dispatch._eager_handles) == {key(*small), key(*big)}
        dispatch._native_call("k", [torch.ones(1)])  # same cache, shape-free key
        assert len(dispatch._eager_handles) == 3

    def test_kmv_launch_respects_flag(self, eager, monkeypatch):
        built, _ = eager
        self._kmv(monkeypatch)
        monkeypatch.setattr(dispatch, "_eager_call_ok", _EAGER_CALL_OK)  # the real gate
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
        monkeypatch.setattr(dispatch, "_EAGER_HANDLE_ENABLED", False)
        x, v, p = torch.ones(4, 3), torch.ones(4, 2), torch.ones(128, 4)
        assert dispatch._kmv_launch(x, None, v, None, p, 0, 1, sim=False)[0] == "op"
        assert built == [] and dispatch._eager_handles == {}

    def test_missing_nki_api_resolves_to_unavailable(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_eager_handles", {})
        monkeypatch.setattr(dispatch, "_wrap_nki", None)
        monkeypatch.setitem(sys.modules, "torch_neuronx", types.ModuleType("torch_neuronx"))
        assert dispatch._eager_handle(_FakeKernel()) is None
        assert dispatch._wrap_nki is False

    def test_torch_neuronx_missing_resolves_to_unavailable(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_eager_handles", {})
        monkeypatch.setattr(dispatch, "_wrap_nki", None)
        monkeypatch.setitem(sys.modules, "torch_neuronx", None)
        assert dispatch._eager_handle(_FakeKernel()) is None
        assert dispatch._wrap_nki is False

    def test_native_kernel_unloaded_is_none(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "trnsparse.nki._native", raising=False)
        assert dispatch._native_kernel("anything") is None

    def test_native_kernel_follows_the_module_attribute(self, monkeypatch):
        mod = types.ModuleType("m")
        native = types.ModuleType("trnsparse.nki._native")
        native.KERNELS = {"k": (mod, "kern"), "c": (mod, "kern", (None, int))}
        monkeypatch.setitem(sys.modules, "trnsparse.nki._native", native)
        assert dispatch._native_kernel("k") is None  # attribute absent (no nki)
        mod.kern = k = _FakeKernel()
        assert dispatch._native_kernel("k") == (k, ())
        assert dispatch._native_kernel("c") == (k, (None, int))
        assert dispatch._native_kernel("other") is None


class TestEagerKernelTable:
    """`_native.KERNELS` lists each op whose body is one kernel call, with that
    kernel and the conversions the body applies to its arguments.

    Checked on the source (AST): importing `_native` needs `torch_neuronx`."""

    @pytest.fixture
    def tree(self):
        import ast
        import pathlib

        return ast.parse((pathlib.Path(dispatch.__file__).parent / "_native.py").read_text())

    @staticmethod
    def _dict(tree, name):
        import ast

        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets
            ):
                return node.value
        raise AssertionError(f"no {name} in _native.py")

    def _table(self, tree):
        import ast

        out = {}
        d = self._dict(tree, "KERNELS")
        for k, v in zip(d.keys, d.values, strict=True):
            conv = ()
            if len(v.elts) > 2:
                conv = tuple(
                    None if isinstance(e, ast.Constant) and e.value is None else e.id
                    for e in v.elts[2].elts
                )
            out[k.value] = (v.elts[0].id, v.elts[1].value, conv)
        return out

    @staticmethod
    def _single_kernel_bodies(tree):
        """op function -> (module alias, kernel, conversions) when its body is
        imports plus `return <alias>.<kernel>(<its params, maybe converted>)`."""
        import ast

        out = {}
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            *pre, last = node.body
            if not all(isinstance(n, (ast.Import, ast.ImportFrom)) for n in pre):
                continue
            call = getattr(last, "value", None)
            if not (
                isinstance(last, ast.Return)
                and isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
            ):
                continue
            params = [a.arg for a in node.args.args]
            names, conv = [], []
            for a in call.args:
                if (
                    isinstance(a, ast.Call)
                    and isinstance(a.func, ast.Name)
                    and a.func.id in ("int", "tuple", "float")
                    and len(a.args) == 1
                    and isinstance(a.args[0], ast.Name)
                ):
                    names.append(a.args[0].id)
                    conv.append(a.func.id)
                elif isinstance(a, ast.Name):
                    names.append(a.id)
                    conv.append(None)
                else:
                    names.append(None)
                    conv.append(None)
            kws = [(k.arg, getattr(k.value, "id", None)) for k in call.keywords]
            if names + [v for _, v in kws] != params or any(k != v for k, v in kws):
                continue  # not a plain passthrough of the op's own arguments
            while conv and conv[-1] is None:
                conv.pop()
            out[node.name] = (call.func.value.id, call.func.attr, tuple(conv))
        return out

    def test_table_matches_op_bodies(self, tree):
        table = self._table(tree)
        bodies = self._single_kernel_bodies(tree)
        assert table
        for name, entry in table.items():
            assert bodies.get(name) == entry, name

    def test_every_single_kernel_op_is_listed(self, tree):
        import ast

        ops = self._dict(tree, "OPS")
        names = {k.value: v for k, v in zip(ops.keys, ops.values, strict=True)}
        bodies = self._single_kernel_bodies(tree)
        single = {k for k, v in names.items() if isinstance(v, ast.Name) and v.id in bodies}
        # Single-kernel ops deliberately left out of KERNELS (see the comment
        # above KERNELS in _native.py): the kmv_* launches take their handle
        # from `_kmv_launch` (same cache, keyed by shape); screened_tiles_keyed
        # keeps the custom op for now.
        not_listed = {"kmv_self", "kmv_cross", "kmv_selfblk", "screened_tiles_keyed"}
        assert not_listed <= single
        assert set(self._table(tree)) == single - not_listed
        # bsr_attn*: whole drivers. segment_sum_tiles / gather_rows (#139):
        # their kernel takes part of the op's arguments (the op carries the
        # other direction's tables for its backward).
        assert set(names) - single == {"bsr_attn", "bsr_attn_bwd"} | SEGMENT_OPS


class TestEagerCallOk:
    """Only plain, grad-free, non-int64 neuron tensors outside compile qualify."""

    @pytest.fixture
    def cpu_is_kernel_device(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")

    def test_plain_tensors_accepted(self, cpu_is_kernel_device):
        assert dispatch._eager_call_ok([torch.ones(2), torch.ones(3, dtype=torch.bfloat16)])

    def test_int32_accepted(self, cpu_is_kernel_device):
        assert dispatch._eager_call_ok([torch.ones(2, dtype=torch.int32)])

    def test_requires_grad_rejected(self, cpu_is_kernel_device):
        assert not dispatch._eager_call_ok([torch.ones(2), torch.ones(2, requires_grad=True)])

    def test_int64_rejected(self, cpu_is_kernel_device):
        assert not dispatch._eager_call_ok([torch.ones(2, dtype=torch.int64)])

    def test_subclass_rejected(self, cpu_is_kernel_device):
        assert not dispatch._eager_call_ok([torch.nn.Parameter(torch.ones(2), False)])

    def test_cpu_tensors_rejected(self):
        assert not dispatch._eager_call_ok([torch.ones(1)])

    def test_flag_off(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_EAGER_HANDLE_ENABLED", False)
        assert not dispatch._eager_call_ok([])

    def test_compiling(self, monkeypatch):
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert not dispatch._eager_call_ok([])

    def test_no_tensors_outside_compile(self):
        assert dispatch._eager_call_ok([])

    def test_flag_parsed_from_env(self):
        code = "import trnsparse.nki.dispatch as d; print(d._EAGER_HANDLE_ENABLED)"
        for value, expect in (("0", "False"), ("off", "False"), ("1", "True"), ("", "True")):
            out = subprocess.run(
                [sys.executable, "-c", code],
                env={**os.environ, "TRNSPARSE_NKI_EAGER_HANDLE": value},
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            assert out.splitlines()[-1] == expect, value


class TestLazyRegistration:
    def test_import_does_not_register_ops(self):
        # Fresh interpreter: importing trnsparse (and the dispatch module)
        # must not load `_native` / `_native_attn` or import torch_neuronx /
        # torch_xla.
        code = (
            "import sys, trnsparse, trnsparse.nki.dispatch; "
            "bad = [m for m in ('trnsparse.nki._native', 'trnsparse.nki._native_attn', "
            "'torch_neuronx', 'torch_xla') if m in sys.modules]; "
            "assert not bad, bad"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    @needs_custom_op
    def test_ops_registered_on_first_native_use(self, monkeypatch):
        recorded = {}
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(recorded=recorded)
        )
        assert "trnsparse.nki._native" not in sys.modules
        assert recorded == {}

        ops = dispatch._get_native_ops()

        assert set(ops) == KERNEL_OPS | STATIC_OPS | COMPOSITE_OPS
        assert set(recorded) == {f"trnsparse::{name}" for name in KERNEL_OPS | STATIC_OPS}
        assert all(r["mutates"] == {} for r in recorded.values())
        assert all(r["fake"] is not None for r in recorded.values())
        with_autograd = {n.split("::")[1] for n, r in recorded.items() if r["autograd"]}
        assert with_autograd == AUTOGRAD_OPS
        assert hasattr(torch.ops.trnsparse, "bsr_attn")
        assert hasattr(torch.ops.trnsparse, "bsr_attn_bwd")

        # Second call reuses the table; no re-registration.
        recorded.clear()
        assert dispatch._get_native_ops() is ops
        assert recorded == {}

    @needs_custom_op
    def test_op_signatures_build_a_schema(self, monkeypatch):
        # nki_op derives the schema with torch.library.infer_schema; check
        # every wrapper is fully annotated (Tensor args, Tensor returns).
        recorded = {}
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(recorded=recorded)
        )
        dispatch._get_native_ops()
        assert len(recorded) == len(KERNEL_OPS | STATIC_OPS)
        for name, r in recorded.items():
            schema = torch.library.infer_schema(r["fn"], mutates_args=r["mutates"])
            ret = schema.split("->")[1].strip()
            assert ret in ("Tensor", "(Tensor, Tensor)", "(Tensor, Tensor, Tensor)"), (name, schema)
            if name.split("::")[1] in KEYED_OPS:
                assert re.search(r"(Sym)?[Ii]nt key[,)]", schema), (name, schema)
            elif name.split("::")[1] in KMV_OPS:
                assert re.search(r"(Sym)?[Ii]nt kind, (Sym)?[Ii]nt group\)", schema), (name, schema)
            elif name.split("::")[1] in SEGMENT_OPS:
                assert re.search(r"(Sym)?[Ii]nt rows_out, (Sym)?[Ii]nt nz\)", schema), (
                    name,
                    schema,
                )
            elif name.split("::")[1] in STATIC_OPS:
                # list[int] infers as SymInt[] (int[] on older torch).
                assert re.search(r"(Sym)?[Ii]nt\[\] row_ptrs, (Sym)?[Ii]nt\[\] cols", schema), (
                    name,
                    schema,
                )
            assert "Tensor" in schema.split("->")[0], (name, schema)

    @needs_custom_op
    def test_fake_fns_give_kernel_output_shapes(self, monkeypatch):
        recorded = {}
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(recorded=recorded)
        )
        dispatch._get_native_ops()

        def fake(name):
            return recorded[f"trnsparse::{name}"]["fake"]

        def m(*shape):
            return torch.empty(*shape, device="meta")

        assert fake("spmm_dense")(m(256, 384), m(384, 64)).shape == (256, 64)
        assert fake("bsr_spmm")(m(3, 2, P, P), m(3, 2, P, 96)).shape == (3 * P, 96)
        assert fake("screened_spmm")(m(256, 256), m(256, 1), m(1, 1), m(256, 32)).shape == (
            256,
            32,
        )
        tmax, tsum = fake("attn_stats")(m(2, P, 64), m(2, 3, P, 64))
        assert tmax.shape == tsum.shape == (2, 3, P, 1)
        args = (m(2, P, 64), m(2, 3, P, 64), m(2, 3, P, 64), m(2, P, 1), m(2, P, 1))
        assert fake("attn_out")(*args).shape == (2 * P, 64)
        dq_args = (m(2, P, 64), m(2, 3, P, 64), m(2, 3, P, 64), m(2, 3, P, 64)) + (m(2, P, 1),) * 3
        assert fake("attn_bwd_dq")(*dq_args).shape == (2 * P, 64)
        dk_args = (m(2, P, 64), m(2, P, 64), m(2, 4, P, 64), m(2, 4, P, 64)) + (m(2, 4, P, 1),) * 3
        dK, dV = fake("attn_bwd_dkdv")(*dk_args)
        assert dK.shape == dV.shape == (2 * P, 64)
        assert fake("bsr_spmm_static")(m(3, P, P), m(2 * P, 96), [0, 1, 1, 3], [0, 0, 1]).shape == (
            3 * P,
            96,
        )
        o, rm, rd = fake("attn_fwd_static")(
            m(64, 2 * P), m(64, 2 * P), m(2 * P, 64), [0, 1, 3], [0, 0, 1]
        )
        assert o.shape == (2 * P, 64) and rm.shape == rd.shape == (2 * P, 1)
        # fused CG: T = 3 block rows, R = 4 right-hand sides
        key = kernels.register_structure([0, 1, 2, 3], [0, 1, 2])
        out = fake("cg_bsr_keyed")(
            m(P, 3 * P), m(P, P), m(P, 2 * 3 * 4 + 2), key, 8, 0, 160, 1, 1, 0
        )
        assert out.shape == (P, 3 * 4 + 3 * 4 + 1)
        # fused power iteration: T = 3, one vector
        out = fake("power_bsr_keyed")(m(P, 3 * P), m(P, 2 * 3 + 2), key, 8, 160, 1, 1, 0)
        assert out.shape == (P, 3 + 4)
        # segment sum / gather (#139): padded rows_out, padded edge count
        tabs = (m(512, 1), m(4 * 8 * P, 8), m(4 * 8 * P, 8), m(4 * P, 1), m(P, 1))
        assert fake("segment_sum_tiles")(m(300, 5), *tabs, 4 * P, 0).shape == (4 * P, 5)
        assert fake("gather_rows")(m(200, 5), *tabs, 4 * P, 0).shape == (512, 5)


class _Ctx:
    def __init__(self, tensors, needs):
        self.saved_tensors = tensors
        self.needs_input_grad = needs


@needs_custom_op
class TestRegisteredBackwardFormulas:
    """The register_autograd backwards match torch.autograd on references."""

    @pytest.fixture
    def native(self, monkeypatch):
        recorded = {}
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(recorded=recorded)
        )
        dispatch._get_native_ops()
        return sys.modules["trnsparse.nki._native"]

    def _check(self, backward, ref, inputs, needs):
        leaves = [t.clone().requires_grad_(n) for t, n in zip(inputs, needs, strict=True)]
        out = ref(*leaves)
        g = torch.randn_like(out)
        out.backward(g)
        got = backward(_Ctx(tuple(inputs), needs), g)
        for leaf, grad, n in zip(leaves, got, needs, strict=True):
            if n:
                torch.testing.assert_close(grad, leaf.grad)
            else:
                assert grad is None

    def test_spmm_dense(self, native):
        torch.manual_seed(0)
        inputs = (torch.randn(256, 128), torch.randn(128, 64))
        self._check(native._spmm_dense_backward, _ref_spmm_dense, inputs, (True, True))
        self._check(native._spmm_dense_backward, _ref_spmm_dense, inputs, (False, True))

    def test_bsr_spmm(self, native):
        torch.manual_seed(1)
        inputs = (torch.randn(3, 2, P, P), torch.randn(3, 2, P, 40))
        self._check(native._bsr_spmm_backward, _ref_bsr_spmm, inputs, (True, True))

    def test_bsr_spmm_static(self, native):
        torch.manual_seed(3)
        row_ptrs, cols = [0, 2, 2, 3], [0, 2, 2]  # empty middle row, column 2 reused
        blocks, b = torch.randn(3, P, P), torch.randn(3 * P, 24)
        for needs in ((True, True), (False, True), (True, False)):
            leaves = [t.clone().requires_grad_(n) for t, n in zip((blocks, b), needs, strict=True)]
            out = _ref_bsr_spmm_static(*leaves, row_ptrs, cols)
            g = torch.randn_like(out)
            out.backward(g)
            ctx = _Ctx((blocks, b), needs + (False, False))
            ctx.row_ptrs, ctx.cols = row_ptrs, cols
            got = native._bsr_spmm_static_backward(ctx, g)
            assert got[2] is None and got[3] is None
            for leaf, grad, n in zip(leaves, got[:2], needs, strict=True):
                if n:
                    torch.testing.assert_close(grad, leaf.grad, atol=1e-4, rtol=1e-4)
                else:
                    assert grad is None

    def test_bsr_spmm_t_keyed(self, native):
        # Pre-transposed layout: grads come back in the (bs, n_blocks * bs) layout.
        torch.manual_seed(4)
        row_ptrs, cols = [0, 2, 2, 3], [0, 2, 2]
        key = kernels.register_structure(row_ptrs, cols)
        blocks_t, b = torch.randn(P, 3 * P), torch.randn(3 * P, 24)
        leaves = [t.clone().requires_grad_() for t in (blocks_t, b)]
        out = _ref_bsr_spmm_t_keyed(*leaves, key)
        g = torch.randn_like(out)
        out.backward(g)
        ctx = _Ctx((), (True, True, False))
        ctx.save_for_backward = lambda *t: setattr(ctx, "saved_tensors", t)
        native._save_t_keyed(ctx, (blocks_t, b, key), out)
        got = native._bsr_spmm_t_keyed_backward(ctx, g)
        assert got[2] is None
        for leaf, grad in zip(leaves, got[:2], strict=True):
            torch.testing.assert_close(grad, leaf.grad, atol=1e-4, rtol=1e-4)

    def test_screened_spmm(self, native):
        torch.manual_seed(2)
        q = torch.rand(128, 1)
        inputs = (torch.randn(128, 128), q, torch.tensor([[0.3]]), torch.randn(128, 16))
        self._check(
            native._screened_spmm_backward,
            _ref_screened_spmm,
            inputs,
            (True, False, False, True),
        )


def _random_csr(M, K, density, seed=0):
    g = torch.Generator().manual_seed(seed)
    dense = torch.randn(M, K, generator=g) * (torch.rand(M, K, generator=g) < density)
    return dense, trnsparse.from_dense(dense)


class TestHostCsrPlacement:
    def test_host_densify_matches_to_dense(self):
        dense, A = _random_csr(37, 53, 0.2, seed=3)
        from trnsparse.formats import _csr_to_dense_host

        torch.testing.assert_close(_csr_to_dense_host(A), A.to_dense())
        torch.testing.assert_close(_csr_to_dense_host(A), dense)

    def test_host_densify_is_differentiable(self):
        from trnsparse.formats import _csr_to_dense_host

        _, A = _random_csr(16, 16, 0.3, seed=4)
        A.values.requires_grad_(True)
        _csr_to_dense_host(A).sum().backward()
        assert torch.equal(A.values.grad, torch.ones_like(A.values))

    def test_host_densify_empty_rows(self):
        from trnsparse.formats import _csr_to_dense_host

        dense = torch.zeros(5, 4)
        dense[1, 2] = 1.0
        dense[4, 0] = 2.0
        torch.testing.assert_close(_csr_to_dense_host(trnsparse.from_dense(dense)), dense)

    def test_spmv_spmm_accept_dense_operand_on_another_device(self):
        # "meta" stands in for "neuron": a host CSR against a device operand
        # takes the densify-on-host path and returns on the operand's device.
        _, A = _random_csr(20, 30, 0.2, seed=5)
        x = torch.empty(30, device="meta")
        B = torch.empty(30, 4, device="meta")
        prev = trnsparse.get_backend()
        trnsparse.set_backend("pytorch")
        try:
            y = trnsparse.spmv(A, x)
            C = trnsparse.spmm(A, B)
        finally:
            trnsparse.set_backend(prev)
        assert y.device.type == "meta" and y.shape == (20,)
        assert C.device.type == "meta" and C.shape == (20, 4)

    def test_spmv_symmetric_dense_branch_matches_sparse(self):
        g = torch.Generator().manual_seed(6)
        S = torch.randn(12, 12, generator=g)
        A = trnsparse.from_dense(torch.triu(S + S.T))
        x = torch.randn(12, generator=g)
        from trnsparse.ops import _spmv_symmetric_dense

        torch.testing.assert_close(
            _spmv_symmetric_dense(A, x, 2.0), trnsparse.spmv_symmetric(A, x, alpha=2.0)
        )
        got = trnsparse.spmv_symmetric(A, x.to("meta"))
        assert got.device.type == "meta" and got.shape == (12,)


class TestNativePathOnCpu:
    """The native wrappers end to end on CPU, with real custom ops whose
    bodies are torch references (no NKI): routing, host CSR structure, and
    gradients through the register_autograd backwards."""

    def test_spmm_host_csr_forward_and_grad(self, cpu_native):
        dense, A = _random_csr(200, 137, 0.05, seed=7)
        B = torch.randn(137, 64, requires_grad=True)
        A.values.requires_grad_(True)
        C = trnsparse.spmm(A, B)
        torch.testing.assert_close(C, dense @ B.detach(), atol=1e-4, rtol=1e-4)
        C.sum().backward()

        dense_ref = dense.clone().requires_grad_(True)
        B_ref = B.detach().clone().requires_grad_(True)
        (dense_ref @ B_ref).sum().backward()
        torch.testing.assert_close(B.grad, B_ref.grad)
        rows = torch.repeat_interleave(torch.arange(200), A.row_ptrs[1:] - A.row_ptrs[:-1])
        torch.testing.assert_close(A.values.grad, dense_ref.grad[rows, A.col_indices])

    def test_spmm_host_csr_traces_fullgraph(self, cpu_native):
        # CPU stand-in for the neuron compile test: the native spmm path
        # (host densify without sparse tensors, pad, op, slice) is one graph,
        # with the host CSR as a closure or as graph inputs, and the
        # registered backward traces too.
        dense, A = _random_csr(256, 256, 0.05, seed=13)
        B = torch.randn(256, 64)
        f = torch.compile(lambda B: trnsparse.spmm(A, B), backend="eager", fullgraph=True)
        torch.testing.assert_close(f(B), dense @ B, atol=1e-4, rtol=1e-4)

        def from_parts(v, ci, rp, B):
            return trnsparse.spmm(trnsparse.CSRMatrix(v, ci, rp, (256, 256)), B)

        f2 = torch.compile(from_parts, backend="eager", fullgraph=True)
        out = f2(A.values, A.col_indices, A.row_ptrs, B)
        torch.testing.assert_close(out, dense @ B, atol=1e-4, rtol=1e-4)

        Bg = B.clone().requires_grad_(True)
        f3 = torch.compile(
            lambda B: trnsparse.spmm(A, B).sum(), backend="aot_eager", fullgraph=True
        )
        f3(Bg).backward()
        torch.testing.assert_close(Bg.grad, dense.T @ torch.ones(256, 64), atol=1e-4, rtol=1e-4)

    def test_spmm_skips_autograd_function(self, cpu_native, monkeypatch):
        def boom(*a):
            raise AssertionError("_SpMMFunction must not run on the native path")

        monkeypatch.setattr(dispatch._SpMMFunction, "apply", boom)
        _, A = _random_csr(128, 128, 0.1, seed=8)
        trnsparse.spmm(A, torch.randn(128, 8))

    def test_bsr_spmm_forward_and_grad(self, cpu_native, monkeypatch):
        def boom(*a):
            raise AssertionError("_BSRSpMMFunction must not run on the native path")

        monkeypatch.setattr(dispatch._BSRSpMMFunction, "apply", boom)
        g = torch.Generator().manual_seed(9)
        dense = torch.randn(256, 384, generator=g)
        dense[:128, 128:256] = 0
        dense[128:, :256] = 0  # block row 1 keeps one block: exercises a padded k-slot
        A = trnsparse.BSRMatrix.from_dense(dense, block_size=P)
        A.blocks.requires_grad_(True)
        B = torch.randn(384, 32, generator=g, requires_grad=True)
        C = trnsparse.bsr_spmm(A, B)
        torch.testing.assert_close(C, A.to_dense().detach() @ B.detach(), atol=1e-4, rtol=1e-4)
        C.square().sum().backward()

        blocks_ref = A.blocks.detach().clone().requires_grad_(True)
        B_ref = B.detach().clone().requires_grad_(True)
        ref = trnsparse.BSRMatrix(
            blocks_ref, A.block_col_indices, A.block_row_ptrs, A.shape, A.block_size
        )
        from trnsparse.ops import _bsr_spmm_pytorch

        _bsr_spmm_pytorch(ref, B_ref).square().sum().backward()
        torch.testing.assert_close(A.blocks.grad, blocks_ref.grad, atol=1e-3, rtol=1e-4)
        torch.testing.assert_close(B.grad, B_ref.grad, atol=1e-3, rtol=1e-4)

    @pytest.mark.parametrize(
        "a_dtype, b_dtype",
        [
            (torch.complex64, torch.complex64),
            (torch.complex128, torch.complex128),
            (torch.complex64, torch.float32),
            (torch.float32, torch.complex64),
        ],
    )
    @pytest.mark.parametrize("static", [True, False])
    def test_bsr_spmm_complex_keeps_imaginary_part(
        self, cpu_native, monkeypatch, a_dtype, b_dtype, static
    ):
        """Through 0.12.1 the static kernel path cast complex operands to fp32 (#78)."""
        monkeypatch.setattr(dispatch, "_STATIC_STRUCTURE", static)
        g = torch.Generator().manual_seed(12)

        def rnd(*shape, dtype):
            if dtype.is_complex:
                return torch.complex(
                    torch.randn(*shape, generator=g, dtype=torch.float64),
                    torch.randn(*shape, generator=g, dtype=torch.float64),
                ).to(dtype)
            return torch.randn(*shape, generator=g, dtype=torch.float64).to(dtype)

        dense = rnd(256, 384, dtype=a_dtype)
        dense[:128, 128:] = 0
        A = trnsparse.BSRMatrix.from_dense(dense, block_size=P)
        B = rnd(384, 5, dtype=b_dtype)
        if torch.complex128 in (a_dtype, b_dtype):
            # The fp64 policy (#84): complex128 raises under REQUIRE_NKI, and
            # the explicit nki backend casts to complex64 with a warning.
            with pytest.raises(NotImplementedError, match="complex128"):
                trnsparse.bsr_spmm(A, B)
            monkeypatch.setattr(dispatch, "_REQUIRE_NKI", False)
            monkeypatch.setattr(dispatch, "_fp64_warned", set())
            with pytest.warns(UserWarning, match="reduced to fp32"):
                C = trnsparse.bsr_spmm(A, B)
        else:
            C = trnsparse.bsr_spmm(A, B)
        want = dense.to(torch.complex128) @ B.to(torch.complex128)
        assert C.dtype == torch.promote_types(a_dtype, b_dtype)
        err = (C.to(torch.complex128) - want).abs().max() / want.abs().max()
        assert err < 1e-5, err

    def test_bsr_spmm_complex_grad(self, cpu_native):
        g = torch.Generator().manual_seed(13)
        dense = torch.complex(
            torch.randn(128, 256, generator=g), torch.randn(128, 256, generator=g)
        )
        A = trnsparse.BSRMatrix.from_dense(dense, block_size=P)
        A.blocks.requires_grad_(True)
        B = torch.complex(torch.randn(256, 3, generator=g), torch.randn(256, 3, generator=g))
        B.requires_grad_(True)
        trnsparse.bsr_spmm(A, B).abs().square().sum().backward()
        blocks_ref = A.blocks.detach().clone().requires_grad_(True)
        B_ref = B.detach().clone().requires_grad_(True)
        ref = trnsparse.BSRMatrix(
            blocks_ref, A.block_col_indices, A.block_row_ptrs, A.shape, A.block_size
        )
        from trnsparse.ops import _bsr_spmm_pytorch

        _bsr_spmm_pytorch(ref, B_ref).abs().square().sum().backward()
        torch.testing.assert_close(A.blocks.grad, blocks_ref.grad, atol=1e-3, rtol=1e-4)
        torch.testing.assert_close(B.grad, B_ref.grad, atol=1e-3, rtol=1e-4)

    def test_attention_rejects_mask_smaller_than_seq_len(self, cpu_native):
        """The native `bsr_attn` path accepted a (256, 256) mask for seq_len 384 (#82)."""
        Q = K = V = torch.randn(384, 16)
        mask = trnsparse.BSRMatrix.from_dense(torch.ones(256, 256), block_size=P)
        with pytest.raises(ValueError, match="must be"):
            trnsparse.block_sparse_attention_tiled(Q, K, V, mask)

    def test_bsr_spmm_static_is_default_and_gather_path_still_works(self, cpu_native, monkeypatch):
        g = torch.Generator().manual_seed(11)
        dense = torch.randn(256, 384, generator=g)
        dense[:128, 128:] = 0
        A = trnsparse.BSRMatrix.from_dense(dense, block_size=P)
        B = torch.randn(384, 600, generator=g)  # > 512 columns: padded to 1024
        calls = []
        real = dispatch._nki_bsr_spmm_static
        monkeypatch.setattr(
            dispatch, "_nki_bsr_spmm_static", lambda *a: calls.append(1) or real(*a)
        )
        C = trnsparse.bsr_spmm(A, B)
        assert calls == [1]
        torch.testing.assert_close(C, dense @ B, atol=1e-3, rtol=1e-4)
        # Disabled (or over the unroll cap): the gather path, same result.
        monkeypatch.setattr(dispatch, "_STATIC_STRUCTURE", False)
        torch.testing.assert_close(trnsparse.bsr_spmm(A, B), C, atol=1e-3, rtol=1e-4)
        assert calls == [1]

    @pytest.mark.parametrize("duplicates", [False, True])
    def test_csr_densify_on_device_matches_host(self, monkeypatch, duplicates):
        dense, A = _random_csr(37, 53, 0.05, seed=4)
        if duplicates:  # repeat each row's first entry: must be summed
            v, ci, rp = [], [], [0]
            for i in range(37):
                lo, hi = A.row_ptrs[i].item(), A.row_ptrs[i + 1].item()
                if hi > lo:
                    v += [A.values[lo].item()]
                    ci += [A.col_indices[lo].item()]
                v += A.values[lo:hi].tolist()
                ci += A.col_indices[lo:hi].tolist()
                rp.append(len(v))
            A = trnsparse.CSRMatrix(torch.tensor(v), torch.tensor(ci), torch.tensor(rp), A.shape)
            dense = A.to_dense()
        # Exercise the device branch on CPU: treat "cpu" as a device target.
        monkeypatch.setattr(
            dispatch.torch, "device", lambda d: types.SimpleNamespace(type="neuron")
        )
        A.values.requires_grad_(True)
        D = dispatch._csr_to_dense_on(A, "cpu")
        torch.testing.assert_close(D, dense)
        D.sum().backward()
        torch.testing.assert_close(A.values.grad, torch.ones_like(A.values))

    def test_attention_static_forward(self, cpu_native):
        from trnsparse.ops import _block_sparse_attn_pytorch

        torch.manual_seed(13)
        seq_len, hd = 4 * P, 64
        bm = torch.eye(4, dtype=torch.bool)
        bm[:, 0] = True
        bm[0, :] = True  # global-token row: 4 blocks, others 2
        pattern = bm.repeat_interleave(P, 0).repeat_interleave(P, 1).float()
        mask = trnsparse.BSRMatrix.from_dense(pattern, block_size=P)
        Q, K, V = (torch.randn(seq_len, hd) for _ in range(3))
        out, rm, rd = dispatch.nki_bsr_attn_tiled(Q, K, V, mask, return_stats=True)
        ref, rm_ref, rd_ref = _block_sparse_attn_pytorch(Q, K, V, mask, hd**-0.5, return_stats=True)
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(rm, rm_ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(rd, rd_ref, atol=1e-3, rtol=1e-4)

        from trnsparse.ops import _block_sparse_attn_backward

        dO = torch.randn(seq_len, hd)
        got = dispatch.nki_bsr_attn_bwd(Q, K, V, dO, out, mask, rm, rd)
        want = _block_sparse_attn_backward(
            Q, K, V, ref, dO, mask, hd**-0.5, row_max=rm_ref, row_denom=rd_ref
        )
        for g_, w_ in zip(got, want, strict=True):
            torch.testing.assert_close(g_, w_, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("scale", [0.1, 1.0, 2.0])
    def test_attention_static_custom_scale(self, cpu_native, scale):
        """trnsparse#47: the static kernels see Q * scale and the dQ scale."""
        from trnsparse.ops import _block_sparse_attn_backward, _block_sparse_attn_pytorch

        torch.manual_seed(15)
        seq_len, hd = 3 * P, 64
        pattern = torch.tril(torch.ones(3, 3)).repeat_interleave(P, 0).repeat_interleave(P, 1)
        mask = trnsparse.BSRMatrix.from_dense(pattern, block_size=P)
        Q, K, V, dO = (torch.randn(seq_len, hd) for _ in range(4))
        out, rm, rd = dispatch.nki_bsr_attn_tiled(Q, K, V, mask, return_stats=True, scale=scale)
        ref, rm_ref, rd_ref = _block_sparse_attn_pytorch(Q, K, V, mask, scale, return_stats=True)
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
        got = dispatch.nki_bsr_attn_bwd(Q, K, V, dO, out, mask, rm, rd, scale=scale)
        want = _block_sparse_attn_backward(
            Q, K, V, ref, dO, mask, scale, row_max=rm_ref, row_denom=rd_ref
        )
        for g_, w_ in zip(got, want, strict=True):
            torch.testing.assert_close(g_, w_, atol=1e-4, rtol=1e-4)

    def test_static_kernels_bf16_operand_contract(self, cpu_native, monkeypatch):
        """bf16 inputs reach the static kernels as bf16 operands; statistics stay fp32."""
        seen = {}

        def recorder(name, ref, out_dtype_of):
            def run(*args):
                seen[name] = [a.dtype for a in args if isinstance(a, torch.Tensor)]
                f32 = [a.float() if isinstance(a, torch.Tensor) else a for a in args]
                res = ref(*f32)
                dt = out_dtype_of(args)
                if isinstance(res, tuple):
                    return (res[0].to(dt),) + tuple(
                        r.to(dt if name == "bwd" else torch.float32) for r in res[1:]
                    )
                return res.to(dt)

            return run

        for attr, name, ref, odt in (
            ("_bsr_spmm_keyed_kernel", "spmm", _ref_bsr_spmm_keyed, lambda a: a[1].dtype),
            ("_attn_fwd_keyed_kernel", "fwd", _ref_attn_fwd_keyed, lambda a: a[2].dtype),
            ("_attn_bwd_static_kernel", "bwd", _ref_attn_bwd_static, lambda a: a[4].dtype),
        ):
            fn = recorder(name, ref, odt)
            monkeypatch.setattr(kernels, attr, fn, raising=False)
            monkeypatch.setattr(dispatch, attr, fn, raising=False)

        bf = torch.bfloat16
        g = torch.Generator().manual_seed(21)
        dense = torch.randn(256, 256, generator=g)
        dense[:128, 128:] = 0
        A = trnsparse.BSRMatrix.from_dense(dense, block_size=P)
        A.blocks = A.blocks.to(bf)
        C = trnsparse.bsr_spmm(A, torch.randn(256, 64, generator=g).to(bf))
        assert C.dtype == bf and seen["spmm"] == [bf, bf]
        # Mixed precision runs in fp32 and returns the promoted dtype.
        C = trnsparse.bsr_spmm(A, torch.randn(256, 64, generator=g))
        assert C.dtype == torch.float32 and seen["spmm"] == [torch.float32] * 2

        seq_len, hd = 2 * P, 64
        mask = trnsparse.BSRMatrix.from_dense(torch.ones(seq_len, seq_len), block_size=P)
        Q, K, V, dO = (torch.randn(seq_len, hd, generator=g).to(bf) for _ in range(4))
        out, rm, rd = dispatch.nki_bsr_attn_tiled(Q, K, V, mask, return_stats=True)
        assert out.dtype == bf and seen["fwd"] == [bf] * 3
        assert rm.dtype == torch.float32 and rd.dtype == torch.float32
        o2, rm2, rd2 = torch.ops.trnsparse.bsr_attn(
            Q, K, V, mask.block_col_indices, mask.block_row_ptrs, P
        )
        assert o2.dtype == bf and rm2.dtype == torch.float32 and rd2.dtype == torch.float32
        dQ, dK, dV = dispatch.nki_bsr_attn_bwd(Q, K, V, dO, out, mask, rm, rd)
        assert seen["bwd"] == [bf] * 7 + [torch.float32] * 6
        assert {t.dtype for t in (dQ, dK, dV)} == {bf}

    def test_column_structure(self):
        assert dispatch._column_structure([0, 2, 2, 5], [0, 1, 0, 1, 2], 3) == (
            [0, 2, 4, 5],
            [0, 2, 0, 2, 2],
        )

    def test_screened_spmm_forward_and_grad(self, cpu_native, monkeypatch):
        def boom(*a):
            raise AssertionError("_ScreenedSpMMFunction must not run on the native path")

        monkeypatch.setattr(dispatch._ScreenedSpMMFunction, "apply", boom)
        g = torch.Generator().manual_seed(10)
        Am = torch.randn(150, 150, generator=g, requires_grad=True)
        diag = torch.rand(150, generator=g)
        B = torch.randn(150, 24, generator=g, requires_grad=True)
        C = trnsparse.screened_spmm(Am, diag, B, threshold=0.2)
        C.sum().backward()

        Q = diag.sqrt()
        mask = ((Q[:, None] * Q[None, :]) > 0.2**0.5).float()
        A_ref = Am.detach().clone().requires_grad_(True)
        B_ref = B.detach().clone().requires_grad_(True)
        ref = (A_ref * mask) @ B_ref
        torch.testing.assert_close(C, ref, atol=1e-4, rtol=1e-4)
        ref.sum().backward()
        torch.testing.assert_close(Am.grad, A_ref.grad)
        torch.testing.assert_close(B.grad, B_ref.grad, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("n,N", [(300, 7), (520, 600)])
    def test_screened_tile_skipping(self, cpu_native, monkeypatch, n, N):
        """Decaying bounds: some tiles skipped, some partial; parity with the mask."""
        calls = []
        real = kernels._screened_tiles_keyed_kernel

        def spy(*args):
            calls.append(kernels._STRUCTURES[args[-1]])
            return real(*args)

        monkeypatch.setattr(kernels, "_screened_tiles_keyed_kernel", spy)
        g = torch.Generator().manual_seed(11)
        Q = torch.exp(-6 * torch.sort(torch.rand(n, generator=g)).values)
        A = torch.randn(n, n, generator=g)
        B = torch.randn(n, N, generator=g)
        tau = float(torch.median(torch.outer(Q, Q)))
        C = trnsparse.screened_spmm(A, Q * Q, B, threshold=tau * tau)
        mask = (torch.outer(Q, Q) > tau).float()
        torch.testing.assert_close(C, (A * mask) @ B, atol=1e-4, rtol=1e-4)
        row_ptrs, cols, partial = calls[0][:3]
        nt = (n + P - 1) // P
        assert 0 < len(cols) < nt * nt and any(partial)
        # A second call with the same bounds reuses the cached plan.
        trnsparse.screened_spmm(A, Q * Q, B, threshold=tau * tau)
        assert len(calls) == 2 and calls[1] is calls[0]

    def test_screened_all_screened_out(self, cpu_native):
        A = torch.randn(200, 200)
        C = trnsparse.screened_spmm(A, torch.full((200,), 1e-3), torch.randn(200, 5), 1.0)
        assert C.shape == (200, 5) and torch.count_nonzero(C) == 0


@needs_custom_op
class TestNativeAttentionOps:
    """`trnsparse::bsr_attn` / `bsr_attn_bwd` (register_autograd) on CPU,
    with the NKI forward/backward replaced by the PyTorch references."""

    @pytest.fixture
    def attn(self, monkeypatch):
        from trnsparse.nki import _native_attn  # registers once per process
        from trnsparse.ops import _block_sparse_attn_backward, _block_sparse_attn_pytorch

        def fwd(Q, K, V, mask, return_stats=False, scale=None):
            scale = Q.shape[1] ** -0.5 if scale is None else scale
            return _block_sparse_attn_pytorch(Q, K, V, mask, scale, return_stats=return_stats)

        def bwd(Q, K, V, dO, O, mask, row_max, row_denom, scale=None):
            scale = Q.shape[1] ** -0.5 if scale is None else scale
            return _block_sparse_attn_backward(
                Q, K, V, O, dO, mask, scale, row_max=row_max, row_denom=row_denom
            )

        monkeypatch.setattr(dispatch, "nki_bsr_attn_tiled", fwd)
        monkeypatch.setattr(dispatch, "nki_bsr_attn_bwd", bwd)
        return _native_attn

    def _mask(self, seq_len):
        nb = seq_len // P
        pattern = torch.zeros(seq_len, seq_len)
        for i in range(nb):
            for j in range(nb):
                if j <= i:  # block-causal
                    pattern[i * P : (i + 1) * P, j * P : (j + 1) * P] = 1.0
        return trnsparse.BSRMatrix.from_dense(pattern, block_size=P)

    def test_forward_and_backward_match_autograd_function(self, attn):
        torch.manual_seed(12)
        seq_len, hd = 3 * P, 32
        mask = self._mask(seq_len)
        Q, K, V = (torch.randn(seq_len, hd, requires_grad=True) for _ in range(3))
        out, row_max, row_denom = torch.ops.trnsparse.bsr_attn(
            Q, K, V, mask.block_col_indices, mask.block_row_ptrs, P
        )
        assert row_max.shape == row_denom.shape == (3, P)
        g = torch.randn_like(out)
        out.backward(g)

        Qr, Kr, Vr = (t.detach().clone().requires_grad_(True) for t in (Q, K, V))
        prev = trnsparse.get_backend()
        trnsparse.set_backend("pytorch")
        try:
            ref = trnsparse.block_sparse_attention_tiled(Qr, Kr, Vr, mask)
        finally:
            trnsparse.set_backend(prev)
        ref.backward(g)
        torch.testing.assert_close(out, ref)
        for got, exp in ((Q.grad, Qr.grad), (K.grad, Kr.grad), (V.grad, Vr.grad)):
            torch.testing.assert_close(got, exp)

    @pytest.mark.parametrize("scale", [0.1, 1.0, 2.0])
    def test_custom_scale_reaches_op_and_backward(self, attn, scale, monkeypatch):
        """trnsparse#47: a non-default scale reaches bsr_attn and bsr_attn_bwd."""
        torch.manual_seed(14)
        seq_len, hd = 3 * P, 32
        mask = self._mask(seq_len)
        Q, K, V = (torch.randn(seq_len, hd, requires_grad=True) for _ in range(3))
        Qr, Kr, Vr = (t.detach().clone().requires_grad_(True) for t in (Q, K, V))
        prev = trnsparse.get_backend()
        trnsparse.set_backend("pytorch")
        try:
            ref = trnsparse.block_sparse_attention_tiled(Qr, Kr, Vr, mask, scale=scale)
        finally:
            trnsparse.set_backend(prev)

        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_USE_SIMULATOR", False)
        monkeypatch.setattr(dispatch, "_backend", "nki")
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_native_ops", {"bsr_attn": torch.ops.trnsparse.bsr_attn})
        out = trnsparse.block_sparse_attention_tiled(Q, K, V, mask, scale=scale)
        g = torch.randn_like(out)
        out.backward(g)
        ref.backward(g)
        torch.testing.assert_close(out, ref)
        for got, exp in ((Q.grad, Qr.grad), (K.grad, Kr.grad), (V.grad, Vr.grad)):
            torch.testing.assert_close(got, exp)

    def test_fake_shapes(self, attn):
        m = torch.empty(2 * P, 64, device="meta")
        idx = torch.zeros(3, dtype=torch.long, device="meta")
        out, rm, rd = attn._bsr_attn_fake(m, m, m, idx, idx, P)
        assert out.shape == (2 * P, 64) and rm.shape == rd.shape == (2, P)

    def test_block_sparse_attention_tiled_routes_to_op(self, attn, monkeypatch):
        calls = []

        def op(*args):
            calls.append(args)
            return torch.ops.trnsparse.bsr_attn(*args)

        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_USE_SIMULATOR", False)
        monkeypatch.setattr(dispatch, "_backend", "nki")
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_native_ops", {"bsr_attn": op})
        mask = self._mask(2 * P)
        Q = torch.randn(2 * P, 64)
        out = trnsparse.block_sparse_attention_tiled(Q, Q, Q, mask)
        assert out.shape == Q.shape
        assert len(calls) == 1
        # Mask structure is passed as host tensors.
        assert calls[0][3].device.type == "cpu" and calls[0][4].device.type == "cpu"


class TestUnsupportedBlockSize:
    """#46: the BSR and attention kernels take 128x128 blocks only. Other
    block sizes go straight to the PyTorch path (no kernel trace, which
    used to fail and cost seconds per call) or, under TRNSPARSE_REQUIRE_NKI,
    raise NotImplementedError naming the supported size."""

    @pytest.fixture(params=["native", "xla"])
    def no_kernels(self, request, monkeypatch):
        # The wrappers catch kernel errors and fall back, so record any
        # launch attempt and check the record, not only the exception.
        attempts = []

        def boom(*a, **k):
            attempts.append(a)
            raise AssertionError("no kernel may be traced for an unsupported block size")

        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_USE_SIMULATOR", False)
        monkeypatch.setattr(dispatch, "_REQUIRE_NKI", False)
        monkeypatch.setattr(dispatch, "_backend", "nki")
        monkeypatch.setattr(dispatch, "_dispatch_path", request.param)
        monkeypatch.setattr(dispatch, "_get_native_ops", boom)
        monkeypatch.setattr(dispatch, "_launch", boom)
        monkeypatch.setattr(dispatch, "_run", boom)
        monkeypatch.setattr(dispatch, "_to_device", boom)
        monkeypatch.setattr(dispatch._BSRSpMMFunction, "apply", boom)
        yield
        assert attempts == [], f"{len(attempts)} kernel launch attempt(s)"

    @staticmethod
    def _bsr(m, n, b, seed=0):
        g = torch.Generator().manual_seed(seed)
        bm = torch.rand(-(-m // b), -(-n // b), generator=g) < 0.5
        bm[-1, -1] = True
        mask = bm.repeat_interleave(b, 0).repeat_interleave(b, 1)[:m, :n]
        dense = torch.randn(m, n, generator=g) * mask
        return dense, trnsparse.BSRMatrix.from_dense(dense, block_size=b)

    @pytest.mark.parametrize("b", [16, 32, 64])
    def test_bsr_spmm_goes_to_torch(self, no_kernels, b):
        dense, A = self._bsr(200, 136, b)
        A.blocks.requires_grad_(True)
        B = torch.randn(136, 7, requires_grad=True)
        C = trnsparse.bsr_spmm(A, B)
        torch.testing.assert_close(C, dense @ B.detach(), atol=1e-4, rtol=1e-4)
        C.sum().backward()
        assert A.blocks.grad is not None and B.grad is not None
        # The dispatch-level entry point is guarded as well.
        torch.testing.assert_close(dispatch.nki_bsr_spmm(A, B.detach()), C.detach())

    @pytest.mark.parametrize("b", [16, 32, 64])
    def test_bsr_spmm_require_nki_raises(self, no_kernels, monkeypatch, b):
        monkeypatch.setattr(dispatch, "_REQUIRE_NKI", True)
        _, A = self._bsr(64, 64, b)
        with pytest.raises(NotImplementedError, match=r"block_size 128 only, got " + str(b)):
            trnsparse.bsr_spmm(A, torch.randn(64, 3))
        with pytest.raises(NotImplementedError, match="block_size 128"):
            dispatch.nki_bsr_spmm(A, torch.randn(64, 3))

    def test_pytorch_backend_never_raises(self, no_kernels, monkeypatch):
        monkeypatch.setattr(dispatch, "_REQUIRE_NKI", True)
        monkeypatch.setattr(dispatch, "_backend", "pytorch")
        dense, A = self._bsr(64, 64, 32)
        B = torch.randn(64, 3)
        torch.testing.assert_close(trnsparse.bsr_spmm(A, B), dense @ B, atol=1e-4, rtol=1e-4)

    def test_cg_bsr_block32_goes_to_torch(self, no_kernels):
        n = 96
        g = torch.Generator().manual_seed(3)
        M = torch.randn(n, n, generator=g) * 0.05
        A = (M + M.T) / 2 + 2.0 * torch.eye(n)
        b = torch.randn(n, generator=g)
        x, iters = trnsparse.cg_bsr(trnsparse.BSRMatrix.from_dense(A, block_size=32), b)[:2]
        torch.testing.assert_close(A @ x, b, atol=1e-4, rtol=1e-4)

    @staticmethod
    def _attn(seq, b, seed=5):
        g = torch.Generator().manual_seed(seed)
        nb = seq // b
        bm = (torch.rand(nb, nb, generator=g) < 0.4) | torch.eye(nb, dtype=torch.bool)
        dense = bm.repeat_interleave(b, 0).repeat_interleave(b, 1).float()
        return trnsparse.BSRMatrix.from_dense(dense, block_size=b)

    @pytest.mark.parametrize("b", [32, 64])
    def test_attention_goes_to_torch(self, no_kernels, b):
        from trnsparse.ops import _block_sparse_attn_pytorch

        mask = self._attn(256, b)
        g = torch.Generator().manual_seed(6)
        Q, K, V = (torch.randn(256, 16, generator=g) for _ in range(3))
        ref = _block_sparse_attn_pytorch(Q, K, V, mask, 16**-0.5)
        torch.testing.assert_close(trnsparse.block_sparse_attention_tiled(Q, K, V, mask), ref)
        Qg, Kg, Vg = (t.clone().requires_grad_(True) for t in (Q, K, V))
        out = trnsparse.block_sparse_attention_tiled(Qg, Kg, Vg, mask)
        torch.testing.assert_close(out, ref)
        out.sum().backward()
        assert all(t.grad is not None for t in (Qg, Kg, Vg))
        # Dispatch-level entry points (what the native composite ops call).
        o, rm, rd = dispatch.nki_bsr_attn_tiled(Q, K, V, mask, return_stats=True)
        torch.testing.assert_close(o, ref)
        dQ, dK, dV = dispatch.nki_bsr_attn_bwd(Q, K, V, torch.ones_like(Q), o, mask, rm, rd)
        torch.testing.assert_close(dQ, Qg.grad, atol=1e-5, rtol=1e-4)

    def test_attention_require_nki_raises(self, no_kernels, monkeypatch):
        monkeypatch.setattr(dispatch, "_REQUIRE_NKI", True)
        mask = self._attn(256, 64)
        Q = torch.randn(256, 16)
        with pytest.raises(NotImplementedError, match="block_size 128 only, got 64"):
            trnsparse.block_sparse_attention_tiled(Q, Q, Q, mask)


@needs_custom_op
class TestNativeSegmentOps:
    """Graph segment sum / gather (#139) on the native path, on CPU: the
    `trnsparse::segment_sum_tiles` / `gather_rows` custom ops (bodies are the
    torch references of the kernels) and their register_autograd backwards,
    each the other op."""

    @staticmethod
    def _graph(n, e, seed=0):
        g = torch.Generator().manual_seed(seed)
        return torch.randint(0, n, (e,), generator=g), g

    def test_forward_and_grads(self, cpu_native, monkeypatch):
        calls = []
        real = dispatch._get_native_ops

        def ops():
            table = real()
            return {k: (lambda *a, k=k, f=f: calls.append(k) or f(*a)) for k, f in table.items()}

        monkeypatch.setattr(dispatch, "_get_native_ops", ops)
        idx, g = self._graph(216, 3000, seed=1)
        plan = trnsparse.segment_plan(idx, 216)
        m = torch.randn(3000, 5, generator=g, requires_grad=True)
        out = trnsparse.segment_sum(m, idx, 216, plan=plan)
        ref = torch.zeros(216, 5).index_add(0, idx, m.detach())
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
        go = torch.randn(216, 5, generator=g)
        (gm,) = torch.autograd.grad(out, m, go)
        assert torch.equal(gm, go[idx])
        h = torch.randn(216, 5, generator=g, requires_grad=True)
        out = trnsparse.gather(h, idx, plan=plan)
        assert torch.equal(out, h.detach()[idx])
        ge = torch.randn(3000, 5, generator=g)
        (gh,) = torch.autograd.grad(out, h, ge)
        torch.testing.assert_close(gh, torch.zeros(216, 5).index_add(0, idx, ge))
        # Forward launches only; the backwards call the registered ops directly.
        assert calls == ["segment_sum_tiles", "gather_rows"]

    def test_double_backward(self, cpu_native):
        idx, g = self._graph(20, 90, seed=2)
        m = torch.randn(90, 3, generator=g, requires_grad=True)
        go = torch.randn(20, 3, generator=g, requires_grad=True)
        out = trnsparse.segment_sum(m, idx, 20)
        (gm,) = torch.autograd.grad(out, m, go, create_graph=True)
        w = torch.randn(90, 3, generator=g)
        (ggo,) = torch.autograd.grad((gm * w).sum(), go)
        torch.testing.assert_close(ggo, torch.zeros(20, 3).index_add(0, idx, w))

    def test_forces_compact_layout_and_bf16(self, cpu_native):
        # Mostly empty tiles (compact layout), bf16 values (fp32 kernel, cast back).
        n = 128 * 20
        g = torch.Generator().manual_seed(3)
        snd = torch.sort(torch.randint(0, 300, (700,), generator=g)).values + 128 * 15
        rcv = torch.randint(0, 300, (700,), generator=g) + 128 * 15
        plan_r = trnsparse.segment_plan(rcv, n)
        assert plan_r.compact
        ev = torch.randn(700, 3, generator=g)
        f = trnsparse.segment_sum(ev, snd, n) - trnsparse.segment_sum(ev, rcv, n, plan=plan_r)
        ref = torch.zeros(n, 3).index_add(0, snd, ev) - torch.zeros(n, 3).index_add(0, rcv, ev)
        torch.testing.assert_close(f, ref, atol=1e-5, rtol=1e-5)
        hb = torch.randn(n, 4, generator=g).to(torch.bfloat16)
        got = trnsparse.gather(hb, rcv, plan=plan_r)
        assert got.dtype == torch.bfloat16 and torch.equal(got, hb[rcv])

    def test_plan_tables_staged_once_per_device(self, cpu_native, monkeypatch):
        idx, g = self._graph(50, 400, seed=4)
        plan = trnsparse.segment_plan(idx, 50)
        moves = []
        real = plan.tables

        def tables(device=None):
            moves.append(device)
            return real(device)

        monkeypatch.setattr(plan, "tables", tables)
        for _ in range(3):
            trnsparse.segment_sum(torch.randn(400, 2, generator=g), idx, 50, plan=plan)
        assert len(moves) == 3 and all(torch.device(d).type == "cpu" for d in moves)

    def test_backward_formulas(self, cpu_native):
        from trnsparse.nki import _native

        idx, g = self._graph(30, 200, seed=5)
        plan = trnsparse.segment_plan(idx, 30)
        tabs = plan.tables()

        class Ctx:
            saved_tensors = tabs
            statics = plan.statics
            needs_input_grad = (True,) + (False,) * 7

        Ctx.rows = 200
        grad = torch.randn(plan.rows_out, 6, generator=g)
        (gm, *rest) = _native._segment_sum_backward(Ctx, grad)
        assert torch.equal(gm, grad[idx]) and all(r is None for r in rest)
        Ctx.rows = 30
        ge = torch.randn(tabs[0].shape[0], 6, generator=g)
        ge[200:] = float("nan")  # padding rows of a gather cotangent are never read
        (gh, *rest) = _native._gather_rows_backward(Ctx, ge)
        torch.testing.assert_close(gh, torch.zeros(30, 6).index_add(0, idx, ge[:200]))


# ── Launch frames kept alive by a trace cycle (#154) ─────────────────────────
#
# On trn2 with SDK 2.33.1 (nki 0.7.0), the first call of a kernel per shape
# traced it, and the trace left its own frame in a reference cycle: the
# per-core tracing context kept the frontend frame that held the context.
# A frame that outlives its call keeps its caller's frame (f_back), so every
# frame on the stack of that launch kept its locals until the cyclic GC ran:
# 9.5 GB after one split 4096-atom gather (window 10 on #152). nki 0.8.0
# resets that reference when tracing ends. These tests put the same cycle
# into the kernel stand-ins (below the real custom-op layer, as on the
# device) and check that no frame of trnsparse's keeps a kernel result, the
# joined output or a gradient alive through it. The traced launch's own
# operands and result stay with the op layer's frames (torch's custom-op
# autograd wrappers bind the result) until the collector runs.

_TRNSPARSE_DIR = os.path.dirname(trnsparse.__file__) + os.sep


class _TraceContext:
    """Stands in for nki 0.7.0's per-core tracing context."""


def _trace_with_cycle():
    # As nki 0.7.0's frontend: the context keeps this frame, which keeps the
    # context (a local), so both outlive the call until the cyclic GC runs.
    ctx = _TraceContext()
    ctx.invocation_frame = sys._getframe()


def _keep_ref(t, refs, traced):
    refs.append((weakref.ref(t), traced))
    return t


def _traced_kernel(ref, results, operands, cycle):
    """`ref` as a kernel stand-in that records weak references to its operand
    and result; with `cycle`, its first call per operand shape traces with
    `_trace_with_cycle`."""
    shapes = set()

    def kernel(x, *rest):
        operands.append(weakref.ref(x))
        traced = cycle and tuple(x.shape) not in shapes
        if traced:
            shapes.add(tuple(x.shape))
            _trace_with_cycle()
        # Not bound here: the stand-in's frame is kept by the cycle.
        return _keep_ref(ref(x, *rest), results, traced)

    return kernel


def _kept_by_trnsparse_frames(refs) -> list[str]:
    """`function.local` for each local of a finished trnsparse frame that holds
    a tensor in `refs` (weak references), a view of one, or a list / tuple of them."""
    live = {id(t) for t in (w() for w in refs) if t is not None}
    hits = []
    for obj in gc.get_objects():
        # `type() is`, not isinstance: no attribute lookups on arbitrary objects.
        if type(obj) is not types.FrameType or not obj.f_code.co_filename.startswith(
            _TRNSPARSE_DIR
        ):
            continue
        for name, v in obj.f_locals.items():
            for t in v if type(v) in (list, tuple) else (v,):
                if isinstance(t, torch.Tensor) and {id(t), id(t._base)} & live:
                    hits.append(f"{obj.f_code.co_name}.{name}")
    return hits


@needs_custom_op
class TestLaunchFrameCycles:
    """#154 on the native path, on CPU: real custom ops, reference kernels."""

    @pytest.mark.parametrize("cycle", [False, True], ids=["plain", "trace_cycle"])
    @pytest.mark.parametrize("split", [False, True], ids=["one_launch", "split"])
    @pytest.mark.parametrize("op", ["gather", "segment_sum"])
    def test_no_result_outlives_the_call(self, cpu_native, monkeypatch, op, split, cycle):
        from trnsparse import segment as seg

        results, operands = [], []
        for name, ref in (
            ("_gather_rows_kernel", _ref_gather_rows_kernel),
            ("_segment_sum_kernel", _ref_segment_sum_kernel),
        ):
            monkeypatch.setattr(kernels, name, _traced_kernel(ref, results, operands, cycle))
        n, e, f = 216, 3000, 5120
        if split:  # 2048 + 2048 + 1024 columns, joined in 700-row blocks
            monkeypatch.setattr(seg, "_SEG_MAX_BYTES", seg._launch_rows(e, n) * 4 * 3000)
            monkeypatch.setattr(seg, "_SEG_SLICE_BYTES", f * 4 * 700)
        g = torch.Generator().manual_seed(154)
        idx = torch.randint(0, n, (e,), generator=g)
        plan = trnsparse.segment_plan(idx, n)
        rows_in, rows_out = (n, e) if op == "gather" else (e, n)
        x = torch.randn(rows_in, f, generator=g, requires_grad=True)
        go = torch.randn(rows_out, f, generator=g)

        def call(v):
            if op == "gather":
                return trnsparse.gather(v, idx, plan=plan)
            return trnsparse.segment_sum(v, idx, n, plan=plan)

        def kept():
            return _kept_by_trnsparse_frames([w for w, _ in results] + extra)

        gc.collect()
        gc.disable()
        try:
            # Forward: the first call per chunk shape traces.
            out = call(x.detach())
            joined = weakref.ref(out if out._base is None else out._base)
            del out
            extra = [joined]
            assert kept() == [], f"trnsparse frames keep kernel results alive: {kept()}"
            # The untraced launches' results go at refcount zero, and so does
            # a split call's joined output.
            live = [(tuple(w().shape), t) for w, t in results if w() is not None]
            assert all(t for _, t in live), live
            if split:
                assert joined() is None
            # Backward (the forward no longer traces). With the cycle,
            # torch.autograd.grad's own frame is on the backward's launch
            # stack, so it keeps `out` and the gradient.
            out = call(x)
            (gx,) = torch.autograd.grad(out, x, go)
            assert gx.shape == x.shape
            extra += [weakref.ref(gx), weakref.ref(out if out._base is None else out._base)]
            del out, gx
            assert kept() == [], f"trnsparse frames keep kernel results alive: {kept()}"
            assert len(results) == (9 if split else 3)
            # One launch: `out` is a view of the forward's (untraced) result,
            # kept by torch.autograd.grad's frame.
            out_base = extra[-1]()
            live = [
                (tuple(w().shape), t) for w, t in results if w() is not None and w() is not out_base
            ]
            del out_base
            assert all(t for _, t in live), live
            if cycle:
                assert sum(not t for _, t in results) == (5 if split else 1)
            else:
                # No cycle anywhere: nothing outlives the call.
                assert live == [] and all(w() is None for w in extra)
                assert all(w() is None for w in operands)
            held = sum(w() is not None for w in operands)
        finally:
            gc.enable()
        if cycle:
            # The stand-in's cycle holds the traced launches' operands and
            # results in the op layer's frames until the collector runs.
            assert held > 0
            gc.collect()
            assert all(w() is None for w in operands)
            assert all(w() is None for w, _ in results) and all(w() is None for w in extra)
