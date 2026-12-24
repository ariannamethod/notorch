"""Single-sequence, CPU-only access to the native notorch training tape."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import json
import math
import operator
import os
from pathlib import Path
import sys
import tempfile
import threading
import zipfile


@dataclass(frozen=True, slots=True)
class _Value:
    index: int
    rows: int
    cols: int  # zero for vectors
    role: str


def _bind(lib):
    i, f = ct.c_int, ct.c_float
    for name, result, args in (
        ("py_begin", i, []), ("py_end", None, []), ("py_rewind", None, []),
        ("py_param", i, [i, i, i]), ("py_tokens", i, [ct.POINTER(i), i, i]),
        ("py_buffer", ct.c_void_p, [i, i, i]), ("py_time", i, [i, i]),
        ("py_chuck_state", i, [ct.c_void_p, i, i]),
        ("seed", None, [ct.c_uint64]), ("seq_embedding", i, [i] * 5),
        ("seq_linear", i, [i] * 3), ("seq_rmsnorm_eps", i, [i] * 4 + [f]),
        ("rope_neox_freq", i, [i, i, i, f]), ("gqa_causal_attention", i, [i] * 7),
        ("add", i, [i, i]), ("swiglu", i, [i, i]),
        ("seq_cross_entropy", i, [i] * 4), ("tape_backward", None, [i]),
        ("tape_adamw_step", None, [f] * 4),
        ("tape_chuck_step_action", i, [f, f, ct.c_void_p, ct.c_void_p]),
        ("tape_accum_grads", None, []), ("tape_apply_accum", None, [i]),
        ("tape_clip_grads", f, [f]),
    ):
        fn = getattr(lib, "nt_" + name)
        fn.argtypes, fn.restype = args, result


def _size(n):
    n = operator.index(n)
    if not 0 < n <= 1 << 28:
        raise ValueError("tensor size outside the native range")
    return n


def _positive(x):
    x = ct.c_float(x).value
    if not math.isfinite(x) or x <= 0:
        raise ValueError("expected a finite positive float32")
    return x


class Training:
    """One exclusive CPU tape. Declare parameters before recording the first graph."""

    def __init__(self, lib, seed=None):
        self._lib = lib
        self._seed = seed
        self._owner = None
        self._phase = "new"
        self._params = {}
        self._live = {}
        self._optimizer = None
        self._accum = []

    def __enter__(self):
        if self._phase != "new":
            raise RuntimeError("use a fresh training context")
        _bind(self._lib)
        if self._lib.nt_py_begin() != 0:
            raise RuntimeError("training needs an unused CPU tape")
        self._owner = threading.current_thread()
        self._phase = "init"
        try:
            if self._seed is not None:
                self._lib.nt_seed(operator.index(self._seed))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        self._check()
        self._phase = "closed"
        self._owner = None
        self._live.clear()
        self._lib.nt_py_end()

    def _check(self, *phases):
        if self._owner is not threading.current_thread():
            raise RuntimeError("training context is closed or owned by another thread")
        if phases and self._phase not in phases:
            raise RuntimeError(f"operation invalid in phase {self._phase}")

    def _value(self, v, role=None):
        self._check()
        if not isinstance(v, _Value) or self._live.get(v.index) is not v:
            raise ValueError("stale or foreign tape value")
        if role and v.role != role:
            raise ValueError(f"expected {role}")
        return v.index

    def _record(self, index, rows, cols, role="sequence"):
        if index < 0:
            raise RuntimeError("native tape operation failed")
        v = _Value(index, rows, cols, role)
        self._live[index] = v
        return v

    def parameter(self, name, rows, cols=None, *, decay=True):
        """Xavier matrix or unit scale vector. Names identify checkpoint entries."""
        self._check("init")
        if not isinstance(name, str) or not name or name in self._params:
            raise ValueError("expected a unique parameter name")
        rows, cols = _size(rows), 0 if cols is None else _size(cols)
        _size(rows * (cols or 1))
        i = self._lib.nt_py_param(rows, cols, bool(decay))
        p = self._record(i, rows, cols, "parameter")
        self._params[name] = (p, bool(decay))
        return p

    def _tokens(self, ids, vocab, expected=None):
        ids = tuple(map(operator.index, ids))
        _size(len(ids))
        if expected is not None and len(ids) != expected:
            raise ValueError("target count must match sequence length")
        if not 0 < vocab <= 1 << 24 or any(t < 0 or t >= vocab for t in ids):
            raise ValueError("token outside vocabulary")
        buf = (ct.c_int * len(ids))(*ids)
        idx = self._lib.nt_py_tokens(buf, len(ids), vocab)
        if idx < 0:
            raise RuntimeError("failed to record token IDs")
        return idx, len(ids)

    def embedding(self, weight, ids):
        self._check("init", "ready", "forward")
        w = self._value(weight, "parameter")
        if not weight.cols:
            raise ValueError("embedding needs a matrix")
        tokens, n = self._tokens(ids, weight.rows)
        self._phase = "forward"
        _size(n * weight.cols)
        return self._record(self._lib.nt_seq_embedding(w, -1, tokens, n, weight.cols),
                            n, weight.cols)

    def _seq(self, x):
        self._check("forward")
        return self._value(x, "sequence")

    def linear(self, weight, x):
        w, a = self._value(weight, "parameter"), self._seq(x)
        if weight.cols != x.cols:
            raise ValueError("linear input width mismatch")
        _size(x.rows * weight.rows)
        return self._record(self._lib.nt_seq_linear(w, a, x.rows), x.rows, weight.rows)

    def rmsnorm(self, x, scale, eps=1e-5):
        a, g = self._seq(x), self._value(scale, "parameter")
        if scale.cols or scale.rows != x.cols:
            raise ValueError("RMSNorm scale must match the sequence width")
        return self._record(self._lib.nt_seq_rmsnorm_eps(a, g, x.rows, x.cols, _positive(eps)),
                            x.rows, x.cols)

    def rope_neox(self, x, head_dim, theta=10000.0):
        """Split each head into halves and rotate (x cos - y sin, x sin + y cos)."""
        a, d = self._seq(x), _size(head_dim)
        if d % 2 or x.cols % d:
            raise ValueError("RoPE needs even heads dividing the width")
        return self._record(self._lib.nt_rope_neox_freq(a, x.rows, d, _positive(theta)),
                            x.rows, x.cols)

    def attention(self, q, k, v, head_dim):
        indices = [self._seq(x) for x in (q, k, v)]
        d = _size(head_dim)
        if not (q.rows == k.rows == v.rows and k.cols == v.cols and
                k.cols % d == 0 and q.cols % k.cols == 0):
            raise ValueError("incompatible attention shapes")
        _size(q.rows * q.rows)
        i = self._lib.nt_gqa_causal_attention(*indices, q.rows, d, q.cols // d, k.cols // d)
        return self._record(i, q.rows, q.cols)

    def _binary(self, op, a, b):
        x, y = self._seq(a), self._seq(b)
        if (a.rows, a.cols) != (b.rows, b.cols):
            raise ValueError("sequence shape mismatch")
        return self._record(op(x, y), a.rows, a.cols)

    def add(self, a, b):
        return self._binary(self._lib.nt_add, a, b)

    def swiglu(self, gate, up):
        return self._binary(self._lib.nt_swiglu, gate, up)

    def cross_entropy(self, logits, targets):
        a = self._seq(logits)
        y, n = self._tokens(targets, logits.cols, logits.rows)
        return self._record(self._lib.nt_seq_cross_entropy(a, y, n, logits.cols), 1, 0, "loss")

    def backward(self, loss):
        self._check("forward")
        index = self._value(loss, "loss")
        self._loss = self.values(loss)[0]
        if not math.isfinite(self._loss):
            raise ValueError("non-finite training loss")
        self._lib.nt_tape_backward(index)
        self._phase = "backward"

    def accumulate(self):
        """Collect one sequence of gradients and release its graph."""
        self._check("backward")
        self._lib.nt_tape_accum_grads()
        self._accum.append(self._loss)
        self.zero_grad()

    def average_gradients(self):
        """Average equally weighted microbatches before clipping and updating."""
        self._check("ready")
        if not self._accum:
            raise RuntimeError("no gradients accumulated")
        self._lib.nt_tape_apply_accum(len(self._accum))
        self._loss = sum(self._accum) / len(self._accum)
        self._accum.clear()
        self._phase = "averaged"
        return self._loss

    def _update_ready(self, optimizer=None):
        self._check("backward", "averaged")
        if self._accum:
            raise RuntimeError("finish accumulating and call average_gradients first")
        if optimizer and self._optimizer not in (None, optimizer):
            raise RuntimeError("optimizer differs from the existing state")

    def clip_grad_norm(self, limit=1.0):
        self._update_ready()
        norm = self._lib.nt_tape_clip_grads(_positive(limit))
        if not math.isfinite(norm):
            raise ValueError("non-finite gradient norm")
        return norm

    def chuck(self, lr):
        """Classic Chuck. A null action selects the checked native legacy step."""
        self._update_ready("chuck")
        status = self._lib.nt_tape_chuck_step_action(_positive(lr), self._loss, None, None)
        if status:
            raise RuntimeError(f"native Chuck step refused ({status})")
        self._optimizer = "chuck"
        self._phase = "updated"

    def adamw(self, lr, weight_decay=0.0, beta1=0.9, beta2=0.999):
        self._update_ready("adamw")
        wd, b1, b2 = (ct.c_float(x).value for x in (weight_decay, beta1, beta2))
        if not (math.isfinite(wd) and wd >= 0 and 0 <= b1 < 1 and 0 <= b2 < 1):
            raise ValueError("invalid AdamW settings")
        self._lib.nt_tape_adamw_step(_positive(lr), wd, b1, b2)
        self._optimizer = "adamw"
        self._phase = "updated"

    def zero_grad(self):
        """Release the graph. Parameter handles and their Adam slots survive."""
        self._check("forward", "backward", "averaged", "updated")
        self._lib.nt_py_rewind()
        self._live = {p.index: p for p, _ in self._params.values()}
        self._phase = "ready"

    def _buffer(self, v, field):
        n = v.rows * (v.cols or 1)
        ptr = self._lib.nt_py_buffer(self._value(v), field, n)
        if not ptr:
            raise ValueError("requested buffer is unavailable")
        return ptr, n * ct.sizeof(ct.c_float)

    def values(self, v, *, grad=False):
        """An independent read-only copy in native float32 format."""
        return memoryview(ct.string_at(*self._buffer(v, int(bool(grad))))).cast("f")

    def _layout(self):
        return [[name, p.rows, p.cols, decay] for name, (p, decay) in self._params.items()]

    def save(self, path):
        """Write same-build model and optimizer state. Callers own data position and LR."""
        self._check("ready", "updated")
        if self._accum or self._optimizer is None:
            raise RuntimeError("save after completing an optimizer step")
        path = Path(path)
        # A failed write must leave the previous checkpoint usable.
        tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with tmp:
                self._write_checkpoint(tmp)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def _write_checkpoint(self, stream):
        steps = [self._lib.nt_py_time(p.index, -1) for p, _ in self._params.values()]
        header = dict(version=1, byteorder=sys.byteorder, params=self._layout(),
                      steps=steps, optimizer=self._optimizer)
        with zipfile.ZipFile(stream, "w") as z:
            z.writestr("state.json", json.dumps(header))
            if self._optimizer == "chuck":
                size = self._lib.nt_py_chuck_state(None, 0, 0)
                data = ct.create_string_buffer(size)
                if self._lib.nt_py_chuck_state(data, size, 0):
                    raise RuntimeError("failed to read Chuck state")
                z.writestr("chuck.bin", data.raw)
            for p, _ in self._params.values():
                for field in (0, 2, 3):
                    z.writestr(f"{p.index}/{field}", ct.string_at(*self._buffer(p, field)))

    def load(self, path):
        """Restore into a fresh context with the same declared parameters."""
        self._check("init")
        with zipfile.ZipFile(path) as z:
            meta = json.loads(z.read("state.json"))
            steps = meta["steps"]
            optimizer = meta["optimizer"]
            if (meta["version"] != 1 or meta["byteorder"] != sys.byteorder
                    or optimizer not in ("chuck", "adamw")
                    or (optimizer == "chuck") != ("chuck.bin" in z.namelist())
                    or meta["params"] != self._layout() or len(steps) != len(self._params)
                    or any(type(t) is not int or not 0 <= t < 2**31 - 1 for t in steps)):
                raise ValueError("incompatible training checkpoint")
            # Read and CRC-check all buffers before changing a single parameter.
            pending = []
            for p, _ in self._params.values():
                for field in (0, 2, 3):
                    dst, size = self._buffer(p, field)
                    key = f"{p.index}/{field}"
                    if z.getinfo(key).file_size != size:
                        raise ValueError("checkpoint tensor size mismatch")
                    data = z.read(key)
                    if len(data) != size:
                        raise ValueError("incomplete checkpoint tensor")
                    pending.append((dst, data))
            if optimizer == "chuck":
                size = self._lib.nt_py_chuck_state(None, 0, 0)
                if z.getinfo("chuck.bin").file_size != size:
                    raise ValueError("incompatible Chuck state")
                state = z.read("chuck.bin")
                if len(state) != size or self._lib.nt_py_chuck_state(state, size, 1):
                    raise ValueError("invalid Chuck state")
        for dst, data in pending:
            ct.memmove(dst, data, len(data))
        for i, t in enumerate(steps):
            self._lib.nt_py_time(i, t)
        self._optimizer = optimizer
        self._phase = "ready"
