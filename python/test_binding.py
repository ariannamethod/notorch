"""test_binding.py — the binding must describe the library, not resemble it.

Three gates. First, the struct layouts: tests/gguf_layout.c prints every field of
every struct the binding mirrors, and the two field lists must be the same list —
a field missing on either side is a failure by name, not a size that happens to
differ — before every offset and size is compared: a Structure whose fields have
drifted reads its neighbours and reports them as data, which is the kind of wrong
that looks right. Second, a GGUF this script writes itself is read back through the
binding, so the value gates run without a model. Third, the same with a real model
when one is given.

    make test_python                      # part of make test
    ./gguf_layout | python3 python/test_binding.py - [model.gguf]
"""

import ctypes
import os
import resource
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from notorch import GGUF_TYPES, Notorch, _GGUFFile, _KV, _TensorInfo  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    if got != want:
        print(f"  {name}: binding says {got}, C says {want}  FAIL")
        fails += 1


layout_path = sys.argv[1] if len(sys.argv) > 1 else None
if not layout_path or (layout_path != "-" and not os.path.exists(layout_path)):
    print("usage: test_binding.py layout.txt|- [model.gguf]")
    print("  the layout comes from tests/gguf_layout.c — see the docstring")
    sys.exit(2)

want = {}
for line in (sys.stdin if layout_path == "-" else open(layout_path)):
    if line.strip():
        key, value = line.rsplit(" ", 1)
        want[key.strip()] = int(value)

for label, cls in (("tensor_info", _TensorInfo), ("kv", _KV), ("file", _GGUFFile)):
    c_fields = [k.split(".", 1)[1] for k in want if k.startswith(label + ".")]
    py_fields = [f[0] for f in cls._fields_]
    for f in c_fields:
        if f not in py_fields:
            print(f"  {label}.{f}: in the C struct, missing from the binding  FAIL")
            fails += 1
    for f in py_fields:
        if f not in c_fields:
            print(f"  {label}.{f}: in the binding, not printed by gguf_layout.c  FAIL")
            fails += 1
    check(f"sizeof {label}", ctypes.sizeof(cls), want[label])
    for f in py_fields:
        if f in c_fields:
            check(f"{label}.{f}", getattr(cls, f).offset, want[f"{label}.{f}"])

if fails == 0:
    n = sum(1 for k in want if "." in k)
    print(f"layout  {n} fields and 3 sizes match what the C compiler produced  PASS")


# ── a GGUF of our own ───────────────────────────────────────────────────────

def write_fixture(path, rows=256, cols=1024):
    """One F32 tensor, [rows, cols] row-major, value (i % 997) / 1000 at flat index i."""
    out = bytearray(struct.pack("<IIQQ", 0x46554747, 3, 1, 2))
    for k, v in ((b"general.architecture", b"llama"),):
        out += struct.pack("<Q", len(k)) + k + struct.pack("<IQ", 8, len(v)) + v
    k = b"llama.block_count"
    out += struct.pack("<Q", len(k)) + k + struct.pack("<II", 4, 3)
    out += struct.pack("<Q", 1) + b"w" + struct.pack("<IQQIQ", 2, cols, rows, 0, 0)
    out += bytes((32 - len(out) % 32) % 32)
    out += struct.pack(f"<{rows * cols}f", *[(i % 997) / 1000 for i in range(rows * cols)])
    with open(path, "wb") as f:
        f.write(out)


lib_path = os.environ.get("NOTORCH_LIB")
try:
    nt = Notorch(lib_path)
except OSError as e:
    print(f"  cannot load libnotorch ({e}); run make shared  FAIL")
    nt = None
    fails += 1

if nt:
    fd, fixture = tempfile.mkstemp(suffix=".gguf")
    os.close(fd)
    try:
        write_fixture(fixture)
        with nt.open(fixture) as g:
            if g.arch != "llama" or g.n_layers != 3:
                print(f"  fixture metadata: arch={g.arch!r} L={g.n_layers}  FAIL")
                fails += 1
            t = g["w"]
            if t.shape != (256, 1024) or t.dtype_name != "F32":
                print(f"  fixture tensor: {t!r}  FAIL")
                fails += 1
            full = t.dequant()
            bad = sum(1 for i in range(0, 256 * 1024, 4099)
                      if full[i] != struct.unpack("<f", struct.pack("<f", (i % 997) / 1000))[0])
            row = t.dequant_row(7)
            bad += sum(1 for i in range(1024) if row[i] != full[7 * 1024 + i])
            if bad:
                print(f"  fixture values: {bad} differ  FAIL")
                fails += 1
            else:
                print("values  a GGUF written here reads back through the binding exactly  PASS")

            # gguf_dequant mallocs; Tensor.dequant must free it. Peak RSS is a high-water
            # mark: a leak raises it by the tensor size per call, a freed buffer is reused.
            unit = 1 if sys.platform == "darwin" else 1024
            calls, mib = 64, t.n_elements * 4 / 2**20
            before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
            for _ in range(calls):
                t.dequant()
            grew = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit - before) / 2**20
            if grew > calls * mib / 4:
                print(f"  {calls} x dequant of {mib:.0f} MiB raised peak RSS by "
                      f"{grew:.1f} MiB: the C buffer is not freed  FAIL")
                fails += 1
            else:
                print(f"free    {calls} x dequant of {mib:.0f} MiB raised peak RSS by "
                      f"{grew:.1f} MiB  PASS")
    finally:
        os.remove(fixture)

model = sys.argv[2] if len(sys.argv) > 2 else None
if model and os.path.exists(model) and nt:
    with nt.open(model) as g:
        print(f"model   {g!r}")
        if g.n_layers <= 0 or g.embed_dim <= 0 or not g.arch:
            print(f"  metadata came back empty: arch={g.arch!r} L={g.n_layers} "
                  f"E={g.embed_dim}  FAIL")
            fails += 1
        # A tensor the kernels can actually consume, dequantized two ways: the
        # whole thing, and one row on its own. They must agree exactly — one is
        # a slice of the other, not an approximation of it.
        picked = None
        for t in g.tensors():
            if t.dtype in (2, 6, 8, 12, 14) and len(t.shape) == 2 and t.shape[0] > 4:
                picked = t
                break
        if picked is None:
            print("  no quantized 2-D tensor in this file  FAIL")
            fails += 1
        else:
            cols = picked.shape[-1]
            full = picked.dequant()
            row = picked.dequant_row(3)
            bad = sum(1 for i in range(cols) if full[3 * cols + i] != row[i])
            if bad:
                print(f"  {picked.name}: dequant_row differs from dequant in "
                      f"{bad}/{cols} values  FAIL")
                fails += 1
            else:
                print(f"row     {picked.name} {picked.dtype_name}: one row equals "
                      f"its slice of the whole tensor  PASS")

            # The packed kernel against the dequantized reference, the same
            # comparison tests/test_qmatvec.c makes on the C side.
            m, k = picked.shape[0], picked.shape[1]
            m = min(m, 64)
            x = (ctypes.c_float * k)()
            for i in range(k):
                x[i] = ((i * 37) % 101) / 101.0 - 0.5
            got = (ctypes.c_float * m)()
            rc = nt.qmatvec(got, picked.packed, picked.dtype, x, m, k)
            if rc != 0:
                print(f"  nt_qmatvec returned {rc} for {picked.dtype_name}  FAIL")
                fails += 1
            else:
                dense = (ctypes.c_float * (m * k))()
                for i in range(m * k):
                    dense[i] = full[i]
                ref = (ctypes.c_float * m)()
                nt.matvec(ref, dense, x, m, k)
                worst = max(abs(ref[i] - got[i]) for i in range(m))
                scale = max(abs(ref[i]) for i in range(m)) or 1.0
                if worst / scale > 1e-3:
                    print(f"  qmatvec vs dequant+matvec: rel {worst/scale:.2e}  FAIL")
                    fails += 1
                else:
                    print(f"kernel  nt_qmatvec matches dequant+matvec, rel "
                          f"{worst/scale:.1e}  PASS")
elif model:
    print(f"model file not found: {model}")
    fails += 1

print("NOTORCH_PY_OK" if fails == 0 else f"{fails} FAILED")
sys.exit(0 if fails == 0 else 1)
