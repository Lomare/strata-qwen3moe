#!/usr/bin/env python3
# gguf-peek: independent GGUF tensor reader (stdlib, parses the file from scratch).
# usage: gguf-peek model.gguf <tensor-name> [f32count]
# prints tensor type, ne, file offset, and first N f32 values (for F32 tensors),
# or writes full f32 values to stdout as .bin with --out.
import sys, struct

TYPES = {0:("f32",4,"f"),1:("f16",2,"e"),23:("iq4_xs?",256,"?"),14:("f64?",8,"d")}

def rd_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)

def skip_val(f, t):
    if t in (0, 1, 7): f.read(1)          # u8 i8 bool
    elif t in (2, 3): f.read(2)           # u16 i16
    elif t in (4, 5, 6): f.read(4)        # u32 i32 f32
    elif t == 8: rd_str(f)                # string
    elif t == 9:                          # array
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n): skip_val(f, et)
    else: raise ValueError(f"kv type {t}")

def main():
    fn, name = sys.argv[1], sys.argv[2].encode()
    out = "--out" in sys.argv
    f = open(fn, "rb")
    assert f.read(4) == b"GGUF"
    ver = struct.unpack("<I", f.read(4))[0]
    nt, nkv = struct.unpack("<QQ", f.read(16))
    for _ in range(nkv):
        rd_str(f); t = struct.unpack("<I", f.read(4))[0]; skip_val(f, t)
    found = None
    for _ in range(nt):
        nm = rd_str(f)
        nd = struct.unpack("<I", f.read(4))[0]
        ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
        ty = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        if nm == name: found = (ne, ty, off)
    ne, ty, off = found
    pos = f.tell()  # end of tensor-info section
    if pos % 32: f.read(32 - pos % 32); pos += 32 - pos % 32
    import os
    n = 1
    for x in ne: n *= x
    fsz = os.path.getsize(fn)
    print(f"data_off={pos} fsize={fsz} need={pos+off+4*n}", file=sys.stderr)
    f.seek(pos + off)
    tname, tsz, _ = TYPES.get(ty, (f"type{ty}", 0, "?"))
    n = 1
    for x in ne: n *= x
    print(f"name={name.decode()} ne={list(ne)} type={ty}({tname}) elems={n} offset={off}", file=sys.stderr)
    if ty == 0:
        vals = struct.unpack(f"<{n}f", f.read(4 * n))
        if out:
            sys.stdout.buffer.write(struct.pack(f"<{n}f", *vals))
        else:
            print(" ".join(f"{v:.6g}" for v in vals[:12]))
    else:
        print(f"(non-f32, first 16 bytes): {f.read(16).hex()}", file=sys.stderr)

main()
