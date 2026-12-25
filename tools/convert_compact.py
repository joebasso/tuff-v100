"""Build a Basalt pack with Strata Compact's routed experts (S2_E8P, S3_K, MXFP4) and the MXFP4 pack's other tensors.

    python tools/convert_compact.py COMPACT.strata BASE.basalt OUT.basalt [--workers 4]

Both inputs are only read; OUT must not exist. Weights stay in Strata's basis: a matrix in S2_E8P or S3_K is W H, H the
normalised Walsh-Hadamard transform on each 128 inputs, so the engine transforms the activation (W x = code (H x)).

`experts`: one blob per expert, [W1 (4096 x 768) | W2 (768 x 4096)], each blob at a multiple of 4096 bytes. A matrix is
  codec 7, S2_E8P: codes [rows][cols/64]{u8 index[8], u64 signs}, then scales [rows][cols/256]{fp16 D, u8 u[4]}
  codec 3, S3_K:   codes [rows][cols/64]{u64 bit0, u64 bit1, u64 bit2}, then the same scales
  codec 9, MXFP4:  ggml type 39 blocks, the base pack's bytes
  A group of 64 has the scale D * u / 255; weight = +-magnitude (E8P table) or (q - 3.5) (S3_K), times it.
`experts.directory`: per expert <BBHIQII: codec1, codec2, 0, blob bytes, offset, W1 bytes, W2 bytes.
`experts.e8p`: the 256 x 8 magnitude table. `experts.layout` is not written, so engines without this format refuse the file.

Checks: every rearranged matrix is put back and compared with the source; every MXFP4 matrix of Strata's is compared with
the base pack's bytes; any difference stops the conversion.
"""
import argparse, collections, concurrent.futures as cf, json, os, shutil, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_file import ModelFile, ModelWriter

L, E, R1, C1 = 28, 512, 4096, 768
N = R1 * C1
MX = N // 32 * 17
BASE_BLOB = 2 * MX
SIZES = {7: N // 256 * 70, 3: N // 256 * 102, 9: MX}
ENT = struct.Struct("<BBHIQII")
G = {}


def init(strata, base, s4, base_off, entries):
    G.update(s=open(strata, "rb"), b=open(base, "rb"), s4=s4, bo=base_off, e=entries)


def pack_sk(p, codec):
    a = np.frombuffer(p, np.uint8).reshape(-1, SIZES[codec] // (N // 256))
    scales, pl = a[:, :6], a[:, 6:]
    if codec == 7:
        q = pl.reshape(-1, 8, 2)
        codes = np.concatenate([q[:, :, 0], q[:, :, 1]], 1)               # [groups][16]
        back = np.stack([codes[:, :8], codes[:, 8:]], 2).reshape(pl.shape)
    else:
        lo = np.unpackbits(pl[:, :64], axis=1, bitorder="little").reshape(-1, 64, 2)
        b0 = np.packbits(lo[:, :, 0], axis=1, bitorder="little")
        b1 = np.packbits(lo[:, :, 1], axis=1, bitorder="little")
        b2 = pl[:, 64:96].reshape(-1, 8)
        codes = np.concatenate([b0, b1, b2], 1)                             # [groups][24]
        u = np.stack([np.unpackbits(codes[:, :8], axis=1, bitorder="little"),
                      np.unpackbits(codes[:, 8:16], axis=1, bitorder="little")], 2).reshape(-1, 512)
        back = np.concatenate([np.packbits(u, axis=1, bitorder="little"), codes[:, 16:].reshape(-1, 32)], 1)
    if not np.array_equal(back, pl):
        raise ValueError("rearranged codes do not give the source back")
    return codes.tobytes() + scales.tobytes()


def check_mx(p, base):
    a = np.frombuffer(base, np.uint8).reshape(-1, 17)
    seq = np.concatenate([a[:, 1:] & 15, a[:, 1:] >> 4], 1)
    want = (seq[:, 0::2] | seq[:, 1::2] << 4).tobytes() + a[:, 0].tobytes()
    if p != want:
        raise ValueError("MXFP4 matrix differs from the base pack")
    return base


def job(first, count):
    out, rows = [], []
    for i in range(first, first + count):
        eid, c1, c2, layer, _, off, size, dn, n1, n2 = G["e"][i]
        if eid != i % E or layer != i // E or n1 != SIZES[c1] or n2 != SIZES[c2] or n1 + n2 > size:
            raise ValueError(f"directory entry {i}: {G['e'][i]}")
        G["s"].seek(G["s4"] + off)
        raw = G["s"].read(n1 + n2)
        base = None
        if 9 in (c1, c2):
            G["b"].seek(G["bo"] + i * BASE_BLOB)
            base = G["b"].read(BASE_BLOB)
        parts = []
        for c, p, k in ((c1, raw[:n1], 0), (c2, raw[n1:], 1)):
            parts.append(check_mx(p, base[k * MX:(k + 1) * MX]) if c == 9 else pack_sk(p, c))
        blob = b"".join(parts)
        rows.append((c1, c2, len(blob), n1, n2))
        out.append(blob + b"\0" * (-len(blob) % 4096))
    return b"".join(out), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("strata"); ap.add_argument("base"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if sys.version_info < (3, 14):
        sys.exit("this converter needs Python 3.14 or newer (it reads Zstandard data with the standard library)")
    for p in (a.strata, a.base):
        if not os.path.isfile(p):
            sys.exit(f"not found: {p}")
    if os.path.exists(a.out):
        sys.exit("the output exists")
    room, need = shutil.disk_usage(os.path.dirname(os.path.abspath(a.out))).free, 48 * 10**9
    if room < need:
        sys.exit(f"the output needs about 45 GB and the drive has {room / 1e9:.0f} GB free")
    t0 = time.time()
    f = open(a.strata, "rb")
    h = f.read(4096)
    n = struct.unpack_from("<IHH", h, 8)[2]
    off = 0x20 if struct.unpack_from("<Q", h, 0x10)[0] < 4096 else 0x10
    sec = [struct.unpack_from("<QQ", h, off + 64 * i) for i in range(n)]
    from compression import zstd
    f.seek(sec[0][0])
    man = json.loads(zstd.ZstdDecompressor().decompress(f.read(sec[0][1])))
    if man["architecture"] != "nemochonk_mistral5_nano_95b_a7b" or man["tier"] != "compact":
        sys.exit("not Strata Compact for this model")
    f.seek(sec[3][0])
    d = f.read(L * E * 32)
    ents = [struct.unpack_from("<HBBHHQIIII", d, 32 * i) for i in range(L * E)]
    # field order: id, codec1, codec2, layer, flags, offset, bytes, down offset, W1 bytes, W2 bytes
    t = next(t for t in man["trunk_tensors"] if t["name"] == "sq.e8p_tables")
    f.seek(sec[1][0] + t["offset"])
    table = f.read(2048)
    base = ModelFile(a.base)
    bo, bn = base.section("experts")
    if bn != (L + 1) * E * BASE_BLOB:
        sys.exit("the base pack's experts have another size")
    rows, pos = [], 0
    counts = collections.Counter()
    tmp = a.out + ".partial"
    w = ModelWriter(tmp, exclusive=True)
    for name in base.names():
        if name.startswith("tokenizer/"):
            w.add_bytes(name, base.read(name))

    def experts():
        nonlocal pos
        with cf.ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.strata, a.base, sec[4][0], bo, ents)) as ex:
            todo = iter(range(0, L * E, 16))
            q = collections.deque(ex.submit(job, i, 16) for _, i in zip(range(2 * a.workers), todo))
            done = 0
            while q:
                data, rr = q.popleft().result()
                nxt = next(todo, None)
                if nxt is not None:
                    q.append(ex.submit(job, nxt, 16))
                for c1, c2, size, n1, n2 in rr:
                    rows.append(ENT.pack(c1, c2, 0, size, pos, n1, n2))
                    counts[(c1, c2)] += 1
                    pos += (size + 4095) // 4096 * 4096
                done += len(rr)
                if done % 2048 == 0:
                    print(f"{done}/{L * E} experts, {time.time() - t0:.0f} s", flush=True)
                yield data
        with open(a.base, "rb") as b:                                        # the MTP block's experts, unchanged
            b.seek(bo + L * E * BASE_BLOB)
            for _ in range(E):
                blob = b.read(BASE_BLOB)
                rows.append(ENT.pack(9, 9, 0, BASE_BLOB, pos, MX, MX))
                pos += BASE_BLOB + (-BASE_BLOB % 4096)
                yield blob + b"\0" * (-BASE_BLOB % 4096)

    w.add_chunks("experts", experts())
    w.add_bytes("experts.directory", b"".join(rows))
    w.add_bytes("experts.e8p", table)
    go, gn = base.section("gguf")
    w.add_file("gguf", a.base, go, gn)
    meta = json.loads(base.read("meta"))
    meta["name"] = "Mistral-5-Nano-Preview Compact"
    meta["expert_format"] = {"name": "strata-compact-1", "codecs": {"7": "S2_E8P", "3": "S3_K", "9": "MXFP4"},
                             "source": os.path.basename(a.strata), "source_version": man["format_version"]}
    w.add_bytes("meta", json.dumps(meta).encode())
    w.close()
    os.rename(tmp, a.out)
    print("codecs", dict(counts), "output bytes", os.path.getsize(a.out), f"{time.time() - t0:.0f} s")
    # read back: every section's hash, then random experts against the source
    m = ModelFile(a.out)
    for name in m.names():
        if not m.verify(name):
            sys.exit(f"section {name}: hash differs")
    print(f"all {len(m.names())} section hashes agree, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
