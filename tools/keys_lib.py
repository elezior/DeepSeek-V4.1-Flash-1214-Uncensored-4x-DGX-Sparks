"""Shared helpers for the Keys-style uncensoring tools of this recipe.

- safetensors read / write by hand (the F8_E4M3 and F8_E8M0 tensors of DeepSeek-V4.1-Flash's native checkpoint)
- FP8 E4M3 weights with E8M0 32x32 block scales: decode, and encode with a fresh scale per block,
  2^ceil(log2(amax / 448))
- EXL3 (mul1 codebook) decoding, for the optional route through an EXL3 pack: the 16x16 tensor-core tile order, the
  tail-biting bitshift trellis read MSB-first from little-endian uint32 words, the mul1 codebook, and the 128-wide
  Sylvester Hadamard rotations on both sides with the stored suh / svh scales.

Runs on the CPU with PyTorch and numpy (the recipe's engine image has both).
"""
import json
import math
import os
import struct

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get('THREADS', '4')))

LAYERS = range(10, 36)          # the layers the Keys overlay edits
SITE = 'layers.{}.attn.wo_b'    # the tensor it edits in each of them


# ---------------------------------------------------------------- safetensors
def header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        return n, json.loads(f.read(n))


def read_raw(path, name):
    """A tensor's bytes as uint8 in its shape, and its dtype string."""
    n, h = header(path)
    meta = h[name]
    a, b = meta['data_offsets']
    with open(path, 'rb') as f:
        f.seek(8 + n + a)
        raw = np.frombuffer(f.read(b - a), dtype=np.uint8).copy()
    return torch.from_numpy(raw.reshape(meta['shape'] if meta['dtype'] in ('F8_E4M3', 'F8_E8M0', 'U8', 'I8') else [-1])), meta['dtype']


def read_tensor(path, name):
    """A tensor in its own dtype (F32, F16, I16, I32, BF16)."""
    n, h = header(path)
    meta = h[name]
    a, b = meta['data_offsets']
    dt = {'F32': np.float32, 'F16': np.float16, 'I16': np.int16, 'I32': np.int32, 'U8': np.uint8}
    with open(path, 'rb') as f:
        f.seek(8 + n + a)
        buf = f.read(b - a)
    if meta['dtype'] == 'BF16':
        x = torch.from_numpy(np.frombuffer(buf, dtype=np.int16).copy()).view(torch.bfloat16)
        return x.reshape(meta['shape'])
    return torch.from_numpy(np.frombuffer(buf, dtype=dt[meta['dtype']]).copy().reshape(meta['shape']))


def write(path, tensors):
    """tensors: {name: (dtype string, uint8 / float tensor)}, written in the given order."""
    meta, off, blobs = {}, 0, []
    for k, (dtype, t) in tensors.items():
        b = t.contiguous().numpy().tobytes()
        meta[k] = {'dtype': dtype, 'shape': list(t.shape), 'data_offsets': [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    head = json.dumps(meta, separators=(',', ':')).encode()
    head += b' ' * ((8 - len(head) % 8) % 8)
    with open(path + '.tmp', 'wb') as f:
        f.write(struct.pack('<Q', len(head)))
        f.write(head)
        for b in blobs:
            f.write(b)
    os.replace(path + '.tmp', path)


def checkpoint_file(snapshot, name):
    """The shard of a Hugging Face snapshot that holds tensor `name`."""
    wm = json.load(open(os.path.join(snapshot, 'model.safetensors.index.json')))['weight_map']
    return os.path.join(snapshot, wm[name])


def load_direction(path, key='r_mean'):
    return read_tensor(path, key).float()


# ---------------------------------------------------------------- FP8 E4M3 with E8M0 32x32 block scales
def _e4m3_table():
    v = np.zeros(256, dtype=np.float32)
    for c in range(256):
        s, e, m = c >> 7, (c >> 3) & 15, c & 7
        v[c] = np.nan if (e == 15 and m == 7) else ((m / 8.0) * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7))
        if s:
            v[c] = -v[c]
    return torch.from_numpy(v)


E4M3 = _e4m3_table()


def fp8_decode(codes, exps):
    """(out, in) float32 from E4M3 codes and E8M0 block exponents."""
    scale = torch.ldexp(torch.ones(exps.shape), exps.int() - 127)
    return E4M3[codes.long()] * scale.repeat_interleave(32, 0).repeat_interleave(32, 1)[:codes.shape[0], :codes.shape[1]]


def fp8_encode(w):
    """E4M3 codes and E8M0 exponents, one scale per 32x32 block: 2^ceil(log2(amax / 448))."""
    o, i = w.shape
    blocks = w.reshape(o // 32, 32, i // 32, 32)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-30)
    exps = (torch.ceil(torch.log2(amax / 448.0)).int() + 127).clamp(0, 254).to(torch.uint8)
    scale = torch.ldexp(torch.ones(exps.shape), exps.int() - 127)
    x = (blocks / scale[:, None, :, None]).reshape(o, i).clamp(-448, 448)
    return x.to(torch.float8_e4m3fn).view(torch.uint8), exps


def fp8_site(path_or_snapshot, layer):
    """attn.wo_b of one layer as (out 5120, in 8192) float32, from a snapshot folder or a single sidecar file."""
    base = SITE.format(layer)
    if os.path.isdir(path_or_snapshot):
        wf, sf = checkpoint_file(path_or_snapshot, base + '.weight'), checkpoint_file(path_or_snapshot, base + '.scale')
    else:
        wf = sf = path_or_snapshot
    codes, dw = read_raw(wf, base + '.weight')
    exps, ds = read_raw(sf, base + '.scale')
    assert dw == 'F8_E4M3' and ds == 'F8_E8M0', (base, dw, ds)
    return fp8_decode(codes, exps)


# ---------------------------------------------------------------- EXL3 (mul1 codebook)
def _tensor_core_perm():
    p = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2; r1 = r0 + 1; r2 = r0 + 8; r3 = r0 + 9
        c0 = t // 4; c1 = c0 + 8
        p[t * 8:t * 8 + 8] = [r0 * 16 + c0, r1 * 16 + c0, r2 * 16 + c0, r3 * 16 + c0,
                              r0 * 16 + c1, r1 * 16 + c1, r2 * 16 + c1, r3 * 16 + c1]
    return np.array(p)


_PERM_I = np.argsort(_tensor_core_perm())


def _mul1_table():
    s = np.arange(65536, dtype=np.uint64)
    x = (s * 0x83DCD12D) & 0xFFFFFFFF
    byte_sum = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)
    h = (1024 + byte_sum).astype(np.float64)
    k_inv = float(np.array([0x1EEE], dtype=np.uint16).view(np.float16)[0])
    k_bias = float(np.array([0xC931], dtype=np.uint16).view(np.float16)[0])
    return (h * k_inv + k_bias).astype(np.float16).astype(np.float32)


_MUL1 = _mul1_table()


def _trellis_reads(K):
    nb = 256 * K
    nw = nb // 32
    t = np.arange(256)
    b0 = t * K + K - 16 + nb
    b1 = b0 + 16
    i1 = (b1 - 1) // 32
    return (b0 // 32) % nw, i1 % nw, ((i1 + 1) * 32 - b1).astype(np.uint64)


def _sylvester(n):
    i = np.arange(n)
    bits = np.vectorize(lambda v: bin(int(v)).count('1'))(i[:, None] & i[None, :])
    return torch.from_numpy(((-1.0) ** bits / math.sqrt(n)).astype(np.float32))


_H128 = _sylvester(128)


def exl3_decode(trellis, suh, svh):
    """(in, out) float32 from one EXL3 mul1 linear (y = x @ w)."""
    tr = trellis.numpy().view(np.uint16)
    tk, tn, words = tr.shape
    i0, i1, s0 = _trellis_reads(words // 16)
    wt = np.empty((tk * 16, tn * 16), dtype=np.float32)
    for a in range(0, tk, 32):
        blk = tr[a:a + 32].astype(np.uint32)
        u32 = blk[..., 0::2] | (blk[..., 1::2] << 16)
        state = (((u32[..., i0].astype(np.uint64) << np.uint64(32)) | u32[..., i1].astype(np.uint64)) >> s0) & np.uint64(0xFFFF)
        rows = _MUL1[state][..., _PERM_I]
        ca = blk.shape[0]
        wt[a * 16:(a + ca) * 16] = rows.reshape(ca, tn, 16, 16).transpose(0, 2, 1, 3).reshape(ca * 16, tn * 16)
    w = torch.from_numpy(wt)
    k, n = w.shape
    w = torch.matmul(_H128, w.view(k // 128, 128, n)).reshape(k, n) * suh.float().view(k, 1)
    return torch.matmul(w.view(k, n // 128, 128), _H128).reshape(k, n) * svh.float().view(1, n)


def exl3_site(path_or_pack, layer):
    """attn.wo_b of one layer as (out 5120, in 8192) float32 (transposed to the FP8 orientation)."""
    base = SITE.format(layer)
    parts = {}
    for s in ('trellis', 'suh', 'svh'):
        f = checkpoint_file(path_or_pack, f'{base}.{s}') if os.path.isdir(path_or_pack) else path_or_pack
        parts[s] = read_tensor(f, f'{base}.{s}')
    return exl3_decode(parts['trellis'], parts['suh'], parts['svh']).T.contiguous()
