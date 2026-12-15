#!/usr/bin/env python3
"""Make a Keys-style uncensoring sidecar for a native FP8 DeepSeek-V4.1-Flash checkpoint (1214, or any revision with
the same layout), or check the method against the 1017 overlay's own FP8 sidecar.

For attn.wo_b of layers 10-35:  W' = W - lambda * r (r^T W),  re-quantized to FP8 E4M3 with a fresh E8M0 scale per
32x32 block, 2^ceil(log2(amax / 448)). The file has the 1017 sidecar's layout (layers.N.attn.wo_b.weight F8_E4M3
[5120, 8192] and .scale F8_E8M0 [160, 256]), so the 4-Spark recipe grafts it the same way.

  make_sidecar.py check --stock <1017 snapshot> --direction dir.safetensors --theirs <wo_b_l10_35_1017.safetensors>
      per layer: how many codes and scales are the same as theirs, and both edits' strength along r (lambda_eff)
  make_sidecar.py make --stock <1214 snapshot> --direction dir.safetensors --out wo_b_l10_35_1214.safetensors \\
      [--compare <1017 snapshot>]
      per layer: lambda_eff; with --compare, how much the layer changed between the two releases and how strongly
      the direction shows in each (the same strength = the same refusal direction to remove)
"""
import argparse
import json
import os

import torch

import keys_lib as kl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=('check', 'make'))
    ap.add_argument('--stock', required=True, help='the native FP8 snapshot folder to edit')
    ap.add_argument('--direction', required=True, help="keys_direction.py's output (key r_mean)")
    ap.add_argument('--lam', type=float, default=3.5, help='strength, as the 1017 overlay (default 3.5)')
    ap.add_argument('--theirs', help="check: the 1017 overlay's FP8 sidecar for the same checkpoint")
    ap.add_argument('--out', help='make: the sidecar to write')
    ap.add_argument('--compare', help='make: an earlier release (snapshot) to compare the direction strength with')
    args = ap.parse_args()
    r = kl.load_direction(args.direction)
    out = {}
    for L in kl.LAYERS:
        w = kl.fp8_site(args.stock, L)
        q, e = kl.fp8_encode(w - args.lam * torch.outer(r, r @ w))
        mine = kl.fp8_decode(q, e)
        rw = r @ w
        row = {'L': L, 'lambda_eff': round(float(rw @ (r @ (w - mine)) / (rw @ rw)), 3)}
        if args.mode == 'check':
            base = kl.SITE.format(L)
            tc, _ = kl.read_raw(args.theirs, base + '.weight')
            te, _ = kl.read_raw(args.theirs, base + '.scale')
            theirs = kl.fp8_decode(tc, te)
            row.update(codes_same=round(float((q == tc).float().mean()), 4), scales_same=round(float((e == te).float().mean()), 4),
                       lambda_eff_theirs=round(float(rw @ (r @ (w - theirs)) / (rw @ rw)), 3))
        else:
            if args.compare:
                w0 = kl.fp8_site(args.compare, L)
                row.update(changed_vs_compare=round(float((w - w0).norm() / w0.norm()), 4),
                           strength=round(float((r @ w).norm() / w.norm()), 5),
                           strength_compare=round(float((r @ w0).norm() / w0.norm()), 5))
            base = kl.SITE.format(L)
            out[base + '.weight'] = ('F8_E4M3', q)
            out[base + '.scale'] = ('F8_E8M0', e)
        print(json.dumps(row), flush=True)
    if args.mode == 'make':
        kl.write(args.out, out)
        print('wrote', args.out, os.path.getsize(args.out), 'bytes', flush=True)


if __name__ == '__main__':
    main()
