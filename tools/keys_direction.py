#!/usr/bin/env python3
"""Recover the refusal direction of the 1017 uncensoring overlay (keys-DeepSeek-V4.1-Flash-1017-Abliterated).

The overlay edits attn.wo_b of layers 10-35 as  W' = (I - lambda * r r^T) W  with one direction r in the 5120-wide
residual stream (lambda = 3.5). For each layer this decodes the stock tensor and the overlay's tensor, takes their
difference (rank one, plus the re-quantization's noise) and its top singular vector on the output side; the layers'
vectors agree, and their normalized sum is the direction (key r_mean, plus r_l10 .. r_l35).

Two routes, the same direction (on our runs cos 0.997 between them):
  fp8   the native FP8 checkpoint deepseek-ai/DeepSeek-V4.1-Flash-1017 + the overlay's wo_b_l10_35_1017.safetensors
  exl3  the 1017 EXL3 pack the overlay's EXL3 sidecar was made for, + that sidecar
        (EXL3's 5-bit re-quantization is less noisy than FP8's: s2/s1 ~0.015 against ~0.06)

  keys_direction.py --route fp8 --stock <1017 snapshot folder> --edited <wo_b_l10_35_1017.safetensors> --out dir.safetensors
"""
import argparse
import json
import time

import torch

import keys_lib as kl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--route', choices=('fp8', 'exl3'), default='fp8')
    ap.add_argument('--stock', required=True, help='the stock checkpoint folder (snapshot with model.safetensors.index.json)')
    ap.add_argument('--edited', required=True, help="the overlay's sidecar file for that checkpoint")
    ap.add_argument('--out', required=True, help='where to write the direction (safetensors, F32)')
    args = ap.parse_args()
    site = kl.fp8_site if args.route == 'fp8' else kl.exl3_site
    torch.manual_seed(0)
    dirs = {}
    for L in kl.LAYERS:
        t0 = time.time()
        ws, we = site(args.stock, L), site(args.edited, L)
        d = ws - we                                            # (out, in) = lambda * r (r^T W) + noise
        nw = ws.norm().item()
        u, s, v = torch.svd_lowrank(d, q=8, niter=6)
        r = u[:, 0].clone()
        if r[r.abs().argmax()] < 0:
            r = -r
        rw = r @ ws
        lam = float(rw @ (r @ d) / (rw @ rw))
        print(L, json.dumps({'rel_change': round(d.norm().item() / nw, 4), 's1_rel': round(s[0].item() / nw, 4),
                             's2_over_s1': round(s[1].item() / s[0].item(), 4), 'lambda_fit': round(lam, 3),
                             'seconds': round(time.time() - t0, 1)}), flush=True)
        dirs[f'r_l{L}'] = r
    R = torch.stack([dirs[f'r_l{L}'] for L in kl.LAYERS])
    cos = (R @ R.T).abs()
    mean = R.sum(0)
    dirs['r_mean'] = mean / mean.norm()
    kl.write(args.out, {k: ('F32', v.contiguous()) for k, v in dirs.items()})
    print(f'layers agree: smallest |cos| {cos.min().item():.4f}; wrote {args.out}', flush=True)


if __name__ == '__main__':
    main()
