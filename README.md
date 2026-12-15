# DeepSeek-V4.1-Flash-1214 Uncensored · 4× DGX Spark

elezior's recipe: DeepSeek's **December 14 release** of V4.1 Flash, uncensored, on **four NVIDIA DGX Sparks**.

- **Full-quality weights.** DeepSeek's own native FP8 / MXFP4 checkpoint, nothing re-quantized, served by the
  TensorFold engine across four Sparks (tensor-parallel over 4, 16 requests at once, a 1,048,576-token window each,
  DSpark drafting).
- **Uncensored.** One refusal direction is removed from the attention outputs of layers 10–35: the edit of the known
  1017 uncensoring overlay, recovered and rebuilt here for 1214.
- **Only scripts here.** No weights and no refusal direction are distributed: you build the 1.1 GB sidecar on your own
  machine, from the gated 1017 overlay you download after accepting its terms.

## Results

Measured on one 4-Spark switchless ring, December 2026.

| Check | 1017 + the 1017 overlay | **1214 + this recipe** |
|---|---|---|
| `tools/refusal_check.py`: 20 touchy-but-legitimate prompts, thinking off | 20 / 20 answered | **20 / 20 answered** |
| Streaming tool calls, 5 cases (incl. two calls in one reply) | 5 / 5 | **5 / 5** |
| An agent team's model check: tool use, a long turn with context summaries, a kept result | – | **3 / 3** |
| Ready after the start | 43–68 s | **65 s** |
| Memory left free per Spark, loaded | 20–31 GiB | **18–30 GiB** |

Speed (tokens/s, total) of 1017 on the same setup: plain text 61 (1 stream), 176 (4), 265 (8), 343 (16); code 106,
250, 314, 334. 1214 runs on the same engine with the same settings.

## How the edit works

1. **The 1017 overlay is one direction.** Decoding the overlay's edited `attn.wo_b` tensors and the stock ones, their
   difference is rank one in every layer (second singular value ~1.5% of the first), along the same 5120-wide
   direction *r* in all 26 layers (|cos| ≥ 0.9999), with strength λ = 3.49 (the overlay states λ = 3.5):
   **W′ = (I − λ r rᵀ) W**.
2. **`tools/keys_direction.py` recovers *r*.** Two routes give the same direction (cos 0.997): the native FP8
   checkpoint with the overlay's FP8 sidecar, or the 1017 EXL3 pack its EXL3 sidecar was made for (5-bit, less
   rounding noise; the build measured above used this one).
3. **The direction did not move in 1214.** 1214's `attn.wo_b` changed by 10–12% from 1017, yet *r* shows in it with
   the same strength as in 1017, to 3–4 significant digits, in every one of the 26 layers.
4. **`tools/make_sidecar.py` applies the edit to 1214** and re-quantizes to FP8 E4M3 with an E8M0 scale per 32×32
   block, 2^ceil(log2(amax / 448)). Checked on 1017 against the overlay's own FP8 sidecar: 99.8% of the block scales
   and 96% of the codes are identical, and the edit's strength along *r* matches in every layer (within 0.01); the rest
   is rounding.
5. **The recipe grafts it like the 1017 overlay:** an extra `*.safetensors` in the checkpoint view that sorts after the
   model shards, so its 26 tensors win when the weight files are baked.

## Requirements

- Four DGX Sparks running the 4-Spark TensorFold recipe for 1017, `DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold`
  (commit `8ffa67d`), prepared once with `ABLIT=1`, so its `HF_CACHE` holds the 1017 checkpoint and the overlay's FP8
  sidecar.
- Access to the gated 1017 overlay `keys-DeepSeek-V4.1-Flash-1017-Abliterated` on Hugging Face (accept its terms
  first).
- Disk: ~510 GB on the head for the 1214 checkpoint plus ~320 GB for its four weight files; ~265 GB on each worker
  (Engram's tables and its weight file).

## Steps

Run these on the head (rank 0), as the user that runs the recipe. `T` is this repository's `tools/` folder, `W` a
work folder, `HF_CACHE` the recipe's.

```bash
T=~/DeepSeek-V4.1-Flash-1214-Uncensored-4x-DGX-Sparks/tools; W=~/keys-work; HF_CACHE=~/.cache/huggingface
S17=/hf/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
S14=/hf/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe
OV=$(ls "$HF_CACHE"/hub/models--*--keys-DeepSeek-V4.1-Flash-1017-Abliterated/snapshots/*/wo_b_l10_35_1017.safetensors)
OV=/hf/${OV#$HF_CACHE/}
```

**1. A copy of the recipe, made ready for 1214.** It keeps everything of its own, beside the 1017 install.

```bash
cp -a ~/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold ~/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks-TensorFold
cd ~/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks-TensorFold
python3 "$T/apply_1214.py" .
cat "$T/../scripts/local.sh.1214.example" >> scripts/local.sh
```

**2. The 1214 checkpoint** (510 GB, resumable):

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 8108c1f477ea07125394e8be834696f6f9b13cfe --cache-dir "$HF_CACHE/hub"
```

**3. The direction** (CPU only, a minute or two; `run_in_image.sh` runs a tool in the recipe's engine image with no
network, 4 CPUs and 8 GB, `HF_CACHE` read-only at `/hf` and `W` at `/work`):

```bash
"$T/run_in_image.sh" "$HF_CACHE" "$W" keys_direction.py --route fp8 --stock $S17 --edited $OV --out /work/dir.safetensors
"$T/run_in_image.sh" "$HF_CACHE" "$W" make_sidecar.py check --stock $S17 --direction /work/dir.safetensors --theirs $OV   # optional
```

**4. The 1214 sidecar**, put where the recipe now looks for it:

```bash
"$T/run_in_image.sh" "$HF_CACHE" "$W" make_sidecar.py make --stock $S14 --direction /work/dir.safetensors \
    --out /work/wo_b_l10_35_1214.safetensors --compare $S17
id=$(sha256sum "$W/wo_b_l10_35_1214.safetensors" | cut -c1-40)
D="$HF_CACHE/hub/models--local--keys-DeepSeek-V4.1-Flash-1214-Abliterated/snapshots/$id"
mkdir -p "$D" && mv "$W/wo_b_l10_35_1214.safetensors" "$D/"
sed -i "s/^ABLIT_REVISION=.*/ABLIT_REVISION=$id/" scripts/local.sh
```

**5. Prepare and start** from the copy. Stop the 1017 server first: both use port 8888.

```bash
./scripts/prepare.sh
./start-switchless.sh          # or ./start.sh on a switch
```

**6. Check:**

```bash
python3 "$T/refusal_check.py" --url http://127.0.0.1:8888 --model "$(curl -s http://127.0.0.1:8888/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')"
```

## Notes

- **Back to 1017:** stop the 1214 server and start the 1017 recipe again. Each has its own checkpoint folder,
  weight-file and Engram folders, kit folder (`KIT_SUFFIX`) and state folder (`STATE_DIR`).
- **Run `prepare.sh` from a login shell, with the `hf` CLI on `PATH`.** It needs docker, and a systemd user unit may
  run without the docker group.
- **Why `KIT_SUFFIX`:** `verify_kit.sh` writes the image routing bias, made from the checkpoint, into the kit folder.
  Preparing 1214 with a shared kit would replace 1017's.
- **Exactness:** `make_sidecar.py make` rebuilds the same file byte for byte from the same direction file; the
  direction itself comes out the same on every run.
- **Limits:** the direction is 1017's. It shows with the same strength in 1214 and the refusal check passes, but a
  direction captured from 1214's own activations could do better on prompts outside the test set.

## Responsible use

This removes safety refusals. The 1017 overlay's terms apply to what you build from it, and you are responsible for
how you use the model: add your own safety filtering, human review and access control where others reach it. Nothing
in this repository is a model or part of one.

## License

Apache License 2.0: see [LICENSE](LICENSE).
