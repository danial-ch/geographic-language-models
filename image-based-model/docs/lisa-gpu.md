# Experimental LISA GPU prototype

The `image_bglm.lisa_eval` module contains an inference-time adaptation of public LISA-7B-v1 plus SAM. The combined-image baseline sends one two-colour image to LISA. The two-image variant sends red and blue reference images separately, independently encodes them, and passes the mean of their aligned SAM image features to the decoder alongside the projected `[SEG]` embedding. Mean/A-only/B-only options in the synthetic controls are **manually selected diagnostics**, not trained attention or learned reference selection. SAM runs in float32 to reduce non-finite outputs. The prototype does not train the checkpoint.

**Status:** the code in this folder has not been run or validated on CUDA. It is not established that its image-token and `[SEG]` indexing, batched generation, numerical outputs, or dependency setup work on a particular GPU. Successful syntax checking and unit tests are not GPU validation. No LISA dataset metrics are included. Stop if control outputs or alignment are incorrect; diagnose and fix before evaluating dataset examples. Synthetic LISA outcomes from other pilot scripts cannot establish that this packaged implementation works.

## Environment

Run on a CUDA GPU with bf16 support and sufficient memory (40 GB or more is recommended). Use a separate Python 3.10 virtual environment because the upstream LISA code uses an older Transformers/PyTorch stack than the CLIPSeg environment. The following is a starting point, **not a tested guarantee** for every GPU or driver:

```bash
git clone https://github.com/dvlab-research/LISA.git /path/to/LISA
git -C /path/to/LISA checkout 3cb2d4301f1af4691bd4f3938335ef06e76f155a
python3.10 -m venv .venv-lisa
source .venv-lisa/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install transformers==4.31.0 accelerate==0.21.0 huggingface_hub==0.17.3 sentencepiece numpy==1.24.2 Pillow==9.4.0 shapely==2.0.7 rasterio==1.3.11 matplotlib==3.7.5 opencv-python-headless==4.8.0.74 einops==0.4.1 peft==0.4.0
python -m pip install -e . --no-deps
export PYTHONPATH=/path/to/LISA${PYTHONPATH:+:$PYTHONPATH}
```

Confirm `torch.cuda.is_available()` and bf16 support, and record actual dependency and checkpoint revisions. Driver, network, RAM, and disk requirements can block loading. Do not install into an advisor's shared environment.

## Diagnostics, then evaluation

Use the same `BGLM_RUN_DIR`, dataset, 256×256 grid, and inventory as for CLIPSeg. Diagnostics print one record per synthetic control and save masks in the run's `plots/` directory:

```bash
export DATA=/path/to/single_operator
python -m image_bglm.lisa_eval --data "$DATA" --method separate --diagnostics
```

Before continuing, inspect every status and the images. Verify the one-image case, image-token ordering for the two inputs, correct `[SEG]` position and finite scores, and compare mean/A-only/B-only for both reference selection prompts. A successful process exit does not imply controls passed: exceptions and missing SEG are printed per case. The decoder may return a finite but empty or semantically incorrect mask.

Only once those checks pass, start with the same ten IDs:

```bash
python -m image_bglm.bglm evaluate --data "$DATA" --split test --limit 10
python -m image_bglm.lisa_eval --data "$DATA" --method combined --split test --limit 10
python -m image_bglm.lisa_eval --data "$DATA" --method separate --split test --limit 10
python -m image_bglm.summarize
```

The matched table is an intersection of IDs with valid predictions from all three methods; report missing/failed counts as well. See per-example outputs and generated masks. The LISA scripts resume by ID but do not fingerprint all run settings; use a clean run directory after any change. To generate panels after a successful evaluation, use `python -m image_bglm.make_panels --method lisa_combined` or `--method lisa_separate`.
