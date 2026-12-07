# Reported results

The only completed dataset-wide model evaluation packaged here is CLIPSeg on 341 eligible held-out Between examples from the single-operator dataset. The original local run used an Apple Silicon Mac with PyTorch MPS. The results table, anonymous per-example metrics and split manifest are in `results/single_operator/`. A selected prediction and failure example are shown in `figures/04_prediction_examples.png`. Metrics and exclusions are described in `data-and-evaluation.md`.

The separate two-image LISA + SAM implementation in this folder is an experimental inference-time prototype. Its CUDA diagnostics and matched evaluation have not been completed; it has no packaged dataset results. Do not compare synthetic diagnostics from separate pilot code to the CLIPSeg held-out dataset averages as though they were a matched benchmark.

Separately, `results/lisa_synthetic/` includes preserved reports, small masks, and the original standalone scripts from the synthetic diagnostics discussed in the capstone draft. They used a 4-bit LISA language model and float32 SAM. Their run is distinct from the unverified reusable `src/image_bglm/lisa_eval.py` implementation and from the dataset-wide CLIPSeg test. See that folder's README.
