# LISA synthetic pilot evidence

These are preserved **synthetic diagnostic** artifacts from two separate local pilot archives, not results from `src/image_bglm/lisa_eval.py`. They use LISA-7B-v1, a 4-bit language model and float32 SAM, without training. The standalone scripts in the folders are kept as historical provenance; they assume a Colab-style `/content` path and upstream LISA source, and they have not been tested after packaging. Model weights and full intermediate logits are not included. `two_reference_pilot/environment.txt` records that pilot's environment; it is not independently confirmed to describe the fusion run.

| Synthetic case | IoU | Interpretation |
|---|---:|---|
| Between, original | 0.0742 | One controlled gap target |
| Select A, A-only SAM features | 0.9945 | Manually selected diagnostic feature |
| Select A, mean SAM features | 0.4517 | Manually selected diagnostic fusion |
| Select A, B-only SAM features | 0.0000 | Manually selected diagnostic feature |

The language branch receives both images in the feature-selection runs; A-only and B-only refer to the SAM decoder image features selected in code. These cases do not prove learned reference selection, represent dataset-wide accuracy, or support a direct comparison with CLIPSeg held-out results. The saved ground-truth and prediction PNGs were compared independently with pixel IoU and match the archived reports. The separate reusable prototype in `src/image_bglm/` remains unverified on CUDA and has not completed a matched evaluation.
