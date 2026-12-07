# Data and evaluation

## Single-operator data

The supplied local source had 20,000 matched IDs in `text/`, `code/`, and `geojson/`. Its operator labels were: SubLocation 4,204; Distance 4,175; Adjacent 3,996; Proximate 3,918; Between 3,707. Exactly 3,528 Between examples passed this pipeline's checks; 179 Between targets were invalid. The other 16,293 examples use operators outside the initial Between task. The split manifest includes every ID and its eligibility reason. Eligibility reasons may overlap in other datasets.

The split is calculated on the example ID using SHA-256 over `bglm-2026-v1:` plus the ID. The first 12 hex digits are divided by `16**12`: values below 0.8 are train, values from 0.8 to below 0.9 are validation, and the rest are test. Splits were created because no official split was found in the supplied local folder. They are not claimed to be official splits, or to be grouped by geography or target identity. The eligible counts are 2,865 / 322 / 341. No training or validation examples were used for CLIPSeg.

The 256×256 grid is a square centered on the union of both reference bounds, with side length `1.4 * max(width, height)`. Rasterization uses `all_touched=False`. Inputs are reference masks and anonymized text only. The target's intersection with the grid is tracked; no eligible example in the local audit had a clipped target. Geometries are rasterized in the stored CRS coordinates, with no reprojection. This pixel-space evaluation does not correct geographic distortions or measure physical-area overlap on the Earth.

CLIPSeg's sigmoid probability is thresholded at 0.5 without tuning. IoU is intersection divided by union; Dice is twice intersection divided by the sum of mask areas. For two empty masks both are defined as 1. Precision and recall are calculated per example from pixel TP, FP, and FN; an empty prediction receives precision 0 when the target is nonempty. The reported means are macro averages, including valid empty predictions. All evaluated targets in this run were nonempty. Failure statuses include inference failures and non-finite outputs, and for the LISA prototype missing or multiple `[SEG]` tokens and alignment failures. Do not silently convert failures into empty predictions.

`results/single_operator/` contains the previously measured counts, complete anonymous split manifest, per-example scores, and summary. It does not contain the raw geometries, text dataset, model weights, or a complete set of saved masks. Representative input/target/prediction panels are in `docs/figures/`.

## Full-task data

The `audit_data` module can inspect `train_all_geometries.xml`, `test.xml`, and the 20 GeoJSON files; it uses test XML only for file integrity and OSM key coverage. It does not create a full-task model-ready dataset. It writes only to the directory you specify:

```bash
python -m image_bglm.audit_data --data /path/to/geocode-data --out runs/full-task-audit
```

The auditor expects the particular single-feature-per-line FeatureCollection format observed locally. A match is based on `(osm_type, osm_id)` and is not evidence that the source annotation refers to the intended place. Its training-development manifest samples entities by deterministic hash, grouping all paragraphs per entity. The full-task model adapter still requires the advisor's actual `example.py` / `format_text` semantics, verified target replacement, explicit geometry mapping, and documented point/line handling. No full-task model evaluation is included. Test XML is reserved for final evaluation after development choices are fixed.
