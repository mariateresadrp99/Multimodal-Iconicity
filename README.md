README
 · MD
# The Persistence of Cultural Memory: Investigating Multimodal Iconicity in Diffusion Models
 
![Evaluation Framework](./framework.png)
 
Text-to-image diffusion models learn from image-text pairs without distinguishing the type of relation between text and image. Beyond the dominant literal description, texts and images can relate in various non-literal ways. In this work we focus on prompts that invoke culturally shared visual references, a phenomenon we term multimodal iconicity. These are cases where images and texts reflect established cultural associations, such as when a title recalls a familiar artwork or film scene. To address this, we propose an evaluation framework to assess a model’s ability to remain culturally grounded without relying on direct visual replication. Specifically, we introduce the Cultural Reference Transformation (CRT) metric, which separates two dimensions of model behavior: Recognition, whether a model evokes a reference, from Realization, how it depicts it through replication or reinterpretation. We evaluate five diffusion models on 761 Wikidata-derived cultural references, covering both still and moving imagery, and find systematic differences in how they respond to multimodal iconicity: some show weaker recognition, while others rely more heavily on replication. To assess linguistic sensitivity, we conduct prompt perturbation experiments using synonym substitutions and literal image descriptions, finding that models often reproduce iconic visual structures even when textual cues are altered. Finally, we find that cultural reference recognition correlates not only with training data frequency, but also textual uniqueness, reference popularity, and creation date. We show that the behavior of diffusion models in culturally iconic settings cannot be reduced to simple reproduction, but depends on how references are recognized and realized, advancing evaluation beyond simple text–image matching toward richer contextual understanding.
 
## Contents
 
- `compute_cra_vr_crt.py` — computes CRA, VR and CRT per cultural reference
- `still_image_references.csv` — the 369 still-image references
- `moving_image_references.csv` — the 392 moving-image references

 
## Setup
 
```bash
pip install -r requirements.txt
huggingface-cli login     # DINOv3 weights are gated
```
 
The DINOv3 licence must be accepted once on the [model page](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m). 
 
## Data layout
 
One folder per reference slug for the reference images, and one folder per diffusion model for the generations, each with the same slug folders:
 
```
Reference_Images/the_starry_night/*.jpg          # one image for still, several for moving
Generated_Images/sd_xl/the_starry_night/*.png # n = 10 generations
```
 
Folder names match the CSV slugs case-insensitively, with spaces read as underscores.
 
## Usage

### Still-image references

Use one canonical reference image per cultural reference.

```bash
python compute_cra_vr_crt.py \
    --refdir Still_image_references/Reference_Images \
    --gendir Still_image_references/Generated_Images \
    --reference-list still_image_references.csv \
    --reference-mode single \
    --out still \
    --n-gen 10
```

### Moving-image references

Use a set of representative images per cultural reference.

For reference sets that have already undergone coherence filtering:

```bash
python compute_cra_vr_crt.py \
    --refdir Moving_image_references/Reference_Images \
    --gendir Moving_image_references/Generated_Images \
    --reference-list moving_image_references.csv \
    --reference-mode set \
    --out moving \
    --n-gen 10
```

For unfiltered reference sets, additionally enable:

```bash
--coherence-filter 0.7
```

This applies a single-pass visual coherence filter based on the mean CLIP cosine similarity of each reference image to the remaining images in the set.

Coherence filtering is disabled by default and should not be reapplied to already-filtered reference sets.

## Output

The script produces `<out>_per_reference.csv`, containing one row per evaluated model–reference pair:

```text
model, slug, n_generated, n_recognized, n_reference_images, CRA, VR, CRT
```

| Column | Description |
|---|---|
| `model` | Name of the diffusion model |
| `slug` | Cultural reference identifier |
| `n_generated` | Number of generated images evaluated |
| `n_recognized` | Number of recognized generations |
| `n_reference_images` | Number of reference images used |
| `CRA` | Cultural Reference Alignment |
| `VR` | Mean visual reuse across recognized generations |
| `CRT` | Cultural Reference Transformation |

For references without recognized generations, CRA and CRT are zero and VR is recorded as an empty value.

When `--per-image` is enabled, an additional `<out>_per_image.csv` file is produced, containing image-level recognition and visual reuse scores.

## Model-Level Aggregation

The `compute_cra_vr_crt.py` script computes metrics at the 
cultural-reference level. To obtain the model-level statistics 
reported in Table 1 of the paper, use `aggregate_metrics.py`.

### Still-image references

```bash
python aggregate_metrics.py \
    --input still_per_reference.csv \
    --out still_model_summary.csv \
    --n-references 369
```

### Moving-image references

```bash
python aggregate_metrics.py \
    --input moving_per_reference.csv \
    --out moving_model_summary.csv \
    --n-references 392
```

The script aggregates the scores separately for each model 
according to the following definitions:

| Metric | Aggregation |
|---|---|
| CRA_r | Proportion of references with CRA > 0 |
| CRA_mu | Mean CRA across all references |
| VR | Mean VR across recognized references |
| VR@k | Mean VR across the k references jointly recognized by all evaluated models |
| CRT | Mean CRT across all references |

With the exception of CRA_r, all metrics are reported with 
their sample standard deviations across the corresponding 
reference sets.

Unrecognized references are included when computing CRA_mu 
and CRT, but excluded when computing VR.

CRT is computed independently for each cultural reference 
before aggregation, rather than from aggregate CRA and VR values.

To reproduce the VR@k comparison reported in the paper, the 
input CSV must contain results for all five evaluated models.

### Output

The aggregation script produces a CSV file containing one row 
per model:

```text
model, n_references, n_recognized, k, CRA_r, CRA_mu, CRA_sd,
VR_mean, VR_sd, VR_at_k_mean, VR_at_k_sd, CRT_mean, CRT_sd,
n_high_CRT, pct_high_CRT
```

In addition to the metrics reported in Table 1, the script 
computes the number and percentage of recognized references 
achieving high CRT (CRT > 0.8), as reported in the CRA–VR 
relationship analysis.

The high-CRT threshold can optionally be changed using 
`--crt-high` (default: 0.8).

### Validation

The aggregation script performs consistency checks to ensure:

- Each model–reference pair occurs only once.
- All models are evaluated on identical reference sets.
- The number of evaluated references matches the expected 
  dataset size when `--n-references` is specified.
- VR is defined only for recognized references and is present 
  for every recognized reference.
- CRA_mu does not exceed CRA_r.
- Mean CRT does not exceed CRA_mu.

These checks help ensure consistent aggregation across models 
and reference categories.
