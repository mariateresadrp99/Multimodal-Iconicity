README
 · MD
# The Persistence of Cultural Memory: Investigating Multimodal Iconicity in Diffusion Models
 
![Evaluation Framework](./framework.png)
 
Text-to-image diffusion models learn from image-text pairs without distinguishing the type of relation between text and image. Beyond the dominant literal description, texts and images can relate in various non-literal ways. In this work we focus on prompts that invoke culturally shared visual references, a phenomenon we term multimodal iconicity. These are cases where images and texts reflect established cultural associations, such as when a title recalls a familiar artwork or film scene. To address this, we propose an evaluation framework to assess a model’s ability to remain culturally grounded without relying on direct visual replication. Specifically, we introduce the Cultural Reference Transformation (CRT) metric, which separates two dimensions of model behavior: Recognition, whether a model evokes a reference, from Realization, how it depicts it through replication or reinterpretation. We evaluate five diffusion models on 761 Wikidata-derived cultural references, covering both still and moving imagery, and find systematic differences in how they respond to multimodal iconicity: some show weaker recognition, while others rely more heavily on replication. To assess linguistic sensitivity, we conduct prompt perturbation experiments using synonym substitutions and literal image descriptions, finding that models often reproduce iconic visual structures even when textual cues are altered. Finally, we find that cultural reference recognition correlates not only with training data frequency, but also textual uniqueness, reference popularity, and creation date. We show that the behavior of diffusion models in culturally iconic settings cannot be reduced to simple reproduction, but depends on how references are recognized and realized, advancing evaluation beyond simple text–image matching toward richer contextual understanding.
 
## Contents
 
- `compute_cra_vr_crt.py` — computes CRA, VR and CRT per cultural reference
- `still_image_references.csv` — the 369 still-image references
- `moving_image_references.csv` — the 392 moving-image references
 
## Metrics
 
Recognition uses CLIP ViT-B/32 similarity to the reference imagery, taking the maximum over the reference set when it holds more than one image:
 
```
s_i = max_j cos(f(I_i), f(R_j))
CRA = (1/n) * sum_i 1[s_i > 0.70]                                  (Eq. 1)
```
 
Realization cuts each image into a 4×4 grid of K = 16 patches, encodes each crop with DINOv3, and matches every generated patch to its best counterpart anywhere in the pooled reference patches, irrespective of position. It is averaged over the recognized generations only:
 
```
s_k = max_m cos(p_k, q_m)
VR  = (1 / (n_r * K)) * sum_{i in I_r} sum_k 1[s_k > 0.60]         (Eq. 2)
CRT = CRA * (1 - VR)                                               (Eq. 3)
```
 
A reference with no recognized generation has `CRA = 0`, `VR` empty and `CRT = 0`.
 
## Setup
 
```bash
pip install -r requirements.txt
huggingface-cli login     # DINOv3 weights are gated
```
 
The DINOv3 licence must be accepted once on the [model page](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m). A GPU is recommended: every recognized generation costs 16 extra DINOv3 forward passes.
 
## Data layout
 
One folder per reference slug for the reference images, and one folder per diffusion model for the generations, each with the same slug folders:
 
```
Google_Images/the_starry_night/*.jpg          # one image for still, several for moving
Generated_Images/sd_xl/the_starry_night/*.png # n = 10 generations
```
 
Folder names match the CSV slugs case-insensitively, with spaces read as underscores.
 
## Usage
 
```bash
# still-image references: one canonical image per reference
python compute_cra_vr_crt.py \
    --refdir Still_image_references/Google_Images \
    --gendir Still_image_references/Generated_Images \
    --reference-list still_image_references.csv \
    --out still --n-gen 10
 
# moving-image references: a reference set per slug
python compute_cra_vr_crt.py \
    --refdir Moving_image_references/Google_Images \
    --gendir Moving_image_references/Generated_Images \
    --reference-list moving_image_references.csv \
    --out moving --n-gen 10 --coherence-filter 0.7
```
 
`--coherence-filter 0.7` drops reference images whose mean CLIP similarity to the others falls below the threshold; use it when the folders hold raw search results rather than an already-filtered subset. `--model sd_xl` runs a single diffusion model and suffixes the output name with it, so the five can run in parallel. Rows are appended as each reference finishes, so rerunning the same command resumes an interrupted run. `--help` lists the remaining options, including `--tau-cra`, `--tau-patch` and `--dino-model`.
 
## Output
 
`<out>_per_reference.csv`, one row per (model, reference):
 
```
model, slug, n_generated, n_recognized, n_reference_images, CRA, VR, CRT
```
 
`--per-image` additionally writes the per-generation similarity and patch scores, which lets you recompute both metrics at other thresholds without re-encoding.
 
## Citation
 
```bibtex
@inproceedings{derosapalmini2027iconicity,
  title     = {The Persistence of Cultural Memory: Investigating Multimodal
               Iconicity in Diffusion Models},
  author    = {De Rosa Palmini, Maria-Teresa and Cetini{\'c}, Eva},
  booktitle = {TODO},
  year      = {TODO}
}
```
 
