## Code for "The Persistence of Cultural Memory: Investigating Multimodal Iconicity in Diffusion Models"

![Evaluation Framework](./framework_overview.pdf)

Text-to-image diffusion models learn from image-text pairs without distinguishing the type of relation between text and image. Beyond the dominant literal description, texts and images can relate in various non-literal ways. In this work we focus on prompts that invoke culturally shared visual references, a phenomenon we term multimodal iconicity. These are cases where images and texts reflect established cultural associations, such as when a title recalls a familiar artwork or film scene. To address this, we propose an evaluation framework to assess a model’s ability to remain culturally grounded without relying on direct visual replication. Specifically, we introduce the Cultural Reference Transformation (CRT) metric, which separates two dimensions of model behavior: Recognition, whether a model evokes a reference, from Realization, how it depicts it through replication or reinterpretation. We evaluate five diffusion models on 761 Wikidata-derived cultural references, covering both still and moving imagery, and find systematic differences in how they respond to multimodal iconicity: some show weaker recognition, while others rely more heavily on replication. To assess linguistic sensitivity, we conduct prompt perturbation experiments using synonym substitutions and literal image descriptions, finding that models often reproduce iconic visual structures even when textual cues are altered. Finally, we find that cultural reference recognition correlates not only with training data frequency, but also textual uniqueness, reference popularity, and creation date. We show that the behavior of diffusion models in culturally iconic settings cannot be reduced to simple reproduction, but depends on how references are recognized and realized, advancing evaluation beyond simple text–image matching toward richer contextual understanding.

# Image Similarity Metrics

## 1. Reference Alignment (CRA)

`compute_CRA.py` computes CLIP-based similarity between generated images and their reference images.

### Modes

* **Static mode**: One reference image per concept → CRA = similarity to that image
* **Dynamic mode**: Multiple reference images per concept → CRA = maximum similarity across (deduplicated) references

### Running CRA

**Static:**
```bash
python compute_CRA.py --mode static
```

**Dynamic:**
```bash
python compute_CRA.py --mode dynamic
```

### Optional Arguments

* `--model MODEL_NAME`
* `--k-gen 50`
* `--ic-tau 0.70`
* `--refdir /path/to/reference_images`
* `--gendir /path/to/generated_images`
* `--prompt-csv /path/to/prompts.csv`
* `--outcsv output.csv`

The script automatically resumes by skipping already processed generated images.

## 2. Visual Reuse (VR)

`compute_VR.py` computes patch-level replication using DINOv3. Images are divided into a grid (default: 4×4 = 16 patches). For each generated patch, the maximum cosine similarity to any reference patch is computed.

**VR score** = fraction of patches with similarity ≥ threshold.

### Running VR
```bash
python compute_VR.py
```

### Optional Arguments

* `--grid-rows 4`
* `--grid-cols 4`
* `--patch-tau 0.60`
* `--k-gen 50`
* `--refdir ...`
* `--gendir ...`

### Output

Output includes:
* Maximum per-patch similarity
* P90 patch similarity
* VR score per generated image

## Dependencies

Install required libraries:
```bash
pip install torch torchvision timm pillow numpy pandas
pip install sentence-transformers transformers
pip install imagehash
```
