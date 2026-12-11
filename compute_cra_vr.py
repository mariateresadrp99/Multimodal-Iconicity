#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Per-reference CRA, VR and CRT for text-to-image diffusion models.

Implements the metrics of "The Persistence of Cultural Memory: Investigating
Multimodal Iconicity in Diffusion Models" exactly as defined, one row per
(model, cultural reference). No aggregation.

  Recognition   s_i = cos(f(I_i), f(R))             still-image  (|R| = 1)
                    = max_j cos(f(I_i), f(R_j))     moving-image (|R| > 1)
                CRA = (1/n) * sum_i 1[s_i > tau_cra]                    (Eq. 1)

  Realization   each image is cut into a 4x4 grid of K = 16 patches; the
                reference patch bank Q holds M = K * |R| embeddings
                s_k = max_m cos(p_k, q_m)           position-independent
                VR  = (1/(n_r K)) * sum_{i in I_r} sum_k 1[s_k > tau_patch]
                                                                        (Eq. 2)
                averaged over the n_r recognized generations only

  Integration   CRT = CRA * (1 - VR)                                    (Eq. 3)

Encoders: CLIP ViT-B/32 (recognition), DINOv3 ViT-B/16 (visual reuse).
Thresholds: tau_cra = 0.70, tau_patch = 0.60.

A reference with no recognized generation has CRA = 0, VR undefined (empty in
the CSV) and CRT = 0.

Output: <out>_per_reference.csv with columns
  model, slug, n_generated, n_recognized, n_reference_images, CRA, VR, CRT
and, with --per-image, <out>_per_image.csv holding s_i and the patch scores of
every single generation.

Usage
-----
# still-image references: one canonical image per slug
python compute_cra_vr.py \
    --refdir Still_image_references/Google_Images \
    --gendir Still_image_references/Generated_Images \
    --reference-list still_image_references.csv \
    --out still --n-gen 10

# moving-image references: a reference set per slug, CLIP-filtered as in the paper
python compute_cra_vr.py \
    --refdir Moving_image_references/Google_Images \
    --gendir Moving_image_references/Generated_Images \
    --reference-list moving_image_references.csv \
    --out moving --n-gen 10 --coherence-filter 0.7

Both expect --gendir to hold one subfolder per diffusion model, each with one
subfolder per reference slug. --model runs a single one of them.

Notes
-----
DINOv3 weights are gated on the Hugging Face Hub: accept the licence on the
model page and `huggingface-cli login` once. Requires transformers >= 4.56.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# ----------------------------------------------------------------------
# Constants from the paper (section C for the thresholds)
# ----------------------------------------------------------------------
TAU_CRA = 0.70         # recognition threshold on CLIP cosine similarity
TAU_PATCH = 0.60       # patch-level visual-reuse threshold on DINOv3 similarity
COHERENCE_TAU = 0.70   # drop reference images below this mean CLIP sim to the rest
GRID_ROWS = 4
GRID_COLS = 4
K = GRID_ROWS * GRID_COLS      # 16 patches per image

CLIP_MODEL = "openai/clip-vit-base-patch32"                 # CLIP ViT-B/32
DINO_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"     # DINOv3 ViT-B/16

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"})
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------
# File discovery
# ----------------------------------------------------------------------
def norm_slug(s: str) -> str:
    """Folder names and CSV entries are matched on this normalised form."""
    return s.strip().replace(" ", "_").lower()


def index_slug_dirs(root: Path) -> Dict[str, Path]:
    """{normalised slug: folder} for every immediate subdirectory of `root`."""
    if not root.is_dir():
        raise FileNotFoundError(f"Missing directory: {root}")
    return {
        norm_slug(d.name): d
        for d in sorted(root.iterdir())
        if d.is_dir() and not d.name.startswith(".")
    }


def read_reference_list(path: Path) -> List[str]:
    """Normalised slugs from still_image_references.csv / moving_image_references.csv."""
    df = pd.read_csv(path)
    col = "references" if "references" in df.columns else df.columns[0]
    slugs = [norm_slug(s) for s in df[col].dropna().astype(str) if s.strip()]
    if len(set(slugs)) != len(slugs):
        raise ValueError(f"{path} contains duplicate slugs.")
    return slugs


def list_images(folder: Path) -> List[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def load_rgb(path: Path) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except Exception as exc:                      # unreadable / truncated file
        log(f"    [warn] cannot read {path.name}: {exc}")
        return None


def load_all(paths: Sequence[Path]) -> Tuple[List[Image.Image], List[Path]]:
    images, kept = [], []
    for path in paths:
        img = load_rgb(path)
        if img is not None:
            images.append(img)
            kept.append(path)
    return images, kept


def split_into_grid(img: Image.Image,
                    rows: int = GRID_ROWS,
                    cols: int = GRID_COLS) -> List[Image.Image]:
    """Cut an image into rows x cols non-overlapping patches."""
    width, height = img.size
    w, h = max(1, width // cols), max(1, height // rows)
    patches = []
    for r in range(rows):
        for c in range(cols):
            left, top = c * w, r * h
            right = (c + 1) * w if c < cols - 1 else width
            bottom = (r + 1) * h if r < rows - 1 else height
            patches.append(img.crop((left, top, right, bottom)))
    return patches


# ----------------------------------------------------------------------
# Encoders
# ----------------------------------------------------------------------
class CLIPEncoder:
    """CLIP ViT-B/32 image encoder -> L2-normalised embeddings."""

    def __init__(self, model_name: str = CLIP_MODEL) -> None:
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.proc = CLIPImageProcessor.from_pretrained(model_name)
        self.model = CLIPVisionModelWithProjection.from_pretrained(model_name)
        self.model.eval().to(DEVICE)
        log(f"[CRA] CLIP encoder: {model_name}")

    @torch.no_grad()
    def encode(self, images: Sequence[Image.Image],
               batch_size: int = 64) -> torch.Tensor:
        if not images:
            return torch.empty(0, 0)
        out = []
        for i in range(0, len(images), batch_size):
            batch = list(images[i:i + batch_size])
            px = self.proc(images=batch, return_tensors="pt")["pixel_values"].to(DEVICE)
            z = self.model(pixel_values=px).image_embeds
            out.append(F.normalize(z.float(), dim=-1).cpu())
        return torch.cat(out, 0)


class DINOEncoder:
    """
    DINOv3 ViT-B/16 encoder -> one L2-normalised vector per input image.

    Default: each of the 16 grid crops is encoded as a standalone image, which
    is the patch-level comparison described in the paper. With --token-patches
    the ViT patch tokens of a single forward pass over the whole image are
    pooled to the same 4x4 grid instead.
    """

    def __init__(self, model_name: str = DINO_MODEL) -> None:
        from transformers import AutoImageProcessor, AutoModel

        try:
            self.proc = AutoImageProcessor.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load '{model_name}': {exc}\n"
                "DINOv3 is gated: accept the licence on the model page and run "
                "`huggingface-cli login`. Needs transformers >= 4.56. "
                "Override the checkpoint with --dino-model."
            ) from exc
        self.model.eval().to(DEVICE)
        log(f"[VR] DINO encoder: {model_name}")

    @torch.no_grad()
    def encode(self, images: Sequence[Image.Image],
               batch_size: int = 64) -> torch.Tensor:
        if not images:
            return torch.empty(0, 0)
        out = []
        for i in range(0, len(images), batch_size):
            batch = list(images[i:i + batch_size])
            px = self.proc(images=batch, return_tensors="pt")["pixel_values"].to(DEVICE)
            res = self.model(pixel_values=px)
            z = getattr(res, "pooler_output", None)
            if z is None:
                z = res.last_hidden_state.mean(dim=1)
            out.append(F.normalize(z.float(), dim=-1).cpu())
        return torch.cat(out, 0)

    @torch.no_grad()
    def encode_token_patches(self, img: Image.Image) -> torch.Tensor:
        """ViT patch tokens from one forward pass, average-pooled to 4x4."""
        px = self.proc(images=[img], return_tensors="pt")["pixel_values"].to(DEVICE)
        tokens = self.model(pixel_values=px).last_hidden_state[0]
        # DINOv3 prefixes one CLS token and `num_register_tokens` registers.
        n_prefix = getattr(self.model.config, "num_register_tokens", 0) + 1
        tokens = tokens[n_prefix:]
        side = int(math.isqrt(tokens.shape[0]))
        if side * side != tokens.shape[0]:
            raise RuntimeError(f"Token grid is not square: {tokens.shape[0]} tokens.")
        grid = tokens.reshape(1, side, side, -1).permute(0, 3, 1, 2)
        pooled = F.adaptive_avg_pool2d(grid, (GRID_ROWS, GRID_COLS))
        z = pooled.permute(0, 2, 3, 1).reshape(K, -1)
        return F.normalize(z.float(), dim=-1).cpu()

    def patches(self, img: Image.Image, token_patches: bool) -> torch.Tensor:
        """The K patch embeddings of one image, by whichever route is selected."""
        return (self.encode_token_patches(img) if token_patches
                else self.encode(split_into_grid(img)))


# ----------------------------------------------------------------------
# Reference set R
# ----------------------------------------------------------------------
def coherent_subset(embeddings: torch.Tensor, tau: float) -> np.ndarray:
    """
    Indices of a visually coherent reference subset: images whose mean CLIP
    similarity to the *other* reference images reaches `tau`.

    One pass, not iterated to a fixed point. If nothing survives, the single
    most central image is kept so the reference set is never empty.
    """
    n = embeddings.shape[0]
    if n < 3:
        return np.arange(n)
    sim = (embeddings @ embeddings.T).numpy()
    np.fill_diagonal(sim, np.nan)
    mean_sim = np.nanmean(sim, axis=1)
    keep = np.flatnonzero(mean_sim >= tau)
    return keep if keep.size else np.array([int(np.argmax(mean_sim))])


class Reference:
    """The canonical depiction(s) of one cultural reference, encoded once."""

    def __init__(self, paths: List[Path], clip: torch.Tensor,
                 patches: torch.Tensor) -> None:
        self.paths = paths
        self.clip = clip            # [|R|, D]   CLIP embeddings
        self.patches = patches      # [K*|R|, D] pooled DINOv3 patch bank Q

    @property
    def size(self) -> int:
        return len(self.paths)


def build_reference(ref_dir: Path, mode: str, coherence_tau: Optional[float],
                    clip_enc: CLIPEncoder, dino_enc: DINOEncoder,
                    token_patches: bool,
                    cache: Optional[dict] = None) -> Optional[Reference]:
    """
    Encode the reference set for one slug, once, and reuse it across models.

    mode "single": the canonical image alone (still-image references, |R| = 1).
    mode "set":    every image in the folder (moving-image references), with
                   the CLIP coherence filter applied when `coherence_tau` is set.
    mode "auto":   "single" if the folder holds one image, else "set".
    """
    paths = list_images(ref_dir)
    if not paths:
        log(f"  [skip] no reference image in {ref_dir}")
        return None

    resolved = "single" if (mode == "single" or
                            (mode == "auto" and len(paths) == 1)) else "set"
    if resolved == "single":
        paths = paths[:1]           # canonical reference = first image

    key = (resolved, coherence_tau if resolved == "set" else None,
           tuple(str(p) for p in paths))
    if cache is not None and key in cache:
        return cache[key]

    images, paths = load_all(paths)
    if not images:
        return None

    clip_emb = clip_enc.encode(images)
    if resolved == "set" and coherence_tau is not None and len(images) > 2:
        keep = coherent_subset(clip_emb, coherence_tau)
        if keep.size < len(images):
            log(f"    [filter] {ref_dir.name}: kept {keep.size}/{len(images)} "
                f"reference images (mean CLIP sim >= {coherence_tau})")
        images = [images[i] for i in keep]
        paths = [paths[i] for i in keep]
        clip_emb = clip_emb[torch.as_tensor(keep)]

    # Pooled patch bank Q: M = K * |R| patch embeddings.
    patch_emb = torch.cat([dino_enc.patches(img, token_patches) for img in images], 0)

    ref = Reference(paths, clip_emb, patch_emb)
    if cache is not None:
        cache[key] = ref
    return ref


# ----------------------------------------------------------------------
# The three metrics, for one (model, reference) pair
# ----------------------------------------------------------------------
def patch_reuse_proportion(gen_patches: torch.Tensor,
                           ref_patches: torch.Tensor,
                           tau_patch: float) -> Tuple[float, np.ndarray]:
    """
    Visual reuse of one generation: the share of its K patches whose best match
    anywhere in the reference patch bank exceeds `tau_patch`. Spatial position
    is ignored, as in Eq. 2. Returns (proportion, the K max-similarities).
    """
    best = (gen_patches @ ref_patches.T).max(dim=1).values      # [K]
    return float((best > tau_patch).float().mean().item()), best.numpy()


def process_reference(slug: str, model_name: str, ref: Reference, gen_dir: Path,
                      clip_enc: CLIPEncoder, dino_enc: DINOEncoder,
                      n_gen: Optional[int], token_patches: bool,
                      tau_cra: float, tau_patch: float) -> Tuple[dict, List[dict]]:
    gen_paths = list_images(gen_dir)
    if n_gen is not None:
        gen_paths = gen_paths[:n_gen]
    gen_imgs, kept = load_all(gen_paths)
    if not gen_imgs:
        log(f"  [skip] no generated images in {gen_dir}")
        return {}, []

    # ---- Recognition: CLIP similarity, max over the reference set ------
    gen_clip = clip_enc.encode(gen_imgs)                        # [n, D]
    sims = (gen_clip @ ref.clip.T).max(dim=1).values.numpy()    # [n]
    recognized = sims > tau_cra
    n = len(gen_imgs)
    cra = float(recognized.mean())                              # Eq. 1

    # ---- Realization: patch reuse, recognized generations only ---------
    per_image, proportions = [], []
    for idx, (img, path) in enumerate(zip(gen_imgs, kept)):
        row = {
            "model": model_name,
            "slug": slug,
            "gen_image": str(path),
            "clip_sim": float(sims[idx]),
            "recognized": bool(recognized[idx]),
            "patch_reuse": np.nan,
            "patch_max_sim": np.nan,
            "patch_mean_sim": np.nan,
        }
        if recognized[idx]:
            emb = dino_enc.patches(img, token_patches)
            proportion, best = patch_reuse_proportion(emb, ref.patches, tau_patch)
            proportions.append(proportion)
            row.update(patch_reuse=proportion,
                       patch_max_sim=float(best.max()),
                       patch_mean_sim=float(best.mean()))
        per_image.append(row)

    vr = float(np.mean(proportions)) if proportions else np.nan    # Eq. 2
    crt = cra * (1.0 - vr) if proportions else 0.0                 # Eq. 3

    log(f"  {slug:<42} n={n:<3} |R|={ref.size:<3} CRA={cra:.3f}  "
        f"VR={'--' if math.isnan(vr) else format(vr, '.3f')}  CRT={crt:.3f}")

    ref_row = {
        "model": model_name,
        "slug": slug,
        "n_generated": n,
        "n_recognized": int(recognized.sum()),
        "n_reference_images": ref.size,
        "CRA": round(cra, 6),
        "VR": "" if math.isnan(vr) else round(vr, 6),
        "CRT": round(crt, 6),
    }
    return ref_row, per_image


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refdir", type=Path, required=True,
                    help="Root with one subfolder per slug of reference images.")
    ap.add_argument("--gendir", type=Path, required=True,
                    help="Root with one subfolder per model, each with slug subfolders.")
    ap.add_argument("--out", type=Path, default=Path("results"),
                    help="Output prefix; writes <out>_per_reference.csv.")
    ap.add_argument("--reference-list", type=Path,
                    help="still_image_references.csv or moving_image_references.csv: "
                         "restricts the run to those slugs.")
    ap.add_argument("--model", type=str,
                    help="Run only this subfolder of --gendir (flux_schnell, imagen_4, "
                         "sd_xl, sd2, sd3). The output prefix is suffixed with it, so "
                         "parallel runs never collide. Omit to run every model found.")
    ap.add_argument("--reference-mode", choices=("auto", "single", "set"),
                    default="auto",
                    help="auto (default): |R|=1 when the folder holds one image, else "
                         "the whole set. single: still-image references. set: "
                         "moving-image references.")
    ap.add_argument("--coherence-filter", type=float, nargs="?",
                    const=COHERENCE_TAU, default=None, metavar="TAU",
                    help=f"For reference sets, drop images whose mean CLIP similarity "
                         f"to the other reference images is below TAU "
                         f"(paper: {COHERENCE_TAU}). Off by default, so pre-filtered "
                         f"folders are used as they are.")
    ap.add_argument("--n-gen", type=int,
                    help="Cap generations per reference (paper uses 10).")
    ap.add_argument("--tau-cra", type=float, default=TAU_CRA,
                    help=f"Recognition threshold (paper: {TAU_CRA}).")
    ap.add_argument("--tau-patch", type=float, default=TAU_PATCH,
                    help=f"Patch-level visual-reuse threshold (paper: {TAU_PATCH}).")
    ap.add_argument("--clip-model", type=str, default=CLIP_MODEL)
    ap.add_argument("--dino-model", type=str, default=DINO_MODEL)
    ap.add_argument("--token-patches", action="store_true",
                    help="Use ViT patch tokens pooled to 4x4 instead of re-encoded crops.")
    ap.add_argument("--per-image", action="store_true",
                    help="Also write <out>_per_image.csv with s_i and the patch scores "
                         "of every generation.")
    ap.add_argument("--device", type=str,
                    help="Override device, e.g. cuda:0. Use with --model to shard "
                         "one model per GPU.")
    return ap


def main() -> None:
    global DEVICE

    ap = build_parser()
    args = ap.parse_args()

    if args.device:
        DEVICE = args.device
    log(f"[device] {DEVICE}")
    log(f"[thresholds] tau_cra={args.tau_cra}  tau_patch={args.tau_patch}  "
        f"grid={GRID_ROWS}x{GRID_COLS}  reference-mode={args.reference_mode}"
        + (f"  coherence>={args.coherence_filter}"
           if args.coherence_filter is not None else ""))

    prefix = f"{args.out}_{args.model}" if args.model else str(args.out)
    ref_csv = Path(f"{prefix}_per_reference.csv")
    img_csv = Path(f"{prefix}_per_image.csv")

    ref_index = index_slug_dirs(args.refdir)
    if args.reference_list:
        wanted = read_reference_list(args.reference_list)
        missing = [s for s in wanted if s not in ref_index]
        ref_index = {s: ref_index[s] for s in wanted if s in ref_index}
        log(f"[list] {len(wanted)} references from {args.reference_list.name}")
        if missing:
            log(f"  [note] {len(missing)} listed references have no folder: "
                f"{missing[:5]}...")
    log(f"[refs] {len(ref_index)} reference folders")

    model_dirs = {d.name: d for d in sorted(args.gendir.iterdir())
                  if d.is_dir() and not d.name.startswith(".")}
    if args.model:
        if args.model not in model_dirs:
            ap.error(f"--model '{args.model}' is not a subfolder of {args.gendir}. "
                     f"Available: {sorted(model_dirs)}")
        model_dirs = {args.model: model_dirs[args.model]}
    log(f"[models] {list(model_dirs)}  ->  {ref_csv}")

    done: set = set()
    if ref_csv.exists():
        prev = pd.read_csv(ref_csv)
        done = set(zip(prev.model, prev.slug))
        log(f"[resume] {len(done)} (model, slug) pairs already computed")

    clip_enc = CLIPEncoder(args.clip_model)
    dino_enc = DINOEncoder(args.dino_model)
    ref_cache: dict = {}        # reference embeddings reused across models

    for model_name, model_dir in model_dirs.items():
        gen_index = index_slug_dirs(model_dir)
        slugs = sorted(set(ref_index) & set(gen_index))
        log(f"\n=== {model_name} | {len(slugs)} slugs with both reference "
            f"and generations ===")
        absent = sorted(set(ref_index) - set(gen_index))
        if absent:
            log(f"  [note] {len(absent)} references have no generations: "
                f"{absent[:5]}...")

        for slug in slugs:
            name = ref_index[slug].name
            if (model_name, name) in done:
                continue
            ref = build_reference(ref_index[slug], args.reference_mode,
                                  args.coherence_filter, clip_enc, dino_enc,
                                  args.token_patches, ref_cache)
            if ref is None:
                continue
            ref_row, img_rows = process_reference(
                name, model_name, ref, gen_index[slug], clip_enc, dino_enc,
                args.n_gen, args.token_patches, args.tau_cra, args.tau_patch)
            if not ref_row:
                continue
            # Appended per reference, so an interrupted run resumes where it stopped.
            pd.DataFrame([ref_row]).to_csv(
                ref_csv, mode="a", index=False, header=not ref_csv.exists())
            if args.per_image:
                pd.DataFrame(img_rows).to_csv(
                    img_csv, mode="a", index=False, header=not img_csv.exists())

    log(f"\n[done] {ref_csv}" + (f"\n       {img_csv}" if args.per_image else ""))


if __name__ == "__main__":
    main()
