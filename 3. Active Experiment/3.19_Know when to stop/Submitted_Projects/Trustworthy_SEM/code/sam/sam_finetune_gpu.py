"""SAM / muSAM fine-tuning experiment for Microscopy Hackathon 3, 3.19.

Exploratory follow-up requested by Ali after the bigger U-Net (trained from
scratch on SE-low + BSE-low) reached 6.18 pp ensemble soft-fraction MAE,
beating classical v2 (7.54 pp). Question: does a pretrained foundation
segmentation encoder do better still, under the identical protocol?

Design (predeclared before any GPU run of this package):

- Backbone: muSAM (Segment Anything for Microscopy) `vit_b_em_organelles`
  checkpoint -- SAM ViT-B fine-tuned by the muSAM authors as an electron
  microscopy generalist for mitochondria/nuclei (organelle/cell-derived,
  NOT materials-specific). Loaded with the lightweight `segment-anything-py`
  architecture code (the same package micro_sam itself depends on); the
  full micro_sam install is deliberately avoided in Colab because it pulls
  napari/PyQt/SAM2/trackastra. Checkpoint provenance, size and SHA-256 are
  pinned below; download tries the official BioImage.IO host first, then a
  hash-identical mirror, then (loudly labelled) vanilla Meta SAM ViT-B.
- NO prompts: no clicks/boxes/text, nothing derived from held-out expert
  masks. A learned semantic head replaces SAM's prompt encoder + mask
  decoder, which are discarded. Carbide is a distributed phase, not a
  promptable object, and SAM does not know which segments are carbide.
- Input encoding: 3 channels [SE-low, BSE-low, (SE+BSE)/2], per-image
  p1/p99 normalised like the classical/U-Net pipelines, scaled to SAM's
  expected 0-255 + ImageNet mean/std normalisation inside the encoder
  wrapper. Imaging cost is unchanged: cheap views only, 0.84 us*Mpx.
- Native 1024x1024 regions go through the encoder at its native size
  (64x64x256 embedding). Most of the encoder is frozen; the last 2 ViT
  blocks + neck are unfrozen at low LR. A trainable convolutional semantic
  head upsamples the embedding, with skip features from a small input stem
  so fine carbide texture is not limited to the 64x64 grid.
- Leave-one-specimen-out: 3 folds x 2 seeds, train on 2 specimens
  (8 regions), test on the held-out specimen (4 regions). Fixed epoch
  count; no held-out model selection, no threshold tuning.
- PRIMARY endpoint (predeclared): 2-seed ensemble soft-fraction MAE (pp)
  across the 12 regions vs the bigger U-Net's 6.18 pp. Secondary: vs
  classical 7.54 pp, per-seed, hard fraction, per-specimen, within-5pp,
  worst region, IoU/Dice, head-to-head wins, uncertainty Spearman and
  LOSO calibrated acceptance at 5 pp tolerance.
- Success needs ensemble MAE < 6.18 pp AND no specimen collapse
  (predeclared: no specimen MAE > 15 pp and none worse than the U-Net's
  same-specimen MAE by more than 5 pp).

Honesty notes: exploratory follow-up designed after seeing classical,
small-U-Net and bigger-U-Net results on the same 12 regions, so even a win
carries selection bias for the choice of method. Within the experiment the
LOSO protocol has no leakage. muSAM EM weights come from biological EM
(mitochondria/nuclei), not SEM of cast iron; transfer is the open question.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

UNET_ENSEMBLE_MAE_PP = 6.18
UNET_PER_SPECIMEN_PP = {"AsCast": 9.07, "Q980_0h_WC": 5.50,
                        "Q980_9h_AC": 3.98}
CLASSICAL_MAE_PP = 7.54
CLASSICAL_PER_SPECIMEN_PP = {"AsCast": 8.02, "Q980_0h_WC": 4.12,
                             "Q980_9h_AC": 10.47}
IMAGING_COST = 0.84  # us*Mpx, SE-low + BSE-low, same as classical v2/U-Net

# --- Checkpoint provenance (pinned; verified size + SHA-256 at download) ---
# muSAM vit_b_em_organelles, BioImage.IO model "noisy-ox" v1.2 (official
# host), mirrored unmodified on Hugging Face. Size/SHA-256 below were
# measured from the downloaded mirror file on 2026-12-15; the mirror states
# its hashes match the micro_sam model registry.
MUSAM_CHECKPOINT = {
    "name": "musam_vit_b_em_organelles",
    "is_musam": True,
    "filename": "musam_vit_b_em_organelles.pt",
    "expected_size": 375023499,
    "sha256": "0e08dd7bf3761df3f2440dcf74b3bc7156dd3c61ced65e838c845dd06102a7ac",
    "urls": [
        # Official BioImage.IO host (original source of the weights).
        "https://uk1s3.embassy.ebi.ac.uk/public-datasets/bioimage.io/"
        "noisy-ox/1.2/files/vit_b.pt",
        # Unmodified mirror; accepted only if size + SHA-256 match exactly.
        "https://huggingface.co/amorsi/micro-sam-vit-b-em-organelles/"
        "resolve/main/model.pt",
    ],
    "provenance": (
        "muSAM (Segment Anything for Microscopy, Archit et al., Nature "
        "Methods 2025) vit_b_em_organelles: SAM ViT-B fine-tuned as an EM "
        "generalist for mitochondria/nuclei. BioImage.IO noisy-ox v1.2. "
        "micro_sam code is MIT-licensed; SAM code/weights Apache-2.0; "
        "weights licence not separately stated by the mirror -- cite "
        "muSAM + SAM and check hackathon rules before redistribution."),
}
# Last-resort fallback ONLY if both muSAM sources fail: vanilla Meta SAM.
# If this is used the run is NOT a muSAM experiment and every output says so.
VANILLA_SAM_CHECKPOINT = {
    "name": "vanilla_sam_vit_b_FALLBACK_NOT_MUSAM",
    "is_musam": False,
    "filename": "sam_vit_b_01ec64.pth",
    "expected_size": None,
    "sha256": None,
    "urls": ["https://dl.fbaipublicfiles.com/segment_anything/"
             "sam_vit_b_01ec64.pth"],
    "provenance": (
        "Vanilla Meta Segment Anything ViT-B (Apache-2.0), used ONLY as a "
        "download-failure fallback. This is not muSAM; results must be "
        "reported as vanilla SAM."),
}


@dataclass
class Config:
    """Predeclared configuration. The notebook passes explicit values; the
    smoke test overrides a few fields (stub encoder, tiny size/epochs).
    Changing these after seeing GPU results breaks the predeclared
    protocol -- if you change them, label the run exploratory."""
    channels: tuple = ("se_low", "bse_low")  # + mean channel added in code
    img_size: int = 1024          # SAM encoder native input size
    batch: int = 2
    epochs: int = 20
    steps_per_epoch: int = 16     # 20*16*2 = 640 images per fold-seed
    seeds: tuple = (0, 1)
    lr_head: float = 1e-3
    lr_encoder: float = 1e-5      # unfrozen encoder blocks only
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    focal_gamma: float = 2.0
    fraction_loss_weight: float = 0.25
    unfreeze_blocks: int = 2      # last N ViT blocks + neck trainable
    tta: bool = True              # flip TTA at inference
    require_gpu: bool = True
    stub_encoder: bool = False    # smoke test only; NOT the real model
    folds: tuple | None = None    # None = all specimens as held-out folds
    label: str = "sam_gpu_v1"

    def images_per_fold_seed(self) -> int:
        return self.epochs * self.steps_per_epoch * self.batch


# --------------------------------------------------------------------------
# Checkpoint download: retries + resume + size/SHA-256 verification
# --------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_one(url: str, dest: Path, expected_size, attempts: int = 4):
    """Download with Range resume and retries. Returns True on success."""
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        if expected_size and have > expected_size:
            part.unlink()
            have = 0
        headers = {"User-Agent": "microscopy-3-19-sam-experiment"}
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                resumed = have > 0 and resp.status == 206
                mode = "ab" if resumed else "wb"
                if have and not resumed:
                    print("  server ignored resume; restarting download")
                    have = 0
                done = have
                last_report = 0
                with part.open(mode) as out:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        if done - last_report >= 50 * 2 ** 20:
                            last_report = done
                            total = (f"/{expected_size / 2**20:.0f}"
                                     if expected_size else "")
                            print(f"  downloaded {done / 2**20:.0f}{total} "
                                  f"MiB", flush=True)
            if expected_size and part.stat().st_size != expected_size:
                raise IOError(
                    f"size mismatch: {part.stat().st_size} != "
                    f"{expected_size}")
            part.replace(dest)
            return True
        except Exception as exc:  # retry with backoff; .part resumes
            print(f"  attempt {attempt}/{attempts} failed: {exc}")
            if attempt < attempts:
                time.sleep(min(30, 5 * attempt))
    return False


def download_checkpoint(dest_dir, allow_vanilla_fallback: bool = True):
    """Fetch the pinned muSAM checkpoint (official host, then mirror).

    Returns a provenance dict including the local path. Falls back to
    vanilla SAM only if both muSAM sources fail and
    allow_vanilla_fallback is True; the returned dict and every printed
    line then state plainly that it is NOT muSAM.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    specs = [MUSAM_CHECKPOINT]
    if allow_vanilla_fallback:
        specs.append(VANILLA_SAM_CHECKPOINT)
    for spec in specs:
        dest = dest_dir / spec["filename"]
        if dest.exists() and spec["expected_size"] and \
                dest.stat().st_size == spec["expected_size"]:
            digest = _sha256_file(dest)
            if digest == spec["sha256"]:
                print(f"Checkpoint cached and verified: {dest} "
                      f"({spec['expected_size']} bytes, sha256 ok)")
                return {**{k: spec[k] for k in
                           ("name", "is_musam", "provenance")},
                        "path": str(dest), "size": spec["expected_size"],
                        "sha256": digest, "source_url": "cached"}
            print("Cached checkpoint failed SHA-256 check; re-downloading.")
            dest.unlink()
        for url in spec["urls"]:
            print(f"Downloading {spec['name']} from {url}")
            if not _download_one(url, dest, spec["expected_size"]):
                print(f"  download failed from {url}")
                continue
            digest = _sha256_file(dest)
            if spec["sha256"] and digest != spec["sha256"]:
                print(f"  SHA-256 mismatch (got {digest}); rejecting file "
                      f"from {url}")
                dest.unlink()
                continue
            print(f"Checkpoint ready: {dest} "
                  f"({dest.stat().st_size} bytes, sha256 {digest[:16]}...)")
            print(f"Provenance: {spec['provenance']}")
            if not spec["is_musam"]:
                print("WARNING: vanilla SAM fallback in use -- this run is "
                      "NOT a muSAM experiment. Report it as vanilla SAM.")
            return {**{k: spec[k] for k in
                       ("name", "is_musam", "provenance")},
                    "path": str(dest), "size": dest.stat().st_size,
                    "sha256": digest, "source_url": url}
    raise RuntimeError(
        "Could not download the muSAM checkpoint from any source. Check "
        "the Colab internet connection and re-run this cell (downloads "
        "resume). Do not substitute other weights silently.")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_regions(root, channels=("se_low", "bse_low")):
    """Load processed starter layout; per-image p1/p99 normalisation.

    Returns regions with x = [SE, BSE, (SE+BSE)/2] float32 in [0, 1],
    the 3-channel encoding fed to the SAM encoder.
    """
    root = Path(root)
    idx = json.loads((root / "index.json").read_text())
    regions = []
    for entry in idx["regions"]:
        roi, specimen = entry["roi"], entry["specimen"]
        imgs = []
        for view in channels:
            a = np.load(root / "images" / f"{roi}__{view}.npy") \
                .astype(np.float32)
            lo, hi = np.percentile(a, [1, 99])
            imgs.append(np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
                        .astype(np.float32))
        mean_ch = ((imgs[0] + imgs[1]) / 2).astype(np.float32)
        label = np.load(root / "labels" / f"{roi}.npy").astype(np.float32)
        regions.append({
            "region": roi, "specimen": specimen,
            "x": np.stack([imgs[0], imgs[1], mean_ch]), "y": label,
            "true_fraction": float(label.mean()),
        })
    return regions


# --------------------------------------------------------------------------
# Model: muSAM ViT-B encoder (mostly frozen) + learned semantic head
# --------------------------------------------------------------------------

class StubEncoder(nn.Module):
    """Tiny stand-in encoder for the CPU smoke test ONLY.

    Produces a 256-channel embedding at input/16 resolution, matching the
    real encoder's output shape contract. Smoke numbers are not results.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=4, padding=0), nn.GELU(),
            nn.Conv2d(32, 64, 4, stride=4, padding=0), nn.GELU(),
            nn.Conv2d(64, 256, 1),
        )
        self.blocks = nn.ModuleList()  # no transformer blocks to unfreeze

    def forward_features(self, x):
        return self.net(x)


class SamEncoderWrapper(nn.Module):
    """Wraps SAM's ImageEncoderViT with SAM's input normalisation.

    Runs the frozen prefix of the transformer under no_grad and the last
    `unfreeze_blocks` blocks + neck with gradients, so fine-tuning adapts
    the top of the encoder without paying full-backprop memory/time.
    """

    def __init__(self, image_encoder, unfreeze_blocks: int = 2):
        super().__init__()
        self.encoder = image_encoder
        self.unfreeze_blocks = unfreeze_blocks
        self.register_buffer(
            "pixel_mean",
            torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1))
        self.register_buffer(
            "pixel_std",
            torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1))
        # Freeze everything, then unfreeze last blocks + neck.
        for p in self.encoder.parameters():
            p.requires_grad = False
        n = len(self.encoder.blocks)
        self.n_frozen = max(0, n - unfreeze_blocks)
        for blk in self.encoder.blocks[self.n_frozen:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.encoder.neck.parameters():
            p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen prefix stays in eval mode (no dropout/BN there anyway).
        for blk in self.encoder.blocks[:self.n_frozen]:
            blk.eval()
        self.encoder.patch_embed.eval()
        return self

    def forward_features(self, x):
        """x: Bx3xHxW in [0,1] at SAM native size -> Bx256x(H/16)x(W/16)."""
        enc = self.encoder
        h = (x * 255.0 - self.pixel_mean) / self.pixel_std
        if self.n_frozen > 0:
            with torch.no_grad():
                h = enc.patch_embed(h)
                h = h + enc.pos_embed
                for blk in enc.blocks[:self.n_frozen]:
                    h = blk(h)
            h = h.detach()
        else:
            h = enc.patch_embed(h)
            h = h + enc.pos_embed
        for blk in enc.blocks[self.n_frozen:]:
            if self.training and h.is_cuda:
                h = torch.utils.checkpoint.checkpoint(
                    blk, h, use_reentrant=False)
            else:
                h = blk(h)
        return enc.neck(h.permute(0, 3, 1, 2))


def build_encoder(checkpoint_path, cfg: Config, device):
    """Build the (mu)SAM ViT-B image encoder; prompt/mask decoder discarded.

    The state dict is loaded with weights_only=True (no pickle code
    execution) and strict=False because only image_encoder weights are
    kept; the number of loaded encoder tensors is printed for checking.
    """
    if cfg.stub_encoder:
        print("STUB ENCODER (smoke test only -- not SAM, not a result)")
        return StubEncoder().to(device)
    from segment_anything import sam_model_registry
    sam = sam_model_registry["vit_b"](checkpoint=None)
    state = torch.load(checkpoint_path, map_location="cpu",
                       weights_only=True)
    enc_state = {k[len("image_encoder."):]: v for k, v in state.items()
                 if k.startswith("image_encoder.")}
    if not enc_state:
        raise RuntimeError(
            "Checkpoint contains no image_encoder.* weights; wrong file?")
    missing, unexpected = sam.image_encoder.load_state_dict(
        enc_state, strict=False)
    print(f"Loaded {len(enc_state)} image-encoder tensors from "
          f"{checkpoint_path}; missing={len(missing)} "
          f"unexpected={len(unexpected)}")
    if missing:
        raise RuntimeError(f"Encoder weights incomplete, missing: "
                           f"{missing[:5]} ...")
    encoder = SamEncoderWrapper(sam.image_encoder,
                                unfreeze_blocks=cfg.unfreeze_blocks)
    del sam  # prompt encoder + mask decoder intentionally discarded
    return encoder.to(device)


class _ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        groups = 8 if cout % 8 == 0 else 4
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(groups, cout), nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(groups, cout), nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class SemanticHead(nn.Module):
    """Learned no-prompt semantic decoder.

    Embedding (256ch, input/16) -> upsample x2 three times to input/2,
    fusing input-stem skips at input/8 and input/4 so fine carbide
    texture survives the coarse SAM grid. Logits are interpolated to
    full input size by the caller.
    """

    def __init__(self, emb_ch: int = 256):
        super().__init__()
        # Input stem: stride 4 -> 16ch (input/4), stride 8 -> 32ch (input/8)
        self.stem1 = nn.Sequential(
            nn.Conv2d(3, 16, 4, stride=4), nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True))
        self.stem2 = nn.Sequential(
            nn.Conv2d(16, 32, 2, stride=2), nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32), nn.SiLU(inplace=True))
        self.stage0 = _ConvBlock(emb_ch, 128)          # input/16
        self.stage1 = _ConvBlock(128 + 32, 96)         # input/8
        self.stage2 = _ConvBlock(96 + 16, 64)          # input/4
        self.stage3 = _ConvBlock(64, 32)               # input/2
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, emb, x):
        s1 = self.stem1(x)                 # input/4, 16ch
        s2 = self.stem2(s1)                # input/8, 32ch
        h = self.stage0(emb)               # input/16, 128ch
        h = F.interpolate(h, scale_factor=2, mode="bilinear",
                          align_corners=False)
        h = self.stage1(torch.cat([h, s2], 1))         # input/8
        h = F.interpolate(h, scale_factor=2, mode="bilinear",
                          align_corners=False)
        h = self.stage2(torch.cat([h, s1], 1))         # input/4
        h = F.interpolate(h, scale_factor=2, mode="bilinear",
                          align_corners=False)
        h = self.stage3(h)                             # input/2
        return self.out(h)


class SamSemanticModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = SemanticHead(emb_ch=256)

    def forward(self, x):
        """x Bx3xHxW in [0,1] -> logits Bx1x(H/2)x(W/2)."""
        emb = self.encoder.forward_features(x)
        return self.head(emb, x)


def count_params(model, trainable_only: bool = False):
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad or not trainable_only)


# --------------------------------------------------------------------------
# Augmentation (full-region; encoder needs native size)
# --------------------------------------------------------------------------

def augment_batch(x, y, gen, img_size):
    """x Bx3xHxW [0,1], y Bx1xHxW. Scale jitter via crop+resize, flips,
    rot90, intensity jitter, noise. Same transform for x and y."""
    B, _, H, W = x.shape
    xs, ys = [], []
    for i in range(B):
        # random crop 75-100% of the region, resized back to img_size
        frac = float(torch.empty(()).uniform_(0.75, 1.0, generator=gen))
        side = max(64, int(H * frac))
        top = int(torch.randint(0, H - side + 1, (), generator=gen))
        left = int(torch.randint(0, W - side + 1, (), generator=gen))
        xi = x[i:i + 1, :, top:top + side, left:left + side]
        yi = y[i:i + 1, :, top:top + side, left:left + side]
        if side != img_size:
            xi = F.interpolate(xi, size=(img_size, img_size),
                               mode="bilinear", align_corners=False)
            yi = F.interpolate(yi, size=(img_size, img_size),
                               mode="area")
        xs.append(xi)
        ys.append(yi)
    x = torch.cat(xs).contiguous()
    y = (torch.cat(ys) > 0.5).float().contiguous()
    if torch.rand((), generator=gen) < 0.5:
        x, y = torch.flip(x, [-1]), torch.flip(y, [-1])
    if torch.rand((), generator=gen) < 0.5:
        x, y = torch.flip(x, [-2]), torch.flip(y, [-2])
    k = int(torch.randint(0, 4, (), generator=gen))
    if k:
        x, y = torch.rot90(x, k, [-2, -1]), torch.rot90(y, k, [-2, -1])
    # common gamma/contrast/brightness
    gamma = float(torch.empty(()).uniform_(0.6, 1.7, generator=gen))
    contrast = float(torch.empty(()).uniform_(0.7, 1.4, generator=gen))
    bright = float(torch.empty(()).uniform_(-0.1, 0.1, generator=gen))
    x = x.clamp(1e-4, 1) ** gamma
    x = (x - 0.5) * contrast + 0.5 + bright
    # per-channel jitter (detector balance shifts between specimens);
    # keep channel 2 the mean of channels 0/1 after jitter
    cj = torch.empty(B, 2, 1, 1).uniform_(0.85, 1.18, generator=gen)
    bj = torch.empty(B, 2, 1, 1).uniform_(-0.05, 0.05, generator=gen)
    x01 = x[:, :2] * cj + bj
    x = torch.cat([x01, x01.mean(dim=1, keepdim=True)], dim=1)
    if torch.rand((), generator=gen) < 0.8:
        sigma = float(torch.empty(()).uniform_(0.0, 0.06, generator=gen))
        x = x + torch.randn(x.shape, generator=gen) * sigma
    return x.clamp(0, 1).float().contiguous(), y.float().contiguous()


# --------------------------------------------------------------------------
# Training / inference
# --------------------------------------------------------------------------

def train_fold(train_regions, cfg: Config, seed, device, checkpoint_path):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    encoder = build_encoder(checkpoint_path, cfg, device)
    model = SamSemanticModel(encoder).to(device)
    print(f"    params: total {count_params(model):,}, trainable "
          f"{count_params(model, trainable_only=True):,} "
          f"(encoder last {cfg.unfreeze_blocks} blocks + neck + head)")
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": cfg.lr_head}]
    if enc_params:
        groups.append({"params": enc_params, "lr": cfg.lr_encoder})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    base_lrs = [g["lr"] for g in groups]
    total_steps = cfg.epochs * cfg.steps_per_epoch
    warmup_steps = cfg.warmup_epochs * cfg.steps_per_epoch

    def lr_scale(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        t = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * t))

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    xs = [torch.from_numpy(r["x"]) for r in train_regions]
    ys = [torch.from_numpy(r["y"][None]) for r in train_regions]
    history, step = [], 0
    for epoch in range(cfg.epochs):
        model.train()
        tot, dice_tot = 0.0, 0.0
        for _ in range(cfg.steps_per_epoch):
            scale = lr_scale(step)
            for group, base in zip(opt.param_groups, base_lrs):
                group["lr"] = base * scale
            idx = [int(rng.integers(len(xs))) for _ in range(cfg.batch)]
            x = torch.stack([xs[i] for i in idx])
            y = torch.stack([ys[i] for i in idx])
            x, y = augment_batch(x, y, gen, cfg.img_size)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=use_amp):
                logits = model(x)  # half resolution
                y_half = F.interpolate(y, size=logits.shape[-2:],
                                       mode="area")
                bce = F.binary_cross_entropy_with_logits(
                    logits.float(), y_half, reduction="none")
                p_t = torch.exp(-bce)
                focal = ((1 - p_t) ** cfg.focal_gamma * bce).mean()
                p = torch.sigmoid(logits.float())
                inter = (p * y_half).sum(dim=(1, 2, 3))
                dice_loss = 1 - ((2 * inter + 1) /
                                 (p.sum(dim=(1, 2, 3)) +
                                  y_half.sum(dim=(1, 2, 3)) + 1)).mean()
                frac_loss = (p.mean(dim=(1, 2, 3)) -
                             y.mean(dim=(1, 2, 3))).abs().mean()
                loss = focal + dice_loss + \
                    cfg.fraction_loss_weight * frac_loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            tot += float(loss.detach())
            dice_tot += float(1 - dice_loss.detach())
        history.append({"epoch": epoch,
                        "train_loss": tot / cfg.steps_per_epoch,
                        "train_dice": dice_tot / cfg.steps_per_epoch})
        if epoch % 5 == 0 or epoch == cfg.epochs - 1:
            print(f"    epoch {epoch:3d}/{cfg.epochs} "
                  f"loss {history[-1]['train_loss']:.4f} "
                  f"train Dice {history[-1]['train_dice']:.3f}",
                  flush=True)
    return model, history


@torch.no_grad()
def predict_region(model, x_np, device, cfg: Config):
    """Full-region probability map, flip TTA if cfg.tta."""
    model.eval()
    flips = [(), (-1,), (-2,), (-2, -1)] if cfg.tta else [()]
    probs = []
    use_amp = device == "cuda"
    for flip_axes in flips:
        xf = np.flip(x_np, axis=flip_axes) if flip_axes else x_np
        xt = torch.from_numpy(np.ascontiguousarray(xf)[None]).to(device)
        with torch.autocast("cuda", enabled=use_amp):
            logits = model(xt)
        logits = F.interpolate(logits.float(), size=x_np.shape[-2:],
                               mode="bilinear", align_corners=False)
        p = torch.sigmoid(logits)[0, 0].cpu().numpy()
        if flip_axes:
            p = np.flip(p, axis=tuple(a + 2 for a in flip_axes))
        probs.append(np.ascontiguousarray(p))
    return np.mean(probs, axis=0)


# --------------------------------------------------------------------------
# Uncertainty / calibrated acceptance (same protocol as U-Net experiment)
# --------------------------------------------------------------------------

def spearman(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


def loso_calibrated_acceptance(df, score_col, tolerance=0.05,
                               error_col="sam_error_pp"):
    """2-bin (median split) expected-error calibration, fitted per fold on
    the other specimens' out-of-fold errors only. Accept if calibrated
    expected error <= tolerance. No threshold tuned on held-out data."""
    rows = []
    for spec, held in df.groupby("specimen"):
        train = df[df.specimen != spec]
        edge = train[score_col].median()
        lo = train.loc[train[score_col] <= edge, error_col]
        hi = train.loc[train[score_col] > edge, error_col]
        lo_err = (lo.mean() if len(lo) else train[error_col].mean()) / 100
        hi_err = (hi.mean() if len(hi) else train[error_col].mean()) / 100
        for _, r in held.iterrows():
            exp_err = lo_err if r[score_col] <= edge else hi_err
            rows.append({"region": r.region, "specimen": spec,
                         "score": r[score_col],
                         "expected_error": exp_err,
                         "accepted": bool(exp_err <= tolerance),
                         "true_error_pp": r[error_col]})
    out = pd.DataFrame(rows)
    acc = out[out.accepted]
    return {
        "score": score_col,
        "coverage": len(acc) / len(out) if len(out) else float("nan"),
        "mae_pp_accepted": (float(acc.true_error_pp.mean())
                            if len(acc) else float("nan")),
        "wrong_stop_rate": (float((acc.true_error_pp > tolerance * 100)
                                  .mean()) if len(acc) else float("nan")),
        "n_accepted": int(len(acc)), "n_regions": int(len(out)),
        "detail": out,
    }


# --------------------------------------------------------------------------
# Full experiment
# --------------------------------------------------------------------------

def _region_metrics(p, y):
    soft = float(p.mean())
    hard_mask = p >= 0.5
    hard = float(hard_mask.mean())
    yb = y > 0.5
    inter = float((hard_mask & yb).sum())
    union = float((hard_mask | yb).sum())
    eps = 1e-7
    entropy = float((-(p * np.log(p + eps) +
                       (1 - p) * np.log(1 - p + eps))).mean())
    return {
        "soft_fraction": soft, "hard_fraction": hard,
        "iou": inter / union if union else float("nan"),
        "dice": float(2 * inter / max(hard_mask.sum() + yb.sum(), 1)),
        "entropy": entropy,
        "ambiguous_mass": float(((p >= 0.3) & (p <= 0.7)).mean()),
    }


def run_experiment(regions, classical_rows, unet_rows, cfg: Config, device,
                   checkpoint_path, checkpoint_info=None):
    """LOSO SAM/muSAM fine-tuning experiment.

    classical_rows / unet_rows: dict region -> dict with error fields
    (may be {}). Returns (per_seed_df, ensemble_df, summary_dict).
    """
    specimens = sorted({r["specimen"] for r in regions})
    folds = list(cfg.folds) if cfg.folds else specimens
    print(f"Config: {asdict(cfg)}")
    print(f"Device: {device} | regions: {len(regions)} | "
          f"specimens: {specimens} | folds: {folds}")
    print(f"Checkpoint: {checkpoint_info}")
    print(f"Imaging cost: {IMAGING_COST} us*Mpx (SE-low + BSE-low, "
          f"same as classical v2 and the U-Net)")

    rows, prob_store = [], {}
    t_start = time.time()
    for held in folds:
        train_r = [r for r in regions if r["specimen"] != held]
        test_r = [r for r in regions if r["specimen"] == held]
        for seed in cfg.seeds:
            print(f"\nFold held-out={held} seed={seed} "
                  f"(train {len(train_r)} regions, "
                  f"{cfg.images_per_fold_seed():,} images)", flush=True)
            t0 = time.time()
            model, hist = train_fold(train_r, cfg, seed, device,
                                     checkpoint_path)
            train_s = time.time() - t0
            for r in test_r:
                p = predict_region(model, r["x"], device, cfg)
                prob_store[(r["region"], seed)] = p.astype(np.float32)
                m = _region_metrics(p, r["y"])
                crow = classical_rows.get(r["region"], {})
                urow = unet_rows.get(r["region"], {})
                row = {
                    "specimen": held, "region": r["region"], "seed": seed,
                    "true_fraction": r["true_fraction"],
                    "sam_soft_fraction": m["soft_fraction"],
                    "sam_hard_fraction": m["hard_fraction"],
                    "sam_error_pp": abs(m["soft_fraction"] -
                                        r["true_fraction"]) * 100,
                    "sam_hard_error_pp": abs(m["hard_fraction"] -
                                             r["true_fraction"]) * 100,
                    "iou": m["iou"], "dice": m["dice"],
                    "entropy": m["entropy"],
                    "ambiguous_mass": m["ambiguous_mass"],
                    "classical_error_pp": crow.get("se_error_pp", np.nan),
                    "unet_error_pp": urow.get("ai_error_pp", np.nan),
                    "train_seconds": round(train_s, 1),
                    "final_train_dice": hist[-1]["train_dice"],
                }
                rows.append(row)
                print(f"  {r['region']}: true {r['true_fraction']:.3f} "
                      f"SAM soft {m['soft_fraction']:.3f} "
                      f"(err {row['sam_error_pp']:.2f}pp) "
                      f"U-Net err {row['unet_error_pp']:.2f}pp "
                      f"classical err {row['classical_error_pp']:.2f}pp "
                      f"IoU {m['iou']:.3f}", flush=True)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
    total_s = time.time() - t_start
    df = pd.DataFrame(rows)

    # ---- Ensemble: average probability maps across seeds per region ----
    ens_rows = []
    for r in regions:
        if r["specimen"] not in folds:
            continue
        probs = [prob_store[(r["region"], s)] for s in cfg.seeds
                 if (r["region"], s) in prob_store]
        if not probs:
            continue
        p_ens = np.mean(probs, axis=0)
        m = _region_metrics(p_ens, r["y"])
        crow = classical_rows.get(r["region"], {})
        urow = unet_rows.get(r["region"], {})
        seed_fracs = [float(p.mean()) for p in probs]
        ens_rows.append({
            "specimen": r["specimen"], "region": r["region"],
            "true_fraction": r["true_fraction"],
            "sam_soft_fraction": m["soft_fraction"],
            "sam_hard_fraction": m["hard_fraction"],
            "sam_error_pp": abs(m["soft_fraction"] -
                                r["true_fraction"]) * 100,
            "sam_hard_error_pp": abs(m["hard_fraction"] -
                                     r["true_fraction"]) * 100,
            "seed_fraction_sd_pp": float(np.std(seed_fracs) * 100),
            "seed_prob_std": float(np.mean(np.std(probs, axis=0))),
            "iou": m["iou"], "dice": m["dice"],
            "entropy": m["entropy"], "ambiguous_mass": m["ambiguous_mass"],
            "classical_se_fraction": crow.get("se_low_multiotsu", np.nan),
            "classical_error_pp": crow.get("se_error_pp", np.nan),
            "classical_disagreement": crow.get("disagreement", np.nan),
            "unet_soft_fraction": urow.get("ai_soft_fraction", np.nan),
            "unet_error_pp": urow.get("ai_error_pp", np.nan),
        })
    ens = pd.DataFrame(ens_rows)
    ens["sam_minus_classical_frac"] = (ens.sam_soft_fraction -
                                       ens.classical_se_fraction).abs()
    ens["sam_minus_unet_frac"] = (ens.sam_soft_fraction -
                                  ens.unet_soft_fraction).abs()

    summary = summarise(df, ens, cfg, total_s, checkpoint_info)
    return df, ens, summary


def summarise(df, ens, cfg: Config, total_s, checkpoint_info=None):
    """Print + return the honest comparison vs U-Net (6.18) and classical
    (7.54)."""
    is_musam = bool(checkpoint_info and checkpoint_info.get("is_musam"))
    if cfg.stub_encoder:
        model_name = "STUB (smoke only, not a result)"
    elif is_musam:
        model_name = "muSAM"
    else:
        model_name = "SAM (vanilla fallback)"
    print(f"\n{'=' * 72}")
    print(f"SAM/muSAM FINE-TUNING EXPERIMENT ({cfg.label}) -- "
          f"total {total_s:.0f}s")
    print(f"Checkpoint: {checkpoint_info}")
    print(f"{'=' * 72}")
    per_seed = {}
    for seed, sdf in df.groupby("seed"):
        per_seed[int(seed)] = {
            "mae_pp": float(sdf.sam_error_pp.mean()),
            "macro_mae_pp": float(sdf.groupby("specimen")
                                  .sam_error_pp.mean().mean()),
            "within_5pp": int((sdf.sam_error_pp <= 5).sum()),
            "per_specimen_pp": {k: float(v) for k, v in
                                sdf.groupby("specimen")
                                .sam_error_pp.mean().items()},
        }
        print(f"Seed {seed}: {model_name} soft MAE "
              f"{per_seed[int(seed)]['mae_pp']:.2f}pp "
              f"within5 {per_seed[int(seed)]['within_5pp']}/{len(sdf)}")
    ens_mae = float(ens.sam_error_pp.mean())
    ens_macro = float(ens.groupby("specimen").sam_error_pp.mean().mean())
    ens_within = int((ens.sam_error_pp <= 5).sum())
    worst = ens.loc[ens.sam_error_pp.idxmax()]
    print(f"\nPRIMARY (predeclared): 2-seed ensemble soft MAE "
          f"{ens_mae:.2f}pp (specimen-macro {ens_macro:.2f}pp), "
          f"within5 {ens_within}/{len(ens)}, "
          f"worst {worst.sam_error_pp:.2f}pp ({worst.region})")
    print(f"References: bigger U-Net ensemble "
          f"{UNET_ENSEMBLE_MAE_PP:.2f}pp within5 6/12 | classical v2 "
          f"{CLASSICAL_MAE_PP:.2f}pp within5 6/12 | cost "
          f"{IMAGING_COST} us*Mpx for all three")
    per_spec = {k: float(v) for k, v in
                ens.groupby("specimen").sam_error_pp.mean().items()}
    table = pd.DataFrame({
        f"{model_name} ensemble MAE pp": per_spec,
        "U-Net ensemble MAE pp": UNET_PER_SPECIMEN_PP,
        "Classical v2 MAE pp": CLASSICAL_PER_SPECIMEN_PP,
    }).round(2)
    print("\nPer-specimen MAE:")
    print(table.to_string())
    wins_unet = int((ens.sam_error_pp < ens.unet_error_pp).sum())
    wins_classical = int((ens.sam_error_pp < ens.classical_error_pp).sum())
    print(f"Head-to-head region wins: vs U-Net {wins_unet}/{len(ens)}, "
          f"vs classical {wins_classical}/{len(ens)}")
    collapse = {s: v for s, v in per_spec.items()
                if v > 15 or v > UNET_PER_SPECIMEN_PP.get(s, 0) + 5}
    beat_unet = ens_mae < UNET_ENSEMBLE_MAE_PP
    beat_classical = ens_mae < CLASSICAL_MAE_PP
    success = bool(beat_unet and not collapse)
    print(f"\nVERDICT: {model_name} ensemble "
          f"{'BEAT' if beat_unet else 'did NOT beat'} the bigger U-Net "
          f"({ens_mae:.2f}pp vs {UNET_ENSEMBLE_MAE_PP:.2f}pp); "
          f"{'beat' if beat_classical else 'did not beat'} classical v2 "
          f"({CLASSICAL_MAE_PP:.2f}pp). "
          f"Specimen collapse: {collapse if collapse else 'none'}. "
          f"Predeclared success: {'YES' if success else 'NO'}.")
    print("Reminder: exploratory follow-up on the same 12 regions; "
          "a win still carries selection bias for the method choice, "
          "and muSAM EM weights are organelle-derived, not materials.")

    print("\nUncertainty Spearman vs ensemble fraction error:")
    unc = {}
    for col in ["entropy", "ambiguous_mass", "seed_prob_std",
                "seed_fraction_sd_pp", "sam_minus_classical_frac",
                "sam_minus_unet_frac", "classical_disagreement"]:
        rho = spearman(ens[col], ens.sam_error_pp)
        unc[col] = rho
        print(f"  {col}: {rho:.2f}")
    print("\nLOSO calibrated acceptance @5pp (calibration fitted on other "
          "specimens' out-of-fold errors only):")
    cal = {}
    for col in ["entropy", "ambiguous_mass", "seed_prob_std",
                "sam_minus_classical_frac"]:
        res = loso_calibrated_acceptance(ens, col)
        cal[col] = {k: v for k, v in res.items() if k != "detail"}
        print(f"  {col}: coverage {res['coverage']:.2f} "
              f"({res['n_accepted']}/{res['n_regions']}), accepted MAE "
              f"{res['mae_pp_accepted']:.2f}pp, wrong-stop "
              f"{res['wrong_stop_rate']}")
    print("References: classical policy v2 calibrated coverage 0.08 "
          "(1/12), accepted MAE 3.19pp, wrong-stop 0.00; U-Net LOSO "
          "calibrated acceptance failed (wrong-stop 1.0).")

    return {
        "label": cfg.label,
        "config": asdict(cfg),
        "checkpoint": checkpoint_info,
        "is_musam": is_musam,
        "imaging_cost_us_mpx": IMAGING_COST,
        "total_seconds": round(total_s, 1),
        "primary_ensemble_mae_pp": ens_mae,
        "ensemble_macro_mae_pp": ens_macro,
        "ensemble_within_5pp": ens_within,
        "ensemble_hard_mae_pp": float(ens.sam_hard_error_pp.mean()),
        "worst_region": str(worst.region),
        "worst_error_pp": float(worst.sam_error_pp),
        "per_seed": per_seed,
        "per_specimen_ensemble_pp": per_spec,
        "unet_ensemble_mae_pp": UNET_ENSEMBLE_MAE_PP,
        "classical_mae_pp": CLASSICAL_MAE_PP,
        "beat_unet": bool(beat_unet),
        "beat_classical": bool(beat_classical),
        "specimen_collapse": collapse,
        "predeclared_success": success,
        "head_to_head_wins_vs_unet": wins_unet,
        "head_to_head_wins_vs_classical": wins_classical,
        "uncertainty_spearman": unc,
        "loso_calibrated_acceptance": cal,
        "mean_iou": float(ens.iou.mean()),
        "mean_dice": float(ens.dice.mean()),
    }
