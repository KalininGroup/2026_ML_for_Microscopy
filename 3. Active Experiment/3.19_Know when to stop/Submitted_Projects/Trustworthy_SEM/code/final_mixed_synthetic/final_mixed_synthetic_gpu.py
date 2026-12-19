"""Final mixed-synthetic hybrid U-Net + muSAM run, Hackathon 3.19.

Current best (Ali's Colab run, 16 Dec 2026): synthetic-pretrained hybrid
(synthetic_hybrid_gpu_v1) ensemble soft-fraction MAE 5.07 pp, 7/12 within
5 pp, AsCast 10.39 pp, Q980_0h_WC 2.88 pp, Q980_9h_AC 1.94 pp, same cheap
SE-low+BSE-low inputs (cost 0.84 us*Mpx), LOSO. Earlier progression:
starter 15.67, classical 7.54, U-Net 6.18, muSAM 5.40, hybrid 5.11 pp.
Expert diagnosis: bottleneck is domain shift -- AsCast is systematically
under-estimated by ~10.4 pp while Q980 specimens are near/over-estimated.

Final-run design (predeclared before any GPU run of this package; exactly
the advised changes, nothing else):
  * LOSO 3 folds x FOUR seeds (0,1,2,3); same hybrid U-Net+muSAM model,
    same width, same unfrozen encoder blocks, same LRs/losses/augmentation.
    No bigger model, no extra unfreezing, no threshold tuning.
  * MIXED synthetic+real training instead of synthetic pretraining only:
    16 mixed epochs, each 16 real steps + 8 synthetic steps interleaved
    R,R,S (synthetic:real step ratio 1:2), then a short 4-epoch real-only
    finish (16 steps/epoch). Total per fold-seed is IDENTICAL to
    synthetic_hybrid_gpu_v1: 320 real steps (640 real images), 128
    synthetic steps (256 synthetic images), 448 steps total -- only the
    ORDER changes, so synthetic knowledge cannot be forgotten during a
    long real-only phase. One optimiser + warmup/cosine schedule spans
    mixed+finish. On synthetic batches the muSAM encoder learning rate is
    set to zero for that step (synthetic data cannot damage pretrained
    features); on real batches it trains exactly as before.
  * HARDER synthetic distribution (broad FIXED domain randomisation,
    identical every fold, no real image/mask/appearance used, so no
    held-out leakage): 65% of target fractions 50-68%, 20% 35-50%, 15%
    15-35%; SE contrast 35% weak 0.00-0.07 darker, 20% reversed
    -0.05-0.00 (SE is etch relief, not composition -- "carbide = darkest
    in SE" is a shortcut), 30% 0.07-0.14, 15% 0.14-0.20; BSE stays
    informative 0.20-0.38 darker, never reversed.
  * D4 test-time augmentation: all 4 rotations x optional flip (8
    transforms), each inverse-transformed before averaging (unit-checked
    in the notebook), replacing flip-only TTA. Carbide fraction is
    rotation/flip invariant, so this is clean variance reduction.
  * RESUME: after every fold-seed, per-region rows CSV + probability-map
    NPZ are saved atomically under outputs/partials/ with a config
    fingerprint. Re-running the train cell skips completed fold-seeds
    (download partials before a runtime reset; re-upload them into
    outputs/partials/ in a new session to resume there).

PRIMARY endpoint (predeclared): 4-seed ensemble soft-fraction MAE (pp)
vs synthetic-pretrained hybrid 5.07 pp. Success ALSO requires AsCast to
improve on 10.39 pp and no specimen collapse (>15 pp, or > previous
same-specimen MAE + 5 pp). The seeds-(0,1) subset ensemble is also
reported for comparability with the 2-seed runs. Secondary: per-seed,
hard fraction, per-specimen, within-5pp, worst region, IoU/Dice,
auxiliary branches, head-to-head vs synthetic-hybrid/hybrid/muSAM/
U-Net/classical, uncertainty Spearman, LOSO calibrated acceptance @5pp,
synthetic diagnostics + panels (synthetic accuracy is NOT evidence).

Honesty notes: exploratory follow-up designed after seeing all prior
results on the same 12 regions, so even a win carries selection bias;
3 specimens only; synthetic images are a domain-randomisation prior,
not real microstructures; muSAM EM weights are organelle-derived, not
materials-specific. Stopping is not solved: synthetic-hybrid best
calibrated rule accepted 10/12 with wrong-stop 0.40; classical policy
remains 1/12 accepted, zero wrong-stops.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

SYNTHETIC_HYBRID_ENSEMBLE_MAE_PP = 5.07
SYNTHETIC_HYBRID_PER_SPECIMEN_PP = {"AsCast": 10.39, "Q980_0h_WC": 2.88,
                                    "Q980_9h_AC": 1.94}
HYBRID_ENSEMBLE_MAE_PP = 5.11
HYBRID_PER_SPECIMEN_PP = {"AsCast": 11.20, "Q980_0h_WC": 2.03,
                          "Q980_9h_AC": 2.11}
SAM_ENSEMBLE_MAE_PP = 5.40
SAM_PER_SPECIMEN_PP = {"AsCast": 10.51, "Q980_0h_WC": 3.23,
                       "Q980_9h_AC": 2.47}
UNET_ENSEMBLE_MAE_PP = 6.18
UNET_PER_SPECIMEN_PP = {"AsCast": 9.07, "Q980_0h_WC": 5.50,
                        "Q980_9h_AC": 3.98}
CLASSICAL_MAE_PP = 7.54
CLASSICAL_PER_SPECIMEN_PP = {"AsCast": 8.02, "Q980_0h_WC": 4.12,
                             "Q980_9h_AC": 10.47}
IMAGING_COST = 0.84  # us*Mpx, SE-low + BSE-low, same as all prior runs

# --- Checkpoint provenance: identical pinning to sam_gpu_v1 (verified in
# Ali's Colab SAM run: 177 encoder tensors loaded, missing=0) ---
MUSAM_CHECKPOINT = {
    "name": "musam_vit_b_em_organelles",
    "is_musam": True,
    "filename": "musam_vit_b_em_organelles.pt",
    "expected_size": 375023499,
    "sha256": "0e08dd7bf3761df3f2440dcf74b3bc7156dd3c61ced65e838c845dd06102a7ac",
    "urls": [
        "https://uk1s3.embassy.ebi.ac.uk/public-datasets/bioimage.io/"
        "noisy-ox/1.2/files/vit_b.pt",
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
    """Predeclared configuration. Changing these after seeing GPU results
    breaks the predeclared protocol -- label such a run exploratory."""
    channels: tuple = ("se_low", "bse_low")  # + mean channel added in code
    img_size: int = 1024          # SAM encoder native input size
    batch: int = 2
    mixed_epochs: int = 16        # mixed synthetic+real phase
    mixed_real_steps_per_epoch: int = 16
    mixed_syn_steps_per_epoch: int = 8   # R,R,S interleave; syn:real = 1:2
    finish_epochs: int = 4        # short real-only finish
    finish_steps_per_epoch: int = 16
    # Totals per fold-seed match synthetic_hybrid_gpu_v1 exactly:
    # 320 real steps (640 images), 128 synthetic steps, 448 steps total.
    seeds: tuple = (0, 1, 2, 3)
    lr_head: float = 1e-3         # SAM semantic head + fusion head
    lr_unet: float = 8e-4         # specialist U-Net branch
    lr_encoder: float = 1e-5      # unfrozen muSAM encoder blocks only
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    focal_gamma: float = 2.0
    fraction_loss_weight: float = 0.25
    aux_sam_weight: float = 0.35
    aux_unet_weight: float = 0.35
    prompt_dropout: float = 0.15  # train-time soft-prompt channel dropout
    prompt_noise: float = 0.05    # train-time soft-prompt noise sigma
    syn_gen_size: int = 512       # generate at 512, upsample to 1024
    syn_freeze_encoder: bool = True  # encoder LR=0 on synthetic batches
    unet_base: int = 24           # scaled from standalone base 32 (memory)
    unfreeze_blocks: int = 2      # last N ViT blocks + neck trainable
    tta: bool = True              # D4 (rotation+flip) TTA at inference
    rotation_tta: bool = True     # False = flip-only (prior runs)
    require_gpu: bool = True
    stub_encoder: bool = False    # smoke test only; NOT the real model
    folds: tuple | None = None    # None = all specimens as held-out folds
    label: str = "final_mixed_synthetic_gpu_v1"

    def real_steps_per_fold_seed(self) -> int:
        return (self.mixed_epochs * self.mixed_real_steps_per_epoch +
                self.finish_epochs * self.finish_steps_per_epoch)

    def synthetic_steps_per_fold_seed(self) -> int:
        return self.mixed_epochs * self.mixed_syn_steps_per_epoch

    def images_per_fold_seed(self) -> int:
        """Real images per fold-seed (640, same as prior runs)."""
        return self.real_steps_per_fold_seed() * self.batch

    def synthetic_images_per_fold_seed(self) -> int:
        return self.synthetic_steps_per_fold_seed() * self.batch

    def total_steps_per_fold_seed(self) -> int:
        return (self.real_steps_per_fold_seed() +
                self.synthetic_steps_per_fold_seed())


# --------------------------------------------------------------------------
# Checkpoint download: retries + resume + size/SHA-256 verification
# (proven logic from sam_gpu_v1)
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
        headers = {"User-Agent": "microscopy-3-19-hybrid-experiment"}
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

    Falls back to vanilla SAM only if both muSAM sources fail; the
    returned dict and every printed line then state it is NOT muSAM.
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
# Data (identical to sam_gpu_v1)
# --------------------------------------------------------------------------

def load_regions(root, channels=("se_low", "bse_low")):
    """Load processed starter layout; per-image p1/p99 normalisation.

    Returns regions with x = [SE, BSE, (SE+BSE)/2] float32 in [0, 1].
    The U-Net branch uses channels 0-1; the SAM branch uses all three.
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
# Model: muSAM branch + specialist U-Net branch + fusion/refinement head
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

    Frozen prefix runs under no_grad; last `unfreeze_blocks` blocks + neck
    train with gradient checkpointing on CUDA. Identical to sam_gpu_v1.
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
            if self.training and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(
                    blk, h, use_reentrant=False)
            else:
                h = blk(h)
        return enc.neck(h.permute(0, 3, 1, 2))


def build_encoder(checkpoint_path, cfg: Config, device):
    """Build the (mu)SAM ViT-B image encoder; prompt/mask decoder discarded.

    State dict loaded with weights_only=True; loaded/missing tensor counts
    printed. This exact path was verified in Ali's sam_gpu_v1 Colab run
    (177 tensors, missing=0, unexpected=0).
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


class SamSemanticHead(nn.Module):
    """Learned no-prompt semantic decoder (sam_gpu_v1 head), additionally
    returning its half-resolution feature map for fusion."""

    def __init__(self, emb_ch: int = 256):
        super().__init__()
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
        """Returns (feature Bx32x(H/2)x(W/2), logits Bx1x(H/2)x(W/2))."""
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
        feat = self.stage3(h)                           # input/2, 32ch
        return feat, self.out(feat)


class UNetBranch(nn.Module):
    """Specialist U-Net branch (standalone topology, base scaled for joint
    training). Returns decoder feature + logits at full resolution."""

    def __init__(self, in_ch: int = 2, base: int = 24):
        super().__init__()
        self.base = base
        self.enc1 = _ConvBlock(in_ch, base)
        self.enc2 = _ConvBlock(base, base * 2)
        self.enc3 = _ConvBlock(base * 2, base * 4)
        self.bot = _ConvBlock(base * 4, base * 8)
        self.dec3 = _ConvBlock(base * 8 + base * 4, base * 4)
        self.dec2 = _ConvBlock(base * 4 + base * 2, base * 2)
        self.dec1 = _ConvBlock(base * 2 + base, base)
        self.head = nn.Conv2d(base, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def _run(self, block, x):
        # Gradient checkpointing in training: full-resolution U-Net
        # activations are the memory peak of the joint model.
        if self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                block, x, use_reentrant=False)
        return block(x)

    def forward(self, x):
        e1 = self._run(self.enc1, x)
        e2 = self._run(self.enc2, self.pool(e1))
        e3 = self._run(self.enc3, self.pool(e2))
        b = self._run(self.bot, self.pool(e3))
        d3 = self._run(self.dec3, torch.cat([F.interpolate(
            b, scale_factor=2, mode="bilinear", align_corners=False), e3], 1))
        d2 = self._run(self.dec2, torch.cat([F.interpolate(
            d3, scale_factor=2, mode="bilinear", align_corners=False), e2], 1))
        feat = self._run(self.dec1, torch.cat([F.interpolate(
            d2, scale_factor=2, mode="bilinear", align_corners=False), e1], 1))
        return feat, self.head(feat)


class HybridModel(nn.Module):
    """Joint dual-branch model with pixel-level fusion at half resolution.

    Fusion inputs: SAM feature (32ch) + U-Net feature downsampled to /2
    (base ch) + branch logits (2ch) + automatic soft-prompt channels
    from the U-Net probability (3ch: p, confident-positive, confident-
    negative; stop-gradient, train-time dropout+noise). Output is a
    zero-initialised residual added to the mean branch logit.
    """

    def __init__(self, encoder, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = encoder
        self.sam_head = SamSemanticHead(emb_ch=256)
        self.unet = UNetBranch(in_ch=2, base=cfg.unet_base)
        fusion_in = 32 + cfg.unet_base + 2 + 3
        self.fusion = nn.Sequential(
            _ConvBlock(fusion_in, 48),
            _ConvBlock(48, 32),
        )
        self.fusion_out = nn.Conv2d(32, 1, 1)
        # Zero-init: hybrid starts exactly at mean branch logit and must
        # learn corrections; prevents early fusion noise destroying the
        # pretrained SAM branch.
        nn.init.zeros_(self.fusion_out.weight)
        nn.init.zeros_(self.fusion_out.bias)

    def _prompt_channels(self, unet_logits_half):
        """Automatic soft prompts from U-Net probability (stop-gradient)."""
        with torch.no_grad():
            p = torch.sigmoid(unet_logits_half.float()).detach()
            pos = (p > 0.8).float()
            neg = (p < 0.2).float()
            prompt = torch.cat([p, pos, neg], dim=1)
            if self.training:
                if self.cfg.prompt_noise > 0:
                    prompt = prompt + torch.randn_like(prompt) * \
                        self.cfg.prompt_noise
                if self.cfg.prompt_dropout > 0:
                    keep = (torch.rand(prompt.shape[0], 1, 1, 1,
                                       device=prompt.device)
                            > self.cfg.prompt_dropout).float()
                    prompt = prompt * keep
            return prompt.clamp(0, 1)

    def forward(self, x):
        """x Bx3xHxW [SE,BSE,mean] in [0,1].

        Returns dict of half-resolution logits: final / sam / unet.
        """
        emb = self.encoder.forward_features(x)
        sam_feat, sam_logits = self.sam_head(emb, x)          # /2
        unet_feat_full, unet_logits_full = self.unet(x[:, :2])
        half = sam_logits.shape[-2:]
        unet_feat = F.interpolate(unet_feat_full, size=half,
                                  mode="bilinear", align_corners=False)
        unet_logits = F.interpolate(unet_logits_full, size=half,
                                    mode="bilinear", align_corners=False)
        prompt = self._prompt_channels(unet_logits)
        fused_in = torch.cat([sam_feat, unet_feat, sam_logits,
                              unet_logits, prompt.to(sam_feat.dtype)], dim=1)
        residual = self.fusion_out(self.fusion(fused_in))
        final_logits = 0.5 * (sam_logits + unet_logits) + residual
        return {"final": final_logits, "sam": sam_logits,
                "unet": unet_logits}


def count_params(model, trainable_only: bool = False):
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad or not trainable_only)


# --------------------------------------------------------------------------
# Augmentation (identical to sam_gpu_v1; full-region, native size)
# --------------------------------------------------------------------------

def augment_batch(x, y, gen, img_size):
    """x Bx3xHxW [0,1], y Bx1xHxW. Scale jitter via crop+resize, flips,
    rot90, intensity jitter, noise. Same transform for x and y."""
    B, _, H, W = x.shape
    xs, ys = [], []
    for i in range(B):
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
    gamma = float(torch.empty(()).uniform_(0.6, 1.7, generator=gen))
    contrast = float(torch.empty(()).uniform_(0.7, 1.4, generator=gen))
    bright = float(torch.empty(()).uniform_(-0.1, 0.1, generator=gen))
    x = x.clamp(1e-4, 1) ** gamma
    x = (x - 0.5) * contrast + 0.5 + bright
    cj = torch.empty(B, 2, 1, 1).uniform_(0.85, 1.18, generator=gen)
    bj = torch.empty(B, 2, 1, 1).uniform_(-0.05, 0.05, generator=gen)
    x01 = x[:, :2] * cj + bj
    x = torch.cat([x01, x01.mean(dim=1, keepdim=True)], dim=1)
    if torch.rand((), generator=gen) < 0.8:
        sigma = float(torch.empty(()).uniform_(0.0, 0.06, generator=gen))
        x = x + torch.randn(x.shape, generator=gen) * sigma
    return x.clamp(0, 1).float().contiguous(), y.float().contiguous()


# --------------------------------------------------------------------------
# Synthetic SEM generator (broad FIXED domain randomisation; no real data,
# no held-out specimen appearance -- parameters below are fixed in advance
# for every fold, so nothing about the held-out specimen can leak in)
# --------------------------------------------------------------------------
#
# Design (checked against the 12 real regions on 16 Dec 2026):
# - True carbide fraction 19-62% overall, AsCast up to 62%, so the final
#   run makes the synthetic distribution HARDER: 65% of target fractions
#   at 50-68%, 20% at 35-50%, 15% at 15-35%.
# - Real SE carbide-vs-non-carbide mean difference: AsCast -0.07,
#   Q980_0h_WC -0.14, Q980_9h_AC -0.16, with within-phase SD 0.19-0.24
#   (heavy overlap). Synthetic SE contrast (carbide darker by) is a
#   mixture (harder than synthetic_hybrid_gpu_v1): 35% weak 0.00-0.07,
#   20% reversed -0.05..0.00, 30% 0.07-0.14, 15% 0.14-0.20. The reversed
#   slice is deliberate:
#   SE contrast is surface/etch relief, not composition, so etching can
#   in principle make carbide appear level with or brighter than matrix;
#   a model that only ever sees "carbide = darkest in SE" learns a
#   shortcut. BSE is composition contrast and is consistently stronger
#   in the real data (-0.26..-0.30), so synthetic BSE contrast stays
#   0.20-0.38 darker, never reversed (BSE must stay informative).
# - Masks: multi-scale random fields (irregular networks) + colony
#   lamellae (eutectic-like stripes warped by the field), thresholded
#   at the exact quantile for the sampled target fraction. A second
#   field defines an intermediate phase so images are never simply
#   two-level (the reason binary thresholding fails on the real data).
# - Rendering per channel from the SAME mask: phase levels + shared and
#   per-channel multi-scale texture (etch), SE edge highlight, low-
#   frequency shading, blur, low-dwell noise, small SE/BSE
#   misregistration (drift), gamma/contrast/brightness jitter.
# Generation is on-the-fly in torch on the training device at
# cfg.syn_gen_size (512) and upsampled to cfg.img_size, so it adds
# negligible time next to the ViT forward/backward.

def _rand_field(batch, size, gen, device, scales=(4, 8, 16, 32, 64)):
    """Multi-scale smooth random field Bx1xSxS, per-sample normalised."""
    field = None
    for i, s in enumerate(scales):
        noise = torch.randn(batch, 1, s, s, generator=gen, device=device)
        up = F.interpolate(noise, size=(size, size), mode="bilinear",
                           align_corners=False)
        w = 1.0 / (1.6 ** i)
        field = up * w if field is None else field + up * w
    mean = field.mean(dim=(2, 3), keepdim=True)
    std = field.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)
    return (field - mean) / std


def _uniform(gen, device, lo, hi, shape=()):
    return lo + (hi - lo) * torch.rand(shape, generator=gen, device=device)


def _sample_se_contrast(gen, device):
    """Harder final-run SE contrast: mostly weak or misleading SE."""
    u = float(torch.rand((), generator=gen, device=device))
    if u < 0.35:      # weak, AsCast-like or weaker
        return float(_uniform(gen, device, 0.00, 0.07))
    if u < 0.55:      # reversed SE relief contrast (see header)
        return float(_uniform(gen, device, -0.05, 0.00))
    if u < 0.85:      # moderate
        return float(_uniform(gen, device, 0.07, 0.14))
    return float(_uniform(gen, device, 0.14, 0.20))


def generate_synthetic_batch(batch, cfg: Config, gen, device,
                             overrides=None):
    """Return (x Bx3xHxW in [0,1] [SE, BSE, mean], y Bx1xHxW mask,
    stats list of per-sample dicts). `overrides` is an optional list of
    dicts (target_fraction / se_contrast / bse_contrast) per sample,
    used only for example panels and diagnostics."""
    size = cfg.syn_gen_size
    field = _rand_field(batch, size, gen, device)
    field2 = _rand_field(batch, size, gen, device,
                         scales=(3, 6, 12, 24, 48))
    # Colony lamellae: stripes inside low-frequency colonies, warped by
    # the main field so they bend like eutectic colonies.
    colony_field = _rand_field(batch, size, gen, device, scales=(3, 5, 9))
    yy, xx = torch.meshgrid(
        torch.arange(size, device=device, dtype=torch.float32),
        torch.arange(size, device=device, dtype=torch.float32),
        indexing="ij")
    scores, targets = [], []
    for i in range(batch):
        ov = (overrides[i] if overrides and i < len(overrides) else {})
        if "target_fraction" in ov:
            target = float(ov["target_fraction"])
        else:
            u = float(torch.rand((), generator=gen, device=device))
            if u < 0.65:      # harder: mostly high-carbide regime
                target = float(_uniform(gen, device, 0.50, 0.68))
            elif u < 0.85:
                target = float(_uniform(gen, device, 0.35, 0.50))
            else:
                target = float(_uniform(gen, device, 0.15, 0.35))
        targets.append(target)
        theta = float(_uniform(gen, device, 0.0, math.pi))
        freq = float(_uniform(gen, device, 0.25, 0.9))  # cycles / 10 px
        phase = float(_uniform(gen, device, 0.0, 2 * math.pi))
        warp = float(_uniform(gen, device, 0.5, 3.0))
        lam = torch.sin((xx * math.cos(theta) + yy * math.sin(theta))
                        * freq + phase + warp * field[i, 0])
        colony = (colony_field[i, 0] > float(_uniform(
            gen, device, -0.6, 0.6))).float()
        lam_w = float(_uniform(gen, device, 0.0, 1.2))
        score = field[i, 0] + lam_w * colony * lam
        scores.append(score)
    score = torch.stack(scores)[:, None]
    # Threshold each sample at its exact (1-target) quantile.
    masks = []
    for i in range(batch):
        q = torch.quantile(score[i].flatten(), 1.0 - targets[i])
        masks.append((score[i] >= q).float())
    mask = torch.stack(masks)                     # Bx1xSxS carbide
    # Intermediate phase from the second field, outside the carbide.
    inter = ((field2 > 0.35) & (mask < 0.5)).float()
    matrix = ((mask < 0.5) & (inter < 0.5)).float()

    shared_tex = _rand_field(batch, size, gen, device,
                             scales=(16, 32, 64, 128))
    channels, stats = [], []
    for ch in range(2):                            # 0 = SE, 1 = BSE
        tex = _rand_field(batch, size, gen, device,
                          scales=(16, 32, 64, 128))
        shading = _rand_field(batch, size, gen, device, scales=(3, 5))
        imgs = []
        for i in range(batch):
            ov = (overrides[i] if overrides and i < len(overrides)
                  else {})
            if ch == 0:
                contrast = float(ov.get(
                    "se_contrast", _sample_se_contrast(gen, device)))
                base = float(_uniform(gen, device, 0.45, 0.68))
                tex_amp = float(_uniform(gen, device, 0.10, 0.22))
                noise_sd = float(_uniform(gen, device, 0.01, 0.06))
            else:
                contrast = float(ov.get(
                    "bse_contrast",
                    float(_uniform(gen, device, 0.20, 0.38))))
                base = float(_uniform(gen, device, 0.50, 0.72))
                tex_amp = float(_uniform(gen, device, 0.06, 0.14))
                noise_sd = float(_uniform(gen, device, 0.008, 0.045))
            inter_level = base - float(_uniform(gen, device, 0.0, 0.7)) \
                * contrast + float(_uniform(gen, device, -0.03, 0.03))
            img = (matrix[i, 0] * base + inter[i, 0] * inter_level
                   + mask[i, 0] * (base - contrast))
            img = img + tex_amp * (0.6 * shared_tex[i, 0]
                                   + 0.8 * tex[i, 0]) / 1.4
            img = img + float(_uniform(gen, device, 0.0, 0.06)) \
                * shading[i, 0]
            if ch == 0:
                # SE edge highlight at phase boundaries.
                gx = torch.zeros_like(mask[i, 0])
                gy = torch.zeros_like(mask[i, 0])
                gx[:, 1:] = (mask[i, 0][:, 1:] - mask[i, 0][:, :-1]).abs()
                gy[1:, :] = (mask[i, 0][1:, :] - mask[i, 0][:-1, :]).abs()
                edge = (gx + gy).clamp(max=1)
                img = img + float(_uniform(gen, device, 0.0, 0.15)) * edge
            if float(torch.rand((), generator=gen, device=device)) < 0.5:
                blurred = F.avg_pool2d(img[None, None], 5, stride=1,
                                       padding=2)[0, 0]
                mix = float(_uniform(gen, device, 0.2, 0.7))
                img = (1 - mix) * img + mix * blurred
            img = img + torch.randn(size, size, generator=gen,
                                    device=device) * noise_sd
            gamma = float(_uniform(gen, device, 0.7, 1.5))
            gain = float(_uniform(gen, device, 0.8, 1.25))
            offset = float(_uniform(gen, device, -0.06, 0.06))
            img = img.clamp(1e-4, 1) ** gamma * gain + offset
            imgs.append(img)
            if ch == 0:
                stats.append({"target_fraction": targets[i],
                              "se_contrast_intended": contrast})
            else:
                stats[i]["bse_contrast_intended"] = contrast
        channels.append(torch.stack(imgs)[:, None])
    se, bse = channels
    # Small SE/BSE misregistration (drift): roll BSE by a few pixels.
    dx = int(torch.randint(-3, 4, (), generator=gen, device=device))
    dy = int(torch.randint(-3, 4, (), generator=gen, device=device))
    if dx or dy:
        bse = torch.roll(bse, shifts=(dy, dx), dims=(2, 3))
    x = torch.cat([se, bse], dim=1)
    y = mask
    if size != cfg.img_size:
        x = F.interpolate(x, size=(cfg.img_size, cfg.img_size),
                          mode="bilinear", align_corners=False)
        y = (F.interpolate(y, size=(cfg.img_size, cfg.img_size),
                           mode="area") > 0.5).float()
    x = x.clamp(0, 1)
    x = torch.cat([x, x.mean(dim=1, keepdim=True)], dim=1)
    for i in range(batch):
        m = y[i, 0] > 0.5
        stats[i]["mask_fraction"] = float(m.float().mean())
        for ch, name in ((0, "se"), (1, "bse")):
            img = x[i, ch]
            stats[i][f"measured_{name}_diff"] = float(
                img[m].mean() - img[~m].mean()) if m.any() and (~m).any() \
                else float("nan")
    return x.float().contiguous(), y.float().contiguous(), stats


def synthetic_diagnostics(cfg: Config, device="cpu", n_samples=64,
                          seed=20261216):
    """Fixed-seed generator sanity check: fraction and contrast ranges.
    Synthetic accuracy is NOT evidence; this only proves the generator
    covers the intended harder regime (mostly 50-68% fractions,
    weak/reversed SE, informative BSE)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    all_stats = []
    remaining = n_samples
    while remaining > 0:
        b = min(8, remaining)
        _, _, stats = generate_synthetic_batch(b, cfg, gen, device)
        all_stats.extend(stats)
        remaining -= b
    frac = np.array([s["mask_fraction"] for s in all_stats])
    se_c = np.array([s["se_contrast_intended"] for s in all_stats])
    bse_c = np.array([s["bse_contrast_intended"] for s in all_stats])
    se_m = np.array([s["measured_se_diff"] for s in all_stats])
    bse_m = np.array([s["measured_bse_diff"] for s in all_stats])
    diag = {
        "n_samples": n_samples,
        "mask_fraction_min": float(frac.min()),
        "mask_fraction_max": float(frac.max()),
        "mask_fraction_mean": float(frac.mean()),
        "frac_ge_0.50_share": float((frac >= 0.50).mean()),
        "frac_ge_0.60_share": float((frac >= 0.60).mean()),
        "se_contrast_intended_min": float(se_c.min()),
        "se_contrast_intended_max": float(se_c.max()),
        "se_weak_le_0.09_share": float((se_c <= 0.09).mean()),
        "se_reversed_lt_0_share": float((se_c < 0).mean()),
        "bse_contrast_intended_min": float(bse_c.min()),
        "bse_contrast_intended_max": float(bse_c.max()),
        "measured_se_diff_min": float(se_m.min()),
        "measured_se_diff_max": float(se_m.max()),
        "measured_bse_diff_min": float(bse_m.min()),
        "measured_bse_diff_max": float(bse_m.max()),
    }
    print("Synthetic generator diagnostics (fixed seed, "
          f"{n_samples} samples):")
    for k, v in diag.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    return diag


def save_synthetic_panels(path, cfg: Config, device="cpu", seed=123):
    """Save example synthetic panels (mask / SE / BSE) as a PNG so the
    synthetic appearance can be eyeballed before trusting the run."""
    from PIL import Image, ImageDraw
    overrides = [
        {"target_fraction": 0.62, "se_contrast": 0.03,
         "bse_contrast": 0.28},
        {"target_fraction": 0.55, "se_contrast": -0.03,
         "bse_contrast": 0.30},
        {"target_fraction": 0.35, "se_contrast": 0.10,
         "bse_contrast": 0.26},
    ]
    gen = torch.Generator(device=device).manual_seed(seed)
    x, y, stats = generate_synthetic_batch(len(overrides), cfg, gen,
                                           device, overrides=overrides)
    x = x.cpu().numpy()
    y = y.cpu().numpy()
    tile = 320
    rows = []
    for i in range(len(overrides)):
        panels = []
        titles = [f"mask {stats[i]['mask_fraction']:.0%} carbide",
                  f"synthetic SE (contrast "
                  f"{stats[i]['se_contrast_intended']:.2f})",
                  f"synthetic BSE (contrast "
                  f"{stats[i]['bse_contrast_intended']:.2f})"]
        for title, arr in zip(titles, [y[i, 0], x[i, 0], x[i, 1]]):
            im = Image.fromarray(
                (np.clip(arr, 0, 1) * 255).astype(np.uint8)
            ).convert("RGB").resize((tile, tile))
            canvas = Image.new("RGB", (tile, tile + 24), "white")
            canvas.paste(im, (0, 24))
            ImageDraw.Draw(canvas).text((8, 6), title, fill="black")
            panels.append(canvas)
        row = Image.new("RGB", (tile * 3, tile + 24), "white")
        for j, p in enumerate(panels):
            row.paste(p, (j * tile, 0))
        rows.append(row)
    out = Image.new("RGB", (tile * 3, (tile + 24) * len(rows)), "white")
    for i, r in enumerate(rows):
        out.paste(r, (0, i * (tile + 24)))
    out.save(path)
    print(f"Wrote synthetic example panels to {path} "
          f"(stats: {stats})")
    return stats


# --------------------------------------------------------------------------
# Training / inference
# --------------------------------------------------------------------------

def _seg_loss(logits, y_full, cfg: Config):
    """Focal + Dice + fraction-L1 at the logits' resolution."""
    y = F.interpolate(y_full, size=logits.shape[-2:], mode="area")
    bce = F.binary_cross_entropy_with_logits(
        logits.float(), y, reduction="none")
    p_t = torch.exp(-bce)
    focal = ((1 - p_t) ** cfg.focal_gamma * bce).mean()
    p = torch.sigmoid(logits.float())
    inter = (p * y).sum(dim=(1, 2, 3))
    dice_loss = 1 - ((2 * inter + 1) /
                     (p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) + 1)
                     ).mean()
    frac_loss = (p.mean(dim=(1, 2, 3)) -
                 y_full.mean(dim=(1, 2, 3))).abs().mean()
    total = focal + dice_loss + cfg.fraction_loss_weight * frac_loss
    return total, 1 - dice_loss


def _interleaved_kinds(n_real, n_syn):
    """Evenly interleaved real/synthetic step kinds (R,R,S for 16/8)."""
    kinds = []
    total = n_real + n_syn
    for i in range(total):
        is_syn = ((i + 1) * n_syn // total) > (i * n_syn // total)
        kinds.append("synthetic" if is_syn else "real")
    assert kinds.count("real") == n_real
    assert kinds.count("synthetic") == n_syn
    return kinds


def _train_schedule(model, cfg: Config, device, sequence, get_batch):
    """One optimiser + warmup/cosine schedule over the whole mixed+finish
    sequence. sequence: list of (kind, epoch, phase_name); get_batch(kind)
    -> (x, y). On synthetic steps the encoder LR is zeroed (and its grads
    cleared) when cfg.syn_freeze_encoder, so synthetic data cannot move
    the pretrained muSAM features; real steps train it as in prior runs.
    Returns per-epoch history."""
    head_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and (n.startswith("sam_head") or
                                           n.startswith("fusion"))]
    unet_params = [p for p in model.unet.parameters() if p.requires_grad]
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": cfg.lr_head},
              {"params": unet_params, "lr": cfg.lr_unet}]
    enc_group = None
    if enc_params:
        enc_group = {"params": enc_params, "lr": cfg.lr_encoder}
        groups.append(enc_group)
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    base_lrs = [g["lr"] for g in groups]
    total_steps = len(sequence)
    warmup_steps = cfg.warmup_epochs * cfg.mixed_real_steps_per_epoch

    def lr_scale(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        t = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * t))

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history = []
    cur_epoch, cur_phase = None, None
    tot, dice_tot, n_in_epoch = 0.0, 0.0, 0

    def flush_epoch():
        if cur_epoch is None:
            return
        rec = {"phase": cur_phase, "epoch": cur_epoch,
               "train_loss": tot / max(n_in_epoch, 1),
               "train_dice": dice_tot / max(n_in_epoch, 1)}
        history.append(rec)
        total_epochs = cfg.mixed_epochs + cfg.finish_epochs
        if cur_epoch % 4 == 0 or cur_epoch == total_epochs - 1:
            print(f"    [{cur_phase}] epoch {cur_epoch:3d}/"
                  f"{total_epochs} loss {rec['train_loss']:.4f} "
                  f"train Dice {rec['train_dice']:.3f}", flush=True)

    model.train()
    for step, (kind, epoch, phase_name) in enumerate(sequence):
        if epoch != cur_epoch:
            flush_epoch()
            cur_epoch, cur_phase = epoch, phase_name
            tot, dice_tot, n_in_epoch = 0.0, 0.0, 0
        scale = lr_scale(step)
        for group, base in zip(opt.param_groups, base_lrs):
            group["lr"] = base * scale
        freeze_enc = (kind == "synthetic" and cfg.syn_freeze_encoder
                      and enc_group is not None)
        if freeze_enc:
            enc_group["lr"] = 0.0
        x, y = get_batch(kind)
        with torch.autocast("cuda", enabled=use_amp):
            out = model(x)
            loss_final, dice = _seg_loss(out["final"], y, cfg)
            loss_sam, _ = _seg_loss(out["sam"], y, cfg)
            loss_unet, _ = _seg_loss(out["unet"], y, cfg)
            loss = (loss_final + cfg.aux_sam_weight * loss_sam +
                    cfg.aux_unet_weight * loss_unet)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if freeze_enc:
            for prm in enc_params:
                prm.grad = None
        scaler.step(opt)
        scaler.update()
        tot += float(loss.detach())
        dice_tot += float(dice.detach())
        n_in_epoch += 1
    flush_epoch()
    return history


def train_fold(train_regions, cfg: Config, seed, device, checkpoint_path):
    """Final run: identical model/LRs/losses/augmentation to prior runs;
    schedule is 16 mixed epochs (16 real + 8 synthetic steps interleaved
    R,R,S per epoch) then 4 real-only finish epochs. Totals match
    synthetic_hybrid_gpu_v1 exactly (320 real + 128 synthetic steps)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    encoder = build_encoder(checkpoint_path, cfg, device)
    model = HybridModel(encoder, cfg).to(device)
    print(f"    params: total {count_params(model):,}, trainable "
          f"{count_params(model, trainable_only=True):,} "
          f"(muSAM last {cfg.unfreeze_blocks} blocks + neck + SAM head + "
          f"U-Net base {cfg.unet_base} + fusion)")
    syn_gen = torch.Generator(device=device).manual_seed(
        1000003 * (seed + 1))
    xs = [torch.from_numpy(r["x"]) for r in train_regions]
    ys = [torch.from_numpy(r["y"][None]) for r in train_regions]

    def get_batch(kind):
        if kind == "synthetic":
            x, y, _ = generate_synthetic_batch(cfg.batch, cfg, syn_gen,
                                               device)
            return x, y
        idx = [int(rng.integers(len(xs))) for _ in range(cfg.batch)]
        x = torch.stack([xs[i] for i in idx])
        y = torch.stack([ys[i] for i in idx])
        x, y = augment_batch(x, y, gen, cfg.img_size)
        return (x.to(device, non_blocking=True),
                y.to(device, non_blocking=True))

    sequence = []
    kinds = _interleaved_kinds(cfg.mixed_real_steps_per_epoch,
                               cfg.mixed_syn_steps_per_epoch)
    for epoch in range(cfg.mixed_epochs):
        sequence += [(kind, epoch, "mixed") for kind in kinds]
    for j in range(cfg.finish_epochs):
        sequence += [("real", cfg.mixed_epochs + j, "real-finish")] * \
            cfg.finish_steps_per_epoch
    n_real = sum(1 for k, _, _ in sequence if k == "real")
    n_syn = sum(1 for k, _, _ in sequence if k == "synthetic")
    print(f"    schedule: {cfg.mixed_epochs} mixed epochs "
          f"({cfg.mixed_real_steps_per_epoch} real + "
          f"{cfg.mixed_syn_steps_per_epoch} synthetic steps, R,R,S) + "
          f"{cfg.finish_epochs} real-only finish epochs = {n_real} real "
          f"steps ({n_real * cfg.batch:,} real images) + {n_syn} "
          f"synthetic steps ({n_syn * cfg.batch:,} synthetic images); "
          f"encoder LR=0 on synthetic steps: {cfg.syn_freeze_encoder}",
          flush=True)
    history = _train_schedule(model, cfg, device, sequence, get_batch)
    return model, history


def _apply_d4(arr, k, flip):
    """Rotate by k*90 degrees (last two axes), then optional flip."""
    out = np.rot90(arr, k, axes=(-2, -1)) if k else arr
    if flip:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)


def _inverse_d4(arr, k, flip):
    """Exact inverse of _apply_d4."""
    out = np.flip(arr, axis=-1) if flip else arr
    if k:
        out = np.rot90(out, -k, axes=(-2, -1))
    return np.ascontiguousarray(out)


def tta_inverse_check(seed=0):
    """Unit check: every D4 transform inverts exactly (rectangular array,
    so axis swaps cannot hide). Returns True; raises on failure."""
    rng = np.random.default_rng(seed)
    arr = rng.random((3, 37, 53)).astype(np.float32)
    for k in range(4):
        for flip in (False, True):
            back = _inverse_d4(_apply_d4(arr, k, flip), k, flip)
            assert back.shape == arr.shape, (k, flip, back.shape)
            assert np.array_equal(back, arr), (k, flip)
    print("TTA inverse-transform check: all 8 D4 transforms invert "
          "exactly (rectangular 37x53 test array).")
    return True


@torch.no_grad()
def predict_region(model, x_np, device, cfg: Config):
    """Full-region probability maps {final, sam, unet} with D4 TTA
    (4 rotations x optional flip = 8 transforms, inverse-transformed
    before averaging); flip-only if cfg.rotation_tta is False."""
    model.eval()
    if not cfg.tta:
        transforms = [(0, False)]
    elif cfg.rotation_tta:
        transforms = [(k, flip) for k in range(4)
                      for flip in (False, True)]
    else:
        transforms = [(0, False), (0, True), (2, False), (2, True)]
    acc = {"final": [], "sam": [], "unet": []}
    use_amp = device == "cuda"
    for k, flip in transforms:
        xf = _apply_d4(x_np, k, flip)
        xt = torch.from_numpy(np.ascontiguousarray(xf)[None]).to(device)
        with torch.autocast("cuda", enabled=use_amp):
            out = model(xt)
        for key in acc:
            logits = F.interpolate(out[key].float(),
                                   size=xf.shape[-2:],
                                   mode="bilinear", align_corners=False)
            p = torch.sigmoid(logits)[0, 0].cpu().numpy()
            acc[key].append(_inverse_d4(p, k, flip))
    return {k: np.mean(v, axis=0) for k, v in acc.items()}


# --------------------------------------------------------------------------
# Uncertainty / calibrated acceptance (same protocol as prior experiments)
# --------------------------------------------------------------------------

def spearman(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


def loso_calibrated_acceptance(df, score_col, tolerance=0.05,
                               error_col="final_error_pp"):
    """2-bin (median split) expected-error calibration, fitted per fold on
    the other specimens' out-of-fold errors only."""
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


# --------------------------------------------------------------------------
# Full experiment
# --------------------------------------------------------------------------

def _config_fingerprint(cfg: Config, checkpoint_info):
    payload = {"config": asdict(cfg),
               "checkpoint_name": (checkpoint_info or {}).get("name"),
               "is_musam": bool((checkpoint_info or {}).get("is_musam")),
               "checkpoint_sha256": (checkpoint_info or {}).get("sha256")}
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def _partial_paths(resume_dir, label, held, seed):
    stem = f"partial_{label}_{held}_seed{seed}"
    return (Path(resume_dir) / f"{stem}.csv",
            Path(resume_dir) / f"{stem}_probs.npz")


def _save_partial(resume_dir, label, held, seed, rows, probs_by_region):
    """Atomically save one fold-seed's rows CSV + probability maps NPZ."""
    resume_dir = Path(resume_dir)
    resume_dir.mkdir(parents=True, exist_ok=True)
    csv_path, npz_path = _partial_paths(resume_dir, label, held, seed)
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    pd.DataFrame(rows).to_csv(tmp_csv, index=False)
    tmp_csv.replace(csv_path)
    arrays = {f"{region}__{key}": np.asarray(val, dtype=np.float16)
              for region, probs in probs_by_region.items()
              for key, val in probs.items()}
    tmp_npz = npz_path.with_suffix(".npz.tmp")
    with open(tmp_npz, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    tmp_npz.replace(npz_path)
    print(f"    Saved resume partials: {csv_path.name} + "
          f"{npz_path.name} (download these before a runtime reset; "
          f"re-upload into outputs/partials/ to resume elsewhere)",
          flush=True)
    return csv_path, npz_path


def _load_partial(resume_dir, label, held, seed, expected_regions,
                  fingerprint):
    """Load a fold-seed partial if present and fingerprint-valid.
    Returns (rows, probs_by_region) or None (with a loud reason)."""
    if resume_dir is None:
        return None
    csv_path, npz_path = _partial_paths(resume_dir, label, held, seed)
    if not (csv_path.exists() and npz_path.exists()):
        return None
    try:
        df = pd.read_csv(csv_path)
        if set(df.region) != set(expected_regions):
            print(f"    Partial {csv_path.name} ignored: regions "
                  f"{sorted(df.region)} != {sorted(expected_regions)}")
            return None
        if not (df.config_fingerprint.astype(str) == fingerprint).all():
            print(f"    Partial {csv_path.name} ignored: config "
                  f"fingerprint mismatch (different config/checkpoint)")
            return None
        probs = {}
        with np.load(npz_path) as z:
            for region in expected_regions:
                probs[region] = {}
                for key in ("final", "sam", "unet"):
                    arr = z[f"{region}__{key}"]
                    assert arr.ndim == 2 and np.isfinite(arr).all()
                    probs[region][key] = arr.astype(np.float16)
        return df.to_dict("records"), probs
    except Exception as exc:
        print(f"    Partial {csv_path.name} ignored: unreadable ({exc})")
        return None


def _build_ensemble(regions, folds, seeds, prob_store, classical_rows,
                    unet_rows, sam_rows, hybrid_rows, synth_rows):
    ens_rows = []
    for r in regions:
        if r["specimen"] not in folds:
            continue
        per_seed = [prob_store[(r["region"], sd)] for sd in seeds
                    if (r["region"], sd) in prob_store]
        if not per_seed:
            continue
        p_ens = {k: np.mean([ps[k].astype(np.float32)
                             for ps in per_seed], axis=0)
                 for k in ("final", "sam", "unet")}
        m = _region_metrics(p_ens["final"], r["y"])
        m_sam = _region_metrics(p_ens["sam"], r["y"])
        m_unet = _region_metrics(p_ens["unet"], r["y"])
        crow = classical_rows.get(r["region"], {})
        urow = unet_rows.get(r["region"], {})
        srow = sam_rows.get(r["region"], {})
        hrow = (hybrid_rows or {}).get(r["region"], {})
        yrow = (synth_rows or {}).get(r["region"], {})
        tf = r["true_fraction"]
        seed_fracs = [float(ps["final"].mean()) for ps in per_seed]
        ens_rows.append({
            "specimen": r["specimen"], "region": r["region"],
            "true_fraction": tf,
            "final_soft_fraction": m["soft_fraction"],
            "final_hard_fraction": m["hard_fraction"],
            "final_error_pp": abs(m["soft_fraction"] - tf) * 100,
            "final_hard_error_pp": abs(m["hard_fraction"] - tf) * 100,
            "sam_branch_soft_fraction": m_sam["soft_fraction"],
            "sam_branch_error_pp": abs(m_sam["soft_fraction"] - tf) * 100,
            "unet_branch_soft_fraction": m_unet["soft_fraction"],
            "unet_branch_error_pp":
                abs(m_unet["soft_fraction"] - tf) * 100,
            "branch_disagreement_frac":
                abs(m_sam["soft_fraction"] - m_unet["soft_fraction"]),
            "branch_prob_mae":
                float(np.abs(p_ens["sam"] - p_ens["unet"]).mean()),
            "seed_fraction_sd_pp": float(np.std(seed_fracs) * 100),
            "seed_prob_std": float(np.mean(np.std(
                [ps["final"].astype(np.float32) for ps in per_seed],
                axis=0))),
            "iou": m["iou"], "dice": m["dice"],
            "entropy": m["entropy"], "ambiguous_mass": m["ambiguous_mass"],
            "classical_se_fraction": crow.get("se_low_multiotsu", np.nan),
            "classical_error_pp": crow.get("se_error_pp", np.nan),
            "classical_disagreement": crow.get("disagreement", np.nan),
            "synth_ref_soft_fraction":
                yrow.get("synth_soft_fraction", np.nan),
            "synth_ref_error_pp": yrow.get("synth_error_pp", np.nan),
            "hybrid_ref_soft_fraction":
                hrow.get("hybrid_soft_fraction", np.nan),
            "hybrid_ref_error_pp": hrow.get("hybrid_error_pp", np.nan),
            "sam_ref_soft_fraction": srow.get("sam_soft_fraction", np.nan),
            "sam_ref_error_pp": srow.get("sam_error_pp", np.nan),
            "unet_ref_soft_fraction": urow.get("ai_soft_fraction", np.nan),
            "unet_ref_error_pp": urow.get("ai_error_pp", np.nan),
        })
    ens = pd.DataFrame(ens_rows)
    if len(ens):
        ens["final_minus_classical_frac"] = (
            ens.final_soft_fraction - ens.classical_se_fraction).abs()
        ens["final_minus_synth_ref_frac"] = (
            ens.final_soft_fraction - ens.synth_ref_soft_fraction).abs()
        ens["final_minus_hybrid_ref_frac"] = (
            ens.final_soft_fraction - ens.hybrid_ref_soft_fraction).abs()
        ens["final_minus_sam_ref_frac"] = (
            ens.final_soft_fraction - ens.sam_ref_soft_fraction).abs()
    return ens


def run_experiment(regions, classical_rows, unet_rows, sam_rows,
                   cfg: Config, device, checkpoint_path,
                   checkpoint_info=None, hybrid_rows=None,
                   synth_rows=None, resume_dir=None):
    """LOSO final mixed-synthetic hybrid experiment with per-fold-seed
    resume partials. Returns (per_seed_df, ensemble_df, summary_dict)."""
    specimens = sorted({r["specimen"] for r in regions})
    folds = list(cfg.folds) if cfg.folds else specimens
    fingerprint = _config_fingerprint(cfg, checkpoint_info)
    is_musam = bool(checkpoint_info and checkpoint_info.get("is_musam"))
    print(f"Config: {asdict(cfg)}")
    print(f"Device: {device} | regions: {len(regions)} | "
          f"specimens: {specimens} | folds: {folds}")
    print(f"Checkpoint: {checkpoint_info}")
    print(f"Config fingerprint: {fingerprint} | resume_dir: {resume_dir}")
    print(f"Imaging cost: {IMAGING_COST} us*Mpx (SE-low + BSE-low, "
          f"same as classical/U-Net/SAM/hybrid/synthetic-hybrid)")
    syn_diag = synthetic_diagnostics(cfg, device=device)

    rows, prob_store = [], {}
    resumed = trained = 0
    t_start = time.time()
    for held in folds:
        train_r = [r for r in regions if r["specimen"] != held]
        test_r = [r for r in regions if r["specimen"] == held]
        for seed in cfg.seeds:
            expected = [r["region"] for r in test_r]
            loaded = _load_partial(resume_dir, cfg.label, held, seed,
                                   expected, fingerprint)
            if loaded is not None:
                fold_rows, probs_by_region = loaded
                rows.extend(fold_rows)
                for region, probs in probs_by_region.items():
                    prob_store[(region, seed)] = probs
                resumed += 1
                print(f"\nRESUMED fold held-out={held} seed={seed} from "
                      f"partials -- training skipped "
                      f"({resumed} resumed so far)", flush=True)
                continue
            print(f"\nFold held-out={held} seed={seed} "
                  f"(train {len(train_r)} regions, "
                  f"{cfg.images_per_fold_seed():,} real + "
                  f"{cfg.synthetic_images_per_fold_seed():,} synthetic "
                  f"images)", flush=True)
            t0 = time.time()
            model, hist = train_fold(train_r, cfg, seed, device,
                                     checkpoint_path)
            train_s = time.time() - t0
            fold_rows, probs_by_region = [], {}
            for r in test_r:
                probs = predict_region(model, r["x"], device, cfg)
                probs_by_region[r["region"]] = {
                    k: v.astype(np.float16) for k, v in probs.items()}
                prob_store[(r["region"], seed)] = \
                    probs_by_region[r["region"]]
                m = _region_metrics(probs["final"], r["y"])
                m_sam = _region_metrics(probs["sam"], r["y"])
                m_unet = _region_metrics(probs["unet"], r["y"])
                crow = classical_rows.get(r["region"], {})
                urow = unet_rows.get(r["region"], {})
                srow = sam_rows.get(r["region"], {})
                hrow = (hybrid_rows or {}).get(r["region"], {})
                yrow = (synth_rows or {}).get(r["region"], {})
                tf = r["true_fraction"]
                row = {
                    "specimen": held, "region": r["region"], "seed": seed,
                    "true_fraction": tf,
                    "final_soft_fraction": m["soft_fraction"],
                    "final_hard_fraction": m["hard_fraction"],
                    "final_error_pp": abs(m["soft_fraction"] - tf) * 100,
                    "final_hard_error_pp":
                        abs(m["hard_fraction"] - tf) * 100,
                    "sam_branch_soft_fraction": m_sam["soft_fraction"],
                    "sam_branch_error_pp":
                        abs(m_sam["soft_fraction"] - tf) * 100,
                    "unet_branch_soft_fraction": m_unet["soft_fraction"],
                    "unet_branch_error_pp":
                        abs(m_unet["soft_fraction"] - tf) * 100,
                    "branch_disagreement_frac":
                        abs(m_sam["soft_fraction"] -
                            m_unet["soft_fraction"]),
                    "iou": m["iou"], "dice": m["dice"],
                    "entropy": m["entropy"],
                    "ambiguous_mass": m["ambiguous_mass"],
                    "synth_ref_error_pp":
                        yrow.get("synth_error_pp", np.nan),
                    "hybrid_ref_error_pp":
                        hrow.get("hybrid_error_pp", np.nan),
                    "sam_ref_error_pp": srow.get("sam_error_pp", np.nan),
                    "unet_ref_error_pp": urow.get("ai_error_pp", np.nan),
                    "classical_error_pp": crow.get("se_error_pp", np.nan),
                    "train_seconds": round(train_s, 1),
                    "final_train_dice": hist[-1]["train_dice"],
                    "label": cfg.label, "is_musam": is_musam,
                    "config_fingerprint": fingerprint,
                }
                fold_rows.append(row)
                print(f"  {r['region']}: true {tf:.3f} "
                      f"final soft {m['soft_fraction']:.3f} "
                      f"(err {row['final_error_pp']:.2f}pp) "
                      f"SAM-branch err {row['sam_branch_error_pp']:.2f}pp "
                      f"U-Net-branch err "
                      f"{row['unet_branch_error_pp']:.2f}pp "
                      f"synth-ref err {row['synth_ref_error_pp']:.2f}pp "
                      f"IoU {m['iou']:.3f}", flush=True)
            rows.extend(fold_rows)
            trained += 1
            if resume_dir is not None:
                _save_partial(resume_dir, cfg.label, held, seed,
                              fold_rows, probs_by_region)
                combined = (Path(resume_dir) /
                            f"results_{cfg.label}_partial_per_region.csv")
                pd.DataFrame(rows).to_csv(combined, index=False)
                print(f"    Combined partial rows so far: {combined} "
                      f"({len(rows)} rows, {trained} trained + "
                      f"{resumed} resumed fold-seeds)", flush=True)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
    total_s = time.time() - t_start
    df = pd.DataFrame(rows)
    ens = _build_ensemble(regions, folds, cfg.seeds, prob_store,
                          classical_rows, unet_rows, sam_rows,
                          hybrid_rows, synth_rows)
    subset_seeds = tuple(sd for sd in (0, 1) if sd in cfg.seeds)
    subset_ens = None
    if len(cfg.seeds) > 2 and len(subset_seeds) == 2:
        subset_ens = _build_ensemble(regions, folds, subset_seeds,
                                     prob_store, classical_rows,
                                     unet_rows, sam_rows, hybrid_rows,
                                     synth_rows)
    summary = summarise(df, ens, cfg, total_s, checkpoint_info,
                        syn_diag=syn_diag, subset_ens=subset_ens,
                        resumed_fold_seeds=resumed,
                        trained_fold_seeds=trained)
    return df, ens, summary


def summarise(df, ens, cfg: Config, total_s, checkpoint_info=None,
              syn_diag=None, subset_ens=None, resumed_fold_seeds=0,
              trained_fold_seeds=0):
    """Print + return the honest comparison vs synthetic-pretrained
    hybrid (5.07), hybrid (5.11), muSAM (5.40), U-Net (6.18),
    classical (7.54)."""
    is_musam = bool(checkpoint_info and checkpoint_info.get("is_musam"))
    if cfg.stub_encoder:
        model_name = "STUB final mixed-synthetic (smoke only, not a result)"
    elif is_musam:
        model_name = "Final mixed-synthetic hybrid U-Net+muSAM"
    else:
        model_name = ("Final mixed-synthetic hybrid U-Net+SAM "
                      "(vanilla fallback)")
    print(f"\n{'=' * 72}")
    print(f"FINAL MIXED-SYNTHETIC HYBRID U-NET + SAM/muSAM EXPERIMENT "
          f"({cfg.label}) -- total {total_s:.0f}s "
          f"({trained_fold_seeds} trained + {resumed_fold_seeds} resumed "
          f"fold-seeds)")
    print(f"Checkpoint: {checkpoint_info}")
    print(f"{'=' * 72}")
    per_seed = {}
    for seed, sdf in df.groupby("seed"):
        per_seed[int(seed)] = {
            "mae_pp": float(sdf.final_error_pp.mean()),
            "macro_mae_pp": float(sdf.groupby("specimen")
                                  .final_error_pp.mean().mean()),
            "within_5pp": int((sdf.final_error_pp <= 5).sum()),
            "per_specimen_pp": {k: float(v) for k, v in
                                sdf.groupby("specimen")
                                .final_error_pp.mean().items()},
            "sam_branch_mae_pp": float(sdf.sam_branch_error_pp.mean()),
            "unet_branch_mae_pp": float(sdf.unet_branch_error_pp.mean()),
        }
        print(f"Seed {seed}: {model_name} soft MAE "
              f"{per_seed[int(seed)]['mae_pp']:.2f}pp "
              f"within5 {per_seed[int(seed)]['within_5pp']}/{len(sdf)} "
              f"(aux SAM-branch "
              f"{per_seed[int(seed)]['sam_branch_mae_pp']:.2f}pp, "
              f"aux U-Net-branch "
              f"{per_seed[int(seed)]['unet_branch_mae_pp']:.2f}pp)")
    ens_mae = float(ens.final_error_pp.mean())
    ens_macro = float(ens.groupby("specimen").final_error_pp.mean().mean())
    ens_within = int((ens.final_error_pp <= 5).sum())
    worst = ens.loc[ens.final_error_pp.idxmax()]
    print(f"\nPRIMARY (predeclared): final {len(cfg.seeds)}-seed ensemble "
          f"soft MAE {ens_mae:.2f}pp (specimen-macro {ens_macro:.2f}pp), "
          f"within5 {ens_within}/{len(ens)}, "
          f"worst {worst.final_error_pp:.2f}pp ({worst.region})")
    subset = None
    if subset_ens is not None and len(subset_ens):
        sub_worst = subset_ens.loc[subset_ens.final_error_pp.idxmax()]
        subset = {
            "seeds": [0, 1],
            "mae_pp": float(subset_ens.final_error_pp.mean()),
            "macro_mae_pp": float(subset_ens.groupby("specimen")
                                  .final_error_pp.mean().mean()),
            "within_5pp": int((subset_ens.final_error_pp <= 5).sum()),
            "per_specimen_pp": {k: float(v) for k, v in
                                subset_ens.groupby("specimen")
                                .final_error_pp.mean().items()},
            "worst_region": str(sub_worst.region),
            "worst_error_pp": float(sub_worst.final_error_pp),
        }
        print(f"Seeds-(0,1) subset ensemble (comparability with 2-seed "
              f"runs): soft MAE {subset['mae_pp']:.2f}pp, within5 "
              f"{subset['within_5pp']}/{len(subset_ens)}, per-specimen "
              f"{ {k: round(v, 2) for k, v in subset['per_specimen_pp'].items()} }")
    print(f"References: synthetic-pretrained hybrid "
          f"{SYNTHETIC_HYBRID_ENSEMBLE_MAE_PP:.2f}pp within5 7/12 | "
          f"hybrid {HYBRID_ENSEMBLE_MAE_PP:.2f}pp within5 7/12 | "
          f"standalone muSAM {SAM_ENSEMBLE_MAE_PP:.2f}pp within5 7/12 | "
          f"bigger U-Net {UNET_ENSEMBLE_MAE_PP:.2f}pp within5 6/12 | "
          f"classical v2 {CLASSICAL_MAE_PP:.2f}pp within5 6/12 | "
          f"cost {IMAGING_COST} us*Mpx for all")
    print(f"Auxiliary branch ensembles (same joint training, NOT the "
          f"standalone runs): SAM-branch "
          f"{ens.sam_branch_error_pp.mean():.2f}pp, U-Net-branch "
          f"{ens.unet_branch_error_pp.mean():.2f}pp")
    per_spec = {k: float(v) for k, v in
                ens.groupby("specimen").final_error_pp.mean().items()}
    table = pd.DataFrame({
        "Final ensemble MAE pp": per_spec,
        "Synth-hybrid ensemble MAE pp": SYNTHETIC_HYBRID_PER_SPECIMEN_PP,
        "Hybrid ensemble MAE pp": HYBRID_PER_SPECIMEN_PP,
        "Standalone muSAM MAE pp": SAM_PER_SPECIMEN_PP,
        "U-Net ensemble MAE pp": UNET_PER_SPECIMEN_PP,
        "Classical v2 MAE pp": CLASSICAL_PER_SPECIMEN_PP,
    }).round(2)
    print("\nPer-specimen MAE (AsCast is the weak specimen; the final "
          "run must improve it):")
    print(table.to_string())
    wins = {}
    for name, col in [("synthetic_hybrid", "synth_ref_error_pp"),
                      ("hybrid", "hybrid_ref_error_pp"),
                      ("sam", "sam_ref_error_pp"),
                      ("unet", "unet_ref_error_pp"),
                      ("classical", "classical_error_pp")]:
        wins[name] = int((ens.final_error_pp < ens[col]).sum())
    print(f"Head-to-head region wins: vs synthetic-hybrid "
          f"{wins['synthetic_hybrid']}/{len(ens)}, vs hybrid "
          f"{wins['hybrid']}/{len(ens)}, vs standalone muSAM "
          f"{wins['sam']}/{len(ens)}, vs U-Net {wins['unet']}/{len(ens)}, "
          f"vs classical {wins['classical']}/{len(ens)}")
    collapse = {sp: v for sp, v in per_spec.items()
                if v > 15 or
                v > SYNTHETIC_HYBRID_PER_SPECIMEN_PP.get(sp, 0) + 5}
    beat_synth = ens_mae < SYNTHETIC_HYBRID_ENSEMBLE_MAE_PP
    ascast_improved = per_spec.get("AsCast", float("inf")) < \
        SYNTHETIC_HYBRID_PER_SPECIMEN_PP["AsCast"]
    beat_hybrid = ens_mae < HYBRID_ENSEMBLE_MAE_PP
    beat_sam = ens_mae < SAM_ENSEMBLE_MAE_PP
    beat_unet = ens_mae < UNET_ENSEMBLE_MAE_PP
    beat_classical = ens_mae < CLASSICAL_MAE_PP
    success = bool(beat_synth and ascast_improved and not collapse)
    print(f"\nVERDICT: {model_name} ensemble "
          f"{'BEAT' if beat_synth else 'did NOT beat'} "
          f"synthetic-pretrained hybrid "
          f"({ens_mae:.2f}pp vs "
          f"{SYNTHETIC_HYBRID_ENSEMBLE_MAE_PP:.2f}pp); "
          f"AsCast {'improved' if ascast_improved else 'did NOT improve'} "
          f"({per_spec.get('AsCast', float('nan')):.2f}pp vs "
          f"synthetic-hybrid "
          f"{SYNTHETIC_HYBRID_PER_SPECIMEN_PP['AsCast']:.2f}pp); "
          f"{'beat' if beat_hybrid else 'did not beat'} hybrid "
          f"({HYBRID_ENSEMBLE_MAE_PP:.2f}pp); "
          f"{'beat' if beat_sam else 'did not beat'} standalone muSAM "
          f"({SAM_ENSEMBLE_MAE_PP:.2f}pp); "
          f"{'beat' if beat_unet else 'did not beat'} U-Net "
          f"({UNET_ENSEMBLE_MAE_PP:.2f}pp); "
          f"{'beat' if beat_classical else 'did not beat'} classical "
          f"({CLASSICAL_MAE_PP:.2f}pp). "
          f"Specimen collapse: {collapse if collapse else 'none'}. "
          f"Predeclared success (beat 5.07 AND AsCast improved AND "
          f"no collapse): {'YES' if success else 'NO'}.")
    print("Reminder: exploratory follow-up on the same 12 regions; "
          "a win still carries selection bias for the method choice, "
          "and muSAM EM weights are organelle-derived, not materials. "
          "Changes vs synthetic_hybrid_gpu_v1: 4 seeds, mixed "
          "synthetic+real schedule (same total steps), harder synthetic "
          "distribution, D4 rotation+flip TTA. Synthetic accuracy "
          "itself is not evidence.")

    print("\nUncertainty Spearman vs final ensemble fraction error:")
    unc = {}
    for col in ["entropy", "ambiguous_mass", "seed_prob_std",
                "seed_fraction_sd_pp", "branch_disagreement_frac",
                "branch_prob_mae", "final_minus_classical_frac",
                "final_minus_synth_ref_frac",
                "final_minus_hybrid_ref_frac",
                "final_minus_sam_ref_frac", "classical_disagreement"]:
        rho = spearman(ens[col], ens.final_error_pp)
        unc[col] = rho
        print(f"  {col}: {rho:.2f}")
    print("\nLOSO calibrated acceptance @5pp (calibration fitted on other "
          "specimens' out-of-fold errors only):")
    cal = {}
    for col in ["entropy", "ambiguous_mass", "seed_prob_std",
                "branch_disagreement_frac"]:
        res = loso_calibrated_acceptance(ens, col)
        cal[col] = {k: v for k, v in res.items() if k != "detail"}
        print(f"  {col}: coverage {res['coverage']:.2f} "
              f"({res['n_accepted']}/{res['n_regions']}), accepted MAE "
              f"{res['mae_pp_accepted']:.2f}pp, wrong-stop "
              f"{res['wrong_stop_rate']}")
    print("References: synthetic-hybrid ambiguous-mass coverage 0.83 "
          "(10/12), accepted MAE 5.24pp, wrong-stop 0.40; hybrid "
          "entropy coverage 0.83 (10/12), accepted MAE 5.45pp, "
          "wrong-stop 0.40; classical policy v2 coverage 0.08 (1/12), "
          "accepted MAE 3.19pp, wrong-stop 0.00. Stopping is not "
          "solved unless wrong-stop falls without coverage collapsing.")

    return {
        "label": cfg.label,
        "config": asdict(cfg),
        "checkpoint": checkpoint_info,
        "is_musam": is_musam,
        "imaging_cost_us_mpx": IMAGING_COST,
        "total_seconds": round(total_s, 1),
        "trained_fold_seeds": trained_fold_seeds,
        "resumed_fold_seeds": resumed_fold_seeds,
        "primary_ensemble_mae_pp": ens_mae,
        "ensemble_macro_mae_pp": ens_macro,
        "ensemble_within_5pp": ens_within,
        "ensemble_hard_mae_pp": float(ens.final_hard_error_pp.mean()),
        "worst_region": str(worst.region),
        "worst_error_pp": float(worst.final_error_pp),
        "per_seed": per_seed,
        "two_seed_subset": subset,
        "per_specimen_ensemble_pp": per_spec,
        "aux_sam_branch_ensemble_mae_pp":
            float(ens.sam_branch_error_pp.mean()),
        "aux_unet_branch_ensemble_mae_pp":
            float(ens.unet_branch_error_pp.mean()),
        "synthetic_hybrid_ensemble_mae_pp":
            SYNTHETIC_HYBRID_ENSEMBLE_MAE_PP,
        "hybrid_ensemble_mae_pp": HYBRID_ENSEMBLE_MAE_PP,
        "sam_ensemble_mae_pp": SAM_ENSEMBLE_MAE_PP,
        "unet_ensemble_mae_pp": UNET_ENSEMBLE_MAE_PP,
        "classical_mae_pp": CLASSICAL_MAE_PP,
        "beat_synthetic_hybrid": bool(beat_synth),
        "ascast_improved_vs_synthetic_hybrid": bool(ascast_improved),
        "beat_hybrid": bool(beat_hybrid),
        "beat_sam": bool(beat_sam),
        "beat_unet": bool(beat_unet),
        "beat_classical": bool(beat_classical),
        "specimen_collapse": collapse,
        "predeclared_success": success,
        "head_to_head_wins_vs_synthetic_hybrid": wins["synthetic_hybrid"],
        "head_to_head_wins_vs_hybrid": wins["hybrid"],
        "head_to_head_wins_vs_sam": wins["sam"],
        "head_to_head_wins_vs_unet": wins["unet"],
        "head_to_head_wins_vs_classical": wins["classical"],
        "uncertainty_spearman": unc,
        "loso_calibrated_acceptance": cal,
        "synthetic_diagnostics": syn_diag,
        "mean_iou": float(ens.iou.mean()),
        "mean_dice": float(ens.dice.mean()),
    }
