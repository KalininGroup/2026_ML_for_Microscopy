"""Phase 4 model loading / CPU inference / memory test. One model per process. Input: a synthetic DEVELOPMENT image (seed 0, mid level).
No segmentation is scored; only load success, time, peak RSS and errors are recorded. Aborts (without running) if MemAvailable is below the guard.
Usage: python scripts/model_resource_test.py dinov2|sam2 <size_px> <out_json>   (out_json must not exist)
"""
import json, resource, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODELS = Path.home() / "models" / "grainfuse"
GUARD_MB = {"dinov2": 900, "sam2": 1800}


def mem_available_mb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"):
            return int(l.split()[1]) // 1024


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def image_rgb(size):
    from src.synthetic import benchmark as B
    from scipy.ndimage import zoom
    d = B.generate(0, 32, "mid")                                    # development seed, synthetic
    x = d["forward"]; lo, hi = np.percentile(x, [0.5, 99.5])
    u = (np.clip((x - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    u = np.clip(zoom(u.astype(float), size / 256, order=1), 0, 255).astype(np.uint8)
    return np.stack([u] * 3, -1)


def main(model, size, out):
    import torch
    torch.set_num_threads(8)
    rec = dict(model=model, input_px=size, torch=torch.__version__, threads=torch.get_num_threads(), mem_available_before_mb=mem_available_mb())
    load_only = size == 0                                           # size 0: load the checkpoint but run no inference
    guard = 700 if load_only else GUARD_MB[model]
    rec["load_only"] = load_only
    if rec["mem_available_before_mb"] < guard:
        rec.update(status="NOT_RUN", reason=f"MemAvailable {rec['mem_available_before_mb']} MB < guard {guard} MB")
        Path(out).write_text(json.dumps(rec, indent=1)); print(rec); return
    rec["rss_after_import_mb"] = rss_mb()
    try:
        img = image_rgb(size or 256)
        t0 = time.time()
        if model == "dinov2":
            sys.path.insert(0, str(MODELS / "src" / "dinov2"))
            from dinov2.models import vision_transformer as vits
            net = vits.vit_small(patch_size=14, img_size=518, init_values=1.0, block_chunks=0)
            sd = torch.load(MODELS / "weights" / "dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True)
            rec["load_state_dict"] = str(net.load_state_dict(sd, strict=False))
            net.eval()
            rec["load_time_s"] = time.time() - t0; rec["rss_after_load_mb"] = rss_mb()
            mean = np.array([0.485, 0.456, 0.406]); std = np.array([0.229, 0.224, 0.225])
            x = torch.from_numpy(((img / 255.0 - mean) / std).transpose(2, 0, 1)[None]).float()
            with torch.inference_mode():
                t1 = time.time(); f = net.forward_features(x)["x_norm_patchtokens"]; rec["first_inference_s"] = time.time() - t1
                t1 = time.time(); f = net.forward_features(x)["x_norm_patchtokens"]; rec["second_inference_s"] = time.time() - t1
            rec["feature_shape"] = list(f.shape); rec["finite"] = bool(torch.isfinite(f).all())
        else:
            from sam2.build_sam import build_sam2
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            net = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", str(MODELS / "weights" / "sam2.1_hiera_tiny.pt"), device="cpu")
            rec["load_time_s"] = time.time() - t0; rec["rss_after_load_mb"] = rss_mb()
            if load_only:
                rec["status"] = "OK_LOAD_ONLY"; rec["peak_rss_mb"] = rss_mb(); rec["mem_available_after_mb"] = mem_available_mb()
                Path(out).write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1)); return
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            pred = SAM2ImagePredictor(net)
            with torch.inference_mode():
                t1 = time.time(); pred.set_image(img); rec["image_encoder_s"] = time.time() - t1; rec["rss_after_encode_mb"] = rss_mb()
                t1 = time.time(); m, s, _ = pred.predict(point_coords=np.array([[size // 2, size // 2]]), point_labels=np.array([1]), multimask_output=False)
                rec["single_point_decode_s"] = time.time() - t1
            rec["mask_shape"] = list(m.shape); rec["mask_fraction"] = float(m.mean())
        rec["status"] = "OK"
    except Exception as e:  # recorded, not hidden
        rec.update(status="FAILED", error=f"{type(e).__name__}: {e}")
    rec["peak_rss_mb"] = rss_mb(); rec["mem_available_after_mb"] = mem_available_mb()
    Path(out).write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
