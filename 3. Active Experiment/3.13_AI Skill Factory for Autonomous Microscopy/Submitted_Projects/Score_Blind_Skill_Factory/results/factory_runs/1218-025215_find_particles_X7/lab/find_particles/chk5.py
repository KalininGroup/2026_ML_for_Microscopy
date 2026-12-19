import json
J = json.load(open("results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/exp101_s487.json"))
i = J["info"]
for k in ("ok", "error", "clip_fraction", "clip_retries", "exposure_s", "frames_per_tile", "counts_per_px_per_tile",
          "n_images", "n_tiles", "registration_min_z", "restored"):
    print(k, i.get(k))
