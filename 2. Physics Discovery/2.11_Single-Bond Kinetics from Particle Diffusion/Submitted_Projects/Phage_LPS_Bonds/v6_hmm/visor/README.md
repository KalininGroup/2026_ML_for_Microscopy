# Interactive viewer of the v6 fit

`visor_v6.html` is a single file with no dependencies: download it and open it in a browser, also offline.
It comes with a demo, movie 8PXAOX (160 of its 529 tracks), where the true bonds are known.

| Panel | What it shows |
|---|---|
| Field of view | the particles moving, coloured by v6 bonds, true bonds or the error between them |
| Fit of the movie | `kon`, `koff`, `kdig`, `D_anchor`, LPS left at the end and accuracy when the truth is known |
| Selected track | bonds over time, and measured diffusion against the one the fit predicts |
| Particles by bonds, LPS left, diffusion law | the same movie as a whole |

Click a particle to select it. Click a plot to jump to that moment. Every plot has its table.

## Load your own data

Use the file button, or drag and drop. Files are read in the browser and are not sent anywhere.

| File | Effect |
|---|---|
| `.json` from `exportar_visor.py` | a movie with its v6 fit |
| `.csv` with `track_id, frame, x_um, y_um` (optional `bonds`, `bonds_true`, `t_s`, `movie_id`) | a new movie |
| `.csv` with `track_id, frame, bonds` | compares those bonds with the active movie |
| `.csv` with `movie_id, kon, koff, kdig, D_anchor` | adds the constants to the loaded movies |

## Export more movies

```bash
export P1_DATOS=/path/to/public
python3 -I v6_hmm/visor/exportar_visor.py --v6 salidas/v6 --peliculas 8PXAOX OJQYV0 --max-trazas 400 \
    --html v6_hmm/visor/visor_v6.html --demo 8PXAOX      # also rewrites the viewer with the demo
```

The JSON files go to `datos/` (6 to 20 MB each) and are not tracked by git.
