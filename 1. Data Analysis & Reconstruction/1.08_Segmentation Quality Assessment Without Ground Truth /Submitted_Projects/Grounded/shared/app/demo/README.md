# The browser demo

The browser demo packages Grounded as static files that any web host can serve with no server and no login. It bundles pre-judged sample datasets and also opens local folders directly inside the browser using [Pyodide](https://pyodide.org), without uploading any files.

Download the three datasets into `data/` first by following [the download steps](../../../evidence/README.md#run-it-again).

```sh
uv run shared/app/demo/build.py
python3 -m http.server -d data/_work/demo-site 8344
```

Open `http://127.0.0.1:8344` in your browser.

| File | Responsibility |
|---|---|
| `build.py` | Runs the judge on sample images, bundles the web files and results, and checks for private data |
| `demo.js` | Serves pre-judged sample data to the web interface |
| `own.js`, `inside.mjs`, `inside.py` | Opens local folders and runs the Python judge inside a browser worker |

Compared to the installed tool, the browser demo judges one image at a time, taking about 2 seconds per lamella image. It handles volumes up to roughly 512 x 512 x 135 voxels, and results stay in browser memory until you export or download them.
