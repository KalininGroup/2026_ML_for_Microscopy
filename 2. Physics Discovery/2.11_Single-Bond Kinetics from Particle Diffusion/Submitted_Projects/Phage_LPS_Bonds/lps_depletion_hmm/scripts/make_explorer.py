"""Interactive explorer (plan item S2): one HTML page with real tracks and their bond posterior.

    scripts/py scripts/make_explorer.py [--offline] [--out docs/explorer.html]

For eight movies (the three bond examples, with truth, and movies of contrasting settings, with
none) and six tracks each, the page shows the path coloured by the decoded bond count, the full
posterior P(k | track) at every position, the step lengths, the movie's LPS clock c(t) and its
submitted parameters with their 90 % intervals. A slider and a play button move along the track.

The page is built by ``bondkin.explorer`` (payload, track choice, colours and template:
``src/bondkin/explorer_template.html``), the module that also shows it inside the notebooks.
Nothing is fitted here: the posterior is recomputed from the stored fits
(data/processed/fits/v4, the fits behind the submitted bonds) and checked against the stored
decode (posteriors/v4); c(t) comes from the stored depletion profiles and the parameters from
results/tables/kinetics_v5.csv.

The page loads plotly.js from its CDN (pinned to the version bundled with the installed plotly
package); ``--offline`` embeds the library instead (about 5 MB, for use without a network).
Deterministic (no random numbers).
"""

from __future__ import annotations

import argparse

import bondkin
from bondkin import explorer


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/explorer.html", help="path relative to the repository")
    ap.add_argument("--offline", action="store_true",
                    help="embed plotly.js instead of loading it from the CDN")
    args = ap.parse_args(argv)

    ex = explorer.show(offline=args.offline, verbose=True)
    out = ex.save(bondkin.REPO_ROOT / args.out)
    print(f"wrote {args.out} ({out.stat().st_size / 1e6:.2f} MB, "
          f"{len(ex.movies)} movies, {ex.n_tracks} tracks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
