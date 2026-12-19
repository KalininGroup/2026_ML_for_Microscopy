# Harness registry and dashboard

- **Dashboard:** open `index.html` in a browser (no server needed). It shows the agents, each version's configuration, a comparison of the versions, every scored try, a replay of the hub session and the skill graph.
- **Data:** `registry/`. It's complete, and an analysis agent reads it directly: start with `registry/README.md`.
- **Rebuild:** `python harness/build.py --hub ../hub-results-17-dec`. It reads git (the code at each run's commit), the hub results folder, and the Colab results on `origin/docs/review-notes-17-dec`. Run `git fetch` first.
- **Backlog:** our own model of the parts of a harness is in [docs/backlog/harness-components.md](../docs/backlog/harness-components.md).
