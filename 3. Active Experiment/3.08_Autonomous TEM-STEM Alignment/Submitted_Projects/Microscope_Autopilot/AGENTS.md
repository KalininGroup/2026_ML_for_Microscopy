# Operating instructions for the coding agent

You are building **Microscope Autopilot** in this repository, unattended, while the owner (Franco) is away.
Read this file fully, then `docs/ARCHITECTURE.md`, `docs/BUILD_PLAN.md`, `docs/BOARDS.md` and `docs/MODEL_ROSTER.md`.
Then work through `docs/BUILD_PLAN.md` in order.

## Deadlines (do not move them)

- Microscopy Hackathon 3: final submission **Thursday Dec 17, 2026, 11:59 PM EST**.
- Fireworks Ultra-fast Buildathon: **Sunday Dec 20, 2026, 11:59 PM PT**.

Everything marked P0 in the build plan serves the Thursday deadline. Do P0 before anything else.

## Environment

- Windows, **PowerShell 5.1**. `&&` does not work: run commands one per line, or join with `;`.
- Write text files as UTF-8 **without BOM** (`Set-Content -Encoding utf8` adds a BOM in PowerShell 5.1; write files with your file tool or Python instead).
- Use a virtual environment: `python -m venv .venv`, then call `.venv\Scripts\python.exe` directly.
- Install only Python packages, only into `.venv`. Do not install system software, change system settings, or touch anything outside this repository folder.
- Third-party checkouts (TEM-view, challenge kits) go in `vendor/`, which is git-ignored. Do not copy their code into `src/`; respect their licences.

## Working unattended

Nobody will answer questions. Never stop to ask.

1. When a choice is unclear, pick the most reasonable option, write one line in `DECISIONS.md` (what, why), and continue.
2. After each work package: run `python -m pytest -q`, update `PROGRESS.md`, commit, and push the `scaffold` branch.
3. If a package fails three honest attempts or passes its time box, write what you tried and the exact error under **Blockers** in `PROGRESS.md`, then move to the next package. Do not loop.
4. If something needs Franco (a key, an account, a registration, a video), add it to **Needs Franco** in `PROGRESS.md` and continue with what does not depend on it.
5. Before you finish, write a short **Summary for Franco** at the top of `PROGRESS.md`: what works, measured results, what is blocked, what to do first.

## Hard rules

- **Secrets.** Never print, log, commit or paste an API key or token. Keys live only in `.env` (git-ignored). Do not read `~/.nexus/` or any credential file. Before every commit, check `git status` and confirm no `.env`, key or `vendor/` content is staged.
- **Git.** Work only on the `scaffold` branch. Never push to `main`, never force-push, never rewrite history.
- **No cheating on scorers.** Do not read hidden values, call blocked methods (`score`, `reveal`, `challenge` inside a submission), or exploit a leak. On your own machine you may use `tem.challenge(id, seed)` and `tem.reveal()` to *generate training data*, as the challenge rules allow. If you find a leak, write it down in `PROGRESS.md` as a finding; do not use it.
- **Submissions are self-contained.** Challenge submissions may import only numpy, scipy, scikit-image, torch and jax, and must make no network or model calls at run time. Models write and improve the code in the Workshop; the code flies alone.
- **Scored live runs.** Do not start scored Virtual SEM sessions. Sandbox sessions only, and only if `SEMTWIN_URL` is set in `.env`. Scored runs are Franco's call.
- **Honest numbers.** Every number in `docs/RESULTS.md`, the README or a summary must come from a command you ran, with the command and seed list next to it. If something was not measured, say "not measured". Never estimate a score, a cost or a saving. Cost is reported only from token counts and a price table whose source is written down; otherwise report tokens and time.
- **No invented model ids.** Use `auto` or ids returned by the live model list in WP01. Never type a model id from memory.
- **Every model call goes through `autopilot.router.Router`** so it lands in the ledger. No direct SDK calls elsewhere.
- **Media.** Do not generate demo video or voice. Fireworks disqualifies AI-generated video and voices; Franco records those himself. You may write the script and build the screens he will record.
- **Scope.** Research and training use on simulated instruments only. No patient data, no clinical claims.

## Code conventions

- Python 3.11+, numpy first. Keep modules small and readable; a judge will open them.
- Skills are plain functions `skill(instrument, **kwargs) -> dict` written against `autopilot.instruments.base.Instrument`.
- Every new module gets an offline test in `tests/` that needs no key, no network and no simulator. Simulator-dependent tests are marked `@pytest.mark.twin` and skipped when the twin is absent.
- Do not weaken or delete an existing test to make it pass. Fix the code.
