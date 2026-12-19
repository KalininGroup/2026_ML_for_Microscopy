# Video — narrative and shot list (≈ 2 minutes)

Team Beyond Vision · challenge 1.3, Decision-Making Forensics. Narration ≈ 285 words at a calm pace (≈ 150 words per minute). Every number is a held-out (LOCKED) result from `reports/locked_eval.json` unless marked DEV. Figures are in `reports/figures/`.

| # | Time | On screen | Narration |
|---|---|---|---|
| 1 | 0:00–0:15 | Title card: "Decision-Making Forensics — what does the agent value?" over the AFM image (left panel of `final_preference_maps.png`). Then a row of 20 patches with one highlighted | An AI agent looks at twenty small patches of one microscope image and picks one. It does this a hundred times. We see only the patches and the picks. Can we work out what it behaves as if it values? |
| 2 | 0:15–0:35 | Schematic: patch → 11 features in four families → weighted sum → softmax over 20 candidates. Then a timeline bar: decisions 0–69 "fit", 70–99 "held out — opened once" | We describe each patch with eleven simple image features — intensity, contrast, edges, texture — and fit a small choice model: a weighted sum, turned into a probability over the twenty candidates. The last thirty decisions of every run were locked away. Models, baselines and the questions to test were frozen and reviewed before those labels were read — once. |
| 3 | 0:35–0:55 | `final_accuracy_locked.png`, top row; counts 6, 7, 14 of 30 appear one by one; chance line labelled | On those held-out decisions, guessing gets one and a half out of thirty. Our frozen models get six, seven and fourteen — above chance for all three GPT runs. The organisers' brightness baseline gets zero, four and nine. |
| 4 | 0:55–1:25 | `final_reward_functions.png`, one panel at a time; then `final_preference_maps.png`, the three coloured maps | What do the runs behave as if they value? The first behaves as if it prefers strong curvature structure: dark valleys and band edges. The second, smooth patches that are bright for their own range, away from edges. The third, fine edge structure with low overall contrast. On the image, each run's held-out picks tend to fall where its own map is dark. |
| 5 | 1:25–1:45 | `final_transfer_locked.png`; own-model dots highlighted, then the foreign ones | The three runs are not one agent with one taste. Each run is ranked well by its own model, and at or below chance by the other two. The first run's model puts the third run's picks near the bottom. All four statements we fixed in advance held up. |
| 6 | 1:45–2:00 | `final_chosen_vs_predicted.png` briefly; then a text card with three limits and the repository link | The limits: one image, thirty held-out decisions per run, and a description of behaviour — not of the agent's reasoning or prompt. Everything, including what did not work, is logged and reproducible in the repository. |

Narration word count: ≈ 285.

## Notes for recording

- Say "run" or "trace", not "agent's goal"; say "behaves as if", "is predicted by". Do not say "the model understands", "the agent wants", "domain walls", "noise ceiling", or "the agents have different objectives".
- When showing the reward-function figure, name families, not single coefficients, for the second and third runs.
- If one sentence must be cut for time, cut the brightness-baseline sentence in shot 3, not a limit in shot 6.
- Shot 2 needs two simple slides that do not exist as figures yet: the model schematic and the 70 / 30 timeline. Everything else is an existing figure.
- Figures to export for slides: `final_accuracy_locked.png`, `final_reward_functions.png`, `final_preference_maps.png`, `final_transfer_locked.png`, `final_chosen_vs_predicted.png`; optional backup: `final_contrasts_locked.png`.
