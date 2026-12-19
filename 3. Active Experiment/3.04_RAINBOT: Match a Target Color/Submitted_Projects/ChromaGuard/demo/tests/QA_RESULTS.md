# Executed QA
Browser: Chromium, desktop 1536×960 and mobile 390×844, via Playwright. The managed browser blocks `file://` URLs, so the standalone HTML was loaded directly for browser automation. Local HTTP server route separately verified using Python HTTP requests.

- Initial warm scenario: raw MAE 20.49, global corrected MAE 8.91, two predicted flags, synthetic F1 1.0.
- Stress scenario: raw MAE 38.70, global MAE 18.18, spatial MAE 1.61.
- 12-scenario seeded batch completed; mean raw 23.86, mean global 7.83, mean spatial 1.01 RGB MAE.
- Wipe compare, error map, well selection, injection, JSON and CSV exports, batch replay, page navigation, mobile width: passed.
- JavaScript page errors in smoke run: none.
- Python server syntax compilation: passed.
- HTTP homepage: 200; missing-model status correctly reports unavailable; inference request returns 503 when model absent.
- Real trained model inference was **not** executed here: the trained weights and local verified benchmark JSON are not present in this environment. Test on author's laptop using instructions in README.
- Synthetic results are demonstration measurements only, not official benchmark claims.

Run browser test optionally: `pip install playwright`, `playwright install chromium`, then `python tests/browser_smoke.py`. Set `CHROMIUM_PATH` if using a system Chromium executable.
- Extended regression: exact warm-preset repeatability, neutral no-truth F1 = N/A, PNG export and zero horizontal mobile overflow all passed after final fixes.
