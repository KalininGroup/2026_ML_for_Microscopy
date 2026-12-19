# Third-party components

The reproduce scripts fetch these into this folder (they are not tracked in git):

- `tem_cnt_data`: https://github.com/cab-ucf/tem_cnt_data, commit `712f1dd` (GPL-3.0). Train/eval samples, encrypted test split, `score.py`.
- `tem_sim`: https://github.com/cab-ucf/tem_sim, commit `34e57ab` (GPL-3.0). Fetched only by the Linux/macOS script, which builds the `temtwin` Python package from source.

`wheels/temtwin-0.1.0-cp39-abi3-win_amd64.whl` is an unmodified Windows build of `tem_sim` at commit `34e57ab`, made by the team so that Windows users do not need a Rust toolchain. Its corresponding source is that commit. Both upstream projects and this repository are GPL-3.0; the full licence text is in `LICENSE`.
