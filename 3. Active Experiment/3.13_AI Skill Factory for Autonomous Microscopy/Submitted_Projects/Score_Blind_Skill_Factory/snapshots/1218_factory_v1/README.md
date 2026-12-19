# 初日の工場（12/16、Windows のノート PC）の保存（2026-12-18 00:20）

工場を 07 の1本にまとめたときに、初日の世代のものをここへ移した。中身は書き換えない（読み取り専用）。
いまの `skills/` の 4 本（`snapshots/1218_skills_v1/`）は、この工場で作った。記録は `results/factory/`（log.csv と attempt_NNN/）にそのまま残っている。

## 初日の工場の動き方
Opus のサブエージェント（タスクごとに1体、5体同時）が `prompts/common.md` とタスクごとの `prompts/<タスク>.md` を読み、
自分で `scripts/03_try_skill.py` を何度も実行して、下書き → 規則の検査 → ツインで採点 → 記録 を繰り返した。
有望な版は `03 --promote` で検証用の seed（501〜512）にかけ、前より良ければ `skills/` に入った。

## 中身
| ファイル | 元の場所 | 何か |
|---|---|---|
| `scripts/03_try_skill.py` | `scripts/` | 工場の1周分（規則の検査、採点、記録、`--promote` で検証と採用） |
| `scripts/05_plot_progress.py` | `scripts/` | `results/factory/log.csv` の全試行の点数を図にする（`results/figs/05_progress.png`） |
| `docs/引き継ぎ_並列実行.md` | `docs/` | このサーバーを手伝いの PC として 07 を並列に回したときの引き継ぎメモ（12/17） |
| `prompts/*.md` | `factory/prompts/`（写し） | 12/18 にまとめる前のプロンプト。`common.md` の「試し方」「進め方」「報告」は 03 を使うための節 |

`prompts/` は写しで、`factory/prompts/` は 07 用に書き換えて使い続けている。

## 元に戻すとき
```bash
cp -p snapshots/1218_factory_v1/scripts/*.py scripts/
```
03 と 05 は `factory/` の部品（guard、bench、twin、paths）を使う。部品は今も同じ場所にある。
