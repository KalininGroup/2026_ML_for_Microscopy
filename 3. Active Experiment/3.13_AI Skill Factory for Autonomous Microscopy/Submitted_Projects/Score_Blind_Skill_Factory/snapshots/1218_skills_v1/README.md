# スキルの保存（2026-12-18 00:11）

新しいキットに合わせて工場を回し直す前に、ここまで育ったスキルを写して残したもの。中身は書き換えない（読み取り専用）。

## skills/：12/16 の提出版（`skills/` と同じ中身）
初日の工場（03 と Opus のサブエージェント）が書いた 4 本。

| タスク | 旧キット（seed 1011〜1020、headless） | 新キット（同じ seed、headless） |
|---|---|---|
| tem_autofocus | 10/10、17.3 秒 | 10/10、4.9 秒 |
| eucentric_height | 10/10、12.4 秒 | 10/10、2.4 秒 |
| center_c2_aperture | 10/10、20.2 秒（較正値 D 入り） | **0/10**（D がかえって絞りをずらす。終わりの指標 0.286） |
| find_particles | なし | なし |
| raster_count | 9/10、8.2 秒 | 10/10、1.7 秒 |
| **合計** | **0.744** | **0.594** |

- 旧キット：MLM3_Challenges 7043f1d、EDMORE 82263a1。記録は `results/runs/1216-135825_final2b_headless_with_c2/`
- 新キット：MLM3_Challenges 2286959、EDMORE aaf8d5f。記録は `results/runs_newkit/1217-235938_newkit_headless/`
- 旧キットは Windows のノート PC、新キットはこのサーバーで測った。秒数は機械が違うので直接は比べられない。

## extra/：新キットで見込みのある、ほかの版
どちらも初日の工場の試行。`skills/` には入っていない。

| ファイル | 元 | 新キット（速い方式、seed 501〜505） |
|---|---|---|
| `find_particles__attempt001.py` | `results/factory/find_particles/attempt_001/skill.py` | 3/5 合格、23.0 秒（点数 0.557）。旧キットでは座標のずれで 0 |
| `center_c2_aperture__attempt001_image_only.py` | `results/factory/center_c2_aperture/attempt_001/skill.py` | 0/5。ただし終わりの指標 0.0105〜0.0119（合格は 0.01 未満）。画像だけで、較正値なし |

記録は `results/runs_newkit/candidates/`。

## 元に戻すとき
`skills/` は読み取り専用になっている。戻すときは書き込みを許してから写す。
```bash
chmod u+w skills && cp -p snapshots/1218_skills_v1/skills/*.py skills/ && chmod a-w skills
```
