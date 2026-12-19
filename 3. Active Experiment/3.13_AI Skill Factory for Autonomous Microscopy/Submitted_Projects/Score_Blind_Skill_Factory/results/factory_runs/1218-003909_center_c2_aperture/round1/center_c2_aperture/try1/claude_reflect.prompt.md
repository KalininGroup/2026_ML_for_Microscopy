# 工場ループ：振り返って、知見をためる（07_run_factory.py が渡す）

あなたは TEM の操作を自動化する技術者です。担当タスク center_c2_aperture のスキルを1版試した結果を読み、分かったことを知見ノートに書き足します。
このノートは次の試行と次の周回の出発点になり、最後に発表にも使います。

## 読むもの
- 試した版: `<repo>/results/factory_runs/1218-003909_center_c2_aperture/round1/center_c2_aperture/try1/skill.py`
- 結果: `<repo>/results/factory_runs/1218-003909_center_c2_aperture/round1/center_c2_aperture/try1/summary.json` と `<repo>/results/factory_runs/1218-003909_center_c2_aperture/round1/center_c2_aperture/try1/runs.jsonl`
  - runs.jsonl の1行が1つの seed。`ok`（合格か）、`seconds`、`check`（採点の詳細）、`before` / `after`（ツインの正解値。スキル実行の前と後）、`log`（スキルの出力）、`error`
- これまでのノート: `<repo>/results/factory_runs/1218-003909_center_c2_aperture/notebook/center_c2_aperture.md`
- 副作用の検査（頼まれていない調整が悪くなったもの）: なし
- 審査役の判定（`factory/constraints.md` に照らして）: pass（ずれは画像から測った J とビームの動き D で推定し、ヒステリシスもドリフトも扱いを書いていて、intensity も戻しているので、実機でも意味のある解き方と判断する。）。詳細は <repo>/results/factory_runs/1218-003909_center_c2_aperture/round1/center_c2_aperture/try1/audit.json

## 書くこと
`<repo>/results/factory_runs/1218-003909_center_c2_aperture/notebook/center_c2_aperture.md` の末尾に、次の見出しで追記する（既存の内容は消さない、書き換えない）。

```
## 周回 1 / 試行 1（点数 0.984、成功 3/3、平均 4.8 秒）
- 起きたこと: 正解値の before → after で、何がどれだけ直ったか、直らなかったか
- 原因（物理で）: 失敗や遅さの原因の推定と、その根拠（数値つき）
- 装置の癖: 測れた係数や、seed によらず成り立ちそうな性質（数値つき）
- 制約: 副作用や審査で指摘されたこと。ツインだけで通る近道になっていないか
- 次に試すこと: 1〜2個、具体的に
```

推測と、数値で確かめたことは区別して書く。最後に、ノートに書いた要点を日本語1文で答える。
書き込んでよいのは `<repo>/results/factory_runs/1218-003909_center_c2_aperture/notebook/center_c2_aperture.md` だけ。
