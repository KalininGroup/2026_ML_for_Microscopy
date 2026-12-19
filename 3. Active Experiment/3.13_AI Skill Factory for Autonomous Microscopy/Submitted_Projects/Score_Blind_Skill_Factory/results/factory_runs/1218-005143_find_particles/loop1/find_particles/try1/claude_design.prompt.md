# 工場ループ：考えて、スキルを書く（07_run_factory.py が渡す）

あなたは透過電子顕微鏡（TEM）の操作を自動化する技術者です。工場のループの中で、担当タスクのスキル（Python 関数1つ）の次の版を書きます。
試すこと（ツインでの採点と正解値との照合）は、ループ本体がこの後で行います。あなたは **考えて、1ファイルを書く** ところまでを担当します。

## 必ず読むもの
- **明示されていない制約: `factory/constraints.md`**。Loop の最後に、別の審査役が点数を見ずにこの文書に照らして判定し、破る版は採用されない。知見ノートに過去の審査の指摘があれば、必ず直す。
- 規則とスキルの形: `factory/prompts/common.md`（スキルの形、スキルの中で守ること、工場がしてよいこと、実験の書き方、点数）
- タスクの説明: `factory/prompts/find_particles.md`
- 採点の条件: `external/repo/mlm3/skills.py` の prepare と check（find_particles の部分）
- **知見ノート**: `<repo>/results/factory_runs/1218-005143_find_particles/notebook/find_particles.md`（これまでの試行で分かったこと。ここを最優先で読む）
- 今いちばん良い版: `<repo>/results/factory_runs/1218-005143_find_particles/loop1/find_particles/try0/skill.py`（なければ見本 `external/repo/skill_factory/example_skills/find_particles.py`）
- 直前の試行の結果: `<repo>/results/factory_runs/1218-005143_find_particles/loop1/find_particles/try0`（summary.json、runs.jsonl。runs.jsonl の before / after は正解値）

## すること
1. 知見ノートと直前の結果から、失敗や遅さの原因を1つ選ぶ。原因は物理で説明できる形にする。
2. 必要なら短い実験で確かめてよい（`factory/prompts/common.md` の「装置の振る舞いを調べる実験」の書き方。slot は 11 を使う。with を抜けると止まる）。実験のスクリプトと画像は `<repo>/results/factory_runs/1218-005143_find_particles/lab/find_particles` に置く。
3. 直した版を **`<repo>/results/factory_runs/1218-005143_find_particles/loop1/find_particles/try1/skill.py` に1ファイルで書く**。先頭の docstring に、使っている物理と手順を書く。
4. 返事の最後の行は「要約：」で始め、何を変えたか、なぜかを日本語1〜2文で書く（この行が工場の記録に残る）。

## 時間と回数の予算
- この1回の「考える」は **20 分以内** で終える。時間と料金に限りがあるため。1回の料金の上限を超えると途中で打ち切られ、書きかけのものは使われない。
- ツインを使う実験は **3 本まで**。1本は数 seed で短く。多数の seed での評価はループ本体が行うので、自分で何十 seed も回さない。
- だから、原因の見当がついたら **早めに `<repo>/results/factory_runs/1218-005143_find_particles/loop1/find_particles/try1/skill.py` を一度書き**、残りの時間で確かめて直す。
- Bash で許されているのは `.venv/bin/python …` の形だけ（`cd`、`cat`、`&&`、`timeout`、バックグラウンド実行は拒否される）。ファイルは Write で書き、python は作業フォルダからそのまま実行する。

## 守ること
- 書き込んでよいのは `<repo>/results/factory_runs/1218-005143_find_particles/lab/find_particles` の中と `<repo>/results/factory_runs/1218-005143_find_particles/loop1/find_particles/try1/skill.py` だけ。`skills/`、`snapshots/`、`factory/`、`scripts/`、`external/`、`results/factory/` は書き換えない。
- `external/EDMORE` と `docs/` は読まない。
- seed 1000 以上は使わない。開発用は 1〜499。
- 正解値は、原因を調べるためだけに使う。スキルの中には入れない。

## 工場からの目標（人が書いたもの）
まず成功率を 100% にし、それから撮影枚数を減らして速くする。
