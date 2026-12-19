# How we work in this repo

Nobody pushes to `main` directly. Every change goes on its own branch and is merged through a pull request.

## One-time setup

```
git clone git@github.com:shafinnahian/microscopy-segmentation-quality-without-ground-truth.git
cd microscopy-segmentation-quality-without-ground-truth
```

## Every time you start something new

**1. Get the latest `main`.**

```
git checkout main
git pull
```

**2. Create a branch and switch to it.** Name it `yourname/what-you-are-doing`.

```
git checkout -b asif/vesicle-features
```

**3. Do your work, then check what changed.**

```
git status
```

**4. Add and commit.** Add only the files you mean to; write a message that says what the change does.

```
git add path/to/file.py
git commit -m "Add ring-closure measure for vesicles"
```

Repeat steps 3 and 4 as often as you like.

**5. Push your branch.** The first push needs `-u`; after that plain `git push` is enough.

```
git push -u origin asif/vesicle-features
```

**6. Ask to merge.** Open the repo on GitHub, click **Compare & pull request** on the yellow banner, write one or two lines on what you did, and click **Create pull request**. Tell the team it is ready.

**7. After it is merged,** go back to step 1 and delete your old branch.

```
git checkout main
git pull
git branch -d asif/vesicle-features
```

## Rules

- One branch per task. Keep it small so it merges quickly.
- Never commit data: no `.tif`, `.tiff` or `.zip` files and no `datasets/` folder. The `.gitignore` blocks these; do not force them in.
- Do not commit `key.csv` or anything else that holds the answers unless the team agrees.
- Pull `main` before starting, so you are not working on an old copy.
- Never use `git push --force` on `main`.
- If git reports a conflict and you are unsure, stop and ask before doing anything else.

## If your branch falls behind `main`

```
git checkout main
git pull
git checkout asif/vesicle-features
git merge main
```

Fix any conflicts git lists, then `git add` the fixed files, `git commit`, and `git push`.
