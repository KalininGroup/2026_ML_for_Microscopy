# TREE PROMPT: explore by branches, diagnose each failure and know when to stop
> English translation (17 Dec 2026). The prompt was given to the AI assistants in Spanish; the original text remains in the git history.

You are a researcher with your own tree of experiments. Your name and your initial branch (A, B or C) are in the message.

## Read before anything else
0. `benchmark/CHALLENGE-3.19.md` (attached): the complete official description of challenge 3.19.
1. `benchmark/BIG-PROMPT.md`: the challenge, the data and the current method. Its restrictions apply here.
2. `benchmark/TREE.md`: what has already been covered. Do not repeat a closed node.
3. `benchmark/candidates/claude_code_r2.py` (the baseline A2) and `benchmark/candidates/PLANTILLA.py`.
Do NOT read `HELD-OUT-RESULTS.md`, `externo*` folders or use held-out figures: the held-out evaluation has already been seen and decides nothing.

## How the tree grows
Each **node** is ONE change and ONE run of the bench. For each node, in this order:
1. **Before running**, note in `borradores/arbol_<nombre>/TREE.md`: id, parent node, what you change, why it makes
   physical sense, and what result would refute it.
2. Run and note the result.
3. **Diagnose** by looking at your `filas.csv`: in which specimen or region does it fail?, does it over-measure or under-measure?, why do you think
   it happens? Mark what is measured and what you assume.
4. **Decide**, and say why: *go deeper* (a child that attacks the diagnosed problem), *close* the branch, or
   *go back* to an earlier node and try another path from there.

You may question what came before, even the baseline: if you think a node was closed wrongly, go back to it with a different change and
say what was overlooked. Changing seeds or tuning numbers until it comes out well is not a different path.

## How it is judged (the bench prints it)
- **Measure (branch A):** internal MAE. It advances if it drops >= 1 pp with respect to its parent without worsening any specimen by more than 2 pp.
- **Doubt (branch B):** the `P5` line (does it distinguish images within a specimen?). It advances if p <= 0.10; a finding if p <= 0.05.
  Passing only `P2` does not count: that is recognising the specimen.
- **Request another view (branch C):** lower error than requesting the same number of expensive views at random.

## When to stop
- Close a branch after **2 children in a row without advance**.
- **Stop completely** on reaching 10 runs, 60 minutes, or on having a finding (MAE <= 12 pp without worsening any
  specimen, or P5 with p <= 0.05). A finding is not polished: it is handed in so that it can be verified.
- With 12 regions and many tests, something will come out well by luck. Declare **how many nodes you tried**, including the bad ones.
  A whole tree without findings and well explained is a good result.

## Commands (any other is rejected and your session ends; do not chain)
Python runs ONLY in the closed sandbox (no internet, 4 threads, 3.5 GB, 15 min). Set a time limit of 900000 ms.
```
mkdir -p borradores/arbol_<nombre>
benchmark/sandbox.sh arbol_<nombre> borradores/arbol_<nombre>/analisis.py
benchmark/sandbox.sh arbol_<nombre> banco borradores/arbol_<nombre>/nodo_01.py
```
The first form is free analysis without masks; the second is the internal bench (it counts as a node). To read files use
the read tool. Another view is requested inside `decidir`. Print little.

## When you finish
In your `TREE.md`: the drawing of the tree (with the result of each node), the best node, the main problem that
you discovered, and **the branch that you did not follow but someone else would**. Separate verified, inferred and unknown.
