# How to tell basement membrane from everything else

Notes from Vismaya (microscopist) after reviewing the v1 model masks, 16 Dec 2026.
Read this together with `dharun_mask_review.zip` (marked-up images, ratings, correction masks).

## 1. What basement membrane is

A **smooth, even, empty grey band** on the **basal side** of an epithelial or endothelial cell.

- Epithelial cells (type I and II) have it on the side facing **away from the air**.
- Endothelial cells have it on the side facing **away from the blood** (outside the capillary).
- Where the two cells sit right against each other, their membranes **fuse into one band** (thin part of the alveolar wall).
- Where cell processes or interstitium sit between them, there are **two separate bands** (see `image22_layers.jpg`).
- It usually has a cell membrane on one or both sides. It can bend, fold or branch (Y-junctions are real, see image 20 and 21), and it stays the same kind of band throughout.
- Typical width in our images: roughly 50 to 150 nm.

## 2. What is NOT basement membrane (rule-outs)

| If you see | It is | Seen in |
|---|---|---|
| Something inside it: vesicles, granules, organelles, cytoplasm texture | A cell or cell process | 43 (green curl), 24 |
| A closed or nearly closed loop | Cell membrane outlining a cell process | 24 (loop), 25 (top) |
| Dots (fibres cut across) or stripes (fibres lengthwise) | Collagen | 24, 25, 34, 42, 18 (fan at top) |
| Single dark line with air on the other side, microvilli or blebs | Apical cell membrane | outer edges in many images |
| Two cell membranes touching with no grey band between | Cell-to-cell junction | |
| Single dark line pressed straight against collagen, no visible band | Cell edge; basement membrane may be there but too thin to see. Treat as unlabelled, not as membrane | 24, 25 left side |

## 3. How to find it in an image (the way I look)

1. Find **air** (empty white). The cell layer touching it is **epithelium**.
2. Find **red blood cells** (large, dark, smooth, no organelles). They sit in a **capillary**; the thin layer around them is **endothelium**.
3. The basement membrane is the grey band on the **inner side** of each: under the epithelium and outside the endothelium.
4. Anything sandwiched between them (cell processes, collagen) is interstitium.

## 4. What the v1 model does

- **Good** where there is a capillary with red blood cells (03, 08, 20, 21, 22, 43): it finds the right band, including branches.
- **Bad** in collagen-rich interstitium (24, 25, 34, 42): it marks collagen fibres and cell-process outlines, because they are also long thin lines.
- **Too wide / offset** in places (18 bottom, 21): it finds *where* the membrane is but not its full width. Use Karol's grey-value thickness, not mask width.
- **Misses** some capillary walls.
- Images 01, 10, 32, 33 are too low magnification to judge.

## 5. Suggestions for the next training round

1. **Three classes instead of two.** Membrane = organisers' white + my green. Not membrane = my red. Everything else = ignore (`ignore_index=255`). Today the model is told that every black pixel is "not membrane", including untraced membrane.
2. **Hard negatives.** My red marks on 24, 25, 34 and 42 are the collagen and cell-outline examples the model needs most.
3. **Context.** Basement membrane is defined by its neighbours (air, red blood cells, cells). Larger tiles, or extra input channels for easy landmarks, should help:
   - air: bright and empty, easy to threshold
   - red blood cells: large, dark, smooth regions
   - nuclei: dark, textured regions
4. **Post-filter (no retraining):** drop predicted segments with collagen-like texture (dotted or striped), closed loops, or nothing smooth inside; optionally keep only segments near a capillary or under an air-facing cell layer.
5. **Test set:** keep 18, 21, 02, 08, 34, 40 out of training and compare v1 and v2 on them.

## Reference images in this folder

- `image22_layers.jpg`: epithelium, endothelium, and the two separate basement membranes
- `image18_where_to_look.jpg`: capillary band (likely membrane) vs edges facing air (not membrane)
- `image05_you_vs_organisers.jpg`: my strokes vs the organisers' mask on one image
