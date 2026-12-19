# Video script

252 words: about 2:27 at a relaxed pace (about 115 words a minute). Slides: `docs/video_deck.pptx` (the same text is in each slide's speaker notes; slides 9 and 10 play videos). Slides 7–13 are marked with the required output they show.

To record: open the deck in PowerPoint and use Slide Show → Record, reading one block per slide.

| # | time | on screen | say |
|---|---|---|---|
| 1 | 0:00-0:05 | Title slide. | This is challenge 1.6: multiscale registration of electron tomograms. |
| 2 | 0:05-0:18 | Required outputs table. | The challenge asks for three outputs: automated registration, aligned images and volumes, and an assessment of accuracy and reliability. We deliver all three. |
| 3 | 0:18-0:29 | Data figure: the red box, then panel (c). | We have one medium-magnification tomogram and fourteen high-magnification ones. For each, we need its position, rotation, scale and depth. |
| 4 | 0:29-0:41 | Architecture: eight boxes, each with real data and its equation. | Each box shows one step on real data, with its equation. The top row works in 2D, the bottom row in 3D. |
| 5 | 0:41-1:00 | Top row of the architecture: input, prepare, 2D search, shared geometry. | We resample and project both tomograms and build three evidence maps. An FFT correlation scores every position at once, and the fused score has one clear peak. All fourteen share one rotation and scale. |
| 6 | 1:00-1:20 | Bottom row: learned check, 3D refinement, label, output. | In 3D, we sweep the depth and refine seven parameters with patch-weighted correlation and gradient fields. A placement is reliable only if the match is strong, the peak is unique, restarts agree, and an independent CNN agrees. |
| 7 | 1:20-1:27 | Output 1: footprint map. | Output one: all fourteen placed automatically. Nine reliable, four uncertain, one unreliable. |
| 8 | 1:27-1:35 | Output 2: aligned 2D image. | Output two: the high-mag tomogram resampled into the medium frame. Membranes continue across the edge. |
| 9 | 1:35-1:42 | Output 2: rotating 3D view (plays automatically). | Every tomogram becomes a box in the medium specimen. |
| 10 | 1:42-1:51 | Output 2: depth sweep video through ts_003 (plays automatically). | Sweeping down, the high-mag tomogram appears at the fitted depth. |
| 11 | 1:51-1:56 | Output 2: orthogonal cuts. | Orthogonal cuts confirm the alignment in depth too. |
| 12 | 1:56-2:10 | Output 3: benchmark figure. | Output three: on synthetic data with a known answer, twenty-three of twenty-four land within one medium voxel, and all twenty-eight impossible cases are flagged unreliable. |
| 13 | 2:10-2:17 | Output 3: cross-reconstruction figure. | On independently processed reconstructions, reliable placements move less than two nanometres. |
| 14 | 2:17-2:27 | Summary slide. | The main limits are depth and warping. Everything runs on CPU, and the code is public. Thank you. |
