# Other models we tried

Each folder keeps its own code, notes and results, and its git history. Bonds are the share of positions
with exactly the right number, on the same three real movies with known bonds. For reference, v5 gets
55.8 % and v6, our main solution, 56.5 %. The second solution, with 56.0 %, has its
own folder: [`lps_depletion_hmm/`](../lps_depletion_hmm/).

| Folder | Idea | Bonds | Outcome |
|---|---|---|---|
| [`bigru_corrector/`](bigru_corrector/) | neural network that corrects the v5 bonds, trained on simulated movies | 55.9 % | gain too small |
| [`hmm_pair_emission/`](hmm_pair_emission/) | v2, but each step depends on the bonds before and after it | 55.1 % | gain too small |
| [`lstm/`](lstm/) | neural network trained on the true bonds | 45.9 % | below the first HMM |
| [`free_hmm_bic/`](free_hmm_bic/) | HMM without physics; the data choose the number of states | 42.5 % | useful as a check |
| [`npe_sbi/`](npe_sbi/) | neural estimator of `koff` and `kdig`, trained on simulations | not applicable | worse than the v1 rule |

## What each one taught us

**`bigru_corrector/`.** A bidirectional recurrent network (BiGRU) reads each track together with the v5
probabilities of every bond count, and learns a small correction to them. It is trained **only on simulated
movies**: the true bonds of the three example movies are used only to score it, each movie left out in turn.
Its v5 baseline reproduces ours to within 0.003 points in each movie. Results, as the share of exact bonds:

| | 8PXAOX | 9HV39E | BWPU3Z | all three |
|---|---|---|---|---|
| v5 | 50.5 % | 57.9 % | 58.5 % | 55.8 % |
| BiGRU corrector | 50.5 % | 58.0 % | 58.7 % | **55.9 %** |
| v6 | 51.4 % | 58.5 % | 59.1 % | 56.5 % |

The gain over v5, 0.12 points, is consistent (its 95 % bootstrap interval stays above zero) but smaller than the
1 point fixed before the training as the threshold to adopt it, and the corrector recognises six bonds less
often in two movies. In 8PXAOX it keeps v5 unchanged. The same network without the v5 probabilities gets
50.6 % or 52.0 %, below v5, like `lstm/`. It does not estimate the rates. The notes, in Spanish, call it
"v6" internally: that name is older than our `v6_hmm/` and unrelated to it.

**`hmm_pair_emission/`** (called v3 in its notes). The bonds improve by 0.1 points over v2. The gain is
consistent but about ten times smaller than expected. It was run only on the example movies.

**`lstm/`.** It learns from two of the three movies and is tested on the third. Its best configuration
gives 47.3 %, or 45.9 % when the configuration is chosen without looking at the test movie. Three movies
with answers are too few for this route.

**`free_hmm_bic/`.** It assumes neither rates nor a diffusion law. The number of states chosen by BIC does
**not** reveal `N`: with simulated movies of `N = 6` it picks 4. It did confirm the corrected diffusion law.
An improved variant reaches 54.5 %, but **only on simulated movies**; on real movies, at 5 s per frame, it
gets 40.3 %. This work led to v6.

**`npe_sbi/`** (called v4 in its notes). On simulated movies its `kdig` error is 0.55, against 0.18 for the v1
rule. More than doubling the simulations, from 14,000 to 30,000, changed only the third decimal: the limit
is the information in the tracks, not the amount of training.

## Notes

- Paths were adapted to this layout. The models were **not re-run** after the move.
- The notes inside `lstm/`, `hmm_pair_emission/`, `npe_sbi/`, `free_hmm_bic/` and `bigru_corrector/` are in Spanish.
- `bigru_corrector/` was moved here from `experimento_03_corrector_bigru/`; its v5 baseline was re-run after the
  move and gives the same 50.5 % on 8PXAOX. Its training needs `torch` and a GPU (Google Colab), and was not
  repeated. Its `README.md` and `configs/protocolo.json` were registered before training and are left unedited.
- Commands in those notes use the original folder names: `v3_hmm/` is now `hmm_pair_emission/`, `v4_hmm/` is
  `npe_sbi/` and `hmm_libre_bic/` is `free_hmm_bic/`.
