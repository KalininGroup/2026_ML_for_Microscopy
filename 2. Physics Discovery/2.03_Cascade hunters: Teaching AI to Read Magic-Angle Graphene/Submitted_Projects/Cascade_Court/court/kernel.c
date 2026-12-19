/* Cascade Court search kernel.
 *
 * For one theory cascade and one resolution variant, F[k][i][j] holds the evidence that data column j
 * is theory row i shifted in bias by shift index k: F = -log(1 - rho^2), rho the Pearson correlation
 * (clipped to [0, 0.9995]). A hypothesis is a gate map (which theory row each column shows: seqs[u][j])
 * plus a bias-shift model (dE0 + gamma * nu, giving kidx[s][i] for every row i). Its log-evidence is the
 * sum over columns. For every gate map we keep the best shift model.
 *
 * Gate maps are visited in decreasing order of an upper bound (each column at its best shift), and the
 * search stops as soon as the bound falls below the best exact score found: the result is exact.
 */
#include <stdint.h>
#include <stddef.h>

int search(const float *F, long kstride, int K, int I, int J,
           const int32_t *seqs, const int32_t *order, const float *ub, int U,
           const int32_t *kidx, int S,
           float *best_score, int32_t *best_u, int32_t *best_s, int32_t *n_visited)
{
    float best = -1e30f; int bu = -1, bs = -1, visited = 0;
    (void)K;
    for (int o = 0; o < U; ++o) {
        int u = order[o];
        if (ub[u] <= best) break;
        ++visited;
        const int32_t *sq = seqs + (size_t)u * J;
        for (int s = 0; s < S; ++s) {
            const int32_t *ks = kidx + (size_t)s * I;
            float acc = 0.f;
            for (int j = 0; j < J; ++j) {
                int i = sq[j];
                if (i < 0) continue;
                acc += F[(size_t)ks[i] * kstride + (size_t)i * J + j];
            }
            if (acc > best) { best = acc; bu = u; bs = s; }
        }
    }
    *best_score = best; *best_u = bu; *best_s = bs; *n_visited = visited;
    return 0;
}

/* Same sum for one fixed hypothesis, column by column (for diagnostics and the misfit map). */
void columns(const float *F, long kstride, int I, int J, const int32_t *seq, const int32_t *ks, float *out)
{
    for (int j = 0; j < J; ++j) {
        int i = seq[j];
        out[j] = (i < 0) ? 0.f : F[(size_t)ks[i] * kstride + (size_t)i * J + j];
    }
}
