// Fast kernels for nuisance-aware cascade matching (MIC Hackathon 3, Cascade Hunters).
// Build: gcc -O3 -march=native -shared -fPIC fastmatch.c -o libfastmatch.so -lm
#include <math.h>
#include <stdlib.h>

// For one candidate cascade: dot products of every data column j with every theory row i in the column's
// window [ilo[j], ihi[j]], for every bias shift s_k = s0 + k*ds. The theory row is sampled at V - s_k by linear
// interpolation on its uniform grid (w0, dw), then divided by its mean over the window (column normalisation).
//   Xt  (ng, nb)  data columns, globally mean-removed
//   th  (nrows, nw) smoothed theory rows
//   D   (ng, W, nk)  output dots, D[(j*W + (i - ilo[j]))*nk + k]
//   N2  (nrows, nk)  output squared norm of the normalised shifted row
void dots_candidate(const double *Xt, int ng, int nb, const double *V,
                    const double *th, int nrows, int nw, double w0, double dw,
                    const int *ilo, const int *ihi, int nk, double s0, double ds,
                    double *D, int W, double *N2)
{
    double *r = (double *)malloc(sizeof(double) * nb);
    int rmin = nrows, rmax = -1;
    for (int j = 0; j < ng; j++) { if (ilo[j] < rmin) rmin = ilo[j]; if (ihi[j] > rmax) rmax = ihi[j]; }
    for (int i = rmin; i <= rmax; i++) {
        const double *row = th + (size_t)i * nw;
        for (int k = 0; k < nk; k++) {
            double s = s0 + k * ds, m = 0.0;
            for (int v = 0; v < nb; v++) {
                double x = (V[v] - s - w0) / dw;
                int i0 = (int)floor(x);
                if (i0 < 0) i0 = 0;
                if (i0 > nw - 2) i0 = nw - 2;
                double f = x - i0;
                if (f < 0) f = 0; if (f > 1) f = 1;
                r[v] = (1.0 - f) * row[i0] + f * row[i0 + 1];
                m += r[v];
            }
            m /= nb;
            if (m < 1e-300) m = 1e-300;
            double n2 = 0.0;
            for (int v = 0; v < nb; v++) { r[v] /= m; n2 += r[v] * r[v]; }
            N2[(size_t)i * nk + k] = n2;
            for (int j = 0; j < ng; j++) {
                if (i < ilo[j] || i > ihi[j]) continue;
                const double *x = Xt + (size_t)j * nb;
                double acc = 0.0;
                for (int v = 0; v < nb; v++) acc += x[v] * r[v];
                D[((size_t)j * W + (i - ilo[j])) * nk + k] = acc;
            }
        }
    }
    free(r);
}

// For one candidate: evaluate every (gate hypothesis g, shift hypothesis h) pair whose types match
// (gate type 0 = nominal map with shift type 0 = no shift; type 1 = distorted map with distorted bias).
//   Irow (ngh, ng) theory row of column j under gate hypothesis g; Irow[g*ng] < 0 marks an invalid hypothesis
//   nu_row (nrows) filling of each row; shift of row i: dE0[h] + gam[h]*nu_row[i], rounded to the shift grid
// Score = Pearson correlation of the data map with the model map (model columns have mean 1 by construction):
//   corr = sum_j D[j, i_j, k_j] / (xnorm * sqrt(sum_j N2[i_j, k_j] - Ntot))
// Outputs: best score and its (g, h); lse = log sum_{g,h} exp(beta * corr) over valid pairs; nvalid.
//   Kidx (nsh, nrows) shift-grid index of row i under shift hypothesis h (precomputed: dE0 + gam*nu_row[i])
void search_candidate(const double *D, int ng, int W, int nk, const int *ilo,
                      const double *N2, int nrows,
                      int ngh, const int *Irow, const int *gtype,
                      int nsh, const int *Kidx, const int *stype,
                      double Ntot, double xnorm, double beta,
                      double *best, int *bg, int *bh, double *lse, int *nvalid)
{
    double bmax = -1e300, ref = -1e300, acc = 0.0;
    int gbest = -1, hbest = -1, nv = 0;
    for (int g = 0; g < ngh; g++) {
        const int *I = Irow + (size_t)g * ng;
        if (I[0] < 0) continue;
        for (int h = 0; h < nsh; h++) {
            if (stype[h] != gtype[g]) continue;
            const int *K = Kidx + (size_t)h * nrows;
            double num = 0.0, den = 0.0;
            for (int j = 0; j < ng; j++) {
                int i = I[j];
                int k = K[i];
                num += D[((size_t)j * W + (i - ilo[j])) * nk + k];
                den += N2[(size_t)i * nk + k];
            }
            double dd = den - Ntot;
            if (dd < 1e-12) dd = 1e-12;
            double c = num / (xnorm * sqrt(dd));
            nv++;
            if (c > bmax) { bmax = c; gbest = g; hbest = h; }
            double z = beta * c;
            if (z > ref) { acc = acc * exp(ref - z) + 1.0; ref = z; }
            else acc += exp(z - ref);
        }
    }
    *best = bmax; *bg = gbest; *bh = hbest; *nvalid = nv;
    *lse = (nv > 0) ? ref + log(acc) : -1e300;
}
