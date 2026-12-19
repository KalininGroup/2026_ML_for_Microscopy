/* Two-dimensional time-dependent Ginzburg-Landau (TDGL) model of polarization switching.
 *
 * p(x, y) is the out-of-plane polarization scaled to +-1 (+1 = favored, -1 = unfavored).
 *
 *   F = sum over pixels of  alpha a(x) (-p^2/2 + p^4/4) + (kappa/2) |grad p|^2 - (m(x) E(t) + h(x)) p
 *   dp/dt = L [ alpha a(x) (p - p^3) + kappa lap p + m(x) E(t) + h(x) ] + sqrt(2 L theta) eta(x, t)
 *
 * a(x) > 0 changes the depth of the double well from place to place (disorder without a preferred
 * sign: it pins walls but does not favour either polarization); h(x) is a random field (with a sign);
 * m(x) is the share of the applied field that drives p at x (e.g. one value per grain, from its orientation).
 *
 * eta is white noise in space (per pixel) and time, so theta is the thermal energy in the units of F
 * (fluctuation-dissipation). Each step adds sqrt(2 L theta dt) r with r uniform and of unit variance,
 * which gives the same averages as Gaussian noise to first order in dt. theta = 0: no noise.
 *
 * Grid spacing = 1 pixel. Explicit Euler, five-point Laplacian. Grain boundary pixels are
 * not updated and every face that touches one has zero gradient coupling, so a domain wall
 * cannot pass through a boundary. The image edge has zero flux.
 * E(t) is constant within a frame; frames follow each other without reset.
 *
 * Usage: tdgl input.bin output.bin
 * input.bin (little endian):
 *   int32  nx, ny, nframes, steps_per_frame, write_p
 *   double dt, alpha, kappa, L, theta
 *   uint64 seed        of the noise
 *   double p0[ny*nx]   initial state
 *   uint8  gb[ny*nx]   1 = grain boundary pixel
 *   double h[ny*nx]    static random field
 *   double a[ny*nx]    local well depth factor (> 0)
 *   double m[ny*nx]    local field factor
 *   double E[nframes]  uniform field of each frame
 * output.bin: for each frame, the state at the end of the frame:
 *   int8 sign[ny*nx] (1 if p > 0, else 0), and if write_p: float32 p[ny*nx]
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void *xmalloc(size_t n)
{
    void *q = malloc(n);
    if (!q) { fprintf(stderr, "out of memory\n"); exit(1); }
    return q;
}

static void xread(void *buf, size_t size, size_t n, FILE *f, const char *what)
{
    if (fread(buf, size, n, f) != n) { fprintf(stderr, "short read: %s\n", what); exit(1); }
}

/* splitmix64: one 64-bit state per run, uniform output */
static inline uint64_t next(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int main(int argc, char **argv)
{
    if (argc != 3) { fprintf(stderr, "usage: %s input.bin output.bin\n", argv[0]); return 1; }
    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { perror(argv[1]); return 1; }
    int32_t hdr[5];
    double par[5];
    uint64_t seed;
    xread(hdr, sizeof(int32_t), 5, fi, "header");
    xread(par, sizeof(double), 5, fi, "parameters");
    xread(&seed, sizeof(uint64_t), 1, fi, "seed");
    const int nx = hdr[0], ny = hdr[1], nframes = hdr[2], steps = hdr[3], write_p = hdr[4];
    const double dt = par[0], alpha = par[1], kappa = par[2], L = par[3], theta = par[4];
    if (!(theta >= 0)) { fprintf(stderr, "theta must not be negative\n"); return 1; }
    const size_t n = (size_t)nx * ny;

    double *p = xmalloc(n * sizeof(double)), *q = xmalloc(n * sizeof(double));
    double *h = xmalloc(n * sizeof(double)), *E = xmalloc(nframes * sizeof(double));
    double *aw = xmalloc(n * sizeof(double)), *mf = xmalloc(n * sizeof(double));
    uint8_t *gb = xmalloc(n);
    xread(p, sizeof(double), n, fi, "p0");
    xread(gb, 1, n, fi, "gb");
    xread(h, sizeof(double), n, fi, "h");
    xread(aw, sizeof(double), n, fi, "a");
    xread(mf, sizeof(double), n, fi, "m");
    xread(E, sizeof(double), nframes, fi, "E");
    fclose(fi);

    /* explicit Euler stability: dt L (8 kappa + 2 alpha max a) < 2 */
    double amax = 0;
    for (size_t i = 0; i < n; i++) {
        if (!(aw[i] > 0)) { fprintf(stderr, "a must be positive\n"); return 1; }
        if (aw[i] > amax) amax = aw[i];
    }
    if (dt * L * (8 * kappa + 2 * alpha * amax) >= 2) {
        fprintf(stderr, "dt = %g too large for kappa = %g, alpha a = %g\n", dt, kappa, alpha * amax);
        return 1;
    }

    /* coupling to the four neighbours: 1 inside a grain, 0 across a boundary or the edge */
    float *wn = xmalloc(n * sizeof(float)), *ws = xmalloc(n * sizeof(float));
    float *ww = xmalloc(n * sizeof(float)), *we = xmalloc(n * sizeof(float));
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            size_t i = (size_t)y * nx + x;
            int ok = !gb[i];
            wn[i] = (ok && y + 1 < ny && !gb[i + nx]) ? 1.0f : 0.0f;
            ws[i] = (ok && y > 0 && !gb[i - nx]) ? 1.0f : 0.0f;
            we[i] = (ok && x + 1 < nx && !gb[i + 1]) ? 1.0f : 0.0f;
            ww[i] = (ok && x > 0 && !gb[i - 1]) ? 1.0f : 0.0f;
        }

    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { perror(argv[2]); return 1; }
    int8_t *sgn = xmalloc(n);
    float *pf = xmalloc(n * sizeof(float));
    const double a = dt * L;
    const double amp = sqrt(2 * L * theta * dt) * sqrt(12.0);    /* uniform on (-1/2, 1/2) has variance 1/12 */

    for (int f = 0; f < nframes; f++) {
        const double e = E[f];
        for (int s = 0; s < steps; s++) {
            for (int y = 0; y < ny; y++) {
                const size_t r = (size_t)y * nx;
                const double *pn = (y + 1 < ny) ? p + r + nx : p + r;   /* weight is 0 at the edge */
                const double *ps = (y > 0) ? p + r - nx : p + r;
                for (int x = 0; x < nx; x++) {
                    const size_t i = r + x;
                    const double pi = p[i];
                    const double pe = (x + 1 < nx) ? p[i + 1] : pi;
                    const double pw = (x > 0) ? p[i - 1] : pi;
                    const double lap = wn[i] * (pn[x] - pi) + ws[i] * (ps[x] - pi)
                                     + we[i] * (pe - pi) + ww[i] * (pw - pi);
                    const double force = alpha * aw[i] * (pi - pi * pi * pi) + kappa * lap + mf[i] * e + h[i];
                    q[i] = gb[i] ? pi : pi + a * force;
                }
            }
            if (theta > 0)
                for (size_t i = 0; i < n; i++) {
                    const double u = (double)(next(&seed) >> 11) * 0x1.0p-53 - 0.5;
                    if (!gb[i]) q[i] += amp * u;
                }
            double *t = p; p = q; q = t;
        }
        for (size_t i = 0; i < n; i++) {
            if (!isfinite(p[i])) { fprintf(stderr, "non-finite value in frame %d\n", f); return 1; }
            sgn[i] = p[i] > 0;
        }
        fwrite(sgn, 1, n, fo);
        if (write_p) {
            for (size_t i = 0; i < n; i++) pf[i] = (float)p[i];
            fwrite(pf, sizeof(float), n, fo);
        }
    }
    fclose(fo);
    return 0;
}
