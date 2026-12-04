// ref-forward: hand-transcribed qwen3moe 1-layer forward (f64, independent of the driver)
// fed from gguf-deq f32 dumps. Writes the same stage names as the driver's DRV_DUMP0.
// usage: ref-forward <deqdir> <tok0> [tok1 ...] <outdir>
// Transcribed from llama.cpp semantics: per-head RMSNorm before NEOX rope (pairs i,i+64,
// freq base^(-2i/128)), FA scale 1/sqrt(128), router softmax -> top-8 by prob desc,
// weights renormalised with clamp(6.103515625e-5), swiglu = silu(gate)*up, residuals.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>

enum { D = 2048, H = 32, HKV = 4, HD = 128, FF = 768, NE = 128, KU = 8, V = 151936 };

static float * loadf(const char * dir, const char * name, size_t expect_bytes) {
    char p[512]; snprintf(p, sizeof p, "%s/%s.f32", dir, name);
    FILE * f = fopen(p, "rb"); if (!f) { fprintf(stderr, "missing %s\n", p); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f) / 4; fseek(f, 0, SEEK_SET);
    if (expect_bytes && (size_t) n * 4 != expect_bytes) {
        fprintf(stderr, "size mismatch %s: %ld B, want %zu B\n", p, n * 4, expect_bytes); exit(1);
    }
    float * d = malloc((size_t) n * 4); if (fread(d, 4, n, f) != (size_t) n) { fprintf(stderr, "read fail\n"); exit(1); }
    fclose(f); return d;
}
static void dumpf32(const char * outdir, int pos, const char * stage, const double * src, int n) {
    char p[512]; snprintf(p, sizeof p, "%s/p%d_%s.bin", outdir, pos, stage);
    float * b = malloc((size_t) n * 4);
    for (int i = 0; i < n; i++) b[i] = (float) src[i];
    FILE * f = fopen(p, "w"); fwrite(b, 4, n, f); fclose(f); free(b);
}
static void rmsnorm(const double * x, int n, double eps, double * y) {
    double s = 0; for (int i = 0; i < n; i++) s += x[i] * x[i];
    double r = 1.0 / sqrt(s / n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * r;
}
static void matvec(const float * W, int n_out, int n_in, const double * x, double * y) {
    // W dumped row-major: W[j*n_in + i] = element(i,j); y[j] = sum_i W[j,i] x[i]
    for (int j = 0; j < n_out; j++) {
        const float * w = W + (long) j * n_in; double a = 0;
        for (int i = 0; i < n_in; i++) a += (double) w[i] * x[i];
        y[j] = a;
    }
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s deqdir tok0 [tok1 ...] outdir\n", argv[0]); return 1; }
    const char * dir = argv[1];
    int toks[64]; int ntok = argc - 3;
    for (int i = 0; i < ntok; i++) toks[i] = atoi(argv[2 + i]);
    const char * outdir = argv[argc - 1]; mkdir(outdir, 0755);
    const double eps = 1e-6, theta = 1e7, kq = 1.0 / sqrt(128.0);

    float * emb  = loadf(dir, "token_embd.weight",    (size_t) V * D * 4);
    float * onorm= loadf(dir, "output_norm.weight",   (size_t) D * 4);
    float * outw = loadf(dir, "output.weight",        (size_t) V * D * 4);
    float * anorm= loadf(dir, "blk.0.attn_norm.weight", (size_t) D * 4);
    float * wq   = loadf(dir, "blk.0.attn_q.weight",  (size_t) H*HD * D * 4);
    float * wk   = loadf(dir, "blk.0.attn_k.weight",  (size_t) HKV*HD * D * 4);
    float * wv   = loadf(dir, "blk.0.attn_v.weight",  (size_t) HKV*HD * D * 4);
    float * qn   = loadf(dir, "blk.0.attn_q_norm.weight", (size_t) HD * 4);
    float * kn   = loadf(dir, "blk.0.attn_k_norm.weight", (size_t) HD * 4);
    float * wo   = loadf(dir, "blk.0.attn_output.weight", (size_t) D * H*HD * 4);
    float * fnorm= loadf(dir, "blk.0.ffn_norm.weight", (size_t) D * 4);
    float * winp = loadf(dir, "blk.0.ffn_gate_inp.weight", (size_t) NE * D * 4);
    float * wgu  = loadf(dir, "blk.0.ffn_gate_exps.weight", (size_t) NE * FF * D * 4);
    float * wup  = loadf(dir, "blk.0.ffn_up_exps.weight",   (size_t) NE * FF * D * 4);
    float * wdn  = loadf(dir, "blk.0.ffn_down_exps.weight", (size_t) NE * D * FF * 4);

    static double kc[64][HKV*HD], vc[64][HKV*HD];
    double x[D], xn[D], qp[H*HD], kp[HKV*HD], qr[H*HD], kr[HKV*HD], v[HKV*HD];
    double attn[HKV*HD], t[D], cur[D], n2[D], probs[NE], wgt[KU], moe[D], inp[D], tmp[D];
    int ids[KU];
    static double logits[V];

    for (int p = 0; p < ntok; p++) {
        int tok = toks[p];
        for (int i = 0; i < D; i++) x[i] = emb[(long) tok * D + i];

        // ---- attention
        rmsnorm(x, D, eps, tmp);
        for (int i = 0; i < D; i++) xn[i] = tmp[i] * anorm[i];
        matvec(wq, H*HD, D, xn, qp);
        matvec(wk, HKV*HD, D, xn, kp);
        matvec(wv, HKV*HD, D, xn, v);
        for (int h = 0; h < H; h++) {
            rmsnorm(qp + h*HD, HD, eps, tmp);
            for (int j = 0; j < HD; j++) qr[h*HD + j] = tmp[j] * qn[j];
        }
        for (int h = 0; h < HKV; h++) {
            rmsnorm(kp + h*HD, HD, eps, tmp);
            for (int j = 0; j < HD; j++) kr[h*HD + j] = tmp[j] * kn[j];
        }
        double qpre[H*HD], kpre[HKV*HD];
        memcpy(qpre, qr, sizeof qpre); memcpy(kpre, kr, sizeof kpre); // pre-rope snapshot
        // NEOX rope (identity at p=0)
        for (int h = 0; h < H; h++) for (int j = 0; j < HD/2; j++) {
            double f = pow(theta, -2.0 * j / HD), a = p * f, c = cos(a), s = sin(a);
            double x1 = qr[h*HD + j], x2 = qr[h*HD + j + HD/2];
            qr[h*HD + j] = x1 * c - x2 * s; qr[h*HD + j + HD/2] = x2 * c + x1 * s;
        }
        for (int h = 0; h < HKV; h++) for (int j = 0; j < HD/2; j++) {
            double f = pow(theta, -2.0 * j / HD), a = p * f, c = cos(a), s = sin(a);
            double x1 = kr[h*HD + j], x2 = kr[h*HD + j + HD/2];
            kr[h*HD + j] = x1 * c - x2 * s; kr[h*HD + j + HD/2] = x2 * c + x1 * s;
        }
        memcpy(kc[p], kr, sizeof kr); memcpy(vc[p], v, sizeof v);
        static double attn32[H*HD];
        for (int h = 0; h < H; h++) {
            int kvh = h / (H / HKV); // GQA group
            double sc[64], m = -1e300, z = 0;
            for (int j = 0; j <= p; j++) {
                double d0 = 0; for (int i = 0; i < HD; i++) d0 += qr[h*HD+i] * kc[j][kvh*HD+i];
                sc[j] = d0 * kq; if (sc[j] > m) m = sc[j];
            }
            for (int j = 0; j <= p; j++) { sc[j] = exp(sc[j] - m); z += sc[j]; }
            for (int j = 0; j <= p; j++) sc[j] /= z;
            for (int i = 0; i < HD; i++) { double a = 0; for (int j = 0; j <= p; j++) a += sc[j] * vc[j][kvh*HD+i]; attn32[h*HD+i] = a; }
        }
        matvec(wo, D, H*HD, attn32, t);
        for (int i = 0; i < D; i++) cur[i] = t[i] + x[i];

        // ---- MoE
        rmsnorm(cur, D, eps, tmp);
        for (int i = 0; i < D; i++) n2[i] = tmp[i] * fnorm[i];
        matvec(winp, NE, D, n2, probs);
        { double m = -1e300, z = 0;
          for (int e = 0; e < NE; e++) if (probs[e] > m) m = probs[e];
          for (int e = 0; e < NE; e++) { probs[e] = exp(probs[e] - m); z += probs[e]; }
          for (int e = 0; e < NE; e++) probs[e] /= z; }
        for (int u = 0; u < KU; u++) {
            int bi = -1; double bv = -1;
            for (int e = 0; e < NE; e++) {
                int taken = 0; for (int u2 = 0; u2 < u; u2++) if (ids[u2] == e) taken = 1;
                if (!taken && (bi < 0 || probs[e] > bv)) { bv = probs[e]; bi = e; }
            }
            ids[u] = bi; wgt[u] = bv;
        }
        double ws = 0; for (int u = 0; u < KU; u++) ws += wgt[u];
        if (ws < 6.103515625e-5) ws = 6.103515625e-5;
        for (int u = 0; u < KU; u++) wgt[u] /= ws;
        for (int i = 0; i < D; i++) moe[i] = 0;
        static double up[FF], gt[FF], dn[D];
        for (int u = 0; u < KU; u++) {
            int e = ids[u];
            matvec(wgu + (long) e * FF * D, FF, D, n2, gt);
            matvec(wup + (long) e * FF * D, FF, D, n2, up);
            for (int j = 0; j < FF; j++) up[j] = gt[j] / (1.0 + exp(-gt[j])) * up[j]; // silu(gate)*up
            matvec(wdn + (long) e * D * FF, D, FF, up, dn);
            for (int i = 0; i < D; i++) moe[i] += wgt[u] * dn[i];
        }
        for (int i = 0; i < D; i++) inp[i] = cur[i] + moe[i];

        // ---- output
        rmsnorm(inp, D, eps, tmp);
        for (int i = 0; i < D; i++) t[i] = tmp[i] * onorm[i];
        matvec(outw, V, D, t, logits);

        dumpf32(outdir, p, "normed", xn, D);
        dumpf32(outdir, p, "q_raw", qp, H*HD);
        dumpf32(outdir, p, "k_raw", kp, HKV*HD);
        dumpf32(outdir, p, "q_pre", qpre, H*HD);
        dumpf32(outdir, p, "k_pre", kpre, HKV*HD);
        dumpf32(outdir, p, "v", v, HKV*HD);
        dumpf32(outdir, p, "q_rope", qr, H*HD);
        dumpf32(outdir, p, "k_rope", kr, HKV*HD);
        dumpf32(outdir, p, "attn", attn32, H*HD);
        dumpf32(outdir, p, "cur", cur, D);
        dumpf32(outdir, p, "n2", n2, D);
        dumpf32(outdir, p, "probs", probs, NE);
        { char pp[512]; snprintf(pp, sizeof pp, "%s/p%d_ids.bin", outdir, p);
          FILE * f = fopen(pp, "w"); fwrite(ids, 4, KU, f); fclose(f); }
        dumpf32(outdir, p, "weights", wgt, KU);
        dumpf32(outdir, p, "moe", moe, D);
        dumpf32(outdir, p, "inpL_out", inp, D);
        dumpf32(outdir, p, "out_normed", t, D);
        dumpf32(outdir, p, "logits", logits, V);
        fprintf(stderr, "pos %d done\n", p);
    }
    fprintf(stderr, "ref-forward done\n");
    return 0;
}
