/*
 * hoec2_ntt64.c — Zero-FP Exact 64x64 2D-NTT Optical Rule Lens over F_998244353
 *
 * Owner & Author: David Tom Foss / Wirkung Inc. (https://wirku.ng)
 * License: PolyForm-Noncommercial-1.0.0
 */
#include "prism_core.h"

#ifndef PRISM_NTT_N
#define PRISM_NTT_N    64u
#define PRISM_NTT_MOD  998244353u
#define PRISM_NTT_PRIM 3u
#endif

uint32_t prism_modpow(uint32_t base, uint32_t exp) {
    uint64_t res = 1ULL;
    uint64_t b = base % PRISM_NTT_MOD;
    while (exp > 0u) {
        if (exp & 1u) res = (res * b) % PRISM_NTT_MOD;
        b = (b * b) % PRISM_NTT_MOD;
        exp >>= 1u;
    }
    return (uint32_t)res;
}

void prism_ntt64(uint32_t a[PRISM_NTT_N], int invert) {
    for (uint32_t i = 1u, j = 0u; i < PRISM_NTT_N; ++i) {
        uint32_t bit = PRISM_NTT_N >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            uint32_t t = a[i];
            a[i] = a[j];
            a[j] = t;
        }
    }

    for (uint32_t len = 2u; len <= PRISM_NTT_N; len <<= 1u) {
        uint32_t wlen = prism_modpow(PRISM_NTT_PRIM, (PRISM_NTT_MOD - 1u) / len);
        if (invert) wlen = prism_modpow(wlen, PRISM_NTT_MOD - 2u);
        uint32_t half = len >> 1u;
        for (uint32_t i = 0u; i < PRISM_NTT_N; i += len) {
            uint64_t w = 1ULL;
            for (uint32_t j = 0u; j < half; ++j) {
                uint32_t u = a[i + j];
                uint32_t v = (uint32_t)(((uint64_t)a[i + j + half] * w) % PRISM_NTT_MOD);
                uint32_t s = u + v;
                if (s >= PRISM_NTT_MOD) s -= PRISM_NTT_MOD;
                uint32_t d = (u >= v) ? (u - v) : (u + PRISM_NTT_MOD - v);
                a[i + j] = s;
                a[i + j + half] = d;
                w = (w * wlen) % PRISM_NTT_MOD;
            }
        }
    }

    if (invert) {
        uint32_t inv_n = prism_modpow(PRISM_NTT_N, PRISM_NTT_MOD - 2u);
        for (uint32_t i = 0u; i < PRISM_NTT_N; ++i) {
            a[i] = (uint32_t)(((uint64_t)a[i] * inv_n) % PRISM_NTT_MOD);
        }
    }
}

int prism_hoec2_apply_lens(
    const uint32_t data[PRISM_NTT_N],
    const uint32_t op[PRISM_NTT_N],
    uint32_t out_field[PRISM_NTT_N * PRISM_NTT_N],
    uint32_t out_conv[PRISM_NTT_N],
    uint32_t *out_max_err
) {
    if (!data || !op || !out_field || !out_conv) return -1;
    uint32_t d_hat[PRISM_NTT_N];
    uint32_t o_hat[PRISM_NTT_N];
    for (uint32_t i = 0u; i < PRISM_NTT_N; ++i) {
        d_hat[i] = data[i] % PRISM_NTT_MOD;
        o_hat[i] = op[i] % PRISM_NTT_MOD;
    }
    prism_ntt64(d_hat, 0);
    prism_ntt64(o_hat, 0);

    for (uint32_t i = 0u; i < PRISM_NTT_N; ++i) {
        uint64_t di = d_hat[i];
        uint32_t *row = out_field + (size_t)i * PRISM_NTT_N;
        for (uint32_t j = 0u; j < PRISM_NTT_N; ++j) {
            row[j] = (uint32_t)((di * o_hat[j]) % PRISM_NTT_MOD);
        }
    }

    for (uint32_t k = 0u; k < PRISM_NTT_N; ++k) {
        out_conv[k] = out_field[k * PRISM_NTT_N + k];
    }
    prism_ntt64(out_conv, 1);

    uint32_t max_err = 0u;
    for (uint32_t t = 0u; t < PRISM_NTT_N; ++t) {
        uint64_t acc = 0ULL;
        for (uint32_t j = 0u; j < PRISM_NTT_N; ++j) {
            uint32_t dj = data[j] % PRISM_NTT_MOD;
            uint32_t oj = op[(t + PRISM_NTT_N - j) & (PRISM_NTT_N - 1u)] % PRISM_NTT_MOD;
            acc = (acc + (uint64_t)dj * oj) % PRISM_NTT_MOD;
        }
        uint32_t ref = (uint32_t)acc;
        uint32_t err = (out_conv[t] >= ref) ? (out_conv[t] - ref) : (ref - out_conv[t]);
        if (err > max_err) max_err = err;
    }
    if (out_max_err) *out_max_err = max_err;
    return (max_err == 0u) ? 0 : -1;
}
