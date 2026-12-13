/* o1 PRISM 0.1 | David Tom Foss / Wirkung Inc., 2026 | PolyForm-Noncommercial-1.0.0
Native integer inference. Uses zlib for the cold checkpoint. */
#define _POSIX_C_SOURCE 200809L
#include "o1_field.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zlib.h>

#define VIEW8_HEADER_BYTES 32u
#define VIEW8_ATOM_BYTES 160u
#define MIND_VOCAB_SIZE 4096u
#define MIND_MAX_SLOTS 32u
#define MIND_MAX_PROMPT 512u
#define MIND_MAX_PENDING 96u

typedef struct __attribute__((packed)) {
    uint8_t magic[8]; /* "CAUSWT8\0" */
    uint32_t n_atoms;
    uint32_t vocab_size; /* 4096 */
    int32_t foss_gate_q12;
    int32_t top_k_atoms;
    uint32_t body_crc32;
    uint32_t reserved;
} CauswtV8Header;

typedef struct __attribute__((packed)) {
    uint8_t domain_id;
    uint8_t torus_class;
    int16_t g_scale_q12;
    int16_t u_scale_q12;
    int16_t sharp_q8;
    uint32_t atom_hash;
    uint8_t g_trit_256[52];
    uint8_t u_bits_256[32];
    uint16_t tok_ids[16];
    int16_t tok_lg_q8[16];
} CauswtV8Atom;

typedef struct __attribute__((packed)) {
    uint8_t magic[8]; /* "GOLAY24I" */
    uint32_t n_atoms;
    uint32_t n_buckets; /* 4096 */
    uint8_t proj_idx[24];
} Golay24IdxHeader;

/* 4.16 KB L1D-resident Zero-FP 4-Band Optical Hypercodec Carrier (0 B/tok KV!) */
typedef struct {
    int32_t b0[256];     /* Band 0: h_fast  (p=0.50,  shift +1) */
    int32_t b1[256];     /* Band 1: h_mid   (p=0.80,  shift +5) */
    int32_t b2[256];     /* Band 2: h_slow  (p=0.94,  shift 0)  */
    int32_t b3[256];     /* Band 3: h_ultra (p=0.985, shift 0)  */
    int32_t fast_p1[40]; /* 1-step delayed h_fast[:40]          */
    uint32_t iq_phase_acc;
    uint32_t step_count;
} MindCarrierState;

typedef struct {
    int8_t k_start_i8[256];
    int8_t k_stop_i8[256];
    int64_t stop_thr_dot; /* exact integer 0.55 * norm(k_stop_i8) * 4096 */
    uint16_t close_toks[8];
    uint32_t n_close_toks;
    uint32_t valid;
} MindSlotDef;

typedef struct {
    uint32_t n_prompt_toks;
    uint32_t n_gen_toks;
    uint32_t fired_steps;
    uint32_t pointer_copies;
    uint32_t abstained;
    uint32_t top_domain_id;
    uint64_t prefill_ns;
    uint64_t decode_ns;
    uint64_t total_ns;
    uint32_t out_utf8_len;
    uint32_t active_atoms;
    int32_t last_sig8[8];
} MindGenReport;

typedef struct {
    uint16_t tok_id;
    uint16_t len;
    uint32_t off;
} VocabBucketItem;

typedef struct {
    CauswtV8Header hdr;

    Golay24IdxHeader ghdr;
    uint32_t h_rows12[12];
    uint32_t syn_lut4096[4096];
    uint32_t cw24_4096[4096];
    uint32_t csr_offsets[4097];
    uint32_t *csr_atoms;
    int32_t mu_fs_q16[256];
    int32_t mu_top_q16[256];
    int32_t mu_fast_q16[256];
    MindSlotDef slots[MIND_MAX_SLOTS];
    uint8_t tmask[MIND_VOCAB_SIZE];

    /* Embedded O15VOCB1 (29,388 B) standalone Zero-UNK 4096 codec */
    uint8_t *vocab_blob;
    uint32_t vocab_blob_len;
    uint32_t tok_off[MIND_VOCAB_SIZE];
    uint16_t tok_len[MIND_VOCAB_SIZE];
    uint32_t pair_off[257];
    VocabBucketItem *pair_items;
    uint32_t n_pair_items;
} MindLiveBank;

static inline uint64_t mind_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint32_t mind_crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static inline uint64_t u64_isqrt(uint64_t x) {
    if (x == 0u)
        return 0u;
    uint64_t r = 0u;
    uint64_t bit = 1ULL << 62;
    while (bit > x)
        bit >>= 2;
    while (bit != 0u) {
        if (x >= r + bit) {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return r;
}

static inline uint64_t splitmix64_step(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static void fwht256_i64(int64_t *v) {
    for (int h = 1; h < 256; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < 256; i += step) {
            for (int j = i; j < i + h; ++j) {
                int64_t a = v[j];
                int64_t b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
}

void view8_pack_trit256(const int8_t *trits_256, uint8_t *out_52b) {
    for (int b = 0; b < 51; ++b) {
        int base = b * 5;
        uint32_t v = 0, mult = 1;
        for (int k = 0; k < 5; ++k) {
            int t = (int)trits_256[base + k];
            uint32_t d = (t < 0) ? 0u : ((t == 0) ? 1u : 2u);
            v += d * mult;
            mult *= 3u;
        }
        out_52b[b] = (uint8_t)v;
    }
    int t255 = (int)trits_256[255];
    out_52b[51] = (uint8_t)((t255 < 0) ? 0u : ((t255 == 0) ? 1u : 2u));
}

static inline int is_punct_or_ws_byte(uint16_t tid) {
    if (tid >= 256u)
        return 0;
    return (tid == ' ' || tid == '\n' || tid == '\r' || tid == '\t' || tid == '.' || tid == '?' ||
            tid == '!' || tid == ',' || tid == ':');
}

void mind_carrier_reset(MindCarrierState *st) {
    if (!st)
        return;
    memset(st, 0, sizeof(*st));
}

void mind_carrier_step(MindCarrierState *st, uint16_t tid, uint32_t iq_phase) {
    uint64_t seed = ((uint64_t)(tid + 1u)) * 0xD1B54A32D192ED03ULL;
    uint64_t bits[4];
    bits[0] = splitmix64_step(seed + 0x1111111111111111ULL);
    bits[1] = splitmix64_step(seed + 0x2222222222222222ULL);
    bits[2] = splitmix64_step(seed + 0x3333333333333333ULL);
    bits[3] = splitmix64_step(seed + 0x4444444444444444ULL);

    /* Save 1-step fast history before advancing b0 */
    memcpy(st->fast_p1, st->b0, 40u * sizeof(int32_t));

    int32_t next_b0[256];
    int32_t next_b1[256];
    int32_t amp_fast = 4096;
    int32_t amp_slow = is_punct_or_ws_byte(tid) ? 1024 : 4096;

    /* Q16.16 decay and drive coefficients:
     *   b0 (fast):  p=0.500 (32768), q=0.866 (56756), cyclic shift +1
     *   b1 (mid):   p=0.800 (52429), q=0.600 (39322), cyclic shift +5
     *   b2 (slow):  p=0.940 (61604), q=0.341 (22360), shift 0 (shift-invariant topic!)
     *   b3 (ultra): p=0.985 (64553), q=0.172 (11303), shift 0 (long-horizon tool/domain!)
     */
    for (int d = 0; d < 256; ++d) {
        int sgn = (int)((bits[d >> 6] >> (d & 63)) & 1ULL) ? 1 : -1;
        int64_t ef = (int64_t)(sgn * amp_fast);
        int64_t es = (int64_t)(sgn * amp_slow);

        int d0 = (d - 1) & 255;
        int d1 = (d - 5) & 255;
        next_b0[d] = (int32_t)(((int64_t)32768 * (int64_t)st->b0[d0] + (int64_t)56756 * ef) >> 16);
        next_b1[d] = (int32_t)(((int64_t)52429 * (int64_t)st->b1[d1] + (int64_t)39322 * ef) >> 16);
        st->b2[d] = (int32_t)(((int64_t)61604 * (int64_t)st->b2[d] + (int64_t)22360 * es) >> 16);
        st->b3[d] = (int32_t)(((int64_t)64553 * (int64_t)st->b3[d] + (int64_t)11303 * es) >> 16);
    }
    memcpy(st->b0, next_b0, sizeof(next_b0));
    memcpy(st->b1, next_b1, sizeof(next_b1));
    st->iq_phase_acc = (st->iq_phase_acc * 1664525u + 1013904223u) ^ iq_phase ^ (uint32_t)tid;
    st->step_count++;
}

void mind_carrier_raw_features(const MindCarrierState *st, int32_t raw_fs_256[256],
                               int32_t raw_top_256[256], int32_t raw_fast_256[256]) {
    /* h_topic = (3 * b2 + b3) >> 2 (shift-invariant semantic & schema blend) */
    for (int d = 0; d < 256; ++d) {
        raw_top_256[d] = (int32_t)(((int64_t)st->b2[d] * 3LL + (int64_t)st->b3[d]) >> 2);
    }
    if (raw_fast_256) {
        memcpy(raw_fast_256, st->b0, 256u * sizeof(int32_t));
    }
    /* q_fs layout: [b0_cur[:40], b0_p1[:40], b1_cur[:48], h_topic[:128]] = 256D! */
    for (int d = 0; d < 40; ++d)
        raw_fs_256[d] = st->b0[d];
    for (int d = 0; d < 40; ++d)
        raw_fs_256[40 + d] = st->fast_p1[d];
    for (int d = 0; d < 48; ++d)
        raw_fs_256[80 + d] = st->b1[d];
    for (int d = 0; d < 128; ++d)
        raw_fs_256[128 + d] = raw_top_256[d];
}

void mind_norm_centered_q12(const int32_t raw_256[256], const int32_t mu_256[256],
                            int32_t out_q12[256]) {
    int64_t c[256];
    uint64_t sum_sq = 0u;
    for (int d = 0; d < 256; ++d) {
        int64_t v = (int64_t)raw_256[d] - (mu_256 ? (int64_t)mu_256[d] : 0LL);
        c[d] = v;
        sum_sq += (uint64_t)(v * v);
    }
    uint64_t nrm = u64_isqrt(sum_sq);
    if (nrm == 0u) {
        memset(out_q12, 0, 256u * sizeof(int32_t));
        return;
    }
    int64_t denom = (int64_t)nrm;
    for (int d = 0; d < 256; ++d) {
        out_q12[d] = (int32_t)((c[d] * 4096LL) / denom);
    }
}

void mind_carrier_sig8_c11(const MindCarrierState *st, int32_t out_sig8[8]) {
    if (!st || !out_sig8)
        return;
    for (int k = 0; k < 8; ++k) {
        int64_t acc = 0;
        int base = k * 32;
        for (int j = 0; j < 32; ++j) {
            acc += (int64_t)st->b0[base + j] + (int64_t)st->b2[base + j];
        }
        out_sig8[k] = (int32_t)(acc >> 5);
    }
}

/* Reconstruct CAUSWT8 gate and topic keys from a carrier observation. */
void mind_pack_atom_c11(uint8_t domain_id, uint8_t torus_class, const int32_t q_fs_q12[256],
                        const int32_t q_top_q12[256], const uint16_t tok_ids_16[16],
                        const int16_t tok_lg_q8_16[16], int16_t sharp_q8, CauswtV8Atom *out_atom) {
    memset(out_atom, 0, sizeof(*out_atom));
    int64_t gw[256], uw[256];
    for (int i = 0; i < 256; ++i) {
        gw[i] = (int64_t)q_fs_q12[i];
        uw[i] = (int64_t)q_top_q12[i];
    }
    fwht256_i64(gw);
    fwht256_i64(uw);
    for (int i = 0; i < 256; ++i) {
        gw[i] >>= 4;
        uw[i] >>= 4;
    }

    int64_t sum_abs_gw = 0;
    for (int i = 0; i < 256; ++i)
        sum_abs_gw += (gw[i] >= 0 ? gw[i] : -gw[i]);
    int64_t thr = (sum_abs_gw * 65LL) / 25600LL;
    if (thr < 1LL)
        thr = 1LL;

    int8_t tr[256];
    int64_t self_dot_g = 0;
    for (int i = 0; i < 256; ++i) {
        if (gw[i] > thr) {
            tr[i] = 1;
            self_dot_g += gw[i];
        } else if (gw[i] < -thr) {
            tr[i] = -1;
            self_dot_g -= gw[i];
        } else {
            tr[i] = 0;
        }
    }
    if (self_dot_g < 1LL)
        self_dot_g = 1LL;
    int64_t g_sc = (4096LL * 4096LL) / self_dot_g;
    if (g_sc < 1LL)
        g_sc = 1LL;
    if (g_sc > 32767LL)
        g_sc = 32767LL;
    view8_pack_trit256(tr, out_atom->g_trit_256);

    int64_t self_dot_u = 0;
    for (int b = 0; b < 32; ++b) {
        uint8_t bv = 0u;
        int base = b * 8;
        for (int k = 0; k < 8; ++k) {
            if (uw[base + k] >= 0) {
                bv |= (uint8_t)(1u << k);
                self_dot_u += uw[base + k];
            } else {
                self_dot_u -= uw[base + k];
            }
        }
        out_atom->u_bits_256[b] = bv;
    }
    if (self_dot_u < 1LL)
        self_dot_u = 1LL;
    int64_t u_sc = (4096LL * 4096LL) / self_dot_u;
    if (u_sc < 1LL)
        u_sc = 1LL;
    if (u_sc > 32767LL)
        u_sc = 32767LL;

    out_atom->domain_id = domain_id;
    out_atom->torus_class = torus_class;
    out_atom->g_scale_q12 = (int16_t)g_sc;
    out_atom->u_scale_q12 = (int16_t)u_sc;
    out_atom->sharp_q8 = sharp_q8;
    out_atom->atom_hash = mind_crc32_ieee(out_atom->g_trit_256, 84u);
    for (int j = 0; j < 16; ++j) {
        out_atom->tok_ids[j] = tok_ids_16[j];
        out_atom->tok_lg_q8[j] = tok_lg_q8_16[j];
    }
}

static inline void build_u_nib_lut(const int64_t *uw, int32_t lut[64][16]) {
    for (int n = 0; n < 64; ++n) {
        int base = n << 2;
        int32_t w0 = (int32_t)uw[base];
        int32_t w1 = (int32_t)uw[base + 1];
        int32_t w2 = (int32_t)uw[base + 2];
        int32_t w3 = (int32_t)uw[base + 3];
        int32_t *row = lut[n];
        for (int m = 0; m < 16; ++m) {
            row[m] = ((m & 1) ? w0 : -w0) + ((m & 2) ? w1 : -w1) + ((m & 4) ? w2 : -w2) +
                     ((m & 8) ? w3 : -w3);
        }
    }
}

static inline int64_t dot_bits256_nib_i64(const uint8_t *bits32, const int32_t lut[64][16]) {
    int64_t acc = 0;
    for (int b = 0; b < 32; ++b) {
        uint8_t byte_v = bits32[b];
        acc += (int64_t)lut[b << 1][byte_v & 15u] + (int64_t)lut[(b << 1) | 1][byte_v >> 4];
    }
    return acc;
}

static inline void build_g_trit_lut(const int64_t *xw, int32_t lut[51][256]) {
    for (int b = 0; b < 51; ++b) {
        int base = b * 5;
        int32_t x0 = (int32_t)xw[base];
        int32_t x1 = (int32_t)xw[base + 1];
        int32_t x2 = (int32_t)xw[base + 2];
        int32_t x3 = (int32_t)xw[base + 3];
        int32_t x4 = (int32_t)xw[base + 4];
        int32_t *row = lut[b];
        int idx = 0;
        for (int d4 = -1; d4 <= 1; ++d4) {
            int32_t s4 = (d4 == 1) ? x4 : ((d4 == -1) ? -x4 : 0);
            for (int d3 = -1; d3 <= 1; ++d3) {
                int32_t s3 = s4 + ((d3 == 1) ? x3 : ((d3 == -1) ? -x3 : 0));
                for (int d2 = -1; d2 <= 1; ++d2) {
                    int32_t s2 = s3 + ((d2 == 1) ? x2 : ((d2 == -1) ? -x2 : 0));
                    for (int d1 = -1; d1 <= 1; ++d1) {
                        int32_t s1 = s2 + ((d1 == 1) ? x1 : ((d1 == -1) ? -x1 : 0));
                        row[idx++] = s1 - x0;
                        row[idx++] = s1;
                        row[idx++] = s1 + x0;
                    }
                }
            }
        }
        for (int pad = 243; pad < 256; ++pad)
            row[pad] = 0;
    }
}

static inline int64_t dot_trit256_lut_i64(const uint8_t *packed_52b, const int32_t g_lut[51][256],
                                          int64_t x255) {
    int64_t acc = 0;
    for (int b = 0; b < 51; ++b)
        acc += (int64_t)g_lut[b][packed_52b[b]];
    uint32_t vl = (uint32_t)packed_52b[51];
    if (vl == 2u)
        acc += x255;
    else if (vl == 0u)
        acc -= x255;
    return acc;
}

static inline uint32_t golay24_decode_bucket12_0mul(uint32_t w24, const uint32_t *h_rows12,
                                                    const uint32_t *syn_lut4096) {
    uint32_t w = w24 & 0xFFFFFFu;
    uint32_t syn = 0u;
    for (int b = 0; b < 12; ++b) {
        uint32_t par = (uint32_t)__builtin_popcount(w & h_rows12[b]) & 1u;
        syn |= (par << b);
    }
    uint32_t err = syn_lut4096[syn];
    if (err & 0x80000000u) {
        uint32_t w1 = w ^ 1u;
        uint32_t syn1 = 0u;
        for (int b = 0; b < 12; ++b) {
            uint32_t par = (uint32_t)__builtin_popcount(w1 & h_rows12[b]) & 1u;
            syn1 |= (par << b);
        }
        uint32_t err1 = syn_lut4096[syn1];
        w = (err1 & 0x80000000u) ? w1 : (w1 ^ (err1 & 0xFFFFFFu));
    } else {
        w ^= (err & 0xFFFFFFu);
    }
    return w & 0xFFFu;
}

static int vocabulary(MindLiveBank *bank, const uint8_t *buf, const uint8_t *end) {
    if (end - buf != 18254 || buf[0] != 120 || buf[1] != 14)
        return -1;
    const uint32_t n_crys = 3704u;
    uint32_t offs[3705] = {0};
    for (unsigned i = 0; i < 3704; i++)
        offs[i + 1] = offs[i] + buf[i + 2];
    size_t off_end = 3706, blob_len = 14548;
    if (offs[3704] != blob_len)
        return -1;
    /* Store 256 raw single bytes at the front of vocab_blob, followed by crystal blob */
    bank->vocab_blob_len = (uint32_t)(256u + blob_len);
    bank->vocab_blob = (uint8_t *)malloc(bank->vocab_blob_len);
    if (!bank->vocab_blob) {
        return -8;
    }
    for (uint32_t b = 0; b < 256u; ++b) {
        bank->vocab_blob[b] = (uint8_t)b;
        bank->tok_off[b] = b;
        bank->tok_len[b] = 1u;
    }
    memcpy(bank->vocab_blob + 256u, buf + off_end, blob_len);
    for (uint32_t idx = 0; idx < n_crys; ++idx) {
        uint32_t s0 = offs[idx], s1 = offs[idx + 1u];
        uint32_t tid = 264u + idx;
        bank->tok_off[tid] = 256u + s0;
        bank->tok_len[tid] = (uint16_t)(s1 - s0);
    }

    /* Build first-byte CSR buckets sorted by descending crystal length */
    uint32_t *counts = (uint32_t *)calloc(256u, sizeof(uint32_t));
    if (!counts) {
        return -9;
    }
    uint32_t total_items = 0;
    for (uint32_t idx = 0; idx < n_crys; ++idx) {
        uint32_t tid = 264u + idx;
        if (bank->tok_len[tid] >= 2u) {
            const uint8_t *p = bank->vocab_blob + bank->tok_off[tid];
            uint32_t k2 = p[0];
            counts[k2]++;
            total_items++;
        }
    }
    bank->pair_off[0] = 0u;
    for (uint32_t k = 0; k < 256u; ++k)
        bank->pair_off[k + 1u] = bank->pair_off[k] + counts[k];
    bank->n_pair_items = total_items;
    bank->pair_items =
        (VocabBucketItem *)malloc((size_t)(total_items + 1u) * sizeof(VocabBucketItem));
    uint32_t *cursor = (uint32_t *)malloc(256u * sizeof(uint32_t));
    if (!bank->pair_items || !cursor) {
        free(cursor);
        free(counts);
        return -10;
    }
    memcpy(cursor, bank->pair_off, 256u * sizeof(uint32_t));
    for (uint32_t idx = 0; idx < n_crys; ++idx) {
        uint32_t tid = 264u + idx;
        if (bank->tok_len[tid] >= 2u) {
            const uint8_t *p = bank->vocab_blob + bank->tok_off[tid];
            uint32_t k2 = p[0];
            uint32_t pos = cursor[k2]++;
            bank->pair_items[pos].tok_id = (uint16_t)tid;
            bank->pair_items[pos].len = bank->tok_len[tid];
            bank->pair_items[pos].off = bank->tok_off[tid];
        }
    }
    /* Insertion-sort each tiny bucket by descending length (longest-match first) */
    for (uint32_t k = 0; k < 256u; ++k) {
        uint32_t s = bank->pair_off[k], e = bank->pair_off[k + 1u];
        for (uint32_t i = s + 1u; i < e; ++i) {
            VocabBucketItem key = bank->pair_items[i];
            uint32_t j = i;
            while (j > s && bank->pair_items[j - 1u].len < key.len) {
                bank->pair_items[j] = bank->pair_items[j - 1u];
                --j;
            }
            bank->pair_items[j] = key;
        }
    }
    free(cursor);
    free(counts);

    return 0;
}

int mind_vocab_encode_c11(const MindLiveBank *bank, const uint8_t *utf8, uint32_t utf8_len,
                          uint16_t *out_toks, uint32_t max_toks) {
    if (!bank || !utf8 || !out_toks)
        return -1;
    uint32_t i = 0, out_n = 0;
    while (i < utf8_len && out_n < max_toks) {
        int matched = 0;
        if (i + 1u < utf8_len) {
            uint32_t k2 = utf8[i];
            uint32_t s = bank->pair_off[k2], e = bank->pair_off[k2 + 1u];
            for (uint32_t p = s; p < e; ++p) {
                uint32_t clen = bank->pair_items[p].len;
                if (i + clen <= utf8_len &&
                    memcmp(utf8 + i, bank->vocab_blob + bank->pair_items[p].off, clen) == 0) {
                    out_toks[out_n++] = bank->pair_items[p].tok_id;
                    i += clen;
                    matched = 1;
                    break;
                }
            }
        }
        if (!matched) {
            out_toks[out_n++] = (uint16_t)utf8[i++];
        }
    }
    return (int)out_n;
}

int mind_vocab_decode_c11(const MindLiveBank *bank, const uint16_t *toks, uint32_t n_toks,
                          uint8_t *out_utf8, uint32_t max_utf8) {
    if (!bank || !toks || !out_utf8)
        return -1;
    uint32_t pos = 0;
    for (uint32_t t = 0; t < n_toks; ++t) {
        uint16_t tid = toks[t];
        if (tid >= MIND_VOCAB_SIZE)
            continue;
        uint16_t len = bank->tok_len[tid];
        if (len == 0u || pos + len >= max_utf8)
            continue;
        memcpy(out_utf8 + pos, bank->vocab_blob + bank->tok_off[tid], len);
        pos += len;
    }
    if (max_utf8 > 0u)
        out_utf8[pos < max_utf8 ? pos : (max_utf8 - 1u)] = '\0';
    return (int)pos;
}

static uint16_t atom_golay_bucket(const MindLiveBank *bank, const CauswtV8Atom *at) {
    uint32_t w24 = 0u;
    for (int k = 0; k < 24; ++k) {
        uint8_t bit_idx = bank->ghdr.proj_idx[k];
        if ((at->u_bits_256[bit_idx >> 3] >> (bit_idx & 7)) & 1u) {
            w24 |= (1u << k);
        }
    }
    return (uint16_t)golay24_decode_bucket12_0mul(w24, bank->h_rows12, bank->syn_lut4096);
}

int mind_bank_set_slot(MindLiveBank *bank, uint32_t slot_id, const int8_t k_start_i8[256],
                       const int8_t k_stop_i8[256], const uint16_t *close_toks, uint32_t n_close) {
    if (!bank || slot_id >= MIND_MAX_SLOTS || !k_start_i8 || !k_stop_i8)
        return -1;
    MindSlotDef *sp = &bank->slots[slot_id];
    memcpy(sp->k_start_i8, k_start_i8, 256u);
    memcpy(sp->k_stop_i8, k_stop_i8, 256u);
    uint64_t sq_stop = 0u;
    for (int d = 0; d < 256; ++d)
        sq_stop += (uint64_t)((int64_t)k_stop_i8[d] * (int64_t)k_stop_i8[d]);
    uint64_t nrm_stop = u64_isqrt(sq_stop);
    /* 0.55 cosine threshold in Q12 integer units */
    sp->stop_thr_dot = (int64_t)((55ULL * nrm_stop * 4096ULL) / 100ULL);
    if (n_close > 8u)
        n_close = 8u;
    for (uint32_t i = 0; i < n_close; ++i)
        sp->close_toks[i] = close_toks[i];
    sp->n_close_toks = n_close;
    sp->valid = 1u;
    return 0;
}

/* Split keys and value tables. Both are shared, only the references are per atom. */
typedef struct __attribute__((packed)) {
    uint8_t domain_id, torus_class;
    int16_t g_scale_q12, u_scale_q12, sharp_q8;
    uint32_t atom_hash;
    uint16_t k, t, v;
} Ref;
typedef struct {
    uint8_t g[52], u[32];
} Key;
_Static_assert(sizeof(Ref) == 18 && sizeof(Key) == 84, "unexpected atom layout");
typedef struct {
    MindLiveBank bank;
    Ref refs[1902];
    Key keys[1640];
    uint16_t tokens[857][16];
    int16_t logits[135][16];
    int32_t shift[2][4][256], prior[2][40], mid2[2][4][256];
    O1Field field;
    O1Pauli effects[9];
    int16_t gain[9][3];
    uint32_t csr[1902];
} Prism;

static void syndrome(MindLiveBank *b, uint32_t err) {
    uint32_t s = 0;
    for (int i = 0; i < 12; i++)
        s |= (__builtin_popcount(err & b->h_rows12[i]) & 1u) << i;
    b->syn_lut4096[s] = err;
}

static void paley(MindLiveBank *b) {
    for (unsigned i = 0; i < 4096; i++) {
        b->syn_lut4096[i] = 0x80000000u;
        uint32_t word = 0;
        for (int j = 0; j < 12; j++)
            if (i & (1u << j))
                word ^= b->h_rows12[j];
        b->cw24_4096[word & 4095] = word;
    }
    syndrome(b, 0);
    for (unsigned i = 0; i < 24; i++) {
        syndrome(b, 1u << i);
        for (unsigned j = i + 1; j < 24; j++) {
            uint32_t v = (1u << i) | (1u << j);
            syndrome(b, v);
            for (unsigned k = j + 1; k < 24; k++)
                syndrome(b, v | (1u << k));
        }
    }
}

static uint16_t next_u16(const uint8_t **p) {
    uint16_t v;
    memcpy(&v, *p, 2);
    *p += 2;
    return v;
}

static void capture(Prism *p, const MindCarrierState *st, int which, int sign) {
    const int32_t *x[4] = {st->b3, st->b2, st->b1, st->b0};
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 256; j++)
            p->shift[which][i][j] += sign * x[i][j];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 256; j++)
            p->mid2[which][i][j] += x[i][j];
    for (int j = 0; j < 40; j++)
        p->prior[which][j] += sign * st->fast_p1[j];
}

/* Rebuild the associative keys before serving. No episode text lookup at inference. */
static int rebuild(Prism *model, const uint8_t *p, const uint8_t *end) {
    MindLiveBank *b = &model->bank;
    if (end - p != 77546)
        return -1;
    const uint8_t *anchors = p;
    p += 4;
    for (int i = 0; i < 4; i++)
        if (anchors[i] >= 66)
            return -1;
    memcpy(b->mu_fs_q16, p, 1024);
    p += 1024;
    memcpy(b->mu_top_q16, p, 1024);
    p += 1024;
    memcpy(b->mu_fast_q16, p, 1024);
    p += 1024;
    for (int j = 0; j < 256; j++)
        b->tmask[j] = 1;
    for (int j = 264; j < 3968; j++)
        b->tmask[j] = 1;
    uint16_t close[3] = {34, 125, 125};
    for (int i = 0; i < 8; i++, p += 512)
        mind_bank_set_slot(b, i, (const int8_t *)p, (const int8_t *)p + 256, close, 3);
    memcpy(b->ghdr.proj_idx, p, 24);
    p += 24;
    memcpy(b->h_rows12, p, 48);
    p += 48;
    paley(b);
    memcpy(&b->hdr, p, 32);
    p += 40;
    if (b->hdr.n_atoms != 1902 || b->hdr.top_k_atoms != 2 || b->hdr.foss_gate_q12 != 3150 ||
        b->hdr.vocab_size != 4096)
        return -1;
    memcpy(model->tokens, p, sizeof(model->tokens));
    p += sizeof(model->tokens);
    memcpy(model->logits, p, sizeof(model->logits));
    p += sizeof(model->logits);
    for (int i = 0; i < 857; i++)
        for (int j = 0; j < 16; j++)
            if (model->tokens[i][j] >= 4096)
                return -1;
    uint16_t bucket[1902];
    uint32_t n = 0, nkeys = 0;
    uLong body = crc32(0L, Z_NULL, 0);
    const uint8_t *stop = end - 18254;
    for (int ep = 0; ep < 66; ep++) {
        if (stop - p < 4)
            return -1;
        unsigned n_in = next_u16(&p), n_out = next_u16(&p);
        if (n_in > 512 || !n_in || n + n_out > 1902 || stop - p < 2 * n_in + 8 * n_out)
            return -1;
#ifdef O1_CAPTURE_TRAJECTORY
        O1_CAPTURE_TRAJECTORY(ep,p,n_in,n,n_out);
#endif
        MindCarrierState state;
        mind_carrier_reset(&state);
        for (unsigned j = 0; j < n_in; j++)
            mind_carrier_step(&state, next_u16(&p), 0);
        for (int i = 0; i < 4; i++)
            if (ep == anchors[i])
                capture(model, &state, i / 2, (i & 1) ? 1 : -1);
        for (unsigned j = 0; j < n_out; j++, n++) {
            int32_t fs[256], tp[256], g[256], u[256];
            mind_carrier_raw_features(&state, fs, tp, NULL);
            mind_norm_centered_q12(fs, b->mu_fs_q16, g);
            mind_norm_centered_q12(tp, b->mu_top_q16, u);
            uint8_t domain = *p++, cls = *p++;
            uint16_t sharp = next_u16(&p), t = next_u16(&p), v = next_u16(&p);
            if (t >= 857 || v >= 135 || sharp > 512)
                return -1;
            CauswtV8Atom a;
            mind_pack_atom_c11(domain, cls, g, u, model->tokens[t], model->logits[v], sharp, &a);
            body = crc32(body, (const Bytef *)&a, sizeof a);
            bucket[n] = atom_golay_bucket(b, &a);
            b->csr_offsets[bucket[n] + 1]++;
            uint32_t k = 0;
            while (k < nkeys && memcmp(&model->keys[k], ((uint8_t *)&a) + 12, 84))
                k++;
            if (k == nkeys) {
                if (nkeys >= 1640)
                    return -1;
                memcpy(&model->keys[nkeys++], ((uint8_t *)&a) + 12, 84);
            }
            Ref *r = &model->refs[n];
            memcpy(r, &a, 12);
            r->k = k;
            r->t = t;
            r->v = v;
            mind_carrier_step(&state, a.tok_ids[0], 0);
        }
    }
    if (n != 1902 || nkeys != 1640 || body != b->hdr.body_crc32 || p != stop)
        return -1;
    for (int j = 0; j < 4096; j++)
        b->csr_offsets[j + 1] += b->csr_offsets[j];
    uint32_t cursor[4096];
    memcpy(cursor, b->csr_offsets, sizeof cursor);
    for (uint32_t i = 0; i < n; i++)
        model->csr[cursor[bucket[i]]++] = i;
    b->csr_atoms = model->csr;
    return vocabulary(b, p, end);
}

void o1_close(Prism *p) {
    if (!p)
        return;
    free(p->bank.vocab_blob);
    free(p->bank.pair_items);
    free(p);
}
Prism *o1_open(const char *path) {
    uint16_t little = 1;
    if (*(uint8_t *)&little != 1)
        return NULL;
    if (!path)
        return NULL;
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    uint8_t packet[131072];
    size_t n = fread(packet, 1, sizeof packet, f);
    int ok = feof(f);
    fclose(f);
    if (!ok || n <= 97 || memcmp(packet, "O1PRISM2", 8))
        return NULL;
    uint32_t size, sum;
    memcpy(&size, packet + 8, 4);
    memcpy(&sum, packet + 12, 4);
    if (size != 77546 || crc32(0, packet + 16, n - 16) != sum)
        return NULL;
    uint8_t *x = malloc(size);
    if (!x)
        return NULL;
    uLongf len = size;
    if (uncompress(x, &len, packet + 97, n - 97) != Z_OK || len != size) {
        free(x);
        return NULL;
    }
    Prism *p = calloc(1, sizeof *p);
    if (p && rebuild(p, x, x + size)) {
        o1_close(p);
        p = NULL;
    }
    free(x);
    if (!p)
        return NULL;
    o1_field_init(&p->field, NULL);
    const uint8_t *s = packet + 16;
    for (int t = 0; t < 9; t++) {
        uint32_t site = s[0] | ((uint32_t)s[1] << 8) | ((uint32_t)s[2] << 16);
        s += 3;
        uint16_t code;
        if (o1_site(&p->field, site, &code)) {
            o1_close(p);
            return NULL;
        }
        p->effects[t] = o1_pull(&p->field.total, code);
        if ((p->effects[t].xz & 0x3f3f) || o1_parity(p->effects[t].xz)) {
            o1_close(p);
            return NULL;
        }
        for (int k = 0; k < 3; k++)
            p->gain[t][k] = (int16_t)next_u16(&s);
    }
    return p;
}

/* One observation pair replaces a frame axis. Input states only. */
int o1_bind(Prism *p, unsigned axis, const char *from, const char *to) {
    if (!p || axis >= 2 || !from || !to)
        return -1;
    MindCarrierState states[2];
    for (int i = 0; i < 2; i++) {
        const char *text = i ? to : from;
        size_t n = strlen(text);
        if (n == 0 || n > 8192)
            return -2;
        uint16_t ids[513];
        int len = mind_vocab_encode_c11(&p->bank, (const uint8_t *)text, n, ids, 513);
        if (len <= 0 || len > 512)
            return -2;
        mind_carrier_reset(&states[i]);
        for (int j = 0; j < len; j++)
            mind_carrier_step(&states[i], ids[j], 0);
    }
    memset(p->shift[axis], 0, sizeof p->shift[axis]);
    memset(p->mid2[axis], 0, sizeof p->mid2[axis]);
    memset(p->prior[axis], 0, sizeof p->prior[axis]);
    capture(p, states, axis, -1);
    capture(p, states + 1, axis, 1);
    return 0;
}
static inline void shared_eval_atom_candidate(uint32_t a, const Ref *at, const Key *key,
                                              const int32_t u_nib_lut[64][16], const int64_t *xw,
                                              int32_t g_trit_lut[51][256], int *g_lut_built,
                                              int64_t x255, int64_t gate_thr, int top_k,
                                              int64_t *best_sc, int32_t *best_id,
                                              int32_t *diag_max_u, int32_t *diag_max_g) {
    int64_t u_q12 = (dot_bits256_nib_i64(key[at->k].u, u_nib_lut) * (int64_t)at->u_scale_q12) >> 12;
    if (diag_max_u && (int32_t)u_q12 > *diag_max_u)
        *diag_max_u = (int32_t)u_q12;
    if (u_q12 <= 3050LL)
        return;

    if (!(*g_lut_built)) {
        build_g_trit_lut(xw, g_trit_lut);
        *g_lut_built = 1;
    }
    int64_t g_q12 =
        (dot_trit256_lut_i64(key[at->k].g, g_trit_lut, x255) * (int64_t)at->g_scale_q12) >> 12;
    if (diag_max_g && (int32_t)g_q12 > *diag_max_g)
        *diag_max_g = (int32_t)g_q12;

    if (at->domain_id == 4u && u_q12 <= 3880LL)
        return;
    int64_t eff_thr = (at->domain_id == 4u) ? 3920LL : gate_thr;
    if (g_q12 <= eff_thr)
        return;

    int64_t excess = g_q12 - eff_thr;
    int64_t e2 = (excess * excess) >> 10;
    int64_t u2 = (u_q12 * u_q12) >> 12;
    int64_t sc = (((e2 * excess) >> 10) * u2) >> 12;
    if (sc <= 0)
        sc = 1;

    if (sc > best_sc[top_k - 1]) {
        int pos = top_k - 1;
        while (pos > 0 && sc > best_sc[pos - 1]) {
            best_sc[pos] = best_sc[pos - 1];
            best_id[pos] = best_id[pos - 1];
            --pos;
        }
        best_sc[pos] = sc;
        best_id[pos] = (int32_t)a;
    }
}

static inline int shared_finalize_topk(uint32_t vocab_size, const Ref *atoms,
                                       const uint16_t (*tokens)[16], const int16_t (*logits)[16],
                                       int top_k, const int64_t *best_sc, const int32_t *best_id,
                                       int32_t *out_delta_q8, int32_t *out_stats) {
    int fired = 0;
    int64_t w_sum = 0;
    for (int k = 0; k < top_k; ++k) {
        if (best_id[k] >= 0 && best_sc[k] > 0) {
            ++fired;
            w_sum += best_sc[k];
        }
    }
    if (fired == 0 || w_sum == 0) {
        if (out_stats) {
            out_stats[0] = 0;
            out_stats[1] = 0;
            out_stats[2] = -1;
            out_stats[3] = 0;
        }
        return 0;
    }
    for (int k = 0; k < top_k; ++k) {
        int32_t aid = best_id[k];
        if (aid < 0 || best_sc[k] <= 0)
            continue;
        const Ref *at = &atoms[aid];
        int64_t w_q8 = (best_sc[k] * (int64_t)at->sharp_q8) / w_sum;
        for (int j = 0; j < 16; ++j) {
            uint16_t tid = tokens[at->t][j];
            int16_t lg = logits[at->v][j];
            if (tid < vocab_size && lg != 0) {
                out_delta_q8[tid] += (int32_t)((w_q8 * (int64_t)lg) >> 8);
            }
        }
    }
    if (out_stats) {
        out_stats[0] = fired;
        out_stats[1] = (int32_t)(best_sc[0] > 2147483647LL ? 2147483647LL : best_sc[0]);
        out_stats[2] = (int32_t)atoms[best_id[0]].domain_id;
        out_stats[3] = (int32_t)atoms[best_id[0]].torus_class;
    }
    return fired;
}

static int shared_exec_golay_internal(const CauswtV8Header *hdr, const Key *key,
                                      const uint16_t (*tokens)[16], const int16_t (*logits)[16],
                                      const Ref *atoms, const uint8_t proj_idx[24],
                                      const uint32_t *h_rows12, const uint32_t *syn_lut4096,
                                      const uint32_t *cw24_4096, const uint32_t *csr_offsets,
                                      const uint32_t *csr_atoms, const int32_t *q_fs_q12,
                                      const int32_t *q_top_q12, int32_t list_k,
                                      int32_t *out_delta_q8, int32_t *out_stats,
                                      int32_t *diag_max_u, int32_t *diag_max_g) {
    for (uint32_t v = 0; v < hdr->vocab_size; ++v)
        out_delta_q8[v] = 0;
    int64_t xw[256], uw[256];
    for (int i = 0; i < 256; ++i) {
        xw[i] = (int64_t)q_fs_q12[i];
        uw[i] = (int64_t)q_top_q12[i];
    }
    fwht256_i64(xw);
    fwht256_i64(uw);
    for (int i = 0; i < 256; ++i) {
        xw[i] >>= 4;
        uw[i] >>= 4;
    }

    int32_t u_nib_lut[64][16];
    int32_t g_trit_lut[51][256];
    int g_lut_built = 0;
    const int64_t x255 = xw[255];

    int top_k = hdr->top_k_atoms;
    if (top_k <= 0)
        top_k = 8;
    if (top_k > 32)
        top_k = 32;
    int64_t best_sc[32];
    int32_t best_id[32];
    for (int k = 0; k < top_k; ++k) {
        best_sc[k] = 0;
        best_id[k] = -1;
    }
    const int64_t gate_thr = (int64_t)hdr->foss_gate_q12;

    if (list_k <= 0) {
        /* Full Four-Russians scan (reference mode) */
        build_u_nib_lut(uw, u_nib_lut);
        for (uint32_t a = 0; a < hdr->n_atoms; ++a) {
            shared_eval_atom_candidate(a, &atoms[a], key, u_nib_lut, xw, g_trit_lut, &g_lut_built,
                                       x255, gate_thr, top_k, best_sc, best_id, diag_max_u,
                                       diag_max_g);
        }
        return shared_finalize_topk(hdr->vocab_size, atoms, tokens, logits, top_k, best_sc, best_id,
                                    out_delta_q8, out_stats);
    }

    if (list_k == 1) {
        uint32_t w24 = 0u;
        for (int k = 0; k < 24; ++k) {
            if (uw[proj_idx[k]] >= 0)
                w24 |= (1u << k);
        }
        uint32_t b0 = golay24_decode_bucket12_0mul(w24, h_rows12, syn_lut4096);
        uint32_t s0 = csr_offsets[b0], e0 = csr_offsets[b0 + 1u];
        if (e0 > s0) {
            build_u_nib_lut(uw, u_nib_lut);
            for (uint32_t p = s0; p < e0; ++p) {
                uint32_t a = csr_atoms[p];
                shared_eval_atom_candidate(a, &atoms[a], key, u_nib_lut, xw, g_trit_lut,
                                           &g_lut_built, x255, gate_thr, top_k, best_sc, best_id,
                                           diag_max_u, diag_max_g);
            }
        }
        return shared_finalize_topk(hdr->vocab_size, atoms, tokens, logits, top_k, best_sc, best_id,
                                    out_delta_q8, out_stats);
    }

    if (list_k > 96)
        list_k = 96;
    uint32_t w24_p = 0u;
    for (int k = 0; k < 24; ++k) {
        if (uw[proj_idx[k]] >= 0)
            w24_p |= (1u << k);
    }
    uint32_t b0_pri = golay24_decode_bucket12_0mul(w24_p, h_rows12, syn_lut4096);

    int32_t g_nib_lut[6][16];
    for (int nb = 0; nb < 6; ++nb) {
        int32_t w0 = (int32_t)uw[proj_idx[nb * 4 + 0]];
        int32_t w1 = (int32_t)uw[proj_idx[nb * 4 + 1]];
        int32_t w2 = (int32_t)uw[proj_idx[nb * 4 + 2]];
        int32_t w3 = (int32_t)uw[proj_idx[nb * 4 + 3]];
        for (int m = 0; m < 16; ++m) {
            g_nib_lut[nb][m] = ((m & 1) ? w0 : -w0) + ((m & 2) ? w1 : -w1) + ((m & 4) ? w2 : -w2) +
                               ((m & 8) ? w3 : -w3);
        }
    }

    int32_t top_sc[96];
    uint16_t top_b[96];
    int n_top = 0, min_idx = 0;
    int32_t min_sc = -2147483647;
    int b0_included = 0;

    for (uint32_t b = 0; b < 4096u; ++b) {
        if (csr_offsets[b + 1u] == csr_offsets[b])
            continue;
        uint32_t cw = cw24_4096[b];
        int32_t sc = g_nib_lut[0][cw & 15u] + g_nib_lut[1][(cw >> 4) & 15u] +
                     g_nib_lut[2][(cw >> 8) & 15u] + g_nib_lut[3][(cw >> 12) & 15u] +
                     g_nib_lut[4][(cw >> 16) & 15u] + g_nib_lut[5][(cw >> 20) & 15u];
        if (n_top < list_k) {
            top_sc[n_top] = sc;
            top_b[n_top] = (uint16_t)b;
            ++n_top;
            if (n_top == list_k) {
                min_idx = 0;
                min_sc = top_sc[0];
                for (int j = 1; j < list_k; ++j) {
                    if (top_sc[j] < min_sc) {
                        min_sc = top_sc[j];
                        min_idx = j;
                    }
                }
            }
        } else if (sc > min_sc) {
            top_sc[min_idx] = sc;
            top_b[min_idx] = (uint16_t)b;
            min_idx = 0;
            min_sc = top_sc[0];
            for (int j = 1; j < list_k; ++j) {
                if (top_sc[j] < min_sc) {
                    min_sc = top_sc[j];
                    min_idx = j;
                }
            }
        }
    }

    if (n_top > 0) {
        build_u_nib_lut(uw, u_nib_lut);
        for (int j = 0; j < n_top; ++j) {
            uint32_t b = (uint32_t)top_b[j];
            if (b == b0_pri)
                b0_included = 1;
            uint32_t sp = csr_offsets[b], ep = csr_offsets[b + 1u];
            for (uint32_t p = sp; p < ep; ++p) {
                uint32_t a = csr_atoms[p];
                shared_eval_atom_candidate(a, &atoms[a], key, u_nib_lut, xw, g_trit_lut,
                                           &g_lut_built, x255, gate_thr, top_k, best_sc, best_id,
                                           diag_max_u, diag_max_g);
            }
        }
        if (!b0_included) {
            uint32_t sp = csr_offsets[b0_pri], ep = csr_offsets[b0_pri + 1u];
            for (uint32_t p = sp; p < ep; ++p) {
                uint32_t a = csr_atoms[p];
                shared_eval_atom_candidate(a, &atoms[a], key, u_nib_lut, xw, g_trit_lut,
                                           &g_lut_built, x255, gate_thr, top_k, best_sc, best_id,
                                           diag_max_u, diag_max_g);
            }
        }
    }
    return shared_finalize_topk(hdr->vocab_size, atoms, tokens, logits, top_k, best_sc, best_id,
                                out_delta_q8, out_stats);
}

static uint32_t mind_pointer_copy_span_c11(const MindLiveBank *bank, uint32_t slot_id,
                                           const uint16_t *prompt_toks,
                                           const int32_t *prompt_hfast_q12, uint32_t n_prompt,
                                           uint32_t u_start, uint32_t u_end, uint16_t *out_seq,
                                           uint32_t max_seq) {
    if (slot_id >= MIND_MAX_SLOTS || !bank->slots[slot_id].valid)
        return 0u;
    const MindSlotDef *sp = &bank->slots[slot_id];
    uint32_t lo = u_start < n_prompt ? u_start : 0u;
    uint32_t hi = (u_end > lo && u_end <= n_prompt) ? u_end : n_prompt;
    if (hi <= lo + 1u)
        return 0u;

    uint32_t best_i = lo;
    int64_t best_sc = -9223372036854775807LL;
    for (uint32_t i = lo; i < hi - 1u; ++i) {
        const int32_t *hf = prompt_hfast_q12 + (size_t)i * 256u;
        int64_t dot = 0;
        for (int d = 0; d < 256; ++d)
            dot += (int64_t)sp->k_start_i8[d] * (int64_t)hf[d];
        if (dot > best_sc) {
            best_sc = dot;
            best_i = i;
        }
    }

    uint16_t raw_span[24];
    uint32_t raw_n = 0u;
    for (uint32_t j = best_i + 1u; j < hi && raw_n < 16u; ++j) {
        const int32_t *hf = prompt_hfast_q12 + (size_t)j * 256u;
        int64_t stop_dot = 0;
        for (int d = 0; d < 256; ++d)
            stop_dot += (int64_t)sp->k_stop_i8[d] * (int64_t)hf[d];
        if (stop_dot > sp->stop_thr_dot && raw_n >= 1u)
            break;
        raw_span[raw_n++] = prompt_toks[j];
    }
    if (raw_n == 0u)
        return 0u;

    /* Decode span via O15VOCB1, trim leading space & BPE-fused sentence-final punct ('.', '?',
     * '\n'), re-encode! */
    uint8_t utf8[256];
    int ulen = mind_vocab_decode_c11(bank, raw_span, raw_n, utf8, sizeof(utf8));
    if (ulen <= 0)
        return 0u;
    int s = 0, e = ulen;
    while (s < e && (utf8[s] == ' ' || utf8[s] == '\t' || utf8[s] == '\n' || utf8[s] == '\r'))
        ++s;
    while (e > s && (utf8[e - 1] == ' ' || utf8[e - 1] == '\t' || utf8[e - 1] == '\n' ||
                     utf8[e - 1] == '\r' || utf8[e - 1] == '.' || utf8[e - 1] == '?'))
        --e;
    if (e <= s)
        return 0u;

    int enc_n = mind_vocab_encode_c11(bank, utf8 + s, (uint32_t)(e - s), out_seq, max_seq);
    if (enc_n <= 0)
        return 0u;
    uint32_t total = (uint32_t)enc_n;
    for (uint32_t k = 0; k < sp->n_close_toks && total < max_seq; ++k) {
        out_seq[total++] = sp->close_toks[k];
    }
    return total;
}

static int str_contains_bytes(const uint8_t *hay, uint32_t hlen, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0u || hlen < nlen)
        return 0;
    for (uint32_t i = 0; i + nlen <= hlen; ++i) {
        if (memcmp(hay + i, needle, nlen) == 0)
            return 1;
    }
    return 0;
}

static int32_t argmax_masked_q8(const int32_t delta_q8[MIND_VOCAB_SIZE],
                                const uint8_t tmask[MIND_VOCAB_SIZE]) {
    int32_t best_v = -1;
    int32_t best_sc = -2147483647;
    for (uint32_t v = 0; v < MIND_VOCAB_SIZE; ++v) {
        if (!tmask[v])
            continue;
        int32_t s = delta_q8[v];
        if (s > best_sc) {
            best_sc = s;
            best_v = (int32_t)v;
        }
    }
    return best_v;
}

/* The checkpoint contains nine physical sites and three signed Q13
   coefficients per site. The common diagonal is implicit. Each action
   mixes the two high bits, preserving the six-bit intra-band coordinate. */
int o1_metric(const Prism *p, unsigned family, const int32_t x[256], int64_t y[256]) {
    if (!p || family > 2 || !x || !y)
        return -1;
    for (int i = 0; i < 256; i++)
        y[i] = (int64_t)x[i] * 32768;
    for (int i = 0; i < 9; i++)
        o1_add(y, x, p->effects[i], p->gain[i][family]);
    return 0; /* denominator 32768 */
}
static int mixture(const Prism *p, int i, int j) {
    int sum = (i == j) ? 3 * 32768 : 0;
    for (int t = 0; t < 9; t++) {
        O1Pauli a = p->effects[t];
        if ((j ^ ((a.xz >> 6) & 3)) != i)
            continue;
        int phase = a.sign ^ __builtin_parity(j & (a.xz >> 14));
        for (int k = 0; k < 3; k++)
            sum += phase ? -p->gain[t][k] : p->gain[t][k];
    }
    return sum / 4;
}
/* Map 4 HOEC bands, ordered slow to fast, to the four tap coordinates.
   Each 8-bit seam label selects a Walsh row. Both state and displacement
   see the same transform. Divide out W^T W = 256 I after contraction. */
static int choose(const Prism *p, const MindCarrierState *st, int mode) {
    int64_t spec[4][256], d[4][256];
    const int32_t *x[4] = {st->b3, st->b2, st->b1, st->b0};
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 256; j++)
            spec[i][j] = 4 * x[i][j] - p->mid2[0][i][j] - p->mid2[1][i][j];
        fwht256_i64(spec[i]);
    }
    int winner = 0;
    int64_t max = 0;
    for (int a = 0; a < 2; a++) {
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 256; j++)
                d[i][j] = p->shift[a][i][j];
            fwht256_i64(d[i]);
        }
        int64_t corr = 0, norm = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) {
                int32_t m = 0;
                if (mode == 2)
                    m = (i == j) ? 24576 : 0;
                else
                    m = mixture(p, i, j);
                int64_t hd = 0, dd = 0;
                for (int t = 0; t < 256; t++) {
                    hd += spec[i][t] * d[j][t];
                    dd += d[i][t] * d[j][t];
                }
                corr += (hd / 256) * m;
                norm += (dd / 256) * m;
            }
        if (norm <= 0)
            continue;
        int64_t response = llabs(corr) / (int64_t)u64_isqrt(norm);
        if (response > max) {
            winner = (corr < 0 ? 1 : -1) * (a + 1);
            max = response;
        }
    }
    return winner;
}
static void move_state(const Prism *p, MindCarrierState *st, int way) {
    int a = abs(way) - 1, sign = way > 0 ? 1 : -1;
    int32_t *x[4] = {st->b3, st->b2, st->b1, st->b0};
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 256; j++)
            x[i][j] += sign * p->shift[a][i][j];
    for (int j = 0; j < 40; j++)
        st->fast_p1[j] += sign * p->prior[a][j];
}
static int first_score(const Prism *p, const MindCarrierState *st) {
    int32_t fs[256], tp[256], q[256], u[256], d[4096], stat[4] = {0};
    const MindLiveBank *b = &p->bank;
    mind_carrier_raw_features(st, fs, tp, NULL);
    mind_norm_centered_q12(fs, b->mu_fs_q16, q);
    mind_norm_centered_q12(tp, b->mu_top_q16, u);
    shared_exec_golay_internal(&b->hdr, p->keys, p->tokens, p->logits, p->refs, b->ghdr.proj_idx,
                               b->h_rows12, b->syn_lut4096, b->cw24_4096, b->csr_offsets,
                               b->csr_atoms, q, u, 64, d, stat, NULL, NULL);
    return stat[1];
}
static int generate(const Prism *model, int mode, int *diagnostics, const MindLiveBank *bank,
                    const uint16_t *prompt_toks, uint32_t n_prompt, uint32_t u_start,
                    uint32_t u_end, uint32_t is_tool_prompt, int32_t list_k, uint32_t max_new,
                    uint32_t iq_phase, uint16_t *out_gen_toks, uint8_t *out_utf8, uint32_t max_utf8,
                    MindGenReport *rep) {
    if (!bank || !prompt_toks || n_prompt == 0u || n_prompt > MIND_MAX_PROMPT || !rep)
        return -1;

    const Ref *atoms = model->refs;
    const Key *key = model->keys;
    const uint16_t (*tokens)[16] = model->tokens;
    const int16_t (*logits)[16] = model->logits;
    memset(rep, 0, sizeof(*rep));
    rep->n_prompt_toks = n_prompt;
    rep->active_atoms = bank->hdr.n_atoms;

    int32_t *prompt_hfast_q12 = (int32_t *)malloc((size_t)n_prompt * 256u * sizeof(int32_t));
    if (!prompt_hfast_q12)
        return -2;

    uint64_t t_all0 = mind_now_ns();
    MindCarrierState st;
    mind_carrier_reset(&st);

    int32_t raw_fs[256], raw_top[256], raw_fast[256];
    int32_t q_fs_q12[256], q_top_q12[256];
    int32_t delta_q8[MIND_VOCAB_SIZE];
    int32_t stats[4] = {0, 0, -1, 0};

    /* 1. Prefill through Zero-FP 4-Band Carrier (keeps temporary per-token pointer features) */
    for (uint32_t t = 0; t < n_prompt; ++t) {
        mind_carrier_step(&st, prompt_toks[t], iq_phase);
        mind_carrier_raw_features(&st, raw_fs, raw_top, raw_fast);
        mind_norm_centered_q12(raw_fast, bank->mu_fast_q16, prompt_hfast_q12 + (size_t)t * 256u);
    }

    int way = 0, base_score = 0, final_score = 0;
    if (mode || diagnostics) {
        final_score = base_score = first_score(model, &st);
        if (mode) {
            way = choose(model, &st, mode);
            if (way) {
                MindCarrierState moved = st;
                move_state(model, &moved, way);
                int alt = first_score(model, &moved);
                if (alt > base_score) {
                    st = moved;
                    final_score = alt;
                }
            }
        }
        if (diagnostics) {
            diagnostics[0] = way;
            diagnostics[1] = base_score;
            diagnostics[2] = final_score;
            diagnostics[3] = final_score > base_score;
        }
    }
    uint64_t t_dec0 = mind_now_ns();
    rep->prefill_ns = t_dec0 - t_all0;

    uint16_t pending[MIND_MAX_PENDING];
    uint32_t pend_head = 0u, pend_tail = 0u;
    uint32_t copied_mask = 0u;
    uint32_t gen_n = 0u;
    uint32_t utf8_pos = 0u;

    /* 2. Autoregressive token generation */
    for (uint32_t step = 0; step < max_new; ++step) {
        uint16_t nxt = 0u;
        if (pend_head < pend_tail) {
            nxt = pending[pend_head++];
            rep->fired_steps++;
        } else {
            mind_carrier_raw_features(&st, raw_fs, raw_top, NULL);
            mind_norm_centered_q12(raw_fs, bank->mu_fs_q16, q_fs_q12);
            mind_norm_centered_q12(raw_top, bank->mu_top_q16, q_top_q12);

            int fired = shared_exec_golay_internal(
                &bank->hdr, key, tokens, logits, atoms, bank->ghdr.proj_idx, bank->h_rows12,
                bank->syn_lut4096, bank->cw24_4096, bank->csr_offsets, bank->csr_atoms, q_fs_q12,
                q_top_q12, list_k, delta_q8, stats, NULL, NULL);
            if (fired <= 0) {
                if (gen_n == 0u)
                    rep->abstained = 1u;
                break;
            }
            rep->fired_steps++;
            if (step == 0u)
                rep->top_domain_id = (uint32_t)stats[2];

            int tc = stats[3];
            if (tc >= 10) {
                uint32_t sid = (uint32_t)(tc - 10);
                if (sid < MIND_MAX_SLOTS && bank->slots[sid].valid &&
                    !(copied_mask & (1u << sid))) {
                    copied_mask |= (1u << sid);
                    uint16_t seq[MIND_MAX_PENDING];
                    uint32_t sn =
                        mind_pointer_copy_span_c11(bank, sid, prompt_toks, prompt_hfast_q12,
                                                   n_prompt, u_start, u_end, seq, MIND_MAX_PENDING);
                    if (sn > 0u) {
                        rep->pointer_copies++;
                        nxt = seq[0];
                        for (uint32_t k = 1u; k < sn && pend_tail < MIND_MAX_PENDING; ++k) {
                            pending[pend_tail++] = seq[k];
                        }
                        goto emit_token;
                    }
                }
            }
            int32_t best_v = argmax_masked_q8(delta_q8, bank->tmask);
            if (best_v < 0)
                break;
            nxt = (uint16_t)best_v;
        }

    emit_token:
        if (out_gen_toks)
            out_gen_toks[gen_n] = nxt;
        gen_n++;
        if (out_utf8 && max_utf8 > 1u) {
            uint16_t tlen = bank->tok_len[nxt];
            if (utf8_pos + tlen >= max_utf8) {
                free(prompt_hfast_q12);
                out_utf8[0] = 0;
                return -3;
            } else {
                memcpy(out_utf8 + utf8_pos, bank->vocab_blob + bank->tok_off[nxt], tlen);
                utf8_pos += tlen;
                out_utf8[utf8_pos] = '\0';
            }
        }
        /* Clean termination checks */
        if (out_utf8) {
            if (str_contains_bytes(out_utf8, utf8_pos, "</tool_call>"))
                break;
            if (!is_tool_prompt && utf8_pos >= 10u && out_utf8[utf8_pos - 1u] == '\n')
                break;
        }
        mind_carrier_step(&st, nxt, iq_phase);
    }

    uint64_t t_end = mind_now_ns();
    rep->decode_ns = t_end - t_dec0;
    rep->total_ns = t_end - t_all0;
    rep->n_gen_toks = gen_n;
    rep->out_utf8_len = utf8_pos;
    mind_carrier_sig8_c11(&st, rep->last_sig8);

    free(prompt_hfast_q12);
    return 0;
}

/* Raw prompt API. mode 0 is the original carrier, 1 uses the folded metric,
   2 is the identity ablation. Optional report gives the native scores. */
int o1_decode(const Prism *p, const char *input, int mode, char *text, uint32_t cap,
              int *diagnostics) {
    if (!p || !input || !text || cap < 2 || mode < 0 || mode > 2)
        return -1;
    text[0] = 0;
    size_t n = strlen(input);
    if (n == 0 || n > 8192)
        return -2;
    uint16_t ids[513];
    const MindLiveBank *b = &p->bank;
    int length = mind_vocab_encode_c11(b, (const uint8_t *)input, n, ids, 513);
    if (length < 1 || length > 512)
        return -2;
    int tool = strncmp(input, "<tools>", 7) == 0;
    int lo = 0, hi = length;
    const char *start = tool ? strchr(input, '\n') : NULL;
    const char *end = strstr(input, "\nAssistant:");
    uint16_t tmp[513];
    if (start)
        lo = mind_vocab_encode_c11(b, (const uint8_t *)input, (uint32_t)(start + 1 - input), tmp,
                                   513);
    if (end)
        hi -= mind_vocab_encode_c11(b, (const uint8_t *)"\nAssistant:", 11, tmp, 513);
    MindGenReport rep;
    if (diagnostics)
        memset(diagnostics, 0, 4 * sizeof(int));
    return generate(p, mode, diagnostics, b, ids, length, lo, hi, tool, 64, 64, 0, NULL,
                    (uint8_t *)text, cap, &rep);
}

/* A field view is a relative Pauli action up to a global sign. Different
   views share one transfer. Local Z controls commute on the physical graph. */
int o1_view(const O1Field *field, const uint32_t *sites, size_t n, uint16_t *out) {
    if (!field || (!sites && n) || !out)
        return -1;
    uint16_t code = 0;
    for (size_t i = 0; i < n; i++) {
        uint16_t e;
        if (o1_site(field, sites[i], &e))
            return -1;
        code ^= e;
    }
    *out = code;
    return 0;
}

/* Given y=U v, materialize P(code)y without reapplying U. */
void o1_read(uint16_t code, const int64_t y[256], int64_t out[256]) {
    int64_t tmp[256];
    for (int i = 0; i < 256; i++)
        tmp[i ^ (code & 255)] = __builtin_parity(i & (code >> 8)) ? -y[i] : y[i];
    memcpy(out, tmp, sizeof tmp);
}

#ifndef O1_LIBRARY
int main(int argc, char **argv) {
    Prism *p = o1_open("o1.prism");
    if (!p) {
        fprintf(stderr, "Cannot open o1.prism\n");
        return 2;
    }
    uint16_t action = 0;
    for (int j = 1; j < argc; j++) {
        char *end = NULL;
        unsigned long v = strtoul(argv[j], &end, 10);
        uint16_t e;
        if (end == argv[j] || *end || v >= O1_SITES || o1_site(&p->field, v, &e)) {
            fprintf(stderr, "Use zero-based site indices from 0 to 999999\n");
            o1_close(p);
            return 2;
        }
        action ^= e;
    }
    printf("o1 PRISM   %u sites   %u bands   %u graph edges   %u overlay toggles\n", O1_SITES,
           O1_BANDS, p->field.edges, p->field.interior + p->field.boundary);
    printf("Clifford frame  %zu bytes    Index with frame  %zu bytes\n", sizeof(O1Frame),
           sizeof(O1Field));
    if (argc == 1) {
        O1Atlas *atlas = malloc(sizeof *atlas);
        int n = o1_catalog(atlas, &p->field);
        if (n < 0) {
            free(atlas);
            o1_close(p);
            return 3;
        }
        printf("One-site image   %d of 65536 actions\n", n);
        for (unsigned j = 0; j < 65536; j++)
            if (atlas->first[j] == UINT32_MAX) {
                uint32_t pair[2];
                uint16_t answer;
                if (o1_locate(atlas, j, pair) != 2 || o1_view(&p->field, pair, 2, &answer) ||
                    answer != j) {
                    free(atlas);
                    o1_close(p);
                    return 4;
                }
                printf("Missing %04x     compiled from sites %u + %u\n", j, pair[0], pair[1]);
            }
        free(atlas);
    } else {
        printf("Boundary action  %04x    X=%02x  Z=%02x\n", action, action & 255, action >> 8);
        O1Pauli pull = o1_pull(&p->field.total, action);
        printf("Input action    %c%04x\n", pull.sign ? '-' : '+', pull.xz);
    }
    o1_close(p);
    return 0;
}
#endif
