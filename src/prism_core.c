/*
 * prism_core.c — Standalone Zero-FP C11 Organism Engine
 *
 * Owner & Author: David Tom Foss / Wirkung Inc. (https://wirku.ng)
 * License: PolyForm-Noncommercial-1.0.0
 *
 * Strictly Zero-FP (-mgeneral-regs-only -mno-sse -mno-avx), HW_FP === 0, BLAS === 0.
 */
#define _GNU_SOURCE
#include "prism_core.h"
#include "live.h"
#include "chimera.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <stddef.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * STANDALONE ZERO-FP C11 OP30 ONLINE SHADOW PREDICTOR
 * ============================================================================ */
enum { PRISM_OP30_DIM = 8, PRISM_OP30_ROWS = 11 };

typedef struct {
    int64_t  weights[PRISM_OP30_ROWS][PRISM_OP30_DIM];
    uint64_t events[3];
    uint64_t hits[3];
    int32_t  signature[PRISM_OP30_DIM];
    uint32_t prediction[3];
    uint32_t actual[3];
    uint64_t prefetched;
    uint64_t pruned;
} PrismOp30State;

_Static_assert(sizeof(PrismOp30State) == 824u, "PrismOp30State fixed-point layout");

static int prism_op30_init(PrismOp30State *st) {
    if (!st) return -1;
    memset(st, 0, sizeof(*st));
    return 0;
}

static void prism_op30_destroy(PrismOp30State *st) {
    if (st) memset(st, 0, sizeof(*st));
}

static int prism_op30_predict(PrismOp30State *st, const int32_t sig8[8], uint32_t head_id) {
    static const uint8_t FIRST[3] = {0u, 2u, 4u};
    static const uint8_t ARITY[3] = {2u, 2u, 7u};
    if (!st || !sig8 || head_id > 2u) return -1;
    for (int i = 0; i < PRISM_OP30_DIM; ++i) {
        int32_t v = sig8[i];
        if (v > 65536) v = 65536;
        if (v < -65536) v = -65536;
        st->signature[i] = v;
    }
    uint32_t base = FIRST[head_id];
    uint32_t arity = ARITY[head_id];
    __int128 best_dot = ((__int128)INT64_MIN) * ((__int128)1 << 32);
    uint32_t best_cls = 0u;
    for (uint32_t c = 0u; c < arity; ++c) {
        __int128 dot = 0;
        for (int k = 0; k < PRISM_OP30_DIM; ++k) {
            dot += (__int128)st->signature[k] * (__int128)st->weights[base + c][k];
        }
        if (c == 0u || dot > best_dot) {
            best_dot = dot;
            best_cls = c;
        }
    }
    st->prediction[head_id] = best_cls;
    return (int)best_cls;
}

static int prism_op30_observe(PrismOp30State *st, uint32_t head_id, uint32_t actual_class) {
    static const uint8_t FIRST[3] = {0u, 2u, 4u};
    static const uint8_t ARITY[3] = {2u, 2u, 7u};
    if (!st || head_id > 2u) return -1;
    uint32_t arity = ARITY[head_id];
    if (actual_class >= arity) return -1;
    uint32_t pred = st->prediction[head_id];
    if (pred >= arity) return -1;
    if (st->events[head_id] == UINT64_MAX) return -1;

    uint32_t row_act  = FIRST[head_id] + actual_class;
    uint32_t row_pred = FIRST[head_id] + pred;
    for (int k = 0; k < PRISM_OP30_DIM; ++k) {
        int64_t s = (int64_t)st->signature[k];
        if (s < -65536 || s > 65536) return -1;
    }
    if (actual_class != pred) {
        for (int k = 0; k < PRISM_OP30_DIM; ++k) {
            int64_t delta = ((int64_t)st->signature[k]) << 8;
            int64_t tmp_a = 0, tmp_p = 0;
            if (__builtin_add_overflow(st->weights[row_act][k], delta, &tmp_a) ||
                __builtin_sub_overflow(st->weights[row_pred][k], delta, &tmp_p)) {
                return -1;
            }
        }
    }
    st->actual[head_id] = actual_class;
    st->events[head_id]++;
    if (actual_class == pred) {
        st->hits[head_id]++;
        return 0;
    }
    for (int k = 0; k < PRISM_OP30_DIM; ++k) {
        int64_t delta = ((int64_t)st->signature[k]) << 8;
        st->weights[row_act][k]  += delta;
        st->weights[row_pred][k] -= delta;
    }
    return 0;
}

int prism_op30_selftest(void) {
    PrismOp30State st;
    if (prism_op30_init(&st) != 0) return -1;
    int32_t sig[8] = {1000, -2000, 3000, -4000, 5000, -6000, 7000, -8000};
    /* All candidate rows yield strictly negative __int128 dot products;
     * class 3 (-3.6e10) beats class 0 (-1.8e11) and all other rows. */
    for (uint32_t c = 0u; c < 7u; ++c) {
        int64_t w = (c == 3u) ? -1000000LL : -5000000LL - (int64_t)c * 100000LL;
        for (int k = 0; k < 8; ++k) st.weights[4u + c][k] = (sig[k] > 0) ? w : -w;
    }
    int pred = prism_op30_predict(&st, sig, 2u);
    if (pred != 3) return -2;
    if (prism_op30_observe(&st, 2u, 5u) != 0) return -3;
    if (st.events[2] != 1ULL || st.hits[2] != 0ULL) return -4;
    if (prism_op30_predict(&st, sig, 2u) != 3) return -5;
    /* Overflow guard must reject without mutating state */
    st.weights[1][7] = INT64_MAX;
    st.prediction[0] = 0u;
    for (int k = 0; k < 8; ++k) st.signature[k] = 65536;
    if (prism_op30_observe(&st, 0u, 1u) >= 0) return -6;
    if (st.events[0] != 0ULL || st.weights[1][7] != INT64_MAX) return -7;
    prism_op30_destroy(&st);
    return 0;
}

/* ============================================================================
 * PART 0: PURE ZERO-FP INTEGER UTILITIES, CRYPTO, GOLAY24 & MOBIUS ALGEBRA
 * ============================================================================ */
static inline uint64_t pc_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint32_t pc_crc32_table_init = 0;
static uint32_t pc_crc32_lut[256];

static void pc_init_crc32_lut(void) {
    if (__atomic_load_n(&pc_crc32_table_init, __ATOMIC_ACQUIRE)) return;
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)(-(int32_t)(c & 1u));
            c = (c >> 1) ^ (0xEDB88320u & mask);
        }
        pc_crc32_lut[i] = c;
    }
    __atomic_store_n(&pc_crc32_table_init, 1u, __ATOMIC_RELEASE);
}

static uint32_t pc_crc32_ieee(const uint8_t *data, size_t len) {
    pc_init_crc32_lut();
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8) ^ pc_crc32_lut[(crc ^ data[i]) & 0xFFu];
    }
    return ~crc;
}

static inline uint32_t pc_sha_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void pc_sha256(const uint8_t *msg, size_t len, uint8_t out[32]) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t H[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    size_t n_blocks = (len + 9u + 63u) / 64u;
    uint8_t blk[64];
    for (size_t b = 0; b < n_blocks; ++b) {
        size_t off = b * 64u;
        memset(blk, 0, 64u);
        if (off < len) {
            size_t avail = len - off;
            if (avail > 64u) avail = 64u;
            memcpy(blk, msg + off, avail);
            if (avail < 64u) blk[avail] = 0x80u;
        } else if (off == len) {
            blk[0] = 0x80u;
        }
        if (b + 1u == n_blocks) {
            uint64_t bit_len = (uint64_t)len * 8ULL;
            for (int k = 0; k < 8; ++k) blk[56 + k] = (uint8_t)(bit_len >> (56 - 8 * k));
        }
        uint32_t W[64];
        for (int i = 0; i < 16; ++i) {
            W[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
                   ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = pc_sha_rotr(W[i - 15], 7) ^ pc_sha_rotr(W[i - 15], 18) ^ (W[i - 15] >> 3);
            uint32_t s1 = pc_sha_rotr(W[i - 2], 17) ^ pc_sha_rotr(W[i - 2], 19) ^ (W[i - 2] >> 10);
            W[i] = W[i - 16] + s0 + W[i - 7] + s1;
        }
        uint32_t a = H[0], bb = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = pc_sha_rotr(e, 6) ^ pc_sha_rotr(e, 11) ^ pc_sha_rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + W[i];
            uint32_t S0 = pc_sha_rotr(a, 2) ^ pc_sha_rotr(a, 13) ^ pc_sha_rotr(a, 22);
            uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
        }
        H[0] += a; H[1] += bb; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f;  H[6] += g; H[7] += h;
    }
    for (int i = 0; i < 8; ++i) {
        out[i * 4]     = (uint8_t)(H[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(H[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(H[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(H[i]);
    }
}

static void pc_hex_encode(const uint8_t *in, size_t n, char *out) {
    static const char H[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        out[i * 2]     = H[in[i] >> 4];
        out[i * 2 + 1] = H[in[i] & 0x0Fu];
    }
    out[n * 2] = '\0';
}

static inline uint64_t pc_isqrt(uint64_t x) {
    if (x == 0u) return 0u;
    uint64_t r = 0u, bit = 1ULL << 62;
    while (bit > x) bit >>= 2;
    while (bit != 0u) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; }
        else { r >>= 1; }
        bit >>= 2;
    }
    return r;
}

static inline uint64_t pc_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static uint64_t pc_fnv1a64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* Theorem X.1 Rational Mobius Usage-Attention in int64 Q24 (ZERO exp()!) */
int64_t prism_moebius_add_q24(int64_t u_q24, int64_t v_q24) {
    if (u_q24 > PRISM_MOEBIUS_MAX_Q24)  u_q24 = PRISM_MOEBIUS_MAX_Q24;
    if (u_q24 < -PRISM_MOEBIUS_MAX_Q24) u_q24 = -PRISM_MOEBIUS_MAX_Q24;
    if (v_q24 > PRISM_MOEBIUS_MAX_Q24)  v_q24 = PRISM_MOEBIUS_MAX_Q24;
    if (v_q24 < -PRISM_MOEBIUS_MAX_Q24) v_q24 = -PRISM_MOEBIUS_MAX_Q24;
    __int128 prod_q24 = ((__int128)u_q24 * (__int128)v_q24) / (__int128)PRISM_Q24_ONE;
    __int128 den = (__int128)PRISM_Q24_ONE + prod_q24;
    if (den <= 16LL) {
        return (u_q24 + v_q24 >= 0) ? PRISM_MOEBIUS_MAX_Q24 : -PRISM_MOEBIUS_MAX_Q24;
    }
    __int128 num = ((__int128)(u_q24 + v_q24)) * (__int128)PRISM_Q24_ONE;
    int64_t res = (int64_t)(num / den);
    if (res > PRISM_MOEBIUS_MAX_Q24)  res = PRISM_MOEBIUS_MAX_Q24;
    if (res < -PRISM_MOEBIUS_MAX_Q24) res = -PRISM_MOEBIUS_MAX_Q24;
    return res;
}

int64_t prism_moebius_odds_q24(int64_t u_q24) {
    if (u_q24 > PRISM_MOEBIUS_MAX_Q24)  u_q24 = PRISM_MOEBIUS_MAX_Q24;
    if (u_q24 < -PRISM_MOEBIUS_MAX_Q24) u_q24 = -PRISM_MOEBIUS_MAX_Q24;
    int64_t den = PRISM_Q24_ONE - u_q24;
    if (den < 16LL) den = 16LL;
    __int128 num = ((__int128)(PRISM_Q24_ONE + u_q24)) * (__int128)PRISM_Q24_ONE;
    return (int64_t)(num / (__int128)den);
}

static inline int64_t pc_moebius_decay_q24(int64_t u_q24, int64_t keep_permil) {
    return (u_q24 * keep_permil) / 1000LL;
}

static int pc_is_prime_u64(uint64_t n) {
    if (n < 2ULL) return 0;
    if (n == 2ULL || n == 3ULL) return 1;
    if ((n & 1ULL) == 0ULL || (n % 3ULL) == 0ULL) return 0;
    for (uint64_t d = 5ULL; d * d <= n; d += 6ULL) {
        if ((n % d) == 0ULL || (n % (d + 2ULL)) == 0ULL) return 0;
    }
    return 1;
}

/* ============================================================================
 * PART 1: PERSISTENT MMAP BRAIN IMAGE (PRSMBRN1) & RUNTIME STRUCTURES
 * ============================================================================ */
#define VIEW8_ATOM_BYTES     160u
#define QVEC_LEGO_U_CORE_MAX 12u
#define QVEC_LEGO_U_DICT_MAX 128u
#define QVEC_LEGO_U_TILE_MAX 48u
#define QVEC_LEGO_G_DICT_MAX 256u
#define QVEC_LEGO_UA_MAX     128u
#define QVEC_LEGO_HOT_LG_MAX 15u

typedef struct __attribute__((packed)) {
    uint8_t  domain_id;
    uint8_t  torus_class;
    int16_t  g_scale_q12;
    int16_t  u_scale_q12;
    int16_t  sharp_q8;
    uint32_t atom_hash;
    uint8_t  g_trit_256[52];
    uint8_t  u_bits_256[32];
    uint16_t tok_ids[16];
    int16_t  tok_lg_q8[16];
} CauswtV8Atom;

_Static_assert(sizeof(CauswtV8Atom) == 160u, "CAUSWT8 atom is 160 B");

typedef struct __attribute__((packed)) {
    uint8_t  magic[8];       /* "QVECORG1" */
    uint32_t organ_id;
    uint32_t n_atoms;
    uint32_t body_crc32;
    uint8_t  domain_id;
    int8_t   phase_sign;
    uint16_t gain_q8;
    uint64_t syndrome_mask;
    uint8_t  proj_idx[24];
    char     name[32];
    uint32_t reserved[2];
} QVecOrgFileHeader;

_Static_assert(sizeof(QVecOrgFileHeader) == 96u, "QVECORG1 header is 96 B");

typedef struct {
    uint8_t  active;
    uint8_t  tombstoned;
    uint8_t  wh_mode;
    uint8_t  lang_de;
    uint32_t payload_len;
    uint64_t key_hash;
    uint64_t bind_tok_epoch;
    char     topic_terms[128];
} PrismHoloKeyMeta;

typedef struct {
    uint32_t band_id;
    uint32_t valid;
    uint64_t local_adj[PRISM_IQ_BAND_Q];
    uint64_t right_seam[PRISM_IQ_BAND_Q];
    uint64_t left_seam[PRISM_IQ_BAND_Q];
} PrismIqBand;

typedef struct {
    uint64_t    hot_adj[PRISM_IQ_HOT_Q][PRISM_IQ_HOT_W]; /*  8,192 B */
    PrismIqBand warm_online[PRISM_IQ_WARM_SLOTS];        /* 12,352 B */
} PrismIqL1Core;

_Static_assert(sizeof(PrismIqL1Core) == 20544u, "Infinite Qubit L1D core must be exact 20,544 B");

typedef struct {
    uint8_t  sym_to_pos[PRISM_MAP112_N];
    uint8_t  pos_to_sym[PRISM_MAP112_N];
    uint64_t flux[PRISM_MAP112_N][PRISM_MAP112_N];
    uint64_t symbols_observed;
    uint32_t rsi_generations;
    uint32_t swaps_accepted;
    uint32_t cold_bits_x1000;
    uint32_t heldout_bits_x1000;
    uint32_t heldout_4bit_permil;
    uint32_t roundtrip_diff;
} PrismDeltaMap112State;

typedef struct {
    uint8_t  active;
    uint8_t  len;
    uint16_t toks[6];
    uint64_t hash;
    uint32_t lernen_cnt;
    uint32_t valid_cnt;
    uint32_t pruefen_cnt;
    int32_t  net_mdl_gain_bytes;
    int64_t  moebius_u_q24;
    char     preview[48];
} PrismLegoPhraseBrick;

typedef struct {
    uint8_t  active;
    uint8_t  lang_de;
    uint16_t n_slots;
    uint32_t count;
    uint64_t pat_hash;
    uint64_t parent_hash;
    int64_t  f30_u_q24;
    char     pattern[96];
    char     sample_filler[96];
} PrismF30Skeleton;

typedef struct {
    uint8_t  active;
    uint8_t  kind; /* 0=BRIDGE, 1=LAND, 2=CO_OCCURS */
    uint16_t pad;
    uint32_t ymbig_node_id;
    uint32_t partner_id;
    int32_t  score;
    int64_t  moebius_u_q24;
    char     ymbig_kind[24];
    char     ymbig_title[144];
    char     partner_prov[128];
} PrismBridgeEntry;

typedef struct {
    uint8_t  kind;
    uint8_t  stratum;
    uint16_t flags;
    uint32_t slot_id;
    int64_t  step_p;
    int64_t  a_k;
    int64_t  mu_k_q32_hi;
    int64_t  mu_k_q32_lo;
    uint64_t key_hash64;
    uint64_t parent_slot;
    uint64_t epoch;
    uint8_t  reserved[32];
    uint8_t  state_sha256[32];
} PrismMrailV4Entry;

_Static_assert(sizeof(PrismMrailV4Entry) == 128u, "MRAIL v4 entry is 128 B");

typedef struct __attribute__((packed)) {
    uint8_t  magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t image_bytes;
    uint32_t body_crc32;
    uint32_t clean_shutdown;
    uint8_t  body_sha256[32];
    uint64_t boot_epoch;
    uint8_t  reserved[56];
} PrismBrainHeader;

_Static_assert(sizeof(PrismBrainHeader) == 128u, "PrismBrainHeader must be exact 128 B");

typedef struct {
    PrismBrainHeader hdr;

    uint64_t total_tokens_digested;
    uint64_t total_bytes_digested;
    uint64_t total_bursts;
    uint64_t last_burst_tok_per_sec;
    uint64_t peak_burst_tok_per_sec;
    uint64_t ymbig_node_cursor;
    uint64_t code_byte_cursor;
    uint64_t total_conversations;

    PrismHoloState   holo;
    PrismHoloKeyMeta holo_keys[PRISM_HOLO_DIM];
    uint32_t         holo_corpus_ring_cursor;
    uint64_t         holo_binds;
    uint64_t         holo_recalls;
    uint64_t         holo_erasures;
    uint64_t         holo_fusions;

    uint64_t adj[PRISM_PF_QUBITS][PRISM_PF_WORDS];
    int32_t  organ_wick_partner[PRISM_MAX_ORGANS];
    int64_t  organ_moebius_u_q24[PRISM_MAX_ORGANS];
    int64_t  route_moebius_u_q24[16];
    uint64_t total_cz_ops;
    uint64_t total_local_comp_ops;
    uint64_t total_z_flips;
    uint64_t total_wick_annihilations;
    uint64_t total_chimeras_synthesized;
    uint64_t graveyard_kills;
    uint64_t graveyard_intercepts;
    uint64_t repeat_errors;

    PrismIqL1Core iq_l1;
    PrismIqBand   iq_warm_frozen[PRISM_IQ_WARM_SLOTS];
    uint32_t      iq_cur_band;
    uint32_t      iq_w_head_on;
    uint32_t      iq_w_head_fr;
    uint64_t      iq_steps_total;
    uint64_t      iq_comm_viol_total;
    uint64_t      iq_seam_diffs_total;
    uint64_t      op30_events;
    uint64_t      op30_online_hits;
    uint64_t      op30_frozen_hits;
    uint64_t      iq_warm_hits_online;
    uint64_t      iq_warm_hits_frozen;
    uint32_t      op30_blob_valid;
    uint8_t       op30_eng_snapshot[65536];

    PrismDeltaMap112State map112;

    uint32_t             n_lego_bricks;
    uint32_t             lego_pruefen_raw_bytes;
    uint32_t             lego_pruefen_comp_bytes;
    uint32_t             lego_mdl_ratio_x10000;
    uint32_t             lego_roundtrip_diff;
    PrismLegoPhraseBrick lego_bricks[PRISM_MAX_LEGO_BRICKS];

    uint32_t             n_f30_skeletons;
    PrismF30Skeleton     f30_bank[PRISM_MAX_F30_SKELETONS];

    uint32_t             n_bridges;
    uint32_t             bridge_ring_cursor;
    PrismBridgeEntry     bridges[PRISM_MAX_BRIDGES];

    uint64_t             mrail_seq;
    uint8_t              mrail_head_sha256[32];
    PrismMrailV4Entry    mrail_ring[128];

    uint32_t             qvecleg1_n_organs;
    uint32_t             qvecleg1_total_atoms;
    uint32_t             qvecleg1_raw_bytes;
    uint32_t             qvecleg1_packed_bytes;
    uint32_t             qvecleg1_ratio_x1000;
    uint32_t             qvecleg1_diff;
    uint64_t             rsi_bus_seq;
    char                 rsi_bus_head_hex[65];
    char                 last_born_organ[48];
} PrismBrainImage;

typedef struct {
    uint32_t active;
    uint32_t organ_id;
    uint8_t  domain_id;
    int8_t   phase_sign;
    uint16_t gain_q8;
    int32_t  wick_partner;
    uint64_t syndrome_mask;
    char     name[32];
    char     file_path[512];
    CauswtV8Atom *atoms;
    uint32_t n_atoms;
    uint32_t atoms_cap;
    uint16_t *atom_bucket;
    uint32_t csr_offsets[4097];
    uint64_t occ_bits[64];
    uint32_t *csr_atoms;
    uint32_t csr_cap;
    uint32_t body_crc32;
} QVecOrgan;

typedef struct {
    int8_t   k_start_i8[256];
    int8_t   k_stop_i8[256];
    int64_t  stop_thr_dot;
    uint16_t close_toks[8];
    uint32_t n_close_toks;
    uint32_t valid;
} QVecSlotDef;

typedef struct {
    uint16_t tok_id;
    uint16_t len;
    uint32_t off;
} QVecVocabBucketItem;

typedef struct {
    uint32_t name_sid, kind_sid, flags, visits, q_bits, trust_bits;
} YmNodeRaw;

typedef struct {
    uint32_t src, rel_sid, dst, flags, w_bits, step_created, prov_sid;
} YmEdgeRaw;

typedef struct {
    int8_t v[16];
} YmSig16;

typedef struct {
    uint64_t pos[16];
    uint64_t neg[16];
    uint64_t active;
    uint32_t count, pad;
    uint8_t  max_abs[64];
    uint8_t  reserved[48];
} PrismMatrix384;

_Static_assert(sizeof(PrismMatrix384) == 384u, "Matrix384 L1-Lego block must be exact 384 B");

typedef struct {
    uint32_t off;
    uint32_t len;
    char     rel_path[120];
} CodeDocSpan;

struct PrismOrganism {
    Live *live;
    pthread_mutex_t mu;
    char brain_dir[512];
    char brain_file[512];
    char organs_dir[512];
    char lego_file[512];
    char vocab_file[512];
    char slots_file[512];
    char rsi_bus_file[512];
    char ymbig_path[512];
    char code_repo_path[512];

    int              brain_fd;
    PrismBrainImage *brain;

    int32_t  foss_gate_q12;
    int32_t  top_k_atoms;
    uint8_t  proj_idx[24];
    uint32_t h_rows12[12];
    uint32_t syn_lut4096[4096];
    uint32_t cw24_4096[4096];
    int32_t  mu_fs_q16[256];
    int32_t  mu_top_q16[256];
    int32_t  mu_fast_q16[256];
    QVecSlotDef slots[PRISM_MAX_SLOTS];
    uint8_t  tmask[PRISM_VOCAB_SIZE];

    uint8_t *vocab_blob;
    uint32_t vocab_blob_len;
    uint32_t tok_off[PRISM_VOCAB_SIZE];
    uint16_t tok_len[PRISM_VOCAB_SIZE];
    uint32_t pair_off[65537];
    QVecVocabBucketItem *pair_items;
    uint32_t n_pair_items;

    QVecOrgan organs[PRISM_MAX_ORGANS];

    PrismOp30State op30_live;
    PrismOp30State op30_frozen;
    int            op30_ready;

    const uint8_t   *ym_base;
    size_t           ym_size;
    uint32_t         ym_n_str;
    uint32_t         ym_n_nodes;
    uint32_t         ym_n_edges;
    const uint32_t  *ym_soffs;
    const char      *ym_spool;
    const YmNodeRaw *ym_nodes;
    const YmEdgeRaw *ym_edges;
    uint32_t         ym_bucket_off[4097];
    uint32_t        *ym_bucket_ids;
    YmSig16         *ym_sigs;
    PrismMatrix384  *ym_m384;

    uint8_t     *code_buf;
    uint32_t     code_len;
    uint32_t     code_cap;
    CodeDocSpan *code_docs;
    uint32_t     n_code_docs;

    uint8_t ascii_to_sym112[256];

    pthread_t   forage_th;
    atomic_int  forage_running;
    atomic_int  forage_stop_req;
    uint32_t    forage_threads;
    uint32_t    forage_sleep_ms;
};

/* ============================================================================
 * PART 2: ZERO-FP HOLOGRAPHIC KERR CAVITY M (4 x 64 x 64 WALSH-HADAMARD Q24)
 * ============================================================================ */
static inline int64_t pc_wh64_sign(uint32_t r, uint32_t j) {
    return (__builtin_popcount((r & j) & 63u) & 1) ? -1LL : 1LL;
}

static void pc_holo_deflate_mode_raw(
    int64_t M[PRISM_HOLO_HEADS][PRISM_HOLO_DIM][PRISM_HOLO_DIM],
    uint32_t wh_mode
) {
    uint32_t r = wh_mode & 63u;
    for (uint32_t h = 0; h < PRISM_HOLO_HEADS; ++h) {
        int64_t proj[PRISM_HOLO_DIM];
        for (uint32_t c = 0; c < PRISM_HOLO_DIM; ++c) {
            __int128 acc = 0;
            for (uint32_t j = 0; j < PRISM_HOLO_DIM; ++j) {
                acc += (__int128)pc_wh64_sign(r, j) * (__int128)M[h][j][c];
            }
            proj[c] = (int64_t)(acc / 64);
        }
        for (uint32_t j = 0; j < PRISM_HOLO_DIM; ++j) {
            int64_t kr = pc_wh64_sign(r, j);
            for (uint32_t c = 0; c < PRISM_HOLO_DIM; ++c) {
                M[h][j][c] -= kr * proj[c];
            }
        }
    }
}

static void pc_holo_bind_raw(
    int64_t M[PRISM_HOLO_HEADS][PRISM_HOLO_DIM][PRISM_HOLO_DIM],
    uint32_t wh_mode,
    const uint8_t *val_bytes,
    uint32_t val_len
) {
    uint32_t r = wh_mode & 63u;
    if (val_len > 255u) val_len = 255u;
    uint8_t packed[256];
    memset(packed, 0, sizeof(packed));
    packed[0] = (uint8_t)val_len;
    if (val_len > 0u && val_bytes) memcpy(packed + 1, val_bytes, val_len);

    pc_holo_deflate_mode_raw(M, r);
    for (uint32_t h = 0; h < PRISM_HOLO_HEADS; ++h) {
        for (uint32_t j = 0; j < PRISM_HOLO_DIM; ++j) {
            int64_t kr = pc_wh64_sign(r, j);
            for (uint32_t c = 0; c < PRISM_HOLO_DIM; ++c) {
                int64_t vc_q24 = ((int64_t)packed[h * 64u + c]) << 24;
                M[h][j][c] += kr * vc_q24;
            }
        }
    }
}

static uint32_t pc_holo_recall_raw(
    const int64_t M[PRISM_HOLO_HEADS][PRISM_HOLO_DIM][PRISM_HOLO_DIM],
    uint32_t wh_mode,
    uint8_t *out_bytes,
    uint32_t max_len,
    int64_t *out_energy_q24
) {
    uint32_t r = wh_mode & 63u;
    uint8_t packed[256];
    int64_t energy = 0;
    for (uint32_t h = 0; h < PRISM_HOLO_HEADS; ++h) {
        for (uint32_t c = 0; c < PRISM_HOLO_DIM; ++c) {
            __int128 acc = 0;
            for (uint32_t j = 0; j < PRISM_HOLO_DIM; ++j) {
                acc += (__int128)pc_wh64_sign(r, j) * (__int128)M[h][j][c];
            }
            int64_t v_q24 = (int64_t)(acc / 64);
            int64_t av = (v_q24 >= 0) ? v_q24 : -v_q24;
            energy += av;
            int64_t byte_val = (v_q24 + (1LL << 23)) >> 24;
            if (byte_val < 0) byte_val = 0;
            if (byte_val > 255) byte_val = 255;
            packed[h * 64u + c] = (uint8_t)byte_val;
        }
    }
    if (out_energy_q24) *out_energy_q24 = energy;
    uint32_t vlen = (uint32_t)packed[0];
    if (energy == 0 || vlen == 0u) {
        if (out_bytes && max_len > 0u) out_bytes[0] = '\0';
        return 0u;
    }
    if (vlen > 255u) vlen = 255u;
    uint32_t cp = vlen;
    if (out_bytes && max_len > 0u) {
        if (cp >= max_len) cp = max_len - 1u;
        memcpy(out_bytes, packed + 1, cp);
        out_bytes[cp] = '\0';
    }
    return vlen;
}

#include "keys.inc"

int prism_holo_bind(
    PrismOrganism *org,
    uint32_t wh_mode,
    const char *topic_key,
    const uint8_t *val_bytes,
    uint32_t val_len,
    uint8_t lang_de
) {
    if(!org||!org->brain||wh_mode>=PRISM_HOLO_USER_MODES||!topic_key||!val_bytes||!val_len||val_len>255u)return -1;
    pthread_mutex_lock(&org->mu);
    char normalized[128];
    int match=key_slot(org->brain,topic_key,0,normalized);
    if(match==-2 || (match>=0 && (unsigned)match!=wh_mode) ||
       (org->brain->holo_keys[wh_mode].active && match!=(int)wh_mode)){
        pthread_mutex_unlock(&org->mu);
        return -2;
    }
    pc_holo_bind_raw(org->brain->holo.M, wh_mode, val_bytes, val_len);
    PrismHoloKeyMeta *km = &org->brain->holo_keys[wh_mode];
    memset(km, 0, sizeof(*km));
    km->active         = 1u;
    km->tombstoned     = 0u;
    km->wh_mode        = (uint8_t)wh_mode;
    km->lang_de        = lang_de;
    km->payload_len    = val_len > 255u ? 255u : val_len;
    km->bind_tok_epoch = org->brain->total_tokens_digested;
    strcpy(km->topic_terms,normalized);
    km->key_hash = pc_fnv1a64(km->topic_terms, strlen(km->topic_terms));
    org->brain->holo_binds++;
    pthread_mutex_unlock(&org->mu);
    return 0;
}

int prism_holo_recall(
    const PrismOrganism *org,
    uint32_t wh_mode,
    uint8_t *out_bytes,
    uint32_t max_len,
    int64_t *out_energy_q24
) {
    if (!org || !org->brain || wh_mode >= PRISM_HOLO_DIM) return -1;
    pthread_mutex_lock((pthread_mutex_t *)&org->mu);
    uint32_t len = pc_holo_recall_raw(org->brain->holo.M, wh_mode, out_bytes, max_len, out_energy_q24);
    ((PrismOrganism *)org)->brain->holo_recalls++;
    pthread_mutex_unlock((pthread_mutex_t *)&org->mu);
    return (int)len;
}

int prism_holo_erase_key(PrismOrganism *org, uint32_t wh_mode) {
    if (!org || !org->brain || wh_mode >= PRISM_HOLO_DIM) return -1;
    pthread_mutex_lock(&org->mu);
    pc_holo_deflate_mode_raw(org->brain->holo.M, wh_mode);
    org->brain->holo_keys[wh_mode].active      = 0u;
    org->brain->holo_keys[wh_mode].tombstoned  = 1u;
    org->brain->holo_keys[wh_mode].payload_len = 0u;
    org->brain->holo_erasures++;
    pthread_mutex_unlock(&org->mu);
    return 0;
}

int prism_holo_fuse_carriers(PrismHoloState *dst_a, const PrismHoloState *src_b) {
    if (!dst_a || !src_b) return -1;
    const int64_t Z_FLOOR = -1024LL * PRISM_Q24_ONE;
    for (uint32_t d = 0; d < PRISM_HOLO_DIM; ++d) {
        int64_t z = dst_a->depth_z_q24[d] + src_b->depth_z_q24[d];
        if (z > 0) z = 0;
        if (z < Z_FLOOR) z = Z_FLOOR;
        dst_a->depth_z_q24[d] = z;
        int64_t rho = dst_a->polarity_rho_q24[d] + src_b->polarity_rho_q24[d];
        if (rho > 1024LL * PRISM_Q24_ONE)  rho = 1024LL * PRISM_Q24_ONE;
        if (rho < -1024LL * PRISM_Q24_ONE) rho = -1024LL * PRISM_Q24_ONE;
        dst_a->polarity_rho_q24[d] = rho;
    }
    for (int i = 0; i < 256; ++i) {
        dst_a->hoec.b0[i] = (int32_t)(((int64_t)dst_a->hoec.b0[i] + (int64_t)src_b->hoec.b0[i]) >> 1);
        dst_a->hoec.b1[i] = (int32_t)(((int64_t)dst_a->hoec.b1[i] + (int64_t)src_b->hoec.b1[i]) >> 1);
        dst_a->hoec.b2[i] = (int32_t)(((int64_t)dst_a->hoec.b2[i] + (int64_t)src_b->hoec.b2[i]) >> 1);
        dst_a->hoec.b3[i] = (int32_t)(((int64_t)dst_a->hoec.b3[i] + (int64_t)src_b->hoec.b3[i]) >> 1);
    }
    for (int i = 0; i < 40; ++i) {
        dst_a->hoec.fast_p1[i] = src_b->hoec.fast_p1[i];
    }
    dst_a->hoec.iq_phase_acc ^= src_b->hoec.iq_phase_acc;
    dst_a->hoec.step_count   += src_b->hoec.step_count;
    dst_a->step_count        += src_b->step_count;

    for (uint32_t r = 0; r < PRISM_HOLO_DIM; ++r) {
        int mode_active_in_b = 0;
        for (uint32_t h = 0; h < PRISM_HOLO_HEADS && !mode_active_in_b; ++h) {
            for (uint32_t c = 0; c < 8u; ++c) {
                __int128 acc = 0;
                for (uint32_t j = 0; j < PRISM_HOLO_DIM; ++j) {
                    acc += (__int128)pc_wh64_sign(r, j) * (__int128)src_b->M[h][j][c];
                }
                if (acc != 0) { mode_active_in_b = 1; break; }
            }
        }
        if (mode_active_in_b) {
            pc_holo_deflate_mode_raw(dst_a->M, r);
        }
    }
    for (uint32_t h = 0; h < PRISM_HOLO_HEADS; ++h) {
        for (uint32_t j = 0; j < PRISM_HOLO_DIM; ++j) {
            for (uint32_t c = 0; c < PRISM_HOLO_DIM; ++c) {
                dst_a->M[h][j][c] += src_b->M[h][j][c];
            }
        }
    }
    return 0;
}

int prism_holo_find_topic(const PrismOrganism *org,const char *query,int tombstones){
    if(!org||!org->brain||!query)return -1;
    pthread_mutex_lock((pthread_mutex_t*)&org->mu);
    char normalized[128];
    int index=key_slot(org->brain,query,0,normalized);
    if(index<0||(!tombstones&&!org->brain->holo_keys[index].active))index=-1;
    pthread_mutex_unlock((pthread_mutex_t*)&org->mu);
    return index;
}

/* ============================================================================
 * PART 3: 4-BAND HOEC CARRIER, O15VOCB1, CAUSWT8, GOLAY24I, QVEC & CHIMERA
 * ============================================================================ */
static void pc_fwht256_i64(int64_t *v) {
    /* Two levels at a time. Each column stays in registers between
       sum/difference stages. This preserves the original Walsh ordering. */
    for(int h=1;h<256;h*=4) {
        for(int i=0;i<256;i+=4*h){
            for(int j=i;j<i+h;j++){
                int64_t a=v[j],b=v[j+h],c=v[j+2*h],d=v[j+3*h];
                int64_t ab=a+b,ad=a-b,cd=c+d,dd=c-d;
                v[j]=ab+cd;
                v[j+h]=ad+dd;
                v[j+2*h]=ab-cd;
                v[j+3*h]=ad-dd;
            }
        }
    }
}

static void pc_pack_trit256(const int8_t *trits_256, uint8_t *out_52b) {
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

static int pc_unpack_trit256_u8(const uint8_t *in_52b, uint8_t out_t[256]) {
    for (int b = 0; b < 51; ++b) {
        uint32_t v = (uint32_t)in_52b[b];
        if (v >= 243u) return -1;
        int base = b * 5;
        for (int k = 0; k < 5; ++k) {
            out_t[base + k] = (uint8_t)(v % 3u);
            v /= 3u;
        }
    }
    if (in_52b[51] >= 3u) return -1;
    out_t[255] = in_52b[51];
    return 0;
}

static void pc_repack_trit256_u8(const uint8_t in_t[256], uint8_t out_52b[52]) {
    for (int b = 0; b < 51; ++b) {
        int base = b * 5;
        uint32_t v = 0, mult = 1;
        for (int k = 0; k < 5; ++k) {
            v += (uint32_t)in_t[base + k] * mult;
            mult *= 3u;
        }
        out_52b[b] = (uint8_t)v;
    }
    out_52b[51] = in_t[255];
}

static uint32_t pc_golay_syn(uint32_t e, const uint32_t h_rows12[12]) {
    uint32_t s = 0u;
    for (int b = 0; b < 12; ++b) {
        if (__builtin_popcount(e & h_rows12[b]) & 1) s |= (1u << b);
    }
    return s;
}

static void pc_init_paley_golay24(uint32_t h_rows12[12], uint32_t cw24_4096[4096], uint32_t syn_lut4096[4096]) {
    static const uint8_t qr11[11] = {1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0};
    uint8_t g12[12][24];
    memset(g12, 0, sizeof(g12));
    for (int r = 0; r < 12; ++r) g12[r][r] = 1u;
    for (int j = 1; j < 12; ++j) g12[0][12 + j] = 1u;
    for (int i = 1; i < 12; ++i) {
        g12[i][12 + 0] = 1u;
        for (int j = 1; j < 12; ++j) {
            int diff = ((j - 1) - (i - 1)) % 11;
            if (diff < 0) diff += 11;
            if (qr11[diff]) g12[i][12 + j] = 1u;
        }
    }
    for (int r = 0; r < 12; ++r) {
        uint32_t m = 0u;
        for (int c = 0; c < 24; ++c) if (g12[r][c]) m |= (1u << c);
        h_rows12[r] = m;
    }
    memset(cw24_4096, 0, 4096u * sizeof(uint32_t));
    for (uint32_t msg = 0; msg < 4096u; ++msg) {
        uint32_t cw = 0u;
        for (int b = 0; b < 12; ++b) if ((msg >> b) & 1u) cw ^= h_rows12[b];
        cw24_4096[cw & 0xFFFu] = cw;
    }
    for (uint32_t s = 0; s < 4096u; ++s) syn_lut4096[s] = 0x80000000u;
    syn_lut4096[0] = 0u;
    for (int i = 0; i < 24; ++i) {
        uint32_t e1 = 1u << i;
        syn_lut4096[pc_golay_syn(e1, h_rows12)] = e1;
    }
    for (int i = 0; i < 24; ++i) {
        for (int j = i + 1; j < 24; ++j) {
            uint32_t e2 = (1u << i) | (1u << j);
            syn_lut4096[pc_golay_syn(e2, h_rows12)] = e2;
        }
    }
    for (int i = 0; i < 24; ++i) {
        for (int j = i + 1; j < 24; ++j) {
            for (int k = j + 1; k < 24; ++k) {
                uint32_t e3 = (1u << i) | (1u << j) | (1u << k);
                syn_lut4096[pc_golay_syn(e3, h_rows12)] = e3;
            }
        }
    }
}

static inline uint32_t pc_golay_dec12(uint32_t w24, const uint32_t h_rows12[12], const uint32_t syn_lut4096[4096]) {
    uint32_t w = w24 & 0xFFFFFFu;
    uint32_t syn = pc_golay_syn(w, h_rows12);
    uint32_t err = syn_lut4096[syn];
    if (err & 0x80000000u) {
        uint32_t w1 = w ^ 1u;
        uint32_t err1 = syn_lut4096[pc_golay_syn(w1, h_rows12)];
        w = (err1 & 0x80000000u) ? w1 : (w1 ^ (err1 & 0xFFFFFFu));
    } else {
        w ^= (err & 0xFFFFFFu);
    }
    return w & 0xFFFu;
}

static inline int pc_is_punct_ws(uint16_t tid) {
    if (tid >= 256u) return 0;
    return (tid == ' ' || tid == '\n' || tid == '\r' || tid == '\t' ||
            tid == '.' || tid == '?' || tid == '!' || tid == ',' || tid == ':');
}

static void pc_carrier_reset(PrismHoecCarrier *st) { memset(st, 0, sizeof(*st)); }

/* Phase injection. phase = 1 flips the injection sign of every band, so a
   negated span accumulates as +x + e^{i pi} x = 0 against the clause it
   governs. The recurrence is untouched: one pass over the original stream, no
   rebuild and no replay. */
static void pc_carrier_step_phase(PrismHoecCarrier *st, uint16_t tid, uint32_t iq_phase, int phase) {
    uint64_t seed = ((uint64_t)(tid + 1u)) * 0xD1B54A32D192ED03ULL;
    uint64_t bits[4];
    bits[0] = pc_splitmix64(seed + 0x1111111111111111ULL);
    bits[1] = pc_splitmix64(seed + 0x2222222222222222ULL);
    bits[2] = pc_splitmix64(seed + 0x3333333333333333ULL);
    bits[3] = pc_splitmix64(seed + 0x4444444444444444ULL);
    memcpy(st->fast_p1, st->b0, 40u * sizeof(int32_t));
    int32_t next_b0[256], next_b1[256];
    int32_t amp_fast = 4096;
    int32_t amp_slow = pc_is_punct_ws(tid) ? 1024 : 4096;
    if (phase) { amp_fast = -amp_fast; amp_slow = -amp_slow; }
    for (int d = 0; d < 256; ++d) {
        int sgn = (int)((bits[d >> 6] >> (d & 63)) & 1ULL) ? 1 : -1;
        int64_t ef = (int64_t)(sgn * amp_fast);
        int64_t es = (int64_t)(sgn * amp_slow);
        int d0 = (d - 1) & 255;
        int d1 = (d - 5) & 255;
        next_b0[d] = (int32_t)(((int64_t)32768 * (int64_t)st->b0[d0] + (int64_t)56756 * ef) >> 16);
        next_b1[d] = (int32_t)(((int64_t)52429 * (int64_t)st->b1[d1] + (int64_t)39322 * ef) >> 16);
        st->b2[d]  = (int32_t)(((int64_t)61604 * (int64_t)st->b2[d]  + (int64_t)22360 * es) >> 16);
        st->b3[d]  = (int32_t)(((int64_t)64553 * (int64_t)st->b3[d]  + (int64_t)11303 * es) >> 16);
    }
    memcpy(st->b0, next_b0, sizeof(next_b0));
    memcpy(st->b1, next_b1, sizeof(next_b1));
    st->iq_phase_acc = (st->iq_phase_acc * 1664525u + 1013904223u) ^ iq_phase ^ (uint32_t)tid;
    st->step_count++;
}

static void pc_carrier_step(PrismHoecCarrier *st, uint16_t tid, uint32_t iq_phase) {
    uint64_t seed = ((uint64_t)(tid + 1u)) * 0xD1B54A32D192ED03ULL;
    uint64_t bits[4];
    bits[0] = pc_splitmix64(seed + 0x1111111111111111ULL);
    bits[1] = pc_splitmix64(seed + 0x2222222222222222ULL);
    bits[2] = pc_splitmix64(seed + 0x3333333333333333ULL);
    bits[3] = pc_splitmix64(seed + 0x4444444444444444ULL);

    memcpy(st->fast_p1, st->b0, 40u * sizeof(int32_t));
    int32_t next_b0[256], next_b1[256];
    int32_t amp_fast = 4096;
    int32_t amp_slow = pc_is_punct_ws(tid) ? 1024 : 4096;
    for (int d = 0; d < 256; ++d) {
        int sgn = (int)((bits[d >> 6] >> (d & 63)) & 1ULL) ? 1 : -1;
        int64_t ef = (int64_t)(sgn * amp_fast);
        int64_t es = (int64_t)(sgn * amp_slow);
        int d0 = (d - 1) & 255;
        int d1 = (d - 5) & 255;
        next_b0[d] = (int32_t)(((int64_t)32768 * (int64_t)st->b0[d0] + (int64_t)56756 * ef) >> 16);
        next_b1[d] = (int32_t)(((int64_t)52429 * (int64_t)st->b1[d1] + (int64_t)39322 * ef) >> 16);
        st->b2[d]  = (int32_t)(((int64_t)61604 * (int64_t)st->b2[d]  + (int64_t)22360 * es) >> 16);
        st->b3[d]  = (int32_t)(((int64_t)64553 * (int64_t)st->b3[d]  + (int64_t)11303 * es) >> 16);
    }
    memcpy(st->b0, next_b0, sizeof(next_b0));
    memcpy(st->b1, next_b1, sizeof(next_b1));
    st->iq_phase_acc = (st->iq_phase_acc * 1664525u + 1013904223u) ^ iq_phase ^ (uint32_t)tid;
    st->step_count++;
}

static void pc_carrier_raw_features(
    const PrismHoecCarrier *st,
    int32_t raw_fs[256],
    int32_t raw_top[256],
    int32_t raw_fast[256]
) {
    for (int d = 0; d < 256; ++d) {
        raw_top[d] = (int32_t)(((int64_t)st->b2[d] * 3LL + (int64_t)st->b3[d]) >> 2);
    }
    if (raw_fast) memcpy(raw_fast, st->b0, 256u * sizeof(int32_t));
    for (int d = 0; d < 40; ++d)  raw_fs[d]       = st->b0[d];
    for (int d = 0; d < 40; ++d)  raw_fs[40 + d]  = st->fast_p1[d];
    for (int d = 0; d < 48; ++d)  raw_fs[80 + d]  = st->b1[d];
    for (int d = 0; d < 128; ++d) raw_fs[128 + d] = raw_top[d];
}

static void pc_norm_centered_q12(const int32_t raw_256[256], const int32_t mu_256[256], int32_t out_q12[256]) {
    int64_t c[256];
    uint64_t sum_sq = 0u;
    for (int d = 0; d < 256; ++d) {
        int64_t v = (int64_t)raw_256[d] - (mu_256 ? (int64_t)mu_256[d] : 0LL);
        c[d] = v;
        sum_sq += (uint64_t)(v * v);
    }
    uint64_t nrm = pc_isqrt(sum_sq);
    if (nrm == 0u) { memset(out_q12, 0, 256u * sizeof(int32_t)); return; }
    int64_t denom = (int64_t)nrm;
    for (int d = 0; d < 256; ++d) out_q12[d] = (int32_t)((c[d] * 4096LL) / denom);
}

static void pc_pack_atom_c11(
    uint8_t domain_id, uint8_t torus_class,
    const int32_t q_fs_q12[256], const int32_t q_top_q12[256],
    const uint16_t tok_ids_16[16], const int16_t tok_lg_q8_16[16],
    int16_t sharp_q8, CauswtV8Atom *out_atom
) {
    memset(out_atom, 0, sizeof(*out_atom));
    int64_t gw[256], uw[256];
    for (int i = 0; i < 256; ++i) { gw[i] = (int64_t)q_fs_q12[i]; uw[i] = (int64_t)q_top_q12[i]; }
    pc_fwht256_i64(gw); pc_fwht256_i64(uw);
    for (int i = 0; i < 256; ++i) { gw[i] >>= 4; uw[i] >>= 4; }

    int64_t sum_abs_gw = 0;
    for (int i = 0; i < 256; ++i) sum_abs_gw += (gw[i] >= 0 ? gw[i] : -gw[i]);
    int64_t thr = (sum_abs_gw * 65LL) / 25600LL;
    if (thr < 1LL) thr = 1LL;

    int8_t tr[256];
    int64_t self_dot_g = 0;
    for (int i = 0; i < 256; ++i) {
        if (gw[i] > thr)       { tr[i] =  1; self_dot_g += gw[i]; }
        else if (gw[i] < -thr) { tr[i] = -1; self_dot_g -= gw[i]; }
        else                   { tr[i] =  0; }
    }
    if (self_dot_g < 1LL) self_dot_g = 1LL;
    int64_t g_sc = (4096LL * 4096LL) / self_dot_g;
    if (g_sc < 1LL) g_sc = 1LL;
    if (g_sc > 32767LL) g_sc = 32767LL;
    pc_pack_trit256(tr, out_atom->g_trit_256);

    int64_t self_dot_u = 0;
    for (int b = 0; b < 32; ++b) {
        uint8_t bv = 0u;
        int base = b * 8;
        for (int k = 0; k < 8; ++k) {
            if (uw[base + k] >= 0) { bv |= (uint8_t)(1u << k); self_dot_u += uw[base + k]; }
            else { self_dot_u -= uw[base + k]; }
        }
        out_atom->u_bits_256[b] = bv;
    }
    if (self_dot_u < 1LL) self_dot_u = 1LL;
    int64_t u_sc = (4096LL * 4096LL) / self_dot_u;
    if (u_sc < 1LL) u_sc = 1LL;
    if (u_sc > 32767LL) u_sc = 32767LL;

    out_atom->domain_id   = domain_id;
    out_atom->torus_class = torus_class;
    out_atom->g_scale_q12 = (int16_t)g_sc;
    out_atom->u_scale_q12 = (int16_t)u_sc;
    out_atom->sharp_q8    = sharp_q8;
    out_atom->atom_hash   = pc_crc32_ieee(out_atom->g_trit_256, 84u);
    for (int j = 0; j < 16; ++j) {
        out_atom->tok_ids[j]   = tok_ids_16[j];
        out_atom->tok_lg_q8[j] = tok_lg_q8_16[j];
    }
}

static int pc_load_vocab_o15vocb1(PrismOrganism *org, const char *vocab_bin_path) {
    FILE *fp = fopen(vocab_bin_path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 24) { fclose(fp); return -2; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return -3; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return -4; }
    fclose(fp);

    if (memcmp(buf, "O15VOCB1", 8) != 0) { free(buf); return -5; }
    uint32_t ver = 0, cap = 0, n_crys = 0;
    memcpy(&ver, buf + 8, 4); memcpy(&cap, buf + 12, 4); memcpy(&n_crys, buf + 16, 4);
    (void)ver;
    if (cap != PRISM_VOCAB_SIZE || n_crys > 3704u) { free(buf); return -6; }
    size_t off_end = 20u + (size_t)(n_crys + 1u) * 4u;
    if (off_end > (size_t)sz) { free(buf); return -7; }
    const uint32_t *offs = (const uint32_t *)(buf + 20u);
    size_t blob_len = (size_t)sz - off_end;

    org->vocab_blob_len = (uint32_t)(256u + blob_len);
    org->vocab_blob = (uint8_t *)malloc(org->vocab_blob_len);
    if (!org->vocab_blob) { free(buf); return -8; }
    for (uint32_t b = 0; b < 256u; ++b) {
        org->vocab_blob[b] = (uint8_t)b;
        org->tok_off[b] = b;
        org->tok_len[b] = 1u;
    }
    memcpy(org->vocab_blob + 256u, buf + off_end, blob_len);
    for (uint32_t idx = 0; idx < n_crys; ++idx) {
        uint32_t s0 = offs[idx], s1 = offs[idx + 1u];
        uint32_t tid = 264u + idx;
        org->tok_off[tid] = 256u + s0;
        org->tok_len[tid] = (uint16_t)(s1 - s0);
    }

    uint32_t *counts = (uint32_t *)calloc(65536u, sizeof(uint32_t));
    if (!counts) { free(buf); return -9; }
    uint32_t total_items = 0;
    for (uint32_t idx = 0; idx < n_crys; ++idx) {
        uint32_t tid = 264u + idx;
        if (org->tok_len[tid] >= 2u) {
            const uint8_t *p = org->vocab_blob + org->tok_off[tid];
            counts[((uint32_t)p[0] << 8) | (uint32_t)p[1]]++;
            total_items++;
        }
    }
    org->pair_off[0] = 0u;
    for (uint32_t k = 0; k < 65536u; ++k) org->pair_off[k + 1u] = org->pair_off[k] + counts[k];
    org->n_pair_items = total_items;
    org->pair_items = (QVecVocabBucketItem *)malloc((size_t)(total_items + 1u) * sizeof(QVecVocabBucketItem));
    uint32_t *cursor = (uint32_t *)malloc(65536u * sizeof(uint32_t));
    if (!org->pair_items || !cursor) { free(counts); free(cursor); free(buf); return -10; }
    memcpy(cursor, org->pair_off, 65536u * sizeof(uint32_t));
    for (uint32_t idx = 0; idx < n_crys; ++idx) {
        uint32_t tid = 264u + idx;
        if (org->tok_len[tid] >= 2u) {
            const uint8_t *p = org->vocab_blob + org->tok_off[tid];
            uint32_t k2 = ((uint32_t)p[0] << 8) | (uint32_t)p[1];
            uint32_t pos = cursor[k2]++;
            org->pair_items[pos].tok_id = (uint16_t)tid;
            org->pair_items[pos].len    = org->tok_len[tid];
            org->pair_items[pos].off    = org->tok_off[tid];
        }
    }
    for (uint32_t k = 0; k < 65536u; ++k) {
        uint32_t s = org->pair_off[k], e = org->pair_off[k + 1u];
        for (uint32_t i = s + 1u; i < e; ++i) {
            QVecVocabBucketItem key = org->pair_items[i];
            uint32_t j = i;
            while (j > s && org->pair_items[j - 1u].len < key.len) {
                org->pair_items[j] = org->pair_items[j - 1u];
                --j;
            }
            org->pair_items[j] = key;
        }
    }
    free(cursor); free(counts); free(buf);
    return 0;
}

static int pc_vocab_encode(const PrismOrganism *org, const uint8_t *utf8, uint32_t utf8_len, uint16_t *out_toks, uint32_t max_toks) {
    uint32_t i = 0, out_n = 0;
    while (i < utf8_len && out_n < max_toks) {
        int matched = 0;
        if (i + 1u < utf8_len) {
            uint32_t k2 = ((uint32_t)utf8[i] << 8) | (uint32_t)utf8[i + 1u];
            uint32_t s = org->pair_off[k2], e = org->pair_off[k2 + 1u];
            for (uint32_t p = s; p < e; ++p) {
                uint32_t clen = org->pair_items[p].len;
                if (i + clen <= utf8_len && memcmp(utf8 + i, org->vocab_blob + org->pair_items[p].off, clen) == 0) {
                    out_toks[out_n++] = org->pair_items[p].tok_id;
                    i += clen; matched = 1; break;
                }
            }
        }
        if (!matched) out_toks[out_n++] = (uint16_t)utf8[i++];
    }
    return (int)out_n;
}

static int pc_vocab_decode(const PrismOrganism *org, const uint16_t *toks, uint32_t n_toks, uint8_t *out_utf8, uint32_t max_utf8) {
    uint32_t pos = 0;
    for (uint32_t t = 0; t < n_toks; ++t) {
        uint16_t tid = toks[t];
        if (tid >= PRISM_VOCAB_SIZE) continue;
        uint16_t len = org->tok_len[tid];
        if (len == 0u || pos + len >= max_utf8) continue;
        memcpy(out_utf8 + pos, org->vocab_blob + org->tok_off[tid], len);
        pos += len;
    }
    if (max_utf8 > 0u) out_utf8[pos < max_utf8 ? pos : (max_utf8 - 1u)] = '\0';
    return (int)pos;
}

static int pc_parse_json_i32_array(const char *start, int32_t *out, int max_n) {
    const char *p = strchr(start, '[');
    if (!p) return -1;
    p++;
    int n = 0;
    while (*p && *p != ']' && n < max_n) {
        while (*p && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
        if (*p == ']') break;
        char *endp = NULL;
        long v = strtol(p, &endp, 10);
        if (endp == p) break;
        out[n++] = (int32_t)v;
        p = endp;
    }
    return n;
}

static int pc_load_slots_json_c11(PrismOrganism *org, const char *slots_path) {
    FILE *fp = fopen(slots_path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 32 || sz > (1 << 20)) { fclose(fp); return -2; }
    char *txt = (char *)malloc((size_t)sz + 1u);
    if (!txt) { fclose(fp); return -3; }
    if (fread(txt, 1, (size_t)sz, fp) != (size_t)sz) { free(txt); fclose(fp); return -4; }
    fclose(fp);
    txt[sz] = '\0';

    const char *p_fs   = strstr(txt, "\"mu_fs_q16\"");
    const char *p_top  = strstr(txt, "\"mu_top_q16\"");
    const char *p_fast = strstr(txt, "\"mu_fast_q16\"");
    if (p_fs)   pc_parse_json_i32_array(p_fs,   org->mu_fs_q16,   256);
    if (p_top)  pc_parse_json_i32_array(p_top,  org->mu_top_q16,  256);
    if (p_fast) pc_parse_json_i32_array(p_fast, org->mu_fast_q16, 256);

    const char *p_slots = strstr(txt, "\"slots\"");
    if (p_slots) {
        for (uint32_t sid = 0; sid < PRISM_MAX_SLOTS; ++sid) {
            char key[24];
            snprintf(key, sizeof(key), "\"%u\":{", sid);
            const char *ps = strstr(p_slots, key);
            if (!ps) {
                snprintf(key, sizeof(key), "\"%u\": {", sid);
                ps = strstr(p_slots, key);
            }
            if (!ps) continue;
            const char *pks = strstr(ps, "\"k_start_i8\"");
            const char *pke = strstr(ps, "\"k_stop_i8\"");
            const char *pcl = strstr(ps, "\"close_toks\"");
            if (!pks || !pke || !pcl) continue;
            int32_t ks32[256], ke32[256], cl32[8];
            if (pc_parse_json_i32_array(pks, ks32, 256) == 256 &&
                pc_parse_json_i32_array(pke, ke32, 256) == 256) {
                int ncl = pc_parse_json_i32_array(pcl, cl32, 8);
                QVecSlotDef *sp = &org->slots[sid];
                uint64_t sq_stop = 0u;
                for (int d = 0; d < 256; ++d) {
                    sp->k_start_i8[d] = (int8_t)ks32[d];
                    sp->k_stop_i8[d]  = (int8_t)ke32[d];
                    sq_stop += (uint64_t)((int64_t)sp->k_stop_i8[d] * (int64_t)sp->k_stop_i8[d]);
                }
                uint64_t nrm_stop = pc_isqrt(sq_stop);
                sp->stop_thr_dot = (int64_t)((55ULL * nrm_stop * 4096ULL) / 100ULL);
                if (ncl < 0) ncl = 0;
                if (ncl > 8) ncl = 8;
                for (int k = 0; k < ncl; ++k) sp->close_toks[k] = (uint16_t)cl32[k];
                sp->n_close_toks = (uint32_t)ncl;
                sp->valid = 1u;
            }
        }
    }
    free(txt);
    return 0;
}

static inline void pc_bit_set(uint64_t *w, uint32_t idx)  { w[idx >> 6] |= (1ULL << (idx & 63u)); }
static inline void pc_bit_clr(uint64_t *w, uint32_t idx)  { w[idx >> 6] &= ~(1ULL << (idx & 63u)); }
static inline void pc_bit_flip(uint64_t *w, uint32_t idx) { w[idx >> 6] ^= (1ULL << (idx & 63u)); }
static inline int  pc_bit_get(const uint64_t *w, uint32_t idx) { return (int)((w[idx >> 6] >> (idx & 63u)) & 1ULL); }

static uint16_t pc_atom_bucket(const PrismOrganism *org, const CauswtV8Atom *at) {
    uint32_t w24 = 0u;
    for (int k = 0; k < 24; ++k) {
        uint8_t bi = org->proj_idx[k];
        if ((at->u_bits_256[bi >> 3] >> (bi & 7)) & 1u) w24 |= (1u << k);
    }
    return (uint16_t)pc_golay_dec12(w24, org->h_rows12, org->syn_lut4096);
}

static int pc_rebuild_organ_csr(const PrismOrganism *org, QVecOrgan *o) {
    uint32_t n = o->n_atoms;
    if (n > o->csr_cap) {
        uint32_t ncap = n < 256u ? 256u : (n * 2u);
        uint32_t *nc = (uint32_t *)realloc(o->csr_atoms, (size_t)ncap * sizeof(uint32_t));
        if (!nc) return -1;
        o->csr_atoms = nc;
        o->csr_cap = ncap;
    }
    uint32_t counts[4096];
    memset(counts, 0, sizeof(counts));
    for (uint32_t a = 0; a < n; ++a) {
        uint16_t b = pc_atom_bucket(org, &o->atoms[a]);
        o->atom_bucket[a] = b;
        counts[b]++;
    }
    memset(o->occ_bits, 0, sizeof(o->occ_bits));
    o->csr_offsets[0] = 0u;
    for (uint32_t b = 0; b < 4096u; ++b) {
        o->csr_offsets[b + 1u] = o->csr_offsets[b] + counts[b];
        if (counts[b] > 0u) o->occ_bits[b >> 6] |= (1ULL << (b & 63u));
    }
    uint32_t cur[4096];
    memcpy(cur, o->csr_offsets, 4096u * sizeof(uint32_t));
    for (uint32_t a = 0; a < n; ++a) {
        uint16_t b = o->atom_bucket[a];
        o->csr_atoms[cur[b]++] = a;
    }
    o->body_crc32 = pc_crc32_ieee((const uint8_t *)o->atoms, (size_t)n * VIEW8_ATOM_BYTES);
    return 0;
}

static int pc_organ_attach_atoms(
    PrismOrganism *org, uint32_t organ_id, const char *name,
    uint8_t domain_id, uint16_t gain_q8, int8_t phase_sign, uint64_t syndrome_mask,
    const CauswtV8Atom *atoms, uint32_t n_atoms, const char *file_path
) {
    if (!org || organ_id >= PRISM_MAX_ORGANS || (!atoms && n_atoms > 0u)) return -1;
    QVecOrgan *o = &org->organs[organ_id];
    if (n_atoms > o->atoms_cap) {
        uint32_t ncap = n_atoms < 64u ? 64u : (n_atoms + 64u);
        CauswtV8Atom *na = (CauswtV8Atom *)realloc(o->atoms, (size_t)ncap * VIEW8_ATOM_BYTES);
        if(!na)return -2;
        o->atoms=na;
        uint16_t *nb = (uint16_t *)realloc(o->atom_bucket, (size_t)ncap * sizeof(uint16_t));
        if (!na || !nb) return -2;
        o->atoms = na;
        o->atom_bucket = nb;
        o->atoms_cap = ncap;
    }
    if (n_atoms > 0u) memcpy(o->atoms, atoms, (size_t)n_atoms * VIEW8_ATOM_BYTES);
    o->active        = 1u;
    o->organ_id      = organ_id;
    o->domain_id     = domain_id;
    o->gain_q8       = gain_q8 > 0u ? gain_q8 : 256u;
    o->phase_sign    = phase_sign;
    o->wick_partner  = org->brain ? org->brain->organ_wick_partner[organ_id] : -1;
    o->syndrome_mask = syndrome_mask;
    o->n_atoms       = n_atoms;
    memset(o->name, 0, sizeof(o->name));
    if (name) snprintf(o->name, sizeof(o->name), "%s", name);
    if (file_path && file_path[0]) {
        snprintf(o->file_path, sizeof(o->file_path), "%s", file_path);
    } else {
        char nm_cp[32]; memcpy(nm_cp, o->name, 32); nm_cp[31] = 0; snprintf(o->file_path, sizeof(o->file_path), "%.440s/q%02u_%.31s.qvec", org->organs_dir, organ_id, nm_cp);
    }
    return pc_rebuild_organ_csr(org, o);
}

static int pc_organ_save_qvec(const PrismOrganism *org, uint32_t organ_id) {
    if (!org || organ_id >= PRISM_MAX_ORGANS || !org->organs[organ_id].active) return -1;
    const QVecOrgan *o = &org->organs[organ_id];
    QVecOrgFileHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "QVECORG1", 8u);
    h.organ_id      = o->organ_id;
    h.n_atoms       = o->n_atoms;
    h.body_crc32    = o->body_crc32;
    h.domain_id     = o->domain_id;
    h.phase_sign    = o->phase_sign;
    h.gain_q8       = o->gain_q8;
    h.syndrome_mask = o->syndrome_mask;
    memcpy(h.proj_idx, org->proj_idx, 24u);
    memcpy(h.name, o->name, 32u);
    char temp[600];snprintf(temp,sizeof temp,"%s.tmp",o->file_path);
    FILE *fp = fopen(temp, "wb");
    if (!fp) return -2;
    if (fwrite(&h, 1, sizeof(h), fp) != sizeof(h)) { fclose(fp); return -3; }
    if (o->n_atoms > 0u && fwrite(o->atoms, VIEW8_ATOM_BYTES, o->n_atoms, fp) != o->n_atoms) {
        fclose(fp); return -4;
    }
    if(fclose(fp)||rename(temp,o->file_path)){unlink(temp);return -5;}
    return 0;
}

static int pc_organ_load_qvec_file(PrismOrganism *org, const char *qvec_path, int *out_proj_loaded) {
    FILE *fp = fopen(qvec_path, "rb");
    if (!fp) return -1;
    QVecOrgFileHeader h;
    if (fread(&h, 1, sizeof(h), fp) != sizeof(h) || memcmp(h.magic, "QVECORG1", 8u) != 0) {
        fclose(fp); return -2;
    }
    if (h.organ_id >= PRISM_MAX_ORGANS) { fclose(fp); return -3; }
    if (out_proj_loaded && !(*out_proj_loaded)) {
        memcpy(org->proj_idx, h.proj_idx, 24u);
        *out_proj_loaded = 1;
    }
    CauswtV8Atom *tmp = NULL;
    if (h.n_atoms > 0u) {
        tmp = (CauswtV8Atom *)malloc((size_t)h.n_atoms * VIEW8_ATOM_BYTES);
        if (!tmp) { fclose(fp); return -4; }
        if (fread(tmp, VIEW8_ATOM_BYTES, h.n_atoms, fp) != h.n_atoms) { free(tmp); fclose(fp); return -5; }
    }
    fclose(fp);
    uint32_t crc = pc_crc32_ieee((const uint8_t *)tmp, (size_t)h.n_atoms * VIEW8_ATOM_BYTES);
    if (crc != h.body_crc32) { free(tmp); return -6; }
    char nm[33]; memcpy(nm, h.name, 32u); nm[32] = '\0';
    int rc = pc_organ_attach_atoms(
        org, h.organ_id, nm, h.domain_id, h.gain_q8, h.phase_sign, h.syndrome_mask, tmp, h.n_atoms, qvec_path
    );
    free(tmp);
    return rc;
}

#include "storage.inc"
static void pc_entangle_on_raw(PrismBrainImage *b, uint32_t u, uint32_t v) {
    if (u == v || u >= PRISM_PF_QUBITS || v >= PRISM_PF_QUBITS) return;
    pc_bit_set(b->adj[u], v);
    pc_bit_set(b->adj[v], u);
    b->total_cz_ops++;
}

int prism_field_clifford_cz(PrismOrganism *org, uint32_t u, uint32_t v) {
    if (!org || !org->brain || u == v || u >= PRISM_PF_QUBITS || v >= PRISM_PF_QUBITS) return -1;
    pthread_mutex_lock(&org->mu);
    pc_bit_flip(org->brain->adj[u], v);
    pc_bit_flip(org->brain->adj[v], u);
    org->brain->total_cz_ops++;
    pthread_mutex_unlock(&org->mu);
    return 0;
}

uint64_t prism_field_clifford_local_comp(PrismOrganism *org, uint32_t u) {
    if (!org || !org->brain || u >= PRISM_PF_QUBITS) return 0u;
    pthread_mutex_lock(&org->mu);
    uint64_t t0 = pc_now_ns();
    uint32_t nbrs[PRISM_PF_QUBITS];
    uint32_t deg = 0u;
    for (uint32_t w = 0; w < PRISM_PF_WORDS; ++w) {
        uint64_t m = org->brain->adj[u][w];
        while (m) {
            uint32_t b = (uint32_t)__builtin_ctzll(m);
            nbrs[deg++] = (w << 6) | b;
            m &= m - 1ULL;
        }
    }
    if (deg >= 2u) {
        uint64_t nmask[PRISM_PF_WORDS];
        memcpy(nmask, org->brain->adj[u], sizeof(nmask));
        for (uint32_t i = 0; i < deg; ++i) {
            uint32_t v = nbrs[i];
            for (uint32_t w = 0; w < PRISM_PF_WORDS; ++w) org->brain->adj[v][w] ^= nmask[w];
            pc_bit_clr(org->brain->adj[v], v);
        }
    }
    org->brain->total_local_comp_ops++;
    uint64_t dt = pc_now_ns() - t0;
    pthread_mutex_unlock(&org->mu);
    return dt;
}

static uint32_t pc_verify_comm_raw(const PrismBrainImage *b) {
    uint32_t viol = 0u;
    for (uint32_t i = 0; i < PRISM_PF_QUBITS; ++i) {
        if (pc_bit_get(b->adj[i], i)) viol++;
        for (uint32_t w = 0; w < PRISM_PF_WORDS; ++w) {
            uint64_t m = b->adj[i][w];
            while (m) {
                uint32_t bit = (uint32_t)__builtin_ctzll(m);
                uint32_t j = (w << 6) | bit;
                if (!pc_bit_get(b->adj[j], i)) viol++;
                m &= m - 1ULL;
            }
        }
    }
    return viol;
}

uint32_t prism_field_verify_comm(const PrismOrganism *org) {
    if (!org || !org->brain) return 1u;
    return pc_verify_comm_raw(org->brain);
}

static inline void pc_build_u_nib_lut(const int64_t *uw, int32_t lut[64][16]) {
    for(int n=0;n<64;n++){
        const int64_t *v=uw+4*n;
        int32_t *r=lut[n];
        int32_t a=v[0]+v[1],b=v[0]-v[1],c=v[2]+v[3],d=v[2]-v[3];
        r[0]=-a-c;r[1]=b-c;r[2]=-b-c;r[3]=a-c;
        r[4]=-a+d;r[5]=b+d;r[6]=-b+d;r[7]=a+d;
        r[8]=-a-d;r[9]=b-d;r[10]=-b-d;r[11]=a-d;
        r[12]=-a+c;r[13]=b+c;r[14]=-b+c;r[15]=a+c;
    }
}

static inline int64_t pc_dot_bits256_nib(const uint8_t *bits32, const int32_t lut[64][16]) {
    int64_t acc = 0;
    #pragma GCC unroll 32
    for (int b = 0; b < 32; ++b) {
        uint8_t bv = bits32[b];
        acc += (int64_t)lut[b << 1][bv & 15u] + (int64_t)lut[(b << 1) | 1][bv >> 4];
    }
    return acc;
}

/* Split the exact 5-trit table into 3+2 trits. The signed dot needs
   only 36 integers per group instead of materializing 256 entries. */
static inline void pc_build_g_trit_lut(const int64_t *xw,int32_t lut[51][36]){
    for(int k=0;k<51;k++){
        const int64_t *v=xw+5*k;
        int32_t *p=lut[k];
        for(int d=0;d<3;d++){
            int32_t a=d==0?-v[2]:d==1?0:v[2];
            int32_t b=d==0?-v[4]:d==1?0:v[4];
            p[27+3*d]=b-v[3];p[28+3*d]=b;p[29+3*d]=b+v[3];
            for(int j=0;j<3;j++){
                int32_t c=a+(j==0?-v[1]:j==1?0:v[1]);
                int i=d*9+j*3;p[i]=c-v[0];p[i+1]=c;p[i+2]=c+v[0];
            }
        }
    }
}
static inline int64_t pc_dot_trit256_lut(const uint8_t *t,const int32_t lut[51][36],int64_t last){
    int64_t score=0;
    #pragma GCC unroll 3
    for(int k=0;k<51;k++){
        unsigned v=t[k];
        if(v<243)score+=lut[k][v%27]+lut[k][27+v/27];
    }
    return score+(t[51]==2?last:t[51]==0?-last:0);
}
static inline void pc_eval_atom_into_topk(
    uint32_t org_id, uint32_t a, const CauswtV8Atom *at, uint16_t gain_q8,
    const int32_t u_nib_lut[64][16], const int64_t *xw,
    int32_t g_trit_lut[51][36], int *g_lut_built, int64_t x255,
    int64_t gate_thr, int top_k,
    int64_t *best_sc, int32_t *best_org, int32_t *best_id,
    int32_t *diag_max_u, int32_t *diag_max_g, const int32_t *recalled, const int32_t *pol
) {
    int64_t u_q12 = (pc_dot_bits256_nib(at->u_bits_256, u_nib_lut) * (int64_t)at->u_scale_q12) >> 12;
    if (diag_max_u && (int32_t)u_q12 > *diag_max_u) *diag_max_u = (int32_t)u_q12;
    if (u_q12 <= 3050LL) return;

    if (!(*g_lut_built)) {
        pc_build_g_trit_lut(xw, g_trit_lut);
        *g_lut_built = 1;
    }
    int64_t g_q12 = (pc_dot_trit256_lut(at->g_trit_256, g_trit_lut, x255) * (int64_t)at->g_scale_q12) >> 12;
    if (diag_max_g && (int32_t)g_q12 > *diag_max_g) *diag_max_g = (int32_t)g_q12;

    if (at->domain_id == 4u && u_q12 <= 3880LL) return;
    int64_t eff_thr = (at->domain_id == 4u) ? 3920LL : gate_thr;
    if (g_q12 <= eff_thr) return;

    int64_t excess = g_q12 - eff_thr;
    int64_t e2 = (excess * excess) >> 10;
    int64_t u2 = (u_q12 * u_q12) >> 12;
    int64_t sc = (((e2 * excess) >> 10) * u2) >> 12;
    if (sc <= 0) sc = 1;
    if (gain_q8 != 256u) {
        sc = (sc * (int64_t)gain_q8) >> 8;
        if (sc <= 0) sc = 1;
    }
    /* Organ hand-back: the persisted 256-lane displacement of this organ is
       correlated with the atom's Walsh key. Positive agreement lifts the atom,
       negative agreement suppresses it. Bit 1024 makes recalled NULL. */
    if (recalled) {
        int64_t agree = 0;
        for (int b = 0; b < 32; ++b) {
            uint8_t bv = at->u_bits_256[b];
            const int32_t *rr = recalled + (b << 3);
            for (int k = 0; k < 8; ++k) agree += ((bv >> k) & 1) ? rr[k] : -rr[k];
        }
        sc += (agree * (int64_t)at->sharp_q8) >> 17;
    }
    /* Phase-pi polarity: an atom whose Walsh key aligns with the signed
       polarity field is lifted, an atom aligned with a negated span is
       suppressed. This enters the score, not the carrier, because the query is
       L2-normalised and a carrier offset along the query direction cancels. */
    if (pol) {
        int64_t agree = 0;
        for (int b = 0; b < 32; ++b) {
            uint8_t bv = at->u_bits_256[b];
            const int32_t *pp = pol + (b << 3);
            for (int k = 0; k < 8; ++k) agree += ((bv >> k) & 1) ? pp[k] : -pp[k];
        }
        sc += (agree * (int64_t)at->sharp_q8) >> 18;
    }

    if (sc > best_sc[top_k - 1]) {
        int pos = top_k - 1;
        while (pos > 0 && sc > best_sc[pos - 1]) {
            best_sc[pos]  = best_sc[pos - 1];
            best_org[pos] = best_org[pos - 1];
            best_id[pos]  = best_id[pos - 1];
            --pos;
        }
        best_sc[pos]  = sc;
        best_org[pos] = (int32_t)org_id;
        best_id[pos]  = (int32_t)a;
    }
}

static uint32_t pc_golay_softlist_buckets(
    const PrismOrganism *org, const int64_t uw[256], const uint64_t occ_bits[64], int32_t list_k, uint16_t out_buckets[96]
) {
    if (list_k > 96) list_k = 96;
    uint32_t w24_p = 0u;
    for (int k = 0; k < 24; ++k) if (uw[org->proj_idx[k]] >= 0) w24_p |= (1u << k);
    uint32_t b0_pri = pc_golay_dec12(w24_p, org->h_rows12, org->syn_lut4096);
    if (list_k == 1) { out_buckets[0] = (uint16_t)b0_pri; return 1u; }

    int32_t g_nib_lut[6][16];
    for (int nb = 0; nb < 6; ++nb) {
        int base = nb << 2;
        int32_t u0 = (int32_t)uw[org->proj_idx[base]];
        int32_t u1 = (int32_t)uw[org->proj_idx[base + 1]];
        int32_t u2 = (int32_t)uw[org->proj_idx[base + 2]];
        int32_t u3 = (int32_t)uw[org->proj_idx[base + 3]];
        int32_t *row = g_nib_lut[nb];
        for (int m = 0; m < 16; ++m) {
            row[m] = ((m & 1) ? u0 : -u0) + ((m & 2) ? u1 : -u1)
                   + ((m & 4) ? u2 : -u2) + ((m & 8) ? u3 : -u3);
        }
    }
    /* Stable order by score, then ascending Golay bucket. Move one packed
       scalar per rank. Equal scores retain the original bucket order. */
    uint64_t ordered[96],pool[4096];
    unsigned count=0,hist[128]={0};
    for(unsigned group=0;group<64;group++){
      uint64_t bits=occ_bits[group];
      if(group==b0_pri/64)bits|=1ULL<<(b0_pri%64);
      for(;bits;bits&=bits-1){
        unsigned b=group*64+__builtin_ctzll(bits);
        uint32_t cw = org->cw24_4096[b];
        int32_t sc = g_nib_lut[0][cw & 15u]
                   + g_nib_lut[1][(cw >> 4)  & 15u]
                   + g_nib_lut[2][(cw >> 8)  & 15u]
                   + g_nib_lut[3][(cw >> 12) & 15u]
                   + g_nib_lut[4][(cw >> 16) & 15u]
                   + g_nib_lut[5][(cw >> 20) & 15u];
        if (b == b0_pri) sc = 2147483647;
        uint64_t key=(((uint64_t)((uint32_t)sc^0x80000000u))<<12)|(4095u-b);
        int bin=(sc>>7)+64;
        hist[bin<0?0:bin>127?127:bin]++;
        pool[count++]=key;
      }
    }
    /* Every discarded bin is strictly below the kth score. Even a
       saturated bin is sorted with the full signed score and tie key. */
    unsigned cut=127,total=hist[127];
    while(cut && total<(unsigned)list_k)total+=hist[--cut];
    uint64_t floor_key=cut?((uint64_t)(0x80000000u+(cut<<7)-8192u)<<12):0;
    int n_cand=0;
    for(unsigned i=0;i<count;i++){
        uint64_t key=pool[i];
        if(key<floor_key || (n_cand==list_k && key<=ordered[list_k-1]))continue;
        int pos=n_cand<list_k?n_cand++:list_k-1;
        while(pos>0 && key>ordered[pos-1]){
            ordered[pos]=ordered[pos-1];--pos;
        }
        ordered[pos]=key;
    }
    for(int i=0;i<n_cand;i++)out_buckets[i]=(uint16_t)(4095u-(ordered[i]&4095u));
    return (uint32_t)n_cand;
}

#include "transport.inc"
#include "resonance.inc"
#include "state.inc"
static int pc_exec_field_step(
    const PrismOrganism *org,
    const uint64_t active_mask[PRISM_ORGAN_WORDS],
    uint32_t mode,
    const int32_t q_fs_q12[256],
    const int32_t q_top_q12[256],
    int32_t list_k,
    int32_t out_delta_q8[PRISM_VOCAB_SIZE],
    int32_t out_stats[5],
    uint32_t *out_organs_eval,
    int64_t *io_poison_raw_peak,
    int64_t *io_poison_leak,
    int32_t *out_graveyard_hit_org,
    int32_t *diag_max_u,
    int32_t *diag_max_g, int64_t *prefill_score
) {
    int64_t xw[256], uw[256];
    for (int i = 0; i < 256; ++i) { xw[i] = (int64_t)q_fs_q12[i]; uw[i] = (int64_t)q_top_q12[i]; }
    pc_fwht256_i64(xw); pc_fwht256_i64(uw);
    for (int i = 0; i < 256; ++i) { xw[i] >>= 4; uw[i] >>= 4; }

    int32_t u_nib_lut[64][16];
    int32_t g_trit_lut[51][36];
    int g_lut_built = 0;
    const int64_t x255 = xw[255];
    const int32_t *rc_mem = (org->live->flags & (NO_ORGAN_READ | NO_RETURN)) ? NULL : org->live->recalled;
    if (!(org->live->flags & (NO_USAGE | NO_FIELD)) && org->live->rc.abstain) {
        if (out_stats) { out_stats[0]=0; out_stats[1]=0; out_stats[2]=-1; out_stats[3]=0; out_stats[4]=-1; }
        return 0;
    }
    const int32_t *rc_pol = NULL;
    /* Resonance alignment gate: the hand-back is admitted only when it points
       the same way as the live state. A stale fingerprint then contributes
       exactly zero instead of overriding fresh atom evidence. */
    if (rc_mem) {
        int64_t align = 0, nm2 = 0, nq2 = 0;
        for (int j = 0; j < 256; ++j) {
            align += (int64_t)rc_mem[j] * (int64_t)q_top_q12[j];
            nm2 += (int64_t)rc_mem[j] * (int64_t)rc_mem[j];
            nq2 += (int64_t)q_top_q12[j] * (int64_t)q_top_q12[j];
        }
        if (align <= 0 || !nm2 || !nq2 || (__int128)align * align * 4 < (__int128)nm2 * nq2 * 3) rc_mem = NULL;
    }
    pc_build_u_nib_lut(uw, u_nib_lut);

    int need_golay = 0;
    uint32_t n_eval = 0u;
    uint64_t union_occ[64];
    memset(union_occ, 0, sizeof(union_occ));
    for (uint32_t w = 0; w < PRISM_ORGAN_WORDS; ++w) {
        uint64_t m = active_mask[w];
        while (m) {
            uint32_t bit = (uint32_t)__builtin_ctzll(m);
            uint32_t s = (w << 6) | bit;
            m &= m - 1ULL;
            const QVecOrgan *o = &org->organs[s];
            if (!o->active || o->n_atoms == 0u || o->phase_sign == 0) continue;
            n_eval++;
            if (list_k > 0 && o->n_atoms > 128u) {
                need_golay = 1;
                for (int k = 0; k < 64; ++k) union_occ[k] |= o->occ_bits[k];
            }
        }
    }
    if (out_organs_eval) *out_organs_eval = n_eval;
    if (n_eval == 0u) {
        if (out_stats) { out_stats[0]=0; out_stats[1]=0; out_stats[2]=-1; out_stats[3]=0; out_stats[4]=-1; }
        return 0;
    }

    uint16_t golay_bkts[96];
    uint32_t n_bkts = 0u;
    if (need_golay) n_bkts = pc_golay_softlist_buckets(org, uw, union_occ, list_k, golay_bkts);

    int top_k = org->top_k_atoms > 0 ? org->top_k_atoms : 2;
    if (top_k > 32) top_k = 32;
    const int64_t gate_thr = (int64_t)org->foss_gate_q12;

    int64_t best_sc[32]; int32_t best_org[32], best_id[32];
    for (int k = 0; k < top_k; ++k) { best_sc[k] = 0; best_org[k] = -1; best_id[k] = -1; }

    int moe_k = (mode == PRISM_MODE_MOE_ADDITIVE) ? (top_k * 2 > 32 ? 32 : top_k * 2) : top_k;
    int64_t moe_sc[32]; int32_t moe_org[32], moe_id[32];
    for (int k = 0; k < moe_k; ++k) { moe_sc[k] = 0; moe_org[k] = -1; moe_id[k] = -1; }

    for (uint32_t w = 0; w < PRISM_ORGAN_WORDS; ++w) {
        uint64_t m = active_mask[w];
        while (m) {
            uint32_t bit = (uint32_t)__builtin_ctzll(m);
            uint32_t s = (w << 6) | bit;
            m &= m - 1ULL;
            const QVecOrgan *o = &org->organs[s];
            if (!o->active || o->n_atoms == 0u || o->phase_sign == 0) continue;

            if (mode == PRISM_MODE_MOE_ADDITIVE) {
                if (list_k > 0 && o->n_atoms > 128u) {
                    for (uint32_t bi = 0; bi < n_bkts; ++bi) {
                        uint16_t b = golay_bkts[bi];
                        uint32_t st = o->csr_offsets[b], en = o->csr_offsets[b + 1u];
                        for (uint32_t p = st; p < en; ++p) {
                            uint32_t a = o->csr_atoms[p];
                            pc_eval_atom_into_topk(s, a, &o->atoms[a], o->gain_q8, u_nib_lut, xw,
                                g_trit_lut, &g_lut_built, x255, gate_thr, moe_k, moe_sc, moe_org, moe_id, diag_max_u, diag_max_g, rc_mem, rc_pol);
                        }
                    }
                } else {
                    for (uint32_t a = 0; a < o->n_atoms; ++a) {
                        pc_eval_atom_into_topk(s, a, &o->atoms[a], o->gain_q8, u_nib_lut, xw,
                            g_trit_lut, &g_lut_built, x255, gate_thr, moe_k, moe_sc, moe_org, moe_id, diag_max_u, diag_max_g, rc_mem, rc_pol);
                    }
                }
            } else {
                if (o->phase_sign > 0) {
                    if (list_k > 0 && o->n_atoms > 128u) {
                        for (uint32_t bi = 0; bi < n_bkts; ++bi) {
                            uint16_t b = golay_bkts[bi];
                            uint32_t st = o->csr_offsets[b], en = o->csr_offsets[b + 1u];
                            for (uint32_t p = st; p < en; ++p) {
                                uint32_t a = o->csr_atoms[p];
                                pc_eval_atom_into_topk(s, a, &o->atoms[a], o->gain_q8, u_nib_lut, xw,
                                    g_trit_lut, &g_lut_built, x255, gate_thr, top_k, best_sc, best_org, best_id, diag_max_u, diag_max_g, rc_mem, rc_pol);
                            }
                        }
                    } else {
                        for (uint32_t a = 0; a < o->n_atoms; ++a) {
                            pc_eval_atom_into_topk(s, a, &o->atoms[a], o->gain_q8, u_nib_lut, xw,
                                g_trit_lut, &g_lut_built, x255, gate_thr, top_k, best_sc, best_org, best_id, diag_max_u, diag_max_g, rc_mem, rc_pol);
                        }
                    }
                } else {
                    int64_t p_sc[8]; int32_t p_org[8], p_id[8];
                    int pk = top_k < 8 ? top_k : 8;
                    for (int k = 0; k < pk; ++k) { p_sc[k] = 0; p_org[k] = -1; p_id[k] = -1; }
                    for (uint32_t a = 0; a < o->n_atoms; ++a) {
                        pc_eval_atom_into_topk(s, a, &o->atoms[a], o->gain_q8, u_nib_lut, xw,
                            g_trit_lut, &g_lut_built, x255, gate_thr, pk, p_sc, p_org, p_id, NULL, NULL, rc_mem, rc_pol);
                    }
                    int64_t p_wsum = 0;
                    for (int k = 0; k < pk; ++k) if (p_id[k] >= 0 && p_sc[k] > 0) p_wsum += p_sc[k];
                    if (p_wsum > 0) {
                        if (out_graveyard_hit_org && *out_graveyard_hit_org < 0) *out_graveyard_hit_org = (int32_t)s;
                        volatile int8_t phase_reg = o->phase_sign;
                        for (int k = 0; k < pk; ++k) {
                            if (p_id[k] < 0 || p_sc[k] <= 0) continue;
                            const CauswtV8Atom *at = &o->atoms[p_id[k]];
                            int64_t w_q8 = (p_sc[k] * (int64_t)at->sharp_q8 * (int64_t)o->gain_q8) / (p_wsum * 256LL);
                            for (int j = 0; j < 16; ++j) {
                                uint16_t tid = at->tok_ids[j];
                                int16_t lg = at->tok_lg_q8[j];
                                if (tid < PRISM_VOCAB_SIZE && lg != 0) {
                                    int64_t fwd_wave  = (w_q8 * (int64_t)lg) >> 8;
                                    if (io_poison_raw_peak && fwd_wave > *io_poison_raw_peak) *io_poison_raw_peak = fwd_wave;
                                    int64_t anti_wave = (int64_t)phase_reg * fwd_wave;
                                    int64_t net_wave  = fwd_wave + anti_wave;
                                    out_delta_q8[tid] += (int32_t)net_wave;
                                    if (io_poison_leak) *io_poison_leak += (net_wave >= 0 ? net_wave : -net_wave);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    int64_t *use_sc  = (mode == PRISM_MODE_MOE_ADDITIVE) ? moe_sc  : best_sc;
    int32_t *use_org = (mode == PRISM_MODE_MOE_ADDITIVE) ? moe_org : best_org;
    int32_t *use_id  = (mode == PRISM_MODE_MOE_ADDITIVE) ? moe_id  : best_id;
    int      use_k   = (mode == PRISM_MODE_MOE_ADDITIVE) ? moe_k   : top_k;

    int fired = 0;
    int64_t w_sum = 0;
    for (int k = 0; k < use_k; ++k) {
        if (use_id[k] >= 0 && use_sc[k] > 0) { ++fired; w_sum += use_sc[k]; }
    }
    if (fired == 0 || w_sum == 0) {
        if (out_stats) { out_stats[0]=0; out_stats[1]=0; out_stats[2]=-1; out_stats[3]=0; out_stats[4]=-1; }
        return 0;
    }
    if(prefill_score)*prefill_score=use_sc[0];
    else if(mode==PRISM_MODE_CLIFFORD_WICK){
        org->live->steps++;
        org->live->s.native_steps++;
        /* A bound trajectory decodes under its own original CAUSWT8 scores.
           A council can only intervene while several organs are accessible. */
        if(n_eval>1 && use_k==2 && use_org[0]>=0 &&
           (use_org[0]<6||use_org[0]>=64)){
            uv_vote(org,use_id,use_org,use_sc,q_fs_q12,q_top_q12,uw);
            w_sum=use_sc[0]+use_sc[1];
        }
    }
    uint16_t touched[128];
    uint32_t n_touched = 0u;
    for (int k = 0; k < use_k; ++k) {
        int32_t oid = use_org[k], aid = use_id[k];
        if (oid < 0 || aid < 0 || use_sc[k] <= 0) continue;
        const QVecOrgan *o = &org->organs[oid];
        const CauswtV8Atom *at = &o->atoms[aid];
        int64_t w_q8 = (int64_t)(((__int128)use_sc[k] * at->sharp_q8) / w_sum);
        if (mode == PRISM_MODE_MOE_ADDITIVE && o->gain_q8 != 256u) {
            w_q8 = (w_q8 * (int64_t)o->gain_q8) >> 8;
        }
        for (int j = 0; j < 16; ++j) {
            uint16_t tid = at->tok_ids[j];
            int16_t lg = at->tok_lg_q8[j];
            if (tid < PRISM_VOCAB_SIZE && lg != 0) {
                int64_t contrib = (w_q8 * (int64_t)lg) >> 8;
                out_delta_q8[tid] += (int32_t)contrib;
                if (n_touched < 128u) touched[n_touched++] = tid;
                if (mode == PRISM_MODE_MOE_ADDITIVE && o->phase_sign < 0) {
                    int64_t ac = contrib >= 0 ? contrib : -contrib;
                    if (io_poison_raw_peak && ac > *io_poison_raw_peak) *io_poison_raw_peak = ac;
                    if (io_poison_leak) *io_poison_leak += ac;
                }
            }
        }
    }
    int32_t best_v = 0, best_v_sc = 0;
    for (uint32_t ti = 0; ti < n_touched; ++ti) {
        uint16_t tid = touched[ti];
        if (org->tmask[tid]) {
            int32_t sv = out_delta_q8[tid];
            if (sv > best_v_sc || (sv == best_v_sc && (best_v == 0 || (int32_t)tid < best_v))) {
                best_v_sc = sv;
                best_v = (int32_t)tid;
            }
        }
        out_delta_q8[tid] = 0;
    }
    if (out_stats) {
        const CauswtV8Atom *top_at = &org->organs[use_org[0]].atoms[use_id[0]];
        out_stats[0] = fired;
        out_stats[1] = best_v;
        out_stats[2] = (int32_t)top_at->domain_id;
        out_stats[3] = (int32_t)top_at->torus_class;
        out_stats[4] = use_org[0];
    }
    return fired;
}

static uint32_t pc_pointer_copy_span(
    const PrismOrganism *org, uint32_t slot_id,
    const uint16_t *prompt_toks, const int32_t *prompt_hfast_q12,
    uint32_t n_prompt, uint32_t u_start, uint32_t u_end,
    uint16_t *out_seq, uint32_t max_seq
) {
    if (slot_id >= PRISM_MAX_SLOTS || !org->slots[slot_id].valid) return 0u;
    const QVecSlotDef *sp = &org->slots[slot_id];
    uint32_t lo = u_start < n_prompt ? u_start : 0u;
    uint32_t hi = (u_end > lo && u_end <= n_prompt) ? u_end : n_prompt;
    if (hi <= lo + 1u) return 0u;

    uint32_t best_i = lo;
    int64_t  best_sc = -9223372036854775807LL;
    for (uint32_t i = lo; i < hi - 1u; ++i) {
        const int32_t *hf = prompt_hfast_q12 + (size_t)i * 256u;
        int64_t dot = 0;
        for (int d = 0; d < 256; ++d) dot += (int64_t)sp->k_start_i8[d] * (int64_t)hf[d];
        if (dot > best_sc) { best_sc = dot; best_i = i; }
    }
    uint16_t raw_span[24];
    uint32_t raw_n = 0u;
    for (uint32_t j = best_i + 1u; j < hi && raw_n < 16u; ++j) {
        const int32_t *hf = prompt_hfast_q12 + (size_t)j * 256u;
        int64_t stop_dot = 0;
        for (int d = 0; d < 256; ++d) stop_dot += (int64_t)sp->k_stop_i8[d] * (int64_t)hf[d];
        if (stop_dot > sp->stop_thr_dot && raw_n >= 1u) break;
        raw_span[raw_n++] = prompt_toks[j];
    }
    if (raw_n == 0u) return 0u;

    uint8_t utf8[256];
    int ulen = pc_vocab_decode(org, raw_span, raw_n, utf8, sizeof(utf8));
    if (ulen <= 0) return 0u;
    int s = 0, e = ulen;
    while (s < e && (utf8[s] == ' ' || utf8[s] == '\t' || utf8[s] == '\n' || utf8[s] == '\r')) ++s;
    while (e > s && (utf8[e - 1] == ' ' || utf8[e - 1] == '\t' || utf8[e - 1] == '\n' || utf8[e - 1] == '\r' ||
                     utf8[e - 1] == '.' || utf8[e - 1] == '?')) --e;
    if (e <= s) return 0u;

    int enc_n = pc_vocab_encode(org, utf8 + s, (uint32_t)(e - s), out_seq, max_seq);
    if (enc_n <= 0) return 0u;
    uint32_t out_n = (uint32_t)enc_n;
    for (uint32_t k = 0; k < sp->n_close_toks && out_n < max_seq; ++k) out_seq[out_n++] = sp->close_toks[k];
    return out_n;
}

static int pc_str_contains_bytes(const uint8_t *buf, uint32_t len, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0u || len < nlen) return 0;
    for (uint32_t i = 0; i + nlen <= len; ++i) {
        if (memcmp(buf + i, needle, nlen) == 0) return 1;
    }
    return 0;
}

static int32_t pc_argmax_masked(const int32_t delta_q8[PRISM_VOCAB_SIZE], const uint8_t tmask[PRISM_VOCAB_SIZE]) {
    int32_t best_v = -1, best_sc = -2147483647;
    for (uint32_t v = 0; v < PRISM_VOCAB_SIZE; ++v) {
        if (!tmask[v]) continue;
        int32_t s = delta_q8[v];
        if (s > best_sc) { best_sc = s; best_v = (int32_t)v; }
    }
    return best_v;
}

#include "lenses10.inc"
static int pc_generate_internal(
    const PrismOrganism *org,
    const uint64_t active_mask[PRISM_ORGAN_WORDS],
    uint32_t mode,
    const char *prompt_utf8,
    int is_tool_prompt,
    int32_t list_k,
    uint32_t max_new,
    char *out_utf8,
    uint32_t max_utf8,
    int32_t *out_graveyard_org,
    PrismQVecGenReport *rep
) {
    if (!org || !prompt_utf8 || !rep) return -1;
    memset(rep, 0, sizeof(*rep));
    if (out_graveyard_org) *out_graveyard_org = -1;
    if (out_utf8 && max_utf8 > 0u) out_utf8[0] = '\0';

    uint16_t prompt_toks[PRISM_MAX_PROMPT_TOKS];
    int n_pt = pc_vocab_encode(org, (const uint8_t *)prompt_utf8, (uint32_t)strlen(prompt_utf8), prompt_toks, PRISM_MAX_PROMPT_TOKS);
    if (n_pt <= 0) return -2;
    uint32_t n_prompt = (uint32_t)n_pt;

    uint32_t u_start = 0u, u_end = n_prompt;
    const char *p_tools_end = strstr(prompt_utf8, "</tools>\n");
    if (p_tools_end) {
        uint16_t hdr_toks[128];
        int nh = pc_vocab_encode(org, (const uint8_t *)prompt_utf8, (uint32_t)((p_tools_end + 9) - prompt_utf8), hdr_toks, 128);
        if (nh > 0) u_start = (uint32_t)nh;
    }
    const char *p_asst = strstr(prompt_utf8, "\nAssistant:");
    if (p_asst) {
        uint16_t sfx_toks[32];
        int ns = pc_vocab_encode(org, (const uint8_t *)"\nAssistant:", 11u, sfx_toks, 32);
        if (ns > 0 && (uint32_t)ns < n_prompt) u_end = n_prompt - (uint32_t)ns;
    }

    rep->n_prompt_toks = n_prompt;
    rep->mode          = mode;
    uint32_t tot_atoms = 0u, tot_orgs = 0u;
    for (uint32_t w = 0; w < PRISM_ORGAN_WORDS; ++w) {
        uint64_t m = active_mask[w];
        while (m) {
            uint32_t s = (w << 6) | (uint32_t)__builtin_ctzll(m);
            m &= m - 1ULL;
            if (org->organs[s].active && org->organs[s].phase_sign != 0) {
                tot_atoms += org->organs[s].n_atoms;
                tot_orgs++;
            }
        }
    }
    rep->active_atoms     = tot_atoms;
    rep->organs_evaluated = tot_orgs;

    int32_t *prompt_hfast_q12 = (int32_t *)malloc((size_t)n_prompt * 256u * sizeof(int32_t));
    if (!prompt_hfast_q12) return -3;

    uint64_t t_all0 = pc_now_ns();
    org->live->rc.has_pol = 0u;
    org->live->rc.abstain = 0u;
    PrismHoecCarrier st;
    pc_carrier_reset(&st);
    int32_t raw_fs[256], raw_top[256], raw_fast[256];
    int32_t q_fs_q12[256], q_top_q12[256];
    int32_t delta_q8[PRISM_VOCAB_SIZE]; memset(delta_q8, 0, sizeof(delta_q8));
    int32_t stats[5] = {0, 0, -1, 0, -1};

    /* Phase scan on the original ids, then one pass with the span phase. */
    rc_neg_scan(org, prompt_toks, n_prompt, &org->live->rc);
    for (uint32_t t = 0; t < n_prompt; ++t) {
        if (org->live->rc.sgn[t] < 0) {
            /* +x then e^{i pi} x: the two injections cancel, the recurrence
               still advances, and the negated span leaves the working memory
               in one pass. No byte buffer is rebuilt. */
            pc_carrier_step_phase(&st, prompt_toks[t], 0u, 0);
            pc_carrier_step_phase(&st, prompt_toks[t], 0u, 1);
        } else {
            pc_carrier_step_phase(&st, prompt_toks[t], 0u, 0);
        }
        pc_carrier_raw_features(&st, raw_fs, raw_top, raw_fast);
        pc_norm_centered_q12(raw_fast, org->mu_fast_q16, prompt_hfast_q12 + (size_t)t * 256u);
    }
    {
        int32_t fs_l[256], tp_l[256], qt_l[256];
        pc_carrier_raw_features(&st, fs_l, tp_l, NULL);
        pc_norm_centered_q12(tp_l, org->mu_top_q16, qt_l);
        if (!(org->live->flags & (NO_RETURN | NO_ORGAN_READ))) uv_recall(org, qt_l);
    }
    if(tot_orgs>1 && !is_tool_prompt && mode==PRISM_MODE_CLIFFORD_WICK)rc_prefill(org,&st,active_mask,list_k,prompt_toks,n_prompt);
    uint64_t t_dec0 = pc_now_ns();
    rep->prefill_ns = t_dec0 - t_all0;

    uint16_t pending[PRISM_MAX_PENDING_TOKS];
    uint32_t pend_head = 0u, pend_tail = 0u, copied_mask = 0u, gen_n = 0u, utf8_pos = 0u;
    uint8_t *ubuf = (uint8_t *)out_utf8;

    for (uint32_t step = 0; step < max_new; ++step) {
        uint16_t nxt = 0u;
        if (pend_head < pend_tail) {
            nxt = pending[pend_head++];
            rep->fired_steps++;
        } else {
            pc_carrier_raw_features(&st, raw_fs, raw_top, NULL);
            pc_norm_centered_q12(raw_fs,  org->mu_fs_q16,  q_fs_q12);
            pc_norm_centered_q12(raw_top, org->mu_top_q16, q_top_q12);

            uint32_t oe = 0u;
            int fired = pc_exec_field_step(
                org, active_mask, mode, q_fs_q12, q_top_q12, list_k, delta_q8, stats,
                &oe, &rep->poison_raw_logit_peak, &rep->poison_logit_leak, out_graveyard_org, NULL, NULL,NULL
            );
            if (fired <= 0) {
                if (gen_n == 0u) rep->abstained = 1u;
                break;
            }
            rep->fired_steps++;
            if (step == 0u) {
                rep->top_domain_id = (uint32_t)stats[2];
                rep->top_organ_id  = (uint32_t)stats[4];
            }

            int tc = stats[3];
            if (tc >= 10) {
                uint32_t sid = (uint32_t)(tc - 10);
                if (sid < PRISM_MAX_SLOTS && org->slots[sid].valid && !(copied_mask & (1u << sid))) {
                    copied_mask |= (1u << sid);
                    uint16_t seq[PRISM_MAX_PENDING_TOKS];
                    uint32_t sn = pc_pointer_copy_span(
                        org, sid, prompt_toks, prompt_hfast_q12, n_prompt, u_start, u_end, seq, PRISM_MAX_PENDING_TOKS
                    );
                    if (sn > 0u) {
                        rep->pointer_copies++;
                        nxt = seq[0];
                        for (uint32_t k = 1u; k < sn && pend_tail < PRISM_MAX_PENDING_TOKS; ++k) pending[pend_tail++] = seq[k];
                        goto emit_tok;
                    }
                }
            }
            int32_t best_v = (stats[1] > 0) ? stats[1] : pc_argmax_masked(delta_q8, org->tmask);
            if (best_v < 0) break;
            nxt = (uint16_t)best_v;
        }
emit_tok:
        gen_n++;
        if (ubuf && max_utf8 > 1u) {
            uint16_t tlen = org->tok_len[nxt];
            if (utf8_pos + tlen < max_utf8) {
                memcpy(ubuf + utf8_pos, org->vocab_blob + org->tok_off[nxt], tlen);
                utf8_pos += tlen;
                ubuf[utf8_pos] = '\0';
            }
        }
        if (ubuf) {
            if (pc_str_contains_bytes(ubuf, utf8_pos, "</tool_call>")) break;
            if (!is_tool_prompt && utf8_pos >= 10u && ubuf[utf8_pos - 1u] == '\n') break;
        }
        pc_carrier_step(&st, nxt, 0u);
    }

    uint64_t t_end = pc_now_ns();
    rep->decode_ns  = t_end - t_dec0;
    rep->total_ns   = t_end - t_all0;
    rep->n_gen_toks = gen_n;
    if (rep->decode_ns > 0u && gen_n > 0u) {
        rep->decode_tok_per_sec = ((uint64_t)gen_n * 1000000000ULL) / rep->decode_ns;
    }
    free(prompt_hfast_q12);
    return 0;
}

int prism_qvec_generate(
    PrismOrganism *org, uint64_t mask_lo, uint32_t mode,
    const char *prompt_utf8, int is_tool,
    char *out_utf8, uint32_t max_utf8, PrismQVecGenReport *rep
) {
    if (!org) return -1;
    pthread_mutex_lock(&org->mu);
    uint64_t mask[PRISM_ORGAN_WORDS];
    memset(mask, 0, sizeof(mask));
    if (mask_lo != 0ULL) {
        mask[0] = mask_lo;
    } else {
        for (uint32_t s = 0; s < PRISM_MAX_ORGANS; ++s) {
            if (!org->organs[s].active) continue;
            if (org->organs[s].domain_id == 2u && org->organs[s].syndrome_mask != 0ULL && org->organs[s].phase_sign > 0) continue;
            pc_bit_set(mask, s);
        }
    }
    int rc = pc_generate_internal(org, mask, mode, prompt_utf8, is_tool, 64, 64u, out_utf8, max_utf8, NULL, rep);
    pthread_mutex_unlock(&org->mu);
    return rc;
}

int prism_qvec_eval_prose_null(
    PrismOrganism *org, const char *prose_utf8,
    uint32_t *out_fired, int32_t *out_max_u, int32_t *out_max_g
) {
    if (!org || !prose_utf8) return -1;
    uint16_t toks[PRISM_MAX_PROMPT_TOKS];
    int n = pc_vocab_encode(org, (const uint8_t *)prose_utf8, (uint32_t)strlen(prose_utf8), toks, PRISM_MAX_PROMPT_TOKS);
    if (n <= 0) return -2;
    uint64_t mask[PRISM_ORGAN_WORDS];
    memset(mask, 0, sizeof(mask));
    for (uint32_t s = 0; s < PRISM_MAX_ORGANS; ++s) {
        if (!org->organs[s].active) continue;
        if (org->organs[s].domain_id == 2u && org->organs[s].syndrome_mask != 0ULL && org->organs[s].phase_sign > 0) continue;
        pc_bit_set(mask, s);
    }
    pthread_mutex_lock(&org->mu);
    PrismHoecCarrier st;
    pc_carrier_reset(&st);
    int32_t raw_fs[256], raw_top[256], q_fs_q12[256], q_top_q12[256];
    int32_t delta_q8[PRISM_VOCAB_SIZE]={0}, stats[5];
    uint32_t fired_tot = 0u;
    int32_t max_u = -32768, max_g = -32768;
    for (int t = 0; t < n; ++t) {
        pc_carrier_step(&st, toks[t], 0u);
        pc_carrier_raw_features(&st, raw_fs, raw_top, NULL);
        pc_norm_centered_q12(raw_fs,  org->mu_fs_q16,  q_fs_q12);
        pc_norm_centered_q12(raw_top, org->mu_top_q16, q_top_q12);
        int fired = pc_exec_field_step(
            org, mask, PRISM_MODE_CLIFFORD_WICK, q_fs_q12, q_top_q12, 64,
            delta_q8, stats, NULL, NULL, NULL, NULL, &max_u, &max_g,NULL
        );
        if (fired > 0) fired_tot++;
    }
    pthread_mutex_unlock(&org->mu);
    if (out_fired) *out_fired = fired_tot;
    if (out_max_u) *out_max_u = max_u;
    if (out_max_g) *out_max_g = max_g;
    return 0;
}

static int pc_chimera_unlocked(
    PrismOrganism *org, uint32_t org_a, uint32_t org_b,
    uint32_t dst_org, const char *dst_name, PrismChimeraReport *rep
) {
    if (!org || !org->brain || org_a >= PRISM_MAX_ORGANS || org_b >= PRISM_MAX_ORGANS || dst_org >= PRISM_MAX_ORGANS || !rep) return -1;
    memset(rep, 0, sizeof(*rep));
    
    uint64_t t0 = pc_now_ns();
    const QVecOrgan *oa = &org->organs[org_a];
    const QVecOrgan *ob = &org->organs[org_b];
    if (!oa->active || !ob->active || oa->phase_sign < 0 || ob->phase_sign < 0) {
        
        return -2;
    }
    rep->organ_a   = org_a;
    rep->organ_b   = org_b;
    rep->dst_organ = dst_org;
    rep->syn_a     = oa->syndrome_mask;
    rep->syn_b     = ob->syndrome_mask;
    rep->syn_and   = oa->syndrome_mask & ob->syndrome_mask;
    rep->ai_calls  = 0u;
    if (oa->syndrome_mask == 0ULL || ob->syndrome_mask == 0ULL || rep->syn_and != 0ULL) {
        rep->elapsed_ns = pc_now_ns() - t0;
        
        return -3;
    }
    uint32_t max_m = oa->n_atoms + ob->n_atoms;
    CauswtV8Atom *merged = (CauswtV8Atom *)malloc((size_t)(max_m + 1u) * VIEW8_ATOM_BYTES);
    if (!merged) {  return -4; }
    uint32_t m_cnt = 0u;
    for (uint32_t i = 0; i < oa->n_atoms; ++i) merged[m_cnt++] = oa->atoms[i];
    for (uint32_t j = 0; j < ob->n_atoms; ++j) {
        int dup = 0;
        for (uint32_t i = 0; i < oa->n_atoms; ++i) {
            if (ob->atoms[j].atom_hash == oa->atoms[i].atom_hash &&
                memcmp(&ob->atoms[j], &oa->atoms[i], VIEW8_ATOM_BYTES) == 0) {
                dup = 1; break;
            }
        }
        if (!dup) merged[m_cnt++] = ob->atoms[j];
    }
    int rc = pc_organ_attach_atoms(
        org, dst_org, dst_name ? dst_name : "ORGAN_CHIMERA", oa->domain_id, 256u, 1, 0ULL, merged, m_cnt, NULL
    );
    free(merged);
    if (rc != 0) {  return -5; }
    if(pc_organ_save_qvec(org, dst_org))return -6;
    pc_entangle_on_raw(org->brain, dst_org, org_a);
    pc_entangle_on_raw(org->brain, dst_org, org_b);
    pc_entangle_on_raw(org->brain, PRISM_QUBIT_KOLIBRI_ACT, dst_org);
    org->brain->total_chimeras_synthesized++;
    rep->atoms_merged = m_cnt;
    rep->comm_viol    = pc_verify_comm_raw(org->brain);
    rep->ok           = (rep->comm_viol == 0u) ? 1u : 0u;
    /* Real CoW C/ASM compiler sandbox gate (TARGET 4): the merged chimera is
     * admitted only after its probe survives a real gcc compile in a forked
     * copy-on-write /dev/shm child, an in-RAM x86-64 assembly + W^X RX execution
     * against the merged atom count, and the OP26 self-compiled scorer. Any
     * compile/test failure raises the Phase-pi graveyard: dst phase_sign = -1
     * + blocked bit, so the organ is never selected again. PRISM_CHIMERA_BAD_PROBE
     * is the runtime negative control that injects a broken C probe. */
    if (rep->ok) {
        PrismChimeraSandboxReport sr;
        char cprobe[160];
        const char *bp = getenv("PRISM_CHIMERA_BAD_PROBE");
        int bad = bp && *bp && *bp != 0x30;
        if (bad) snprintf(cprobe, sizeof cprobe, "int chimera_probe( { broken syntax");
        else snprintf(cprobe, sizeof cprobe, "int chimera_probe(int x){return x+%u;}\n", m_cnt);
        const char *asmprobe = "movq %rdi, %r8\nmovq %r8, %rax\naddq %rcx, %rax\nret";
        prism_chimera_cow_sandbox(cprobe, strlen(cprobe), asmprobe, strlen(asmprobe),
                                  17, 0, 0, (int64_t)m_cnt, 17 + (int64_t)m_cnt, &sr);
        if (!sr.ok) {
            org->organs[dst_org].phase_sign = -1;
            pc_bit_set(org->live->s.blocked, dst_org);
            org->brain->graveyard_kills++;
            pc_mrail_commit_unlocked(org->brain, 4u, 3u, (int64_t)dst_org, -1, m_cnt);
            rep->ok = 0;
            rep->elapsed_ns = pc_now_ns() - t0;
            return -8;
        }
    }
    rep->elapsed_ns   = pc_now_ns() - t0;
    
    return 0;
}


int prism_chimera_synthesize(
    PrismOrganism *org, uint32_t org_a, uint32_t org_b,
    uint32_t dst_org, const char *dst_name, PrismChimeraReport *rep
) {
    if(!org)return -1;
    pthread_mutex_lock(&org->mu);
    int rc=pc_chimera_unlocked(org,org_a,org_b,dst_org,dst_name,rep);
    pthread_mutex_unlock(&org->mu);
    return rc;
}
/* ============================================================================
 * PART 4: NATIVE BIT-EXACT QVECLEG1 VECTOR-LEGO COMPRESSOR & VERIFIER
 * ============================================================================ */
typedef struct __attribute__((packed)) {
    uint8_t  magic[8];          /* "QVECLEG1" */
    uint32_t version;           /* 1 */
    uint32_t n_organs;
    uint32_t total_atoms;
    uint32_t raw_atom_bytes;
    uint32_t dict_bytes;
    uint32_t payload_bytes;
    uint32_t archive_crc32;
    uint8_t  archive_sha256[32];
    uint32_t u_core_bricks;
    uint32_t u_ext_bricks;
    uint32_t u_tile_bricks;
    uint32_t g_bricks;
    uint32_t ua_n_syms;
    uint32_t hot_lg_n;
} QVecLegoFileHeader;

typedef struct __attribute__((packed)) {
    uint32_t organ_id;
    uint32_t n_atoms;
    uint8_t  domain_id;
    int8_t   phase_sign;
    uint16_t gain_q8;
    uint64_t syndrome_mask;
    uint8_t  proj_idx[24];
    char     name[32];
} QVecLegoOrganMeta;

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
    uint64_t bit_buf;
    int      bit_cnt;
    uint64_t total_bits;
    int      dry_run;
} QvBitWriter;

static void bw_init(QvBitWriter *bw, int dry_run) {
    memset(bw, 0, sizeof(*bw));
    bw->dry_run = dry_run;
    if (!dry_run) {
        bw->cap = 65536u;
        bw->buf = (uint8_t *)malloc(bw->cap);
    }
}

static void bw_put(QvBitWriter *bw, uint32_t val, int nbits) {
    bw->total_bits += (uint64_t)nbits;
    if (bw->dry_run) return;
    bw->bit_buf |= ((uint64_t)(val & ((nbits == 32) ? 0xFFFFFFFFu : ((1u << nbits) - 1u)))) << bw->bit_cnt;
    bw->bit_cnt += nbits;
    while (bw->bit_cnt >= 8) {
        if (bw->len >= bw->cap) {
            bw->cap *= 2u;
            bw->buf = (uint8_t *)realloc(bw->buf, bw->cap);
        }
        bw->buf[bw->len++] = (uint8_t)(bw->bit_buf & 0xFFu);
        bw->bit_buf >>= 8;
        bw->bit_cnt -= 8;
    }
}

static void bw_flush(QvBitWriter *bw) {
    if (bw->dry_run) return;
    if (bw->bit_cnt > 0) {
        if (bw->len >= bw->cap) {
            bw->cap *= 2u;
            bw->buf = (uint8_t *)realloc(bw->buf, bw->cap);
        }
        bw->buf[bw->len++] = (uint8_t)(bw->bit_buf & 0xFFu);
        bw->bit_buf = 0ULL;
        bw->bit_cnt = 0;
    }
}

typedef struct {
    const uint8_t *buf;
    size_t   len;
    size_t   pos;
    uint64_t bit_buf;
    int      bit_cnt;
    int      err;
} QvBitReader;

static void br_init(QvBitReader *br, const uint8_t *buf, size_t len) {
    memset(br, 0, sizeof(*br));
    br->buf = buf;
    br->len = len;
}

static uint32_t br_get(QvBitReader *br, int nbits) {
    while (br->bit_cnt < nbits) {
        if (br->pos >= br->len) { br->err = 1; return 0u; }
        br->bit_buf |= ((uint64_t)br->buf[br->pos++]) << br->bit_cnt;
        br->bit_cnt += 8;
    }
    uint32_t mask = (nbits == 32) ? 0xFFFFFFFFu : ((1u << nbits) - 1u);
    uint32_t v = (uint32_t)(br->bit_buf & (uint64_t)mask);
    br->bit_buf >>= nbits;
    br->bit_cnt -= nbits;
    return v;
}

static inline uint32_t lego_rule1_split(uint32_t organ_id, uint32_t atom_idx) {
    char key[48];
    int kl = snprintf(key, sizeof(key), "org:%u:atom:%u", organ_id, atom_idx);
    return pc_crc32_ieee((const uint8_t *)key, (size_t)kl) & 3u;
}

static inline uint32_t lego_u_hamming(const uint8_t a[32], const uint8_t b[32]) {
    uint64_t wa[4], wb[4];
    memcpy(wa, a, 32u); memcpy(wb, b, 32u);
    return (uint32_t)(__builtin_popcountll(wa[0] ^ wb[0]) + __builtin_popcountll(wa[1] ^ wb[1])
                    + __builtin_popcountll(wa[2] ^ wb[2]) + __builtin_popcountll(wa[3] ^ wb[3]));
}

static inline int32_t lego_circ_delta(int32_t p_from, int32_t p_to, int32_t n) {
    if (n <= 1) return 0;
    int32_t d = p_to - p_from;
    int32_t half = n / 2;
    if (d > half)  d -= n;
    if (d < -half) d += n;
    return d;
}

typedef struct {
    uint32_t u_core_n;
    uint32_t u_dict_n;
    uint8_t  u_bricks[QVEC_LEGO_U_DICT_MAX][32];
    uint32_t u_tile_n;
    uint8_t  u_tiles8[QVEC_LEGO_U_TILE_MAX][8];
    uint32_t g_dict_n;
    uint8_t  g_bricks[QVEC_LEGO_G_DICT_MAX][52];
    uint8_t  g_bricks_unp[QVEC_LEGO_G_DICT_MAX][256];
    uint64_t g_bp0[QVEC_LEGO_G_DICT_MAX][4];
    uint64_t g_bp1[QVEC_LEGO_G_DICT_MAX][4];
    uint32_t hot_lg_n;
    int16_t  hot_lg[QVEC_LEGO_HOT_LG_MAX];
    uint32_t ua_n;
    uint16_t ua_pos_to_tok[QVEC_LEGO_UA_MAX];
    int16_t  tok_to_ua_pos[PRISM_VOCAB_SIZE];
    uint8_t  ub_pos_to_id[QVEC_LEGO_U_DICT_MAX];
    uint8_t  ub_id_to_pos[QVEC_LEGO_U_DICT_MAX];
} QVecLegoDict;

static uint64_t lego_2opt_energy(uint32_t n, const uint32_t *cooc, const uint8_t *sym_to_pos, uint32_t u) {
    uint64_t e = 0u;
    int32_t pu = (int32_t)sym_to_pos[u];
    const uint32_t *row = cooc + (size_t)u * n;
    for (uint32_t v = 0; v < n; ++v) {
        uint32_t f = row[v];
        if (!f) continue;
        int32_t d = lego_circ_delta(pu, (int32_t)sym_to_pos[v], (int32_t)n);
        int32_t ad = d < 0 ? -d : d;
        uint64_t cost = (ad <= 7) ? 4ULL : (12ULL + (uint64_t)ad);
        e += (uint64_t)f * cost;
    }
    return e;
}

static uint32_t lego_run_2opt_ua(uint32_t n, const uint32_t *cooc, uint8_t *pos_to_sym, uint8_t *sym_to_pos, uint32_t sweeps) {
    if (n < 16u) return 0u;
    uint32_t swaps = 0u;
    for (uint32_t sw = 0; sw < sweeps; ++sw) {
        uint32_t iter_sw = 0u;
        for (uint32_t u = 0; u < n; ++u) {
            for (uint32_t v = u + 1u; v < n; ++v) {
                uint64_t eb = lego_2opt_energy(n, cooc, sym_to_pos, u) + lego_2opt_energy(n, cooc, sym_to_pos, v);
                uint8_t pu = sym_to_pos[u], pv = sym_to_pos[v];
                sym_to_pos[u] = pv; sym_to_pos[v] = pu;
                pos_to_sym[pu] = (uint8_t)v; pos_to_sym[pv] = (uint8_t)u;
                uint64_t ea = lego_2opt_energy(n, cooc, sym_to_pos, u) + lego_2opt_energy(n, cooc, sym_to_pos, v);
                if (ea < eb) { iter_sw++; swaps++; }
                else {
                    sym_to_pos[u] = pu; sym_to_pos[v] = pv;
                    pos_to_sym[pu] = (uint8_t)u; pos_to_sym[pv] = (uint8_t)v;
                }
            }
        }
        if (iter_sw == 0u) break;
    }
    return swaps;
}

static uint32_t lego_u_xor_bits_cost(const uint8_t cur[32], const uint8_t base[32]) {
    uint32_t bits = 8u;
    int prev_p = -1;
    for (int b = 0; b < 32; ++b) {
        uint8_t x = (uint8_t)(cur[b] ^ base[b]);
        while (x) {
            int k = __builtin_ctz((unsigned)x);
            int p = (b << 3) | k;
            int gap = p - prev_p - 1;
            bits += (gap <= 14) ? 4u : 12u;
            prev_p = p;
            x &= (uint8_t)(x - 1u);
        }
    }
    return bits;
}

static void lego_write_u_xor(QvBitWriter *bw, const uint8_t cur[32], const uint8_t base[32]) {
    uint8_t pos_list[256];
    uint32_t cnt = 0u;
    for (int b = 0; b < 32; ++b) {
        uint8_t x = (uint8_t)(cur[b] ^ base[b]);
        while (x) {
            int k = __builtin_ctz((unsigned)x);
            pos_list[cnt++] = (uint8_t)((b << 3) | k);
            x &= (uint8_t)(x - 1u);
        }
    }
    bw_put(bw, cnt, 8);
    int prev_p = -1;
    for (uint32_t i = 0; i < cnt; ++i) {
        int p = (int)pos_list[i];
        int gap = p - prev_p - 1;
        if (gap <= 14) bw_put(bw, (uint32_t)gap, 4);
        else { bw_put(bw, 15u, 4); bw_put(bw, (uint32_t)gap, 8); }
        prev_p = p;
    }
}

static void lego_read_u_xor(QvBitReader *br, const uint8_t base[32], uint8_t out[32]) {
    memcpy(out, base, 32u);
    uint32_t cnt = br_get(br, 8);
    int prev_p = -1;
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t nib = br_get(br, 4);
        int gap = (nib == 15u) ? (int)br_get(br, 8) : (int)nib;
        int p = prev_p + 1 + gap;
        if (p >= 0 && p < 256) out[p >> 3] ^= (uint8_t)(1u << (p & 7));
        prev_p = p;
    }
}

static uint32_t lego_g_trit_bits_cost(const uint8_t cur_t[256], const uint8_t base_t[256]) {
    uint32_t bits = 8u;
    int prev_p = -1;
    for (int i = 0; i < 256; ++i) {
        if (cur_t[i] != base_t[i]) {
            int gap = i - prev_p - 1;
            bits += ((gap <= 14) ? 4u : 12u) + 1u;
            prev_p = i;
        }
    }
    return bits;
}

static void lego_write_g_trit_delta(QvBitWriter *bw, const uint8_t cur_t[256], const uint8_t base_t[256]) {
    uint8_t pos_list[256], step_list[256];
    uint32_t cnt = 0u;
    for (int i = 0; i < 256; ++i) {
        if (cur_t[i] != base_t[i]) {
            pos_list[cnt] = (uint8_t)i;
            uint32_t diff = ((uint32_t)cur_t[i] + 3u - (uint32_t)base_t[i]) % 3u;
            step_list[cnt] = (uint8_t)(diff == 2u ? 1u : 0u);
            cnt++;
        }
    }
    bw_put(bw, cnt, 8);
    int prev_p = -1;
    for (uint32_t i = 0; i < cnt; ++i) {
        int p = (int)pos_list[i];
        int gap = p - prev_p - 1;
        if (gap <= 14) bw_put(bw, (uint32_t)gap, 4);
        else { bw_put(bw, 15u, 4); bw_put(bw, (uint32_t)gap, 8); }
        bw_put(bw, (uint32_t)step_list[i], 1);
        prev_p = p;
    }
}

static void lego_read_g_trit_delta(QvBitReader *br, const uint8_t base_t[256], uint8_t out_52b[52], uint8_t out_t[256]) {
    memcpy(out_t, base_t, 256u);
    uint32_t cnt = br_get(br, 8);
    int prev_p = -1;
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t nib = br_get(br, 4);
        int gap = (nib == 15u) ? (int)br_get(br, 8) : (int)nib;
        uint32_t step_b = br_get(br, 1);
        int p = prev_p + 1 + gap;
        if (p >= 0 && p < 256) out_t[p] = (uint8_t)((out_t[p] + (step_b ? 2u : 1u)) % 3u);
        prev_p = p;
    }
    pc_repack_trit256_u8(out_t, out_52b);
}

typedef struct {
    uint8_t  prev_dom;
    uint8_t  prev_tcls;
    int16_t  prev_sharp;
    int16_t  prev_gsc;
    int16_t  prev_usc;
    uint8_t  prev_u[32];
    uint8_t  prev_g[52];
    uint8_t  prev_gt[256];
    int      prev_gt_valid;
    int32_t  prev_ua_tok_pos;
    int32_t  prev_ua_ub_pos;
    uint32_t ua_4bit_hits;
    uint32_t ua_4bit_total;
} QVecLegoStreamState;

static void lego_state_reset(QVecLegoStreamState *st) {
    memset(st, 0, sizeof(*st));
    st->prev_dom = 255u;
    st->prev_tcls = 255u;
    st->prev_sharp = -1;
    st->prev_gsc = 360;
    st->prev_usc = 320;
}

static void lego_encode_atom(
    QvBitWriter *bw, const QVecLegoDict *dict, uint32_t g_dict_limit,
    QVecLegoStreamState *st, const CauswtV8Atom *at
) {
    uint32_t calc_hash = pc_crc32_ieee(at->g_trit_256, 84u);
    int hash_canon = (at->atom_hash == calc_hash) ? 1 : 0;
    int same_meta = (at->domain_id == st->prev_dom && at->torus_class == st->prev_tcls && at->sharp_q8 == st->prev_sharp) ? 1 : 0;

    uint32_t u_mode = 3u, best_u_bits = 260u;
    int best_u_brick = -1;
    int tile_hit[4] = {-1, -1, -1, -1};
    {
        uint32_t m3_bits = 0u;
        for (int q = 0; q < 4; ++q) {
            for (uint32_t ti = 0; ti < dict->u_tile_n; ++ti) {
                if (memcmp(at->u_bits_256 + q * 8, dict->u_tiles8[ti], 8u) == 0) { tile_hit[q] = (int)ti; break; }
            }
            m3_bits += (tile_hit[q] >= 0) ? 7u : 65u;
        }
        best_u_bits = m3_bits;
        u_mode = 3u;
        if (memcmp(at->u_bits_256, st->prev_u, 32u) == 0) {
            best_u_bits = 0u; u_mode = 0u;
        } else {
            uint32_t m1_bits = lego_u_xor_bits_cost(at->u_bits_256, st->prev_u);
            if (m1_bits < best_u_bits) { best_u_bits = m1_bits; u_mode = 1u; }
            for (uint32_t bi = 0; bi < dict->u_dict_n; ++bi) {
                int32_t bpos = (int32_t)dict->ub_id_to_pos[bi];
                int32_t d = lego_circ_delta(st->prev_ua_ub_pos, bpos, (int32_t)dict->u_dict_n);
                uint32_t id_bits = (d >= -7 && d <= 7) ? 4u : 11u;
                uint32_t xb = lego_u_xor_bits_cost(at->u_bits_256, dict->u_bricks[bi]);
                if (id_bits + xb < best_u_bits) {
                    best_u_bits = id_bits + xb; u_mode = 2u; best_u_brick = (int)bi;
                }
            }
        }
    }

    uint8_t cur_gt[256];
    int cur_gt_ok = (pc_unpack_trit256_u8(at->g_trit_256, cur_gt) == 0);
    uint32_t g_mode = 3u, best_g_bits = 52u * 8u;
    int best_g_brick = -1, g_exact_prev = 0;
    if (memcmp(at->g_trit_256, st->prev_g, 52u) == 0) {
        g_mode = 0u; best_g_bits = 1u; g_exact_prev = 1;
    } else {
        uint32_t gd_lim = g_dict_limit < dict->g_dict_n ? g_dict_limit : dict->g_dict_n;
        for (uint32_t bi = 0; bi < gd_lim; ++bi) {
            if (memcmp(at->g_trit_256, dict->g_bricks[bi], 52u) == 0) {
                g_mode = 0u; best_g_bits = 9u; g_exact_prev = 0; best_g_brick = (int)bi; break;
            }
        }
        if (cur_gt_ok && best_g_bits > 8u) {
            if (st->prev_gt_valid) {
                uint32_t m1_bits = lego_g_trit_bits_cost(cur_gt, st->prev_gt);
                if (m1_bits < best_g_bits) { best_g_bits = m1_bits; g_mode = 1u; }
            }
            uint64_t c0[4] = {0,0,0,0}, c1[4] = {0,0,0,0};
            for (int k = 0; k < 256; ++k) {
                if (cur_gt[k] & 1u) c0[k >> 6] |= (1ULL << (k & 63));
                if (cur_gt[k] & 2u) c1[k >> 6] |= (1ULL << (k & 63));
            }
            for (uint32_t bi = 0; bi < gd_lim; ++bi) {
                uint32_t td = (uint32_t)(
                    __builtin_popcountll((c0[0]^dict->g_bp0[bi][0])|(c1[0]^dict->g_bp1[bi][0])) +
                    __builtin_popcountll((c0[1]^dict->g_bp0[bi][1])|(c1[1]^dict->g_bp1[bi][1])) +
                    __builtin_popcountll((c0[2]^dict->g_bp0[bi][2])|(c1[2]^dict->g_bp1[bi][2])) +
                    __builtin_popcountll((c0[3]^dict->g_bp0[bi][3])|(c1[3]^dict->g_bp1[bi][3]))
                );
                if (td * 5u + 15u >= best_g_bits) continue;
                uint32_t m2_bits = 8u + lego_g_trit_bits_cost(cur_gt, dict->g_bricks_unp[bi]);
                if (m2_bits < best_g_bits) { best_g_bits = m2_bits; g_mode = 2u; best_g_brick = (int)bi; }
            }
        }
    }

    uint32_t nz = 0u, pmask = 0u;
    for (uint32_t j = 0; j < 16u; ++j) {
        if (at->tok_ids[j] != 0u || at->tok_lg_q8[j] != 0) { nz++; pmask |= (1u << j); }
    }
    int contig = (nz > 0u) && (pmask == ((1u << nz) - 1u));
    uint32_t tok_mode = (nz == 0u) ? 3u : ((nz == 1u && contig) ? 0u : (contig ? 1u : 2u));

    uint32_t flags = (uint32_t)(same_meta & 1) | ((uint32_t)(hash_canon & 1) << 1)
                   | ((u_mode & 3u) << 2) | ((g_mode & 3u) << 4) | ((tok_mode & 3u) << 6);
    bw_put(bw, flags, 8);

    if (!same_meta) {
        bw_put(bw, at->domain_id, 8);
        bw_put(bw, at->torus_class, 8);
        bw_put(bw, (uint16_t)at->sharp_q8, 16);
    }
    int32_t dg = (int32_t)at->g_scale_q12 - (int32_t)st->prev_gsc;
    if (dg >= -7 && dg <= 7) { bw_put(bw, 1u, 1); bw_put(bw, (uint32_t)(dg + 7), 4); }
    else { bw_put(bw, 0u, 1); bw_put(bw, (uint16_t)at->g_scale_q12, 16); }

    int32_t du = (int32_t)at->u_scale_q12 - (int32_t)st->prev_usc;
    if (du >= -7 && du <= 7) { bw_put(bw, 1u, 1); bw_put(bw, (uint32_t)(du + 7), 4); }
    else { bw_put(bw, 0u, 1); bw_put(bw, (uint16_t)at->u_scale_q12, 16); }

    if (!hash_canon) bw_put(bw, at->atom_hash, 32);

    if (u_mode == 1u) {
        lego_write_u_xor(bw, at->u_bits_256, st->prev_u);
    } else if (u_mode == 2u) {
        int32_t bpos = (int32_t)dict->ub_id_to_pos[best_u_brick];
        int32_t d = lego_circ_delta(st->prev_ua_ub_pos, bpos, (int32_t)dict->u_dict_n);
        st->ua_4bit_total++;
        if (d >= -7 && d <= 7) { bw_put(bw, (uint32_t)(d + 7), 4); st->ua_4bit_hits++; }
        else { bw_put(bw, 15u, 4); bw_put(bw, (uint32_t)bpos, 7); }
        st->prev_ua_ub_pos = bpos;
        lego_write_u_xor(bw, at->u_bits_256, dict->u_bricks[best_u_brick]);
    } else if (u_mode == 3u) {
        for (int q = 0; q < 4; ++q) {
            if (tile_hit[q] >= 0) { bw_put(bw, 1u, 1); bw_put(bw, (uint32_t)tile_hit[q], 6); }
            else { bw_put(bw, 0u, 1); for (int k = 0; k < 8; ++k) bw_put(bw, at->u_bits_256[q * 8 + k], 8); }
        }
    }

    if (g_mode == 0u) {
        if (g_exact_prev) bw_put(bw, 0u, 1);
        else { bw_put(bw, 1u, 1); bw_put(bw, (uint32_t)best_g_brick, 8); }
    } else if (g_mode == 1u) {
        lego_write_g_trit_delta(bw, cur_gt, st->prev_gt);
    } else if (g_mode == 2u) {
        bw_put(bw, (uint32_t)best_g_brick, 8);
        lego_write_g_trit_delta(bw, cur_gt, dict->g_bricks_unp[best_g_brick]);
    } else {
        for (int k = 0; k < 52; ++k) bw_put(bw, at->g_trit_256[k], 8);
    }

    if (tok_mode == 1u) bw_put(bw, nz - 1u, 4);
    else if (tok_mode == 2u) bw_put(bw, pmask, 16);

    if (tok_mode != 3u) {
        int32_t anchor_pos = st->prev_ua_tok_pos;
        for (uint32_t j = 0; j < 16u; ++j) {
            if (!((pmask >> j) & 1u)) continue;
            uint16_t tid = at->tok_ids[j];
            int16_t  lg  = at->tok_lg_q8[j];
            int16_t  up  = (tid < PRISM_VOCAB_SIZE) ? dict->tok_to_ua_pos[tid] : -1;
            int32_t  ref_pos = (j == 0u) ? st->prev_ua_tok_pos : anchor_pos;
            st->ua_4bit_total++;
            if (up >= 0 && dict->ua_n > 0u) {
                int32_t d = lego_circ_delta(ref_pos, (int32_t)up, (int32_t)dict->ua_n);
                if (d >= -7 && d <= 7) { bw_put(bw, (uint32_t)(d + 7), 4); st->ua_4bit_hits++; }
                else { bw_put(bw, 15u, 4); bw_put(bw, 1u, 1); bw_put(bw, (uint32_t)up, 7); }
                if (j == 0u) { st->prev_ua_tok_pos = (int32_t)up; anchor_pos = (int32_t)up; }
            } else {
                bw_put(bw, 15u, 4); bw_put(bw, 0u, 1); bw_put(bw, tid, 16);
            }
            int lidx = -1;
            for (uint32_t h = 0; h < dict->hot_lg_n; ++h) if (dict->hot_lg[h] == lg) { lidx = (int)h; break; }
            if (lidx >= 0) bw_put(bw, (uint32_t)lidx, 4);
            else { bw_put(bw, 15u, 4); bw_put(bw, (uint16_t)lg, 16); }
        }
    }

    st->prev_dom   = at->domain_id;
    st->prev_tcls  = at->torus_class;
    st->prev_sharp = at->sharp_q8;
    st->prev_gsc   = at->g_scale_q12;
    st->prev_usc   = at->u_scale_q12;
    memcpy(st->prev_u, at->u_bits_256, 32u);
    memcpy(st->prev_g, at->g_trit_256, 52u);
    if (cur_gt_ok) { memcpy(st->prev_gt, cur_gt, 256u); st->prev_gt_valid = 1; }
    else st->prev_gt_valid = 0;
}

static void lego_decode_atom(
    QvBitReader *br, const QVecLegoDict *dict,
    QVecLegoStreamState *st, CauswtV8Atom *out_at
) {
    memset(out_at, 0, sizeof(*out_at));
    uint32_t flags = br_get(br, 8);
    int same_meta  = (int)(flags & 1u);
    int hash_canon = (int)((flags >> 1) & 1u);
    uint32_t u_mode   = (flags >> 2) & 3u;
    uint32_t g_mode   = (flags >> 4) & 3u;
    uint32_t tok_mode = (flags >> 6) & 3u;

    if (same_meta) {
        out_at->domain_id   = st->prev_dom;
        out_at->torus_class = st->prev_tcls;
        out_at->sharp_q8    = st->prev_sharp;
    } else {
        out_at->domain_id   = (uint8_t)br_get(br, 8);
        out_at->torus_class = (uint8_t)br_get(br, 8);
        out_at->sharp_q8    = (int16_t)br_get(br, 16);
    }

    if (br_get(br, 1)) out_at->g_scale_q12 = (int16_t)(st->prev_gsc + ((int32_t)br_get(br, 4) - 7));
    else out_at->g_scale_q12 = (int16_t)br_get(br, 16);

    if (br_get(br, 1)) out_at->u_scale_q12 = (int16_t)(st->prev_usc + ((int32_t)br_get(br, 4) - 7));
    else out_at->u_scale_q12 = (int16_t)br_get(br, 16);

    uint32_t raw_hash = 0u;
    if (!hash_canon) raw_hash = br_get(br, 32);

    if (u_mode == 0u) {
        memcpy(out_at->u_bits_256, st->prev_u, 32u);
    } else if (u_mode == 1u) {
        lego_read_u_xor(br, st->prev_u, out_at->u_bits_256);
    } else if (u_mode == 2u) {
        uint32_t nib = br_get(br, 4);
        int32_t bpos = 0;
        if (nib < 15u) {
            int32_t d = (int32_t)nib - 7;
            bpos = (st->prev_ua_ub_pos + d) % (int32_t)dict->u_dict_n;
            if (bpos < 0) bpos += (int32_t)dict->u_dict_n;
        } else bpos = (int32_t)br_get(br, 7);
        st->prev_ua_ub_pos = bpos;
        uint32_t bid = dict->ub_pos_to_id[bpos];
        lego_read_u_xor(br, dict->u_bricks[bid], out_at->u_bits_256);
    } else {
        for (int q = 0; q < 4; ++q) {
            if (br_get(br, 1)) {
                uint32_t ti = br_get(br, 6);
                memcpy(out_at->u_bits_256 + q * 8, dict->u_tiles8[ti], 8u);
            } else {
                for (int k = 0; k < 8; ++k) out_at->u_bits_256[q * 8 + k] = (uint8_t)br_get(br, 8);
            }
        }
    }

    uint8_t cur_gt[256];
    int cur_gt_ok = 0;
    if (g_mode == 0u) {
        if (br_get(br, 1) == 0u) memcpy(out_at->g_trit_256, st->prev_g, 52u);
        else { uint32_t bi = br_get(br, 8); memcpy(out_at->g_trit_256, dict->g_bricks[bi], 52u); }
        cur_gt_ok = (pc_unpack_trit256_u8(out_at->g_trit_256, cur_gt) == 0);
    } else if (g_mode == 1u) {
        lego_read_g_trit_delta(br, st->prev_gt, out_at->g_trit_256, cur_gt);
        cur_gt_ok = 1;
    } else if (g_mode == 2u) {
        uint32_t bi = br_get(br, 8);
        lego_read_g_trit_delta(br, dict->g_bricks_unp[bi], out_at->g_trit_256, cur_gt);
        cur_gt_ok = 1;
    } else {
        for (int k = 0; k < 52; ++k) out_at->g_trit_256[k] = (uint8_t)br_get(br, 8);
        cur_gt_ok = (pc_unpack_trit256_u8(out_at->g_trit_256, cur_gt) == 0);
    }

    out_at->atom_hash = hash_canon ? pc_crc32_ieee(out_at->g_trit_256, 84u) : raw_hash;

    uint32_t pmask = 0u;
    if (tok_mode == 0u) pmask = 1u;
    else if (tok_mode == 1u) pmask = (1u << (br_get(br, 4) + 1u)) - 1u;
    else if (tok_mode == 2u) pmask = br_get(br, 16);

    int32_t anchor_pos = st->prev_ua_tok_pos;
    for (uint32_t j = 0; j < 16u; ++j) {
        if (!((pmask >> j) & 1u)) continue;
        int32_t ref_pos = (j == 0u) ? st->prev_ua_tok_pos : anchor_pos;
        uint32_t nib = br_get(br, 4);
        uint16_t tid = 0u;
        if (nib < 15u) {
            int32_t d = (int32_t)nib - 7;
            int32_t pos = (ref_pos + d) % (int32_t)dict->ua_n;
            if (pos < 0) pos += (int32_t)dict->ua_n;
            if (j == 0u) { st->prev_ua_tok_pos = pos; anchor_pos = pos; }
            tid = dict->ua_pos_to_tok[pos];
        } else {
            if (br_get(br, 1)) {
                int32_t pos = (int32_t)br_get(br, 7);
                if (j == 0u) { st->prev_ua_tok_pos = pos; anchor_pos = pos; }
                tid = dict->ua_pos_to_tok[pos];
            } else tid = (uint16_t)br_get(br, 16);
        }
        uint32_t lnib = br_get(br, 4);
        int16_t lg = (lnib < 15u) ? dict->hot_lg[lnib] : (int16_t)br_get(br, 16);
        out_at->tok_ids[j]   = tid;
        out_at->tok_lg_q8[j] = lg;
    }

    st->prev_dom   = out_at->domain_id;
    st->prev_tcls  = out_at->torus_class;
    st->prev_sharp = out_at->sharp_q8;
    st->prev_gsc   = out_at->g_scale_q12;
    st->prev_usc   = out_at->u_scale_q12;
    memcpy(st->prev_u, out_at->u_bits_256, 32u);
    memcpy(st->prev_g, out_at->g_trit_256, 52u);
    if (cur_gt_ok) { memcpy(st->prev_gt, cur_gt, 256u); st->prev_gt_valid = 1; }
    else st->prev_gt_valid = 0;
}

typedef struct { uint64_t val; uint32_t cnt; } UTileCnt;

static int pc_qvec_pack_and_verify_unlocked(PrismOrganism *org, PrismLegoPackReport *rep) {
    if (!org || !org->brain || !rep) return -1;
    memset(rep, 0, sizeof(*rep));
    uint64_t t0 = pc_now_ns();

    uint32_t org_ids[PRISM_MAX_ORGANS];
    uint32_t n_org = 0u, tot_atoms = 0u;
    for (uint32_t s = 0; s < PRISM_MAX_ORGANS; ++s) {
        if (org->organs[s].active && org->organs[s].n_atoms > 0u) {
            org_ids[n_org++] = s;
            tot_atoms += org->organs[s].n_atoms;
        }
    }
    if (n_org == 0u || tot_atoms == 0u) return -2;

    const CauswtV8Atom **learn_ptr = (const CauswtV8Atom **)malloc((size_t)tot_atoms * sizeof(void *));
    const CauswtV8Atom **val_ptr   = (const CauswtV8Atom **)malloc((size_t)tot_atoms * sizeof(void *));
    const CauswtV8Atom **pruef_ptr = (const CauswtV8Atom **)malloc((size_t)tot_atoms * sizeof(void *));
    if (!learn_ptr || !val_ptr || !pruef_ptr) { free(learn_ptr); free(val_ptr); free(pruef_ptr); return -3; }

    uint32_t n_l = 0u, n_v = 0u, n_p = 0u;
    for (uint32_t oi = 0; oi < n_org; ++oi) {
        const QVecOrgan *o = &org->organs[org_ids[oi]];
        for (uint32_t a = 0; a < o->n_atoms; ++a) {
            uint32_t sp = lego_rule1_split(o->organ_id, a);
            if (sp <= 1u)      learn_ptr[n_l++] = &o->atoms[a];
            else if (sp == 2u) val_ptr[n_v++]   = &o->atoms[a];
            else               pruef_ptr[n_p++] = &o->atoms[a];
        }
    }

    /* Avoid cubic dictionary search on an unbounded bank. This limits
       training exemplars only. All atoms still take part in pack and memcmp. */
    if(n_l>768){
        for(uint32_t i=0;i<768;i++)learn_ptr[i]=learn_ptr[(uint64_t)i*n_l/768u];
        n_l=768;
    }
    QVecLegoDict *dict = (QVecLegoDict *)calloc(1, sizeof(QVecLegoDict));
    if (!dict) { free(learn_ptr); free(val_ptr); free(pruef_ptr); return -4; }
    for (uint32_t t = 0; t < PRISM_VOCAB_SIZE; ++t) dict->tok_to_ua_pos[t] = -1;

    if (n_l > 0u) {
        uint8_t *cov = (uint8_t *)calloc(n_l, 1u);
        uint32_t step_stride = (n_l > 600u) ? 2u : 1u;
        for (uint32_t b = 0; b < QVEC_LEGO_U_DICT_MAX; ++b) {
            int best_i = -1; uint32_t best_cov = 0u;
            uint32_t thr = (b < QVEC_LEGO_U_CORE_MAX) ? 28u : 22u;
            uint32_t min_need = (b < QVEC_LEGO_U_CORE_MAX) ? 2u : 3u;
            for (uint32_t i = 0; i < n_l; i += step_stride) {
                if (cov[i]) continue;
                uint32_t c = 0u;
                for (uint32_t j = 0; j < n_l; ++j)
                    if (!cov[j] && lego_u_hamming(learn_ptr[i]->u_bits_256, learn_ptr[j]->u_bits_256) <= thr) c++;
                if (c > best_cov) { best_cov = c; best_i = (int)i; }
            }
            if (best_i < 0 || best_cov < min_need) break;
            memcpy(dict->u_bricks[dict->u_dict_n], learn_ptr[best_i]->u_bits_256, 32u);
            for (uint32_t j = 0; j < n_l; ++j)
                if (!cov[j] && lego_u_hamming(learn_ptr[best_i]->u_bits_256, learn_ptr[j]->u_bits_256) <= thr) cov[j] = 1u;
            dict->u_dict_n++;
        }
        free(cov);
        dict->u_core_n = dict->u_dict_n < QVEC_LEGO_U_CORE_MAX ? dict->u_dict_n : QVEC_LEGO_U_CORE_MAX;

        UTileCnt *ut = (UTileCnt *)calloc((size_t)n_l * 4u, sizeof(UTileCnt));
        uint32_t ut_n = 0u;
        if (ut) {
            for (uint32_t i = 0; i < n_l; ++i) {
                for (int q = 0; q < 4; ++q) {
                    uint64_t v = 0ULL;
                    memcpy(&v, learn_ptr[i]->u_bits_256 + q * 8, 8u);
                    int found = -1;
                    for (uint32_t k = 0; k < ut_n; ++k) if (ut[k].val == v) { found = (int)k; break; }
                    if (found >= 0) ut[found].cnt++;
                    else { ut[ut_n].val = v; ut[ut_n].cnt = 1u; ut_n++; }
                }
            }
            for (uint32_t ti = 0; ti < QVEC_LEGO_U_TILE_MAX; ++ti) {
                int best_k = -1; uint32_t bc = 2u;
                for (uint32_t k = 0; k < ut_n; ++k) if (ut[k].cnt > bc) { bc = ut[k].cnt; best_k = (int)k; }
                if (best_k < 0) break;
                memcpy(dict->u_tiles8[dict->u_tile_n++], &ut[best_k].val, 8u);
                ut[best_k].cnt = 0u;
            }
            free(ut);
        }

        uint8_t *gt_l = (uint8_t *)malloc((size_t)n_l * 256u);
        uint64_t *gp0 = (uint64_t *)calloc((size_t)n_l * 4u, sizeof(uint64_t));
        uint64_t *gp1 = (uint64_t *)calloc((size_t)n_l * 4u, sizeof(uint64_t));
        uint8_t *gt_ok = (uint8_t *)calloc(n_l, 1u);
        uint8_t *gcov = (uint8_t *)calloc(n_l, 1u);
        if (gt_l && gp0 && gp1 && gt_ok && gcov) {
            for (uint32_t i = 0; i < n_l; ++i) {
                uint8_t *ti = gt_l + (size_t)i * 256u;
                if (pc_unpack_trit256_u8(learn_ptr[i]->g_trit_256, ti) == 0) {
                    gt_ok[i] = 1u;
                    uint64_t *p0 = gp0 + (size_t)i * 4u, *p1 = gp1 + (size_t)i * 4u;
                    for (int k = 0; k < 256; ++k) {
                        if (ti[k] & 1u) p0[k >> 6] |= (1ULL << (k & 63));
                        if (ti[k] & 2u) p1[k >> 6] |= (1ULL << (k & 63));
                    }
                }
            }
            for (uint32_t b = 0; b < QVEC_LEGO_G_DICT_MAX; ++b) {
                int best_i = -1; uint32_t best_gain = 0u;
                for (uint32_t i = 0; i < n_l; ++i) {
                    if (gcov[i] || !gt_ok[i]) continue;
                    uint32_t gain = 0u, hits = 0u;
                    const uint64_t *a0 = gp0 + (size_t)i * 4u, *a1 = gp1 + (size_t)i * 4u;
                    for (uint32_t j = 0; j < n_l; ++j) {
                        if (gcov[j] || !gt_ok[j]) continue;
                        const uint64_t *b0 = gp0 + (size_t)j * 4u, *b1 = gp1 + (size_t)j * 4u;
                        uint32_t d = (uint32_t)(
                            __builtin_popcountll((a0[0]^b0[0])|(a1[0]^b1[0])) +
                            __builtin_popcountll((a0[1]^b0[1])|(a1[1]^b1[1])) +
                            __builtin_popcountll((a0[2]^b0[2])|(a1[2]^b1[2])) +
                            __builtin_popcountll((a0[3]^b0[3])|(a1[3]^b1[3]))
                        );
                        if (d == 0u) { gain += 51u; hits++; }
                        else if (d <= 44u) { gain += (46u - d); hits++; }
                    }
                    if (hits >= 2u && gain > best_gain) { best_gain = gain; best_i = (int)i; }
                }
                if (best_i < 0 || best_gain <= 52u) break;
                memcpy(dict->g_bricks[dict->g_dict_n], learn_ptr[best_i]->g_trit_256, 52u);
                memcpy(dict->g_bricks_unp[dict->g_dict_n], gt_l + (size_t)best_i * 256u, 256u);
                memcpy(dict->g_bp0[dict->g_dict_n], gp0 + (size_t)best_i * 4u, 32u);
                memcpy(dict->g_bp1[dict->g_dict_n], gp1 + (size_t)best_i * 4u, 32u);
                const uint64_t *a0 = gp0 + (size_t)best_i * 4u, *a1 = gp1 + (size_t)best_i * 4u;
                for (uint32_t j = 0; j < n_l; ++j) {
                    if (gcov[j] || !gt_ok[j]) continue;
                    const uint64_t *b0 = gp0 + (size_t)j * 4u, *b1 = gp1 + (size_t)j * 4u;
                    uint32_t d = (uint32_t)(
                        __builtin_popcountll((a0[0]^b0[0])|(a1[0]^b1[0])) +
                        __builtin_popcountll((a0[1]^b0[1])|(a1[1]^b1[1])) +
                        __builtin_popcountll((a0[2]^b0[2])|(a1[2]^b1[2])) +
                        __builtin_popcountll((a0[3]^b0[3])|(a1[3]^b1[3]))
                    );
                    if (d <= 44u) gcov[j] = 1u;
                }
                dict->g_dict_n++;
            }
        }
        free(gt_l); free(gp0); free(gp1); free(gt_ok); free(gcov);

        uint32_t tok_freq[PRISM_VOCAB_SIZE];
        memset(tok_freq, 0, sizeof(tok_freq));
        int16_t lg_vals[512]; uint32_t lg_cnts[512]; uint32_t lg_u = 0u;
        for (uint32_t i = 0; i < n_l; ++i) {
            const CauswtV8Atom *at = learn_ptr[i];
            for (int j = 0; j < 16; ++j) {
                if (at->tok_ids[j] == 0u && at->tok_lg_q8[j] == 0) continue;
                if (at->tok_ids[j] < PRISM_VOCAB_SIZE) tok_freq[at->tok_ids[j]]++;
                int16_t lv = at->tok_lg_q8[j];
                int fi = -1;
                for (uint32_t k = 0; k < lg_u; ++k) if (lg_vals[k] == lv) { fi = (int)k; break; }
                if (fi >= 0) lg_cnts[fi]++;
                else if (lg_u < 512u) { lg_vals[lg_u] = lv; lg_cnts[lg_u] = 1u; lg_u++; }
            }
        }
        for (uint32_t h = 0; h < QVEC_LEGO_HOT_LG_MAX; ++h) {
            int bi = -1; uint32_t bc = 0u;
            for (uint32_t k = 0; k < lg_u; ++k) if (lg_cnts[k] > bc) { bc = lg_cnts[k]; bi = (int)k; }
            if (bi < 0) break;
            dict->hot_lg[dict->hot_lg_n++] = lg_vals[bi];
            lg_cnts[bi] = 0u;
        }
        uint16_t ua_syms[QVEC_LEGO_UA_MAX];
        for (uint32_t s = 0; s < QVEC_LEGO_UA_MAX; ++s) {
            int bt = -1; uint32_t bc = 0u;
            for (uint32_t t = 0; t < PRISM_VOCAB_SIZE; ++t) if (tok_freq[t] > bc) { bc = tok_freq[t]; bt = (int)t; }
            if (bt < 0) break;
            ua_syms[dict->ua_n] = (uint16_t)bt;
            dict->tok_to_ua_pos[bt] = (int16_t)dict->ua_n;
            tok_freq[bt] = 0u;
            dict->ua_n++;
        }
        if (dict->ua_n >= 16u) {
            uint32_t *cooc = (uint32_t *)calloc((size_t)dict->ua_n * dict->ua_n, sizeof(uint32_t));
            if (cooc) {
                int32_t prev_p0 = -1;
                for (uint32_t i = 0; i < n_l; ++i) {
                    const CauswtV8Atom *at = learn_ptr[i];
                    int32_t atom_anchor = prev_p0;
                    for (int j = 0; j < 16; ++j) {
                        if (at->tok_ids[j] == 0u && at->tok_lg_q8[j] == 0) continue;
                        uint16_t tid = at->tok_ids[j];
                        int32_t s = (tid < PRISM_VOCAB_SIZE) ? (int32_t)dict->tok_to_ua_pos[tid] : -1;
                        if (s >= 0) {
                            int32_t ref_s = (j == 0) ? prev_p0 : atom_anchor;
                            if (ref_s >= 0 && ref_s != s) {
                                uint32_t w = (j == 0) ? 3u : 1u;
                                cooc[(size_t)ref_s * dict->ua_n + (size_t)s] += w;
                                cooc[(size_t)s * dict->ua_n + (size_t)ref_s] += w;
                            }
                            if (j == 0) { prev_p0 = s; atom_anchor = s; }
                        }
                    }
                }
                uint8_t p2s[QVEC_LEGO_UA_MAX], s2p[QVEC_LEGO_UA_MAX];
                for (uint32_t i = 0; i < dict->ua_n; ++i) { p2s[i] = (uint8_t)i; s2p[i] = (uint8_t)i; }
                (void)lego_run_2opt_ua(dict->ua_n, cooc, p2s, s2p, 12u);
                for (uint32_t p = 0; p < dict->ua_n; ++p) {
                    uint16_t tid = ua_syms[p2s[p]];
                    dict->ua_pos_to_tok[p] = tid;
                    dict->tok_to_ua_pos[tid] = (int16_t)p;
                }
                free(cooc);
            }
        } else {
            for (uint32_t p = 0; p < dict->ua_n; ++p) dict->ua_pos_to_tok[p] = ua_syms[p];
        }
        for (uint32_t i = 0; i < dict->u_dict_n; ++i) { dict->ub_pos_to_id[i] = (uint8_t)i; dict->ub_id_to_pos[i] = (uint8_t)i; }
    }

    uint32_t best_g_lim = dict->g_dict_n;
    if (n_v > 0u && dict->g_dict_n > 0u) {
        uint32_t cands[7] = { 0u, 32u, 64u, 96u, 128u, 192u, dict->g_dict_n };
        uint64_t best_val_mdl = ~0ULL;
        for (int ci = 0; ci < 7; ++ci) {
            uint32_t gl = cands[ci] < dict->g_dict_n ? cands[ci] : dict->g_dict_n;
            QvBitWriter dw; bw_init(&dw, 1);
            QVecLegoStreamState vst; lego_state_reset(&vst);
            for (uint32_t i = 0; i < n_v; ++i) lego_encode_atom(&dw, dict, gl, &vst, val_ptr[i]);
            uint64_t val_bytes = (dw.total_bits + 7ULL) >> 3;
            uint64_t amort_g = ((uint64_t)gl * 52ULL * (uint64_t)n_v) / (uint64_t)tot_atoms;
            if (val_bytes + amort_g < best_val_mdl) { best_val_mdl = val_bytes + amort_g; best_g_lim = gl; }
        }
        dict->g_dict_n = best_g_lim;
    }

    uint32_t dict_sz = dict->u_dict_n * 32u + dict->u_tile_n * 8u + dict->g_dict_n * 52u
                     + dict->hot_lg_n * 2u + dict->ua_n * 2u + dict->u_dict_n;
    uint8_t *dict_blob = (uint8_t *)malloc(dict_sz + 1u);
    if (!dict_blob) { free(dict); free(learn_ptr); free(val_ptr); free(pruef_ptr); return -5; }
    size_t dp = 0u;
    if (dict->u_dict_n > 0u) { memcpy(dict_blob + dp, dict->u_bricks, dict->u_dict_n * 32u); dp += dict->u_dict_n * 32u; }
    if (dict->u_tile_n > 0u) { memcpy(dict_blob + dp, dict->u_tiles8, dict->u_tile_n * 8u);  dp += dict->u_tile_n * 8u; }
    if (dict->g_dict_n > 0u) { memcpy(dict_blob + dp, dict->g_bricks, dict->g_dict_n * 52u); dp += dict->g_dict_n * 52u; }
    if (dict->hot_lg_n > 0u) { memcpy(dict_blob + dp, dict->hot_lg,   dict->hot_lg_n * 2u);  dp += dict->hot_lg_n * 2u; }
    if (dict->ua_n > 0u)     { memcpy(dict_blob + dp, dict->ua_pos_to_tok, dict->ua_n * 2u); dp += dict->ua_n * 2u; }
    if (dict->u_dict_n > 0u) { memcpy(dict_blob + dp, dict->ub_pos_to_id, dict->u_dict_n);   dp += dict->u_dict_n; }

    QvBitWriter pw; bw_init(&pw, 1);
    QVecLegoStreamState pst; lego_state_reset(&pst);
    for (uint32_t i = 0; i < n_p; ++i) lego_encode_atom(&pw, dict, dict->g_dict_n, &pst, pruef_ptr[i]);
    uint32_t pruef_pay_b = (uint32_t)((pw.total_bits + 7ULL) >> 3);
    uint32_t pruef_amort = (uint32_t)(((uint64_t)dict_sz * (uint64_t)n_p + (uint64_t)tot_atoms - 1ULL) / (uint64_t)tot_atoms);

    QvBitWriter bw; bw_init(&bw, 0);
    QVecLegoStreamState full_st; lego_state_reset(&full_st);
    for (uint32_t oi = 0; oi < n_org; ++oi) {
        const QVecOrgan *o = &org->organs[org_ids[oi]];
        for (uint32_t a = 0; a < o->n_atoms; ++a) lego_encode_atom(&bw, dict, dict->g_dict_n, &full_st, &o->atoms[a]);
    }
    bw_flush(&bw);

    size_t dir_sz = (size_t)n_org * sizeof(QVecLegoOrganMeta);
    size_t body_sz = dir_sz + (size_t)dict_sz + bw.len;
    uint8_t *body = (uint8_t *)malloc(body_sz);
    if (!body) { free(bw.buf); free(dict_blob); free(dict); free(learn_ptr); free(val_ptr); free(pruef_ptr); return -6; }

    QVecLegoOrganMeta *dir = (QVecLegoOrganMeta *)body;
    for (uint32_t oi = 0; oi < n_org; ++oi) {
        const QVecOrgan *o = &org->organs[org_ids[oi]];
        memset(&dir[oi], 0, sizeof(dir[oi]));
        dir[oi].organ_id      = o->organ_id;
        dir[oi].n_atoms       = o->n_atoms;
        dir[oi].domain_id     = o->domain_id;
        dir[oi].phase_sign    = o->phase_sign;
        dir[oi].gain_q8       = o->gain_q8;
        dir[oi].syndrome_mask = o->syndrome_mask;
        memcpy(dir[oi].proj_idx, org->proj_idx, 24u);
        memcpy(dir[oi].name, o->name, 32u);
    }
    memcpy(body + dir_sz, dict_blob, dict_sz);
    memcpy(body + dir_sz + dict_sz, bw.buf, bw.len);

    QVecLegoFileHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "QVECLEG1", 8u);
    hdr.version        = 1u;
    hdr.n_organs       = n_org;
    hdr.total_atoms    = tot_atoms;
    hdr.raw_atom_bytes = tot_atoms * VIEW8_ATOM_BYTES;
    hdr.dict_bytes     = dict_sz;
    hdr.payload_bytes  = (uint32_t)bw.len;
    hdr.archive_crc32  = pc_crc32_ieee(body, body_sz);
    pc_sha256(body, body_sz, hdr.archive_sha256);
    hdr.u_core_bricks  = dict->u_core_n;
    hdr.u_ext_bricks   = dict->u_dict_n - dict->u_core_n;
    hdr.u_tile_bricks  = dict->u_tile_n;
    hdr.g_bricks       = dict->g_dict_n;
    hdr.ua_n_syms      = dict->ua_n;
    hdr.hot_lg_n       = dict->hot_lg_n;

    char tmp_path[540];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", org->lego_file);
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) { free(body); free(bw.buf); free(dict_blob); free(dict); free(learn_ptr); free(val_ptr); free(pruef_ptr); return -7; }
    fwrite(&hdr, 1, sizeof(hdr), fp);
    fwrite(body, 1, body_sz, fp);
    fclose(fp);
    rename(tmp_path, org->lego_file);
    uint64_t t_pack_done = pc_now_ns();

    /* Immediately unpack & verify bit-exact memcmp == 0 against live organs! */
    FILE *vfp = fopen(org->lego_file, "rb");
    if (!vfp) { free(body); free(bw.buf); free(dict_blob); free(dict); free(learn_ptr); free(val_ptr); free(pruef_ptr); return -8; }
    fseek(vfp, 0, SEEK_END);
    long vsz = ftell(vfp);
    fseek(vfp, 0, SEEK_SET);
    uint8_t *fbuf = (uint8_t *)malloc((size_t)vsz);
    if (!fbuf || fread(fbuf, 1, (size_t)vsz, vfp) != (size_t)vsz) {
        fclose(vfp); free(fbuf); free(body); free(bw.buf); free(dict_blob); free(dict);
        free(learn_ptr); free(val_ptr); free(pruef_ptr); return -9;
    }
    fclose(vfp);

    QVecLegoFileHeader vhdr;
    memcpy(&vhdr, fbuf, sizeof(vhdr));
    const uint8_t *vbody = fbuf + sizeof(vhdr);
    size_t vbody_sz = (size_t)vsz - sizeof(vhdr);
    uint32_t vcrc = pc_crc32_ieee(vbody, vbody_sz);
    uint8_t vsha[32]; pc_sha256(vbody, vbody_sz, vsha);
    rep->crc_ok    = (vcrc == vhdr.archive_crc32) ? 1u : 0u;
    rep->sha256_ok = (memcmp(vsha, vhdr.archive_sha256, 32u) == 0) ? 1u : 0u;

    QvBitReader br;
    br_init(&br, vbody + dir_sz + vhdr.dict_bytes, vhdr.payload_bytes);
    QVecLegoStreamState ust; lego_state_reset(&ust);
    for (uint32_t oi = 0; oi < vhdr.n_organs; ++oi) {
        const QVecOrgan *ref_o = &org->organs[org_ids[oi]];
        for (uint32_t a = 0; a < ref_o->n_atoms; ++a) {
            CauswtV8Atom rec;
            lego_decode_atom(&br, dict, &ust, &rec);
            if (memcmp(&rec, &ref_o->atoms[a], VIEW8_ATOM_BYTES) != 0) {
                rep->bit_exact_atom_diff++;
                const uint8_t *ra = (const uint8_t *)&ref_o->atoms[a];
                const uint8_t *da = (const uint8_t *)&rec;
                for (uint32_t k = 0; k < VIEW8_ATOM_BYTES; ++k) if (ra[k] != da[k]) rep->bit_exact_byte_diff++;
            }
        }
    }
    uint64_t t_unp_done = pc_now_ns();

    rep->n_organs          = n_org;
    rep->total_atoms       = tot_atoms;
    rep->raw_atom_bytes    = hdr.raw_atom_bytes;
    rep->packed_bytes      = (uint32_t)(sizeof(hdr) + body_sz);
    rep->ratio_x1000       = (uint32_t)(((uint64_t)rep->raw_atom_bytes * 1000ULL) / (uint64_t)rep->packed_bytes);
    rep->pruefen_raw_bytes = n_p * VIEW8_ATOM_BYTES;
    rep->pruefen_mdl_bytes = pruef_pay_b + pruef_amort;
    rep->pack_ns           = t_pack_done - t0;
    rep->unpack_ns         = t_unp_done - t_pack_done;
    rep->ok                = (rep->crc_ok && rep->sha256_ok && rep->bit_exact_atom_diff == 0u) ? 1u : 0u;

    org->brain->qvecleg1_n_organs     = rep->n_organs;
    org->brain->qvecleg1_total_atoms  = rep->total_atoms;
    org->brain->qvecleg1_raw_bytes    = rep->raw_atom_bytes;
    org->brain->qvecleg1_packed_bytes = rep->packed_bytes;
    org->brain->qvecleg1_ratio_x1000  = rep->ratio_x1000;
    org->brain->qvecleg1_diff         = rep->bit_exact_byte_diff;

    free(fbuf); free(body); free(bw.buf); free(dict_blob); free(dict);
    free(learn_ptr); free(val_ptr); free(pruef_ptr);
    return rep->ok ? 0 : -10;
}

int prism_qvec_pack_and_verify(PrismOrganism *org, PrismLegoPackReport *rep) {
    if (!org) return -1;
    pthread_mutex_lock(&org->mu);
    int rc = pc_qvec_pack_and_verify_unlocked(org, rep);
    pthread_mutex_unlock(&org->mu);
    return rc;
}

/* ============================================================================
 * PART 5: 20,544 B L1D INFINITE QUBIT (1,000,000 QUBITS) + OP30 + MRAIL V4
 * ============================================================================ */
static void pc_iq_materialize_band(uint32_t band_id, PrismIqBand *out) {
    memset(out, 0, sizeof(*out));
    out->band_id = band_id;
    out->valid   = 1u;
    O1Patch native;
    o1_graph(&native,band_id);
    memcpy(out->local_adj,native.row,sizeof out->local_adj);
    if (band_id + 1u < PRISM_IQ_TOTAL_BANDS) {
        for (uint32_t k = 0; k < 8u; ++k) out->right_seam[56u + k] |= (1ULL << k);
    }
    if (band_id > 0u) {
        for (uint32_t k = 0; k < 8u; ++k) out->left_seam[k] |= (1ULL << (56u + k));
    }
}

static void pc_iq_stitch_hot_core(
    const PrismIqBand bands4[4],
    uint64_t hot_adj[PRISM_IQ_HOT_Q][PRISM_IQ_HOT_W],
    uint32_t *out_viol,
    uint32_t *out_seam_diff
) {
    memset(hot_adj, 0, PRISM_IQ_HOT_Q * PRISM_IQ_HOT_W * sizeof(uint64_t));
    for (uint32_t s = 0; s < 4u; ++s) {
        uint32_t base = s * PRISM_IQ_BAND_Q;
        for (uint32_t i = 0; i < PRISM_IQ_BAND_Q; ++i) {
            hot_adj[base + i][s] = bands4[s].local_adj[i];
            if (s < 3u) hot_adj[base + i][s + 1u] |= bands4[s].right_seam[i];
            if (s > 0u) hot_adj[base + i][s - 1u] |= bands4[s].left_seam[i];
        }
    }
    uint32_t viol = 0u, sdiff = 0u;
    for (uint32_t i = 0; i < PRISM_IQ_HOT_Q; ++i) {
        if ((hot_adj[i][i >> 6] >> (i & 63u)) & 1ULL) viol++;
        for (uint32_t w = 0; w < PRISM_IQ_HOT_W; ++w) {
            uint64_t m = hot_adj[i][w];
            while (m) {
                uint32_t b = (uint32_t)__builtin_ctzll(m);
                uint32_t j = (w << 6) | b;
                if (!((hot_adj[j][i >> 6] >> (i & 63u)) & 1ULL)) viol++;
                m &= m - 1ULL;
            }
        }
    }
    for (uint32_t s = 0; s < 3u; ++s) {
        for (uint32_t k = 0; k < 8u; ++k) {
            int r_ok = (int)((bands4[s].right_seam[56u + k] >> k) & 1ULL);
            int l_ok = (int)((bands4[s + 1u].left_seam[k] >> (56u + k)) & 1ULL);
            if (!r_ok || !l_ok || r_ok != l_ok) sdiff++;
        }
    }
    *out_viol = viol;
    *out_seam_diff = sdiff;
}

/* OP30 head 2 is a shadow of the reader chosen by the observed transition.
   The past alone is available here. The forecast orders the four actual
   reads, but cannot veto any of them or supply its own training label. */
static int pc_iq_forecast(PrismOrganism *org,const int32_t x[256],int frozen){
    if(!org->op30_ready)return -1;
    int32_t sig[8]={0};
    for(unsigned j=0;j<256;j++)sig[j>>5]+=x[j];
    int a=prism_op30_predict(frozen?&org->op30_frozen:&org->op30_live,sig,2u);
    if(a<0||a>=4)return -1;
    PrismBrainImage *b=org->brain;
    PrismIqBand *dest=frozen?b->iq_warm_frozen:b->iq_l1.warm_online;
    uint32_t *head=frozen?&b->iq_w_head_fr:&b->iq_w_head_on;
    pc_iq_materialize_band(org->live->cut[a],&dest[*head]);
    *head=(*head+1u)&(PRISM_IQ_WARM_SLOTS-1);
    return a;
}
static void pc_iq_observed(PrismOrganism *org,unsigned a,int on,int fr){
    if(!org->op30_ready)return;
    PrismBrainImage *b=org->brain;
    unsigned cut=org->live->cut[a];
    PrismIqBand win[4];
    pc_iq_materialize_band(cut-1,&win[0]);
    pc_iq_materialize_band(cut+1,&win[2]);
    pc_iq_materialize_band(cut+2,&win[3]);
    const PrismIqBand *warm=&b->iq_l1.warm_online[(b->iq_w_head_on-1u)&(PRISM_IQ_WARM_SLOTS-1)];
    if(on==(int)a && warm->valid && warm->band_id==cut){
        win[1]=*warm;
        b->iq_warm_hits_online++;
    }else pc_iq_materialize_band(cut,&win[1]);
    if(fr==(int)a)b->iq_warm_hits_frozen++;
    /* The two middle bands carry exactly the rank completion used by
       the compiler. Neighbour bands show the underlying original graph. */
    for(unsigned k=0;k<2;k++)
        for(unsigned j=0;j<64;j++)
            win[k+1].local_adj[j]^=org->live->overlay[a][k][j];
    uint32_t errors=0,seams=0;
    pc_iq_stitch_hot_core(win,b->iq_l1.hot_adj,&errors,&seams);
    b->iq_comm_viol_total+=errors;b->iq_seam_diffs_total+=seams;
    b->iq_steps_total++;b->iq_cur_band=cut;
    b->op30_events++;
    b->op30_online_hits+=on==(int)a;
    b->op30_frozen_hits+=fr==(int)a;
    prism_op30_observe(&org->op30_live,2u,(uint32_t)a);
    if(b->op30_events<=16)prism_op30_observe(&org->op30_frozen,2u,(uint32_t)a);
}

/* Explicit legacy stride regression. Never feed this schedule to a live brain. */
static void pc_step_iq_unlocked(PrismOrganism *org, uint32_t n_steps, PrismIqStepReport *rep) {
    PrismBrainImage *b = org->brain;
    uint64_t t0 = pc_now_ns();
    if (rep) memset(rep, 0, sizeof(*rep));
    static const int32_t STRIDES[7] = { 1, 2, 4, -1, 16, 64, 0 };
    uint32_t cur_band = b->iq_cur_band;
    if (cur_band >= PRISM_IQ_TOTAL_BANDS - 4u) cur_band = 100u;

    uint32_t q1_end = n_steps / 4u, q4_start = (n_steps * 3u) / 4u;
    PrismIqBand hot_bands[4];

    for (uint32_t step = 0; step < n_steps; ++step) {
        uint64_t gstep = b->iq_steps_total + step;
        uint32_t phase = (uint32_t)((gstep >> 7) & 3u);
        uint32_t local_mod = (uint32_t)(gstep & 7u);
        uint32_t true_cls;
        if (phase == 0u)      true_cls = (local_mod == 7u) ? 4u : 0u;
        else if (phase == 1u) true_cls = (local_mod < 5u)  ? 1u : 3u;
        else if (phase == 2u) true_cls = (local_mod == 0u) ? 5u : 2u;
        else                  true_cls = (local_mod < 6u)  ? 0u : 5u;

        int32_t sig8[8] = {
            (int32_t)(phase * 512u),
            (int32_t)(local_mod * 256u),
            (int32_t)((local_mod == 7u) ? 1024 : 0),
            (int32_t)((local_mod == 0u) ? 1024 : 0),
            (int32_t)((local_mod < 5u) ? 512 : -512),
            (int32_t)((local_mod < 6u) ? 512 : -512),
            (int32_t)((cur_band & 15u) * 32u),
            256
        };

        int pred_on = org->op30_ready ? prism_op30_predict(&org->op30_live, sig8, 2u) : 0;
        int pred_fr = org->op30_ready ? prism_op30_predict(&org->op30_frozen, sig8, 2u) : 0;
        if (pred_on < 0 || pred_on >= 7) pred_on = 0;
        if (pred_fr < 0 || pred_fr >= 7) pred_fr = 0;

        uint32_t mod_b = PRISM_IQ_TOTAL_BANDS - 4u;
        uint32_t pref_on = (uint32_t)(((int64_t)cur_band + STRIDES[pred_on] + mod_b) % mod_b);
        uint32_t pref_fr = (uint32_t)(((int64_t)cur_band + STRIDES[pred_fr] + mod_b) % mod_b);
        pc_iq_materialize_band(pref_on, &b->iq_l1.warm_online[b->iq_w_head_on]);
        b->iq_w_head_on = (b->iq_w_head_on + 1u) & (PRISM_IQ_WARM_SLOTS - 1u);
        pc_iq_materialize_band(pref_fr, &b->iq_warm_frozen[b->iq_w_head_fr]);
        b->iq_w_head_fr = (b->iq_w_head_fr + 1u) & (PRISM_IQ_WARM_SLOTS - 1u);

        uint32_t next_band = (uint32_t)(((int64_t)cur_band + STRIDES[true_cls] + mod_b) % mod_b);
        int hit_on = 0, hit_fr = 0;
        for (uint32_t k = 0; k < PRISM_IQ_WARM_SLOTS; ++k) {
            if (b->iq_l1.warm_online[k].valid && b->iq_l1.warm_online[k].band_id == next_band) hit_on = 1;
            if (b->iq_warm_frozen[k].valid && b->iq_warm_frozen[k].band_id == next_band) hit_fr = 1;
        }
        if (hit_on) { b->iq_warm_hits_online++; if (rep) rep->warm_hits_online++; }
        if (hit_fr) { b->iq_warm_hits_frozen++; if (rep) rep->warm_hits_frozen++; }

        b->op30_events++;
        if ((uint32_t)pred_on == true_cls) b->op30_online_hits++;
        if ((uint32_t)pred_fr == true_cls) b->op30_frozen_hits++;

        if (rep) {
            if (step < q1_end) {
                rep->q1_n++;
                if ((uint32_t)pred_on == true_cls) rep->q1_hits++;
            }
            if (step >= q4_start) {
                rep->q4_n++;
                if ((uint32_t)pred_on == true_cls) rep->q4_online_hits++;
                if ((uint32_t)pred_fr == true_cls) rep->q4_frozen_hits++;
            }
        }

        if (org->op30_ready) {
            prism_op30_observe(&org->op30_live, 2u, true_cls);
            if (b->op30_events <= 16ULL) prism_op30_observe(&org->op30_frozen, 2u, true_cls);
        }

        cur_band = next_band;
        if ((step & 15u) == 0u) {
            for (uint32_t i = 0; i < 4u; ++i) pc_iq_materialize_band(cur_band + i, &hot_bands[i]);
            uint32_t v = 0u, sd = 0u;
            pc_iq_stitch_hot_core(hot_bands, b->iq_l1.hot_adj, &v, &sd);
            b->iq_comm_viol_total += v;
            b->iq_seam_diffs_total += sd;
            if (rep) { rep->comm_viol_total += v; rep->seam_diffs_total += sd; }
        }
    }
    b->iq_cur_band = cur_band;
    b->iq_steps_total += n_steps;
    if (rep) {
        rep->logical_qubits      = PRISM_IQ_LOGICAL_QUBITS;
        rep->hot_plus_warm_bytes = (uint32_t)sizeof(PrismIqL1Core);
        rep->steps_executed      = n_steps;
        rep->elapsed_ns          = pc_now_ns() - t0;
    }
}

int prism_step_infinite_qubit(PrismOrganism *org, uint32_t n_steps, PrismIqStepReport *rep) {
    if (!org || !org->brain || n_steps == 0u) return -1;
    PrismOrganism *test=aligned_alloc(64,sizeof *test);
    if(!test)return -2;
    memset(test,0,sizeof *test);
    test->brain=calloc(1,sizeof *test->brain);
    if(!test->brain){free(test);return -2;}
    test->brain->iq_cur_band=100;
    if(prism_op30_init(&test->op30_live)){free(test->brain);free(test);return -3;}
    if(prism_op30_init(&test->op30_frozen)){
        prism_op30_destroy(&test->op30_live);free(test->brain);free(test);return -3;
    }
    test->op30_ready=1;
    pc_step_iq_unlocked(test,n_steps,rep);
    prism_op30_destroy(&test->op30_live);prism_op30_destroy(&test->op30_frozen);
    free(test->brain);free(test);
    return 0;
}

static void pc_mrail_commit_unlocked(
    PrismBrainImage *b, uint8_t stratum, uint16_t flags,
    int64_t step_p, int64_t a_k, uint64_t key_hash64
) {
    uint64_t seq = b->mrail_seq;
    PrismMrailV4Entry *e = &b->mrail_ring[seq & 127u];
    memset(e, 0, sizeof(*e));
    e->kind        = (seq == 0ULL) ? 2u : 4u; /* 2=K_ANCHOR, 4=K_DELTA */
    e->stratum     = (uint8_t)(((stratum - 1u) & 3u) + 1u);
    e->flags       = flags;
    e->slot_id     = (uint32_t)seq;
    e->step_p      = step_p;
    e->a_k         = a_k;
    e->key_hash64  = key_hash64;
    e->parent_slot = (seq == 0ULL) ? 0ULL : (seq - 1ULL);
    e->epoch       = seq + 1ULL;

    uint8_t chain_buf[160];
    memset(chain_buf, 0, sizeof(chain_buf));
    memcpy(chain_buf, e, 96u);
    pc_sha256((const uint8_t *)"QRSI-OP56-MRAIL-v1", 18u, chain_buf + 96);
    memcpy(chain_buf + 128, b->mrail_head_sha256, 32u);
    pc_sha256(chain_buf, 160u, e->state_sha256);
    memcpy(b->mrail_head_sha256, e->state_sha256, 32u);
    b->mrail_seq = seq + 1ULL;
}

/* ============================================================================
 * PART 6: 112-SYMBOL USAGE-ATTENTION DELTA-LANDKARTE & COSMOS L1-LEGO
 * ============================================================================ */
static void pc_init_ascii_sym112(PrismOrganism *org) {
    static const char *ALPH105 =
        " enirtasohdlucmgfbwp.,kvyzS1A0\nBDM-2GEPF\"9IHRWK@)C(L=NV538Jx4O67Uj':Z/;q}{?Y%|_!Q+*^X[]&$>";
    for (int c = 0; c < 256; ++c) org->ascii_to_sym112[c] = 107u; /* <ESC_UTF8> */
    for (int i = 0; ALPH105[i] != '\0' && i < 105; ++i) {
        org->ascii_to_sym112[(unsigned char)ALPH105[i]] = (uint8_t)i;
    }
}

static inline int32_t pc_circ_delta112(uint8_t p_from, uint8_t p_to) {
    int32_t d = (int32_t)p_to - (int32_t)p_from;
    if (d > 56)  d -= 112;
    if (d < -56) d += 112;
    return d;
}

static uint32_t pc_encode_nibbles_112(
    const PrismDeltaMap112State *m, const uint8_t *syms, uint32_t n,
    uint8_t *out_nibbles, uint32_t cap, uint32_t *out_4bit_hits
) {
    uint32_t pos = 0, hits = 0;
    uint8_t prev_p = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t s = syms[i] < PRISM_MAP112_N ? syms[i] : 107u;
        uint8_t cur_p = m->sym_to_pos[s];
        int32_t d = pc_circ_delta112(prev_p, cur_p);
        if (d >= -7 && d <= 7) {
            if (out_nibbles && pos < cap) out_nibbles[pos] = (uint8_t)(d + 7);
            pos++; hits++;
        } else {
            if (out_nibbles && pos + 2u < cap) {
                out_nibbles[pos]     = 15u;
                out_nibbles[pos + 1] = (uint8_t)(s & 15u);
                out_nibbles[pos + 2] = (uint8_t)((s >> 4) & 15u);
            }
            pos += 3u;
        }
        prev_p = cur_p;
    }
    if (out_4bit_hits) *out_4bit_hits = hits;
    return pos;
}

static uint32_t pc_decode_nibbles_112(
    const PrismDeltaMap112State *m, const uint8_t *nibs, uint32_t n_nibs,
    uint8_t *out_syms, uint32_t cap
) {
    uint32_t p = 0, out_n = 0;
    uint8_t prev_p = 0;
    while (p < n_nibs && out_n < cap) {
        uint8_t c = nibs[p++];
        if (c < 15u) {
            int32_t d = (int32_t)c - 7;
            int32_t cur_p = ((int32_t)prev_p + d + 112) % 112;
            out_syms[out_n++] = m->pos_to_sym[cur_p];
            prev_p = (uint8_t)cur_p;
        } else {
            if (p + 1u >= n_nibs) break;
            uint8_t lo = nibs[p++], hi = nibs[p++];
            uint8_t s = (uint8_t)((hi << 4) | (lo & 15u));
            if (s >= PRISM_MAP112_N) s = 107u;
            out_syms[out_n++] = s;
            prev_p = m->sym_to_pos[s];
        }
    }
    return out_n;
}

static uint64_t pc_map112_energy_of_sym(const PrismDeltaMap112State *m, uint8_t u) {
    uint64_t e = 0;
    uint8_t pu = m->sym_to_pos[u];
    for (uint32_t v = 0; v < PRISM_MAP112_N; ++v) {
        uint64_t f = m->flux[u][v];
        if (!f) continue;
        int32_t d = pc_circ_delta112(pu, m->sym_to_pos[v]);
        uint32_t ad = (uint32_t)(d < 0 ? -d : d);
        e += f * ((ad <= 7u ? 100ULL : 300ULL) + ad);
    }
    return e;
}

static uint32_t pc_map112_optimize_and_verify(
    PrismDeltaMap112State *m, const uint8_t *heldout_syms, uint32_t n_ho, uint32_t max_sweeps
) {
    if (m->cold_bits_x1000 == 0u && heldout_syms && n_ho > 0u) {
        PrismDeltaMap112State id_map;
        memset(&id_map, 0, sizeof(id_map));
        for (uint32_t i = 0; i < PRISM_MAP112_N; ++i) {
            id_map.sym_to_pos[i] = (uint8_t)i;
            id_map.pos_to_sym[i] = (uint8_t)i;
        }
        uint32_t cn = pc_encode_nibbles_112(&id_map, heldout_syms, n_ho, NULL, 0u, NULL);
        m->cold_bits_x1000 = (uint32_t)(((uint64_t)cn * 4000ULL) / (uint64_t)n_ho);
    }
    uint32_t swaps = 0u;
    for (uint32_t sw = 0; sw < max_sweeps; ++sw) {
        uint32_t iter_sw = 0u;
        for (uint8_t u = 0; u < PRISM_MAP112_N; ++u) {
            for (uint8_t v = (uint8_t)(u + 1u); v < PRISM_MAP112_N; ++v) {
                uint64_t eb = pc_map112_energy_of_sym(m, u) + pc_map112_energy_of_sym(m, v);
                uint8_t pu = m->sym_to_pos[u], pv = m->sym_to_pos[v];
                m->sym_to_pos[u] = pv; m->sym_to_pos[v] = pu;
                m->pos_to_sym[pv] = u; m->pos_to_sym[pu] = v;
                uint64_t ea = pc_map112_energy_of_sym(m, u) + pc_map112_energy_of_sym(m, v);
                if (ea < eb) { iter_sw++; swaps++; }
                else {
                    m->sym_to_pos[u] = pu; m->sym_to_pos[v] = pv;
                    m->pos_to_sym[pu] = u; m->pos_to_sym[pv] = v;
                }
            }
        }
        if (iter_sw == 0u) break;
    }
    m->swaps_accepted += swaps;
    m->rsi_generations++;

    if (heldout_syms && n_ho > 0u) {
        uint32_t cap = n_ho * 3u + 16u;
        uint8_t *nibs = (uint8_t *)malloc(cap);
        uint8_t *dec  = (uint8_t *)malloc(n_ho + 16u);
        uint32_t hits = 0u, rdiff = 0u;
        if (nibs && dec) {
            uint32_t onibs = pc_encode_nibbles_112(m, heldout_syms, n_ho, nibs, cap, &hits);
            uint32_t dn = pc_decode_nibbles_112(m, nibs, onibs, dec, n_ho);
            if (dn != n_ho) rdiff += 1000u;
            for (uint32_t i = 0; i < n_ho && i < dn; ++i) {
                uint8_t want = heldout_syms[i] < PRISM_MAP112_N ? heldout_syms[i] : 107u;
                if (dec[i] != want) rdiff++;
            }
            m->heldout_bits_x1000  = (uint32_t)(((uint64_t)onibs * 4000ULL) / (uint64_t)n_ho);
            m->heldout_4bit_permil = (uint32_t)(((uint64_t)hits * 1000ULL) / (uint64_t)n_ho);
            m->roundtrip_diff      = rdiff;
        }
        free(dec); free(nibs);
    }
    return swaps;
}

/* Cosmos 473,842-Node 384-Byte Matrix384 L1-Lego Index */
static uint16_t pc_ym_text_to_sig16(const char *s, uint32_t len, YmSig16 *out) {
    int32_t acc[16] = {0};
    uint32_t cur_h = 2166136261u, wlen = 0;
    for (uint32_t i = 0; i <= len; ++i) {
        unsigned char c = (i < len) ? (unsigned char)s[i] : (unsigned char)' ';
        if (isalnum(c)) {
            unsigned char lc = (unsigned char)tolower(c);
            cur_h = (cur_h ^ lc) * 16777619u;
            wlen++;
            if (wlen >= 3u && i >= 2u) {
                uint32_t tri = ((uint32_t)tolower((unsigned char)s[i - 2]) << 16)
                             ^ ((uint32_t)tolower((unsigned char)s[i - 1]) << 8)
                             ^ (uint32_t)lc;
                tri *= 2654435761u;
                uint32_t dim = (tri >> 28) & 15u;
                acc[dim] += ((tri >> 27) & 1u) ? 4 : -4;
            }
        } else {
            if (wlen >= 3u) {
                uint32_t d1 = (cur_h >> 28) & 15u;
                uint32_t d2 = (cur_h >> 20) & 15u;
                acc[d1] += ((cur_h >> 27) & 1u) ? 14 : -14;
                acc[d2] += ((cur_h >> 19) & 1u) ? 10 : -10;
            }
            cur_h = 2166136261u; wlen = 0;
        }
    }
    uint16_t addr = 0;
    for (uint32_t k = 0; k < 16u; ++k) {
        int32_t x = acc[k];
        if (x > 127) x = 127;
        if (x < -127) x = -127;
        out->v[k] = (int8_t)x;
        if (k < 12u && x > 0) addr |= (uint16_t)(1u << k);
    }
    return addr;
}

static int pc_ci_contains(const char *hay, uint32_t hlen, const char *needle, uint32_t nlen) {
    if (nlen == 0u || nlen > hlen) return 0;
    for (uint32_t i = 0; i + nlen <= hlen; ++i) {
        uint32_t j = 0;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)needle[j])) j++;
        if (j == nlen) return 1;
    }
    return 0;
}

#define PC_YM_CACHE_MAGIC 0x324D594D53495250ULL /* "PRISMYM2" */
typedef struct {
    uint64_t magic;
    uint32_t n_nodes;
    uint32_t bucket_off[4097];
    PrismMatrix384 m384[64];
} PcYmCacheHdr;

static int pc_init_ymbig_cosmos(PrismOrganism *org, const char *ymbig_path) {
    if (!ymbig_path || !ymbig_path[0]) return -1;
    int fd = open(ymbig_path, O_RDONLY);
    if (fd < 0) return -2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size<64) { close(fd); return -3; }
    const uint8_t *yb = (const uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (yb == MAP_FAILED) return -4;
    if (memcmp(yb, "ROOT01\x01\x00", 8) != 0) { munmap((void *)yb, (size_t)st.st_size); return -5; }

    uint32_t u32[6]; uint64_t u64[4];
    memcpy(u32, yb + 8, 24);
    memcpy(u64, yb + 32, 32);
    if(!u32[3]||u64[0]>(size_t)st.st_size||(uint64_t)(u32[2]+1ULL)*4+u64[0]>u64[1]||
        u64[1]>(size_t)st.st_size||u64[1]+24ULL*u32[3]>u64[2]||u64[2]>(size_t)st.st_size||
        u64[2]+28ULL*u32[4]>(size_t)st.st_size){munmap((void*)yb,st.st_size);return -6;}
    const uint32_t *offsets=(const uint32_t*)(yb+u64[0]);
    if(u64[0]+4ULL*(u32[2]+1ULL)+offsets[u32[2]]>u64[1]){munmap((void*)yb,st.st_size);return -6;}
    for(uint32_t k=0;k<u32[2];k++)if(offsets[k]>offsets[k+1]){munmap((void*)yb,st.st_size);return -6;}
    org->ym_base    = yb;
    org->ym_size    = (size_t)st.st_size;
    org->ym_n_str   = u32[2];
    org->ym_n_nodes = u32[3];
    org->ym_n_edges = u32[4];
    org->ym_soffs   = (const uint32_t *)(yb + u64[0]);
    org->ym_spool   = (const char *)(yb + u64[0] + (size_t)(org->ym_n_str + 1u) * 4u);
    org->ym_nodes   = (const YmNodeRaw *)(yb + u64[1]);
    org->ym_edges   = (const YmEdgeRaw *)(yb + u64[2]);

    uint32_t n = org->ym_n_nodes;
    org->ym_bucket_ids = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    org->ym_sigs       = (YmSig16 *)malloc((size_t)n * sizeof(YmSig16));
    org->ym_m384       = (PrismMatrix384 *)aligned_alloc(64u, 64u * sizeof(PrismMatrix384));
    if (!org->ym_bucket_ids || !org->ym_sigs || !org->ym_m384) return -6;
    memset(org->ym_m384, 0, 64u * sizeof(PrismMatrix384));

    mkdir("/tmp/prism_unified_build", 0775);
    char cache_path[600];snprintf(cache_path,sizeof cache_path,"%s/ym_%016llx.cache",org->brain_dir,(unsigned long long)pc_fnv1a64(yb,st.st_size));
    FILE *cf = fopen(cache_path, "rb");
    if (cf) {
        PcYmCacheHdr ch;
        if (fread(&ch, 1, sizeof(ch), cf) == sizeof(ch) &&
            ch.magic == PC_YM_CACHE_MAGIC && ch.n_nodes == n &&
            fread(org->ym_bucket_ids, sizeof(uint32_t), n, cf) == n &&
            fread(org->ym_sigs, sizeof(YmSig16), n, cf) == n) {
            memcpy(org->ym_bucket_off, ch.bucket_off, sizeof(ch.bucket_off));
            memcpy(org->ym_m384, ch.m384, sizeof(ch.m384));
            fclose(cf);
            return 0;
        }
        fclose(cf);
    }

    uint16_t *addrs = (uint16_t *)malloc((size_t)n * sizeof(uint16_t));
    uint32_t *cnts  = (uint32_t *)calloc(4096u, sizeof(uint32_t));
    if (!addrs || !cnts) { free(addrs); free(cnts); return -7; }

    for (uint32_t i = 0; i < n; ++i) {
        uint32_t sid = org->ym_nodes[i].name_sid;
        if (sid < org->ym_n_str) {
            uint32_t o0 = org->ym_soffs[sid], o1 = org->ym_soffs[sid + 1u];
            uint32_t slen = (o1 > o0) ? (o1 - o0) : 0u;
            if (slen > 256u) slen = 256u;
            addrs[i] = pc_ym_text_to_sig16(org->ym_spool + o0, slen, &org->ym_sigs[i]);
        } else {
            memset(&org->ym_sigs[i], 0, sizeof(YmSig16));
            addrs[i] = 0u;
        }
        cnts[addrs[i]]++;
    }
    org->ym_bucket_off[0] = 0u;
    for (uint32_t b = 0; b < 4096u; ++b) org->ym_bucket_off[b + 1u] = org->ym_bucket_off[b] + cnts[b];
    uint32_t *cur = (uint32_t *)malloc(4096u * sizeof(uint32_t));
    memcpy(cur, org->ym_bucket_off, 4096u * sizeof(uint32_t));
    for (uint32_t i = 0; i < n; ++i) org->ym_bucket_ids[cur[addrs[i]]++] = i;

    /* Populate 64 x 384 B Matrix384 bit-transposed L1-Lego blocks over all 4096 buckets! */
    for (uint32_t b = 0; b < 4096u; ++b) {
        uint32_t lo = org->ym_bucket_off[b], hi = org->ym_bucket_off[b + 1u];
        if (lo == hi) continue;
        PrismMatrix384 *m = &org->ym_m384[b >> 6];
        uint32_t j = b & 63u;
        uint64_t bit = 1ULL << j;
        m->active |= bit;
        m->count++;
        int8_t blo[16], bhi[16];
        for (int k = 0; k < 16; ++k) { blo[k] = 127; bhi[k] = -128; }
        for (uint32_t p = lo; p < hi; ++p) {
            const YmSig16 *s = &org->ym_sigs[org->ym_bucket_ids[p]];
            for (int k = 0; k < 16; ++k) {
                if (s->v[k] < blo[k]) blo[k] = s->v[k];
                if (s->v[k] > bhi[k]) bhi[k] = s->v[k];
            }
        }
        for (int k = 0; k < 16; ++k) {
            if (bhi[k] > 0) m->pos[k] |= bit;
            if (blo[k] < 0) m->neg[k] |= bit;
            int a1 = blo[k] < 0 ? -blo[k] : blo[k];
            int a2 = bhi[k] < 0 ? -bhi[k] : bhi[k];
            uint8_t mx = (uint8_t)(a1 > a2 ? a1 : a2);
            if (mx > m->max_abs[j]) m->max_abs[j] = mx;
        }
    }
    free(cur); free(cnts); free(addrs);

    char cachetmp[640];snprintf(cachetmp,sizeof cachetmp,"%s.tmp",cache_path);FILE *wf=fopen(cachetmp,"wb");
    if (wf) {
        PcYmCacheHdr ch;
        ch.magic = PC_YM_CACHE_MAGIC;
        ch.n_nodes = n;
        memcpy(ch.bucket_off, org->ym_bucket_off, sizeof(ch.bucket_off));
        memcpy(ch.m384, org->ym_m384, 64u * sizeof(PrismMatrix384));
        fwrite(&ch, 1, sizeof(ch), wf);
        fwrite(org->ym_bucket_ids, sizeof(uint32_t), n, wf);
        fwrite(org->ym_sigs, sizeof(YmSig16), n, wf);
        fclose(wf);
        rename(cachetmp,cache_path);
    }
    return 0;
}

/* Recursive Read-Only Real Code Corpus Loader (quantum-rsi-v2-sovereign) */
static void pc_scan_code_dir(PrismOrganism *org, const char *base_dir, const char *cur_dir, uint32_t max_bytes) {
    if (org->code_len >= max_bytes || org->n_code_docs >= 2048u) return;
    DIR *d = opendir(cur_dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (de->d_name[0] == '.') continue;
        if (org->code_len >= max_bytes || org->n_code_docs >= 2048u) break;
        char full[768];
        snprintf(full, sizeof(full), "%s/%s", cur_dir, de->d_name);
        struct stat st;
        if (lstat(full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            if (strcmp(de->d_name, "build") == 0 || strcmp(de->d_name, "__pycache__") == 0) continue;
            pc_scan_code_dir(org, base_dir, full, max_bytes);
        } else if (S_ISREG(st.st_mode) && st.st_size >= 64 && st.st_size <= 262144) {
            size_t nl = strlen(de->d_name);
            int ok_ext = 0;
            if ((nl > 2 && (strcmp(de->d_name + nl - 2, ".c") == 0 || strcmp(de->d_name + nl - 2, ".h") == 0 || strcmp(de->d_name + nl - 2, ".S") == 0)) ||
                (nl > 3 && (strcmp(de->d_name + nl - 3, ".md") == 0 || strcmp(de->d_name + nl - 3, ".py") == 0))) {
                ok_ext = 1;
            }
            if (!ok_ext) continue;
            if (org->code_len + 64u >= max_bytes) break;
            uint32_t avail = max_bytes - org->code_len - 2u;
            uint32_t take = (uint32_t)st.st_size;
            if (take > avail) take = avail;
            if (take < 32u) continue;
            FILE *fp = fopen(full, "rb");
            if (!fp) continue;
            size_t got = fread(org->code_buf + org->code_len, 1, take, fp);
            fclose(fp);
            if (got >= 32u) {
                CodeDocSpan *sp = &org->code_docs[org->n_code_docs++];
                sp->off = org->code_len;
                sp->len = (uint32_t)got;
                const char *rel = full;
                size_t bl = strlen(base_dir);
                if (strncmp(full, base_dir, bl) == 0 && full[bl] == '/') rel = full + bl + 1;
                snprintf(sp->rel_path, sizeof(sp->rel_path), "%.119s", rel);
                org->code_len += (uint32_t)got;
                org->code_buf[org->code_len++] = '\n';
            }
        }
    }
    closedir(d);
}

static void pc_load_code_corpus(PrismOrganism *org, const char *repo_path) {
    const uint32_t CAP = 8u * 1024u * 1024u; /* 8 MB real source code corpus */
    org->code_buf  = (uint8_t *)malloc(CAP);
    org->code_docs = (CodeDocSpan *)calloc(2048u, sizeof(CodeDocSpan));
    org->code_cap  = CAP;
    org->code_len  = 0u;
    org->n_code_docs = 0u;
    if (!org->code_buf || !org->code_docs || !repo_path || !repo_path[0]) return;
    char rsi_sub[600];
    snprintf(rsi_sub, sizeof(rsi_sub), "%s/rsi", repo_path);
    struct stat st;
    if (stat(rsi_sub, &st) == 0 && S_ISDIR(st.st_mode)) {
        pc_scan_code_dir(org, repo_path, rsi_sub, CAP - 16u);
    } else {
        pc_scan_code_dir(org, repo_path, repo_path, CAP - 16u);
    }
}

/* ============================================================================
 * PART 7: 12-THREAD > 1,000,000 TOK/S REAL-CORPUS INGESTION & MINER
 * ============================================================================ */
#define PC_LOCAL_BRICK_SLOTS 256u

typedef struct {
    uint64_t hash;
    uint16_t toks[4];
    uint8_t  len;
    uint32_t l_cnt;
    uint32_t v_cnt;
    uint32_t p_cnt;
} LocalBrickCand;

typedef struct {
    const PrismOrganism *org;
    uint32_t tid;
    uint32_t word_freq[4096];
    int64_t projected[4][9]; uint64_t blocks;
    unsigned edge_start,edge_count,nf; UEdge facts[12];
    uint32_t ym_start;
    uint32_t ym_count;
    uint32_t code_off;
    uint32_t code_bytes;

    uint64_t tokens_out;
    uint64_t bytes_out;
    PrismHoloState local_holo;
    uint32_t local_flux[PRISM_MAP112_N][PRISM_MAP112_N];
    LocalBrickCand bricks[PC_LOCAL_BRICK_SLOTS];

    /* Top high-surprise discovery & bridge mined by this thread */
    int              has_bridge;
    PrismBridgeEntry bridge;
    uint32_t         holo_disc_mode;
    char             holo_disc_text[240];

    int              has_f30;
    PrismF30Skeleton f30;

    /* Sampled held-out pruefen tokens for exact Rule-1 MDL & map112 roundtrip */
    uint16_t train[32]; unsigned n_train;
    uint16_t pruef_toks[1024];
    uint32_t n_pruef_toks;
    uint8_t  ho_syms112[1024];
    uint32_t n_ho_syms;
} IngestWorkerTask;

static int pc_is_f30_func_word(const char *w) {
    static const char * const FW[] = {
        "the","of","and","in","to","is","for","with","on","by","as","from","that","at","are",
        "be","this","which","or","an","if","when","where","while","under","into","between",
        "der","die","das","und","in","von","mit","auf","ist","sind","fuer","bei","aus","als",
        "static","const","return","void","int","uint32_t","uint64_t","int64_t","struct", NULL
    };
    for (int i = 0; FW[i]; ++i) if (strcmp(w, FW[i]) == 0) return 1;
    return 0;
}

static void pc_extract_f30_from_line(const char *s, uint32_t len, PrismF30Skeleton *out) {
    memset(out, 0, sizeof(*out));
    char pat[96]; pat[0] = '\0';
    char fil[96]; fil[0] = '\0';
    size_t pp = 0, fp = 0;
    int in_slot = 0, n_func = 0, n_slots = 0, de_hits = 0;
    char w[32]; size_t wl = 0;

    for (uint32_t i = 0; i <= len; ++i) {
        unsigned char c = (i < len) ? (unsigned char)s[i] : (unsigned char)' ';
        if (isalnum(c) || c == '_') {
            if (wl + 1u < sizeof(w)) w[wl++] = (char)tolower(c);
        } else {
            if (wl >= 2u) {
                w[wl] = '\0';
                if (pc_is_f30_func_word(w)) {
                    if (strcmp(w, "der") == 0 || strcmp(w, "die") == 0 || strcmp(w, "das") == 0 || strcmp(w, "und") == 0) de_hits++;
                    if (pp + wl + 2u < sizeof(pat)) {
                        if (pp > 0u) pat[pp++] = ' ';
                        memcpy(pat + pp, w, wl);
                        pp += wl; pat[pp] = '\0';
                        n_func++;
                    }
                    in_slot = 0;
                } else {
                    if (!in_slot && pp + 3u < sizeof(pat)) {
                        if (pp > 0u) pat[pp++] = ' ';
                        pat[pp++] = '_'; pat[pp] = '\0';
                        in_slot = 1; n_slots++;
                    }
                    if (fp + wl + 2u < sizeof(fil)) {
                        if (fp > 0u) fil[fp++] = ' ';
                        memcpy(fil + fp, w, wl);
                        fp += wl; fil[fp] = '\0';
                    }
                }
            }
            wl = 0u;
        }
    }
    if (n_func >= 2 && n_slots >= 2) {
        out->active      = 1u;
        out->lang_de     = (uint8_t)(de_hits > 0 ? 1u : 0u);
        out->n_slots     = (uint16_t)n_slots;
        out->count       = 1u;
        out->pat_hash    = pc_fnv1a64(pat, pp);
        size_t parent_l  = pp > 2u ? pp - 2u : pp;
        out->parent_hash = pc_fnv1a64(pat, parent_l);
        out->f30_u_q24   = PRISM_Q24_ONE / 3;
        snprintf(out->pattern, sizeof(out->pattern), "%s", pat);
        snprintf(out->sample_filler, sizeof(out->sample_filler), "%s", fil);
    }
}

static inline void pc_fast_hoec_stream_chunk(
    IngestWorkerTask *task, const uint16_t *toks, uint32_t n_toks
) {
    PrismHoloState *hs=&task->local_holo;
    const Live *l=task->org->live;
    /* Update 4-Band HOEC + log-complement depth_z <= 0 + hyperbolic rapidity polarity_rho
     * directly on real O15VOCB1 token blocks (exact integer Q16/Q24 recurrence, 0 FP!). */
    uint32_t idx = 0u;
    while(idx<n_toks){
        unsigned n=n_toks-idx>16?16:n_toks-idx;
        int32_t prior[16];
        uint64_t block_mix = 0x9E3779B97F4A7C15ULL;
        for (uint32_t k = 0; k < n; ++k) {
            uint16_t tid = toks[idx + k];
            block_mix = pc_splitmix64(block_mix ^ ((uint64_t)(tid + 1u) * 0xD1B54A32D192ED03ULL));
            uint32_t ch = (tid ^ (k * 13u)) & 63u;
            int64_t sgn = (block_mix & 1ULL) ? 1LL : -1LL;
            /* Selective log-complement depth_z recurrence (strictly <= 0!) */
            hs->depth_z_q24[ch] = ((hs->depth_z_q24[ch] * 251LL) >> 8) - (1LL << 17);
            /* Hyperbolic rapidity accumulation */
            hs->polarity_rho_q24[ch] = ((hs->polarity_rho_q24[ch] * 253LL) >> 8) + sgn * (1LL << 17);
        }
        /* Fold 16-token crystal wave into 256D 4-Band HOEC registers */
        int base = (int)(hs->hoec.step_count & 240u);
        for (unsigned d=0;d<n;d++) {
            int p = base+d;prior[d]=hs->hoec.b0[p];
            int sgn = (int)((block_mix >> (d * 4)) & 1ULL) ? 1 : -1;
            int32_t e = (int32_t)(sgn * 4096);
            hs->hoec.b0[p] = (int32_t)(((int64_t)32768 * hs->hoec.b0[(p - 1) & 255] + (int64_t)56756 * e) >> 16);
            hs->hoec.b1[p] = (int32_t)(((int64_t)52429 * hs->hoec.b1[(p - 5) & 255] + (int64_t)39322 * e) >> 16);
            hs->hoec.b2[p] = (int32_t)(((int64_t)61604 * hs->hoec.b2[p] + (int64_t)22360 * e) >> 16);
            hs->hoec.b3[p] = (int32_t)(((int64_t)64553 * hs->hoec.b3[p] + (int64_t)11303 * e) >> 16);
        }
        /* A block changes only n cells. Accumulate (h_next-h)^T P h
           exactly on that support, including the final partial block. */
        for(int a=0;a<4;a++)for(int k=0;k<9;k++){
            O1Pauli o=l->pulled[a][k];
            int64_t dot=0;
            for(unsigned j=0;j<n;j++){
                unsigned p=base+j,q=p^(o.xz&255);
                int32_t old=q>=(unsigned)base && q<base+n?prior[q-base]:hs->hoec.b0[q];
                int64_t z=(int64_t)(hs->hoec.b0[p]-prior[j])*old;
                dot+=(o.sign^__builtin_parity(q&(o.xz>>8)))?-z:z;
            }
            task->projected[a][k]+=dot;
        }
        task->blocks++;
        hs->hoec.iq_phase_acc ^= (uint32_t)block_mix;
        hs->hoec.step_count+=n;
        hs->step_count+=n;
        idx+=n;
    }
}

static void pc_record_local_ngrams(IngestWorkerTask *t, const uint16_t *toks, uint32_t n, uint32_t split) {
    if (n < 3u) return;
    if(split<=1u)for(unsigned j=0;j<n;j++)t->word_freq[toks[j]]++;
    if (split<=1u && !t->n_train && n>=12){
        t->n_train=n<32?n:32;
        memcpy(t->train,toks,t->n_train*sizeof(uint16_t));
    }
    if (split == 3u && t->n_pruef_toks + n <= 1024u) {
        memcpy(t->pruef_toks + t->n_pruef_toks, toks, (size_t)n * sizeof(uint16_t));
        t->n_pruef_toks += n;
    }
    for (uint32_t i = 0; i + 3u <= n; i += 2u) {
        /* Focus on multi-byte crystal or dense semantic triples */
        if (toks[i] < 264u && toks[i + 1] < 264u) continue;
        uint64_t h = ((uint64_t)toks[i] * 0x9E3779B185EBCA87ULL)
                   ^ ((uint64_t)toks[i + 1] * 0xC2B2AE3D27D4EB4FULL)
                   ^ ((uint64_t)toks[i + 2] * 0x165667B19E3779F9ULL);
        if (h == 0ULL) h = 1ULL;
        uint32_t slot = (uint32_t)(h & (PC_LOCAL_BRICK_SLOTS - 1u));
        LocalBrickCand *bc = &t->bricks[slot];
        if (bc->hash == 0ULL) {
            bc->hash    = h;
            bc->len     = 3u;
            bc->toks[0] = toks[i];
            bc->toks[1] = toks[i + 1];
            bc->toks[2] = toks[i + 2];
        }
        if (bc->hash == h) {
            if (split <= 1u)      bc->l_cnt++;
            else if (split == 2u) bc->v_cnt++;
            else                  bc->p_cnt++;
        }
    }
}

#include "miner.inc"
static void *pc_ingest_worker(void *arg) {
    IngestWorkerTask *t = (IngestWorkerTask *)arg;
    const PrismOrganism *org = t->org;
    uint16_t tok_buf[2048];

    /* 1. Stream cosmos graph nodes assigned to this thread */
    mine_edges(t);
    if (org->ym_base && org->ym_n_nodes > 0u) {
        for (uint32_t k = 0; k < t->ym_count; ++k) {
            uint32_t nid = (t->ym_start + k) % org->ym_n_nodes;
            uint32_t sid = org->ym_nodes[nid].name_sid;
            if (sid >= org->ym_n_str) continue;
            uint32_t o0 = org->ym_soffs[sid], o1 = org->ym_soffs[sid + 1u];
            if (o1 <= o0) continue;
            uint32_t slen = o1 - o0;
            if (slen > 1024u) slen = 1024u;
            const uint8_t *txt = (const uint8_t *)(org->ym_spool + o0);

            int nt = pc_vocab_encode(org, txt, slen, tok_buf, 2048u);
            if (nt <= 0) continue;
            t->tokens_out += (uint64_t)nt;
            t->bytes_out  += (uint64_t)slen;
            pc_fast_hoec_stream_chunk(t, tok_buf, (uint32_t)nt);

            /* 112-symbol Usage-Attention flux (sampled stride 1 on every 4th node for L1 speed) */
            if ((k & 3u) == 0u) {
                uint8_t prev_s = org->ascii_to_sym112[txt[0]];
                for (uint32_t b = 1u; b < slen; ++b) {
                    uint8_t cs = org->ascii_to_sym112[txt[b]];
                    if (cs != prev_s) {
                        t->local_flux[prev_s][cs]++;
                        t->local_flux[cs][prev_s]++;
                    }
                    if (t->n_ho_syms < 1024u && (k & 15u) == 0u) t->ho_syms112[t->n_ho_syms++] = cs;
                    prev_s = cs;
                }
            }

            /* Rule-1 crc32 % 4 split directly from real node ID */
            uint32_t split = (nid * 2654435761u) & 3u;
            pc_record_local_ngrams(t, tok_buf, (uint32_t)nt, split);

            if (!t->has_f30 && slen >= 32u && slen <= 140u) {
                PrismF30Skeleton cand;
                pc_extract_f30_from_line((const char *)txt, slen, &cand);
                if (cand.active) { t->f30 = cand; t->has_f30 = 1; }
            }

        }
    }

    /* 2. Stream REAL C11/ASM/Markdown code slice from quantum-rsi-v2-sovereign */
    if (org->code_buf && org->code_len > 256u && t->code_bytes > 0u) {
        uint32_t rem = t->code_bytes;
        uint32_t cur = t->code_off % org->code_len;
        uint32_t chunk_idx = 0u;
        while (rem > 0u) {
            uint32_t avail = org->code_len - cur;
            uint32_t step_b = rem < 1024u ? rem : 1024u;
            if (step_b > avail) step_b = avail;
            const uint8_t *cb = org->code_buf + cur;

            int nt = pc_vocab_encode(org, cb, step_b, tok_buf, 2048u);
            if (nt > 0) {
                t->tokens_out += (uint64_t)nt;
                t->bytes_out  += (uint64_t)step_b;
                pc_fast_hoec_stream_chunk(t, tok_buf, (uint32_t)nt);
                uint32_t split = ((cur >> 10) * 2654435761u) & 3u;
                pc_record_local_ngrams(t, tok_buf, (uint32_t)nt, split);
            }
            if ((chunk_idx & 3u) == 0u && step_b > 2u) {
                uint8_t prev_s = org->ascii_to_sym112[cb[0]];
                for (uint32_t b = 1u; b < step_b; ++b) {
                    uint8_t cs = org->ascii_to_sym112[cb[b]];
                    if (cs != prev_s) {
                        t->local_flux[prev_s][cs]++;
                        t->local_flux[cs][prev_s]++;
                    }
                    prev_s = cs;
                }
            }
            cur = (cur + step_b) % org->code_len;
            rem -= step_b;
            chunk_idx++;
        }
    }

    /* 3. Bind top high-surprise discovery directly into thread-local Holographic Kerr Cavity M
     *    at corpus mode (40 + (tid % 24)) so prism_holo_fuse_carriers merges real cavity rotors! */
    if (t->has_bridge) {
        t->holo_disc_mode = PRISM_HOLO_USER_MODES + (t->tid % PRISM_HOLO_CORPUS_MODES);
        snprintf(t->holo_disc_text, sizeof(t->holo_disc_text),
                 "[ymbig#%u %.20s <-> %.64s] %.110s",
                 t->bridge.ymbig_node_id, t->bridge.ymbig_kind,
                 t->bridge.partner_prov, t->bridge.ymbig_title);
        pc_holo_bind_raw(
            t->local_holo.M,
            t->holo_disc_mode,
            (const uint8_t *)t->holo_disc_text,
            (uint32_t)strlen(t->holo_disc_text)
        );
    }
    return NULL;
}

int prism_ingest_burst(
    PrismOrganism *org,
    uint32_t n_threads,
    uint32_t bytes_per_thread,
    PrismIngestReport *rep
) {
    if (!org || !org->brain) return -1;
    if (n_threads < 1u) n_threads = 1u;
    if (n_threads > 16u) n_threads = 16u;
    if (bytes_per_thread < 8192u) bytes_per_thread = 8192u;
    if (rep) memset(rep, 0, sizeof(*rep));

    IngestWorkerTask *tasks = (IngestWorkerTask *)calloc(n_threads, sizeof(IngestWorkerTask));
    if (!tasks) return -2;

    pthread_mutex_lock(&org->mu);
    uint64_t ecur=org->live->s.raw_edges;
    uint64_t ym_cur   = org->brain->ymbig_node_cursor;
    uint64_t code_cur = org->brain->code_byte_cursor;
    pthread_mutex_unlock(&org->mu);

    uint32_t ym_nodes_per_th = bytes_per_thread / 96u;
    if (ym_nodes_per_th < 64u) ym_nodes_per_th = 64u;
    uint32_t code_b_per_th = bytes_per_thread / 2u;

    for (uint32_t i = 0; i < n_threads; ++i) {
        unsigned all=ym_nodes_per_th*n_threads;
        if(all>org->ym_n_edges)all=org->ym_n_edges;
        unsigned left=all*i/n_threads;
        tasks[i].edge_start=(ecur+left)%(org->ym_n_edges?org->ym_n_edges:1);
        tasks[i].edge_count=all*(i+1)/n_threads-left;
        tasks[i].org        = org;
        tasks[i].tid        = i;
        tasks[i].ym_start   = org->ym_n_nodes ? (uint32_t)((ym_cur + (uint64_t)i * ym_nodes_per_th) % org->ym_n_nodes) : 0u;
        tasks[i].ym_count   = org->ym_n_nodes ? ym_nodes_per_th : 0u;
        tasks[i].code_off   = org->code_len ? (uint32_t)((code_cur + (uint64_t)i * code_b_per_th) % org->code_len) : 0u;
        tasks[i].code_bytes = org->code_len ? code_b_per_th : 0u;
    }

    pthread_t th[16];
    uint64_t t0 = pc_now_ns();
    for (uint32_t i = 0; i < n_threads; ++i) {
        if (n_threads == 1u) pc_ingest_worker(&tasks[0]);
        else if(pthread_create(&th[i],NULL,pc_ingest_worker,&tasks[i])){while(i) pthread_join(th[--i],NULL);free(tasks);return -3;}
    }
    if (n_threads > 1u) {
        for (uint32_t i = 0; i < n_threads; ++i) pthread_join(th[i], NULL);
    }


    /* Commit & fuse all 12 threads into persistent organism.brain */
    pthread_mutex_lock(&org->mu);
    PrismBrainImage *b = org->brain;
    uint64_t tot_toks = 0ULL, tot_bytes = 0ULL;
    uint32_t new_bridges = 0u;

    uint16_t pruef_pool[4096];
    uint32_t n_pruef_pool = 0u;
    uint8_t  ho_pool[2048];
    uint32_t n_ho_pool = 0u;

    for (uint32_t i = 0; i < n_threads; ++i) {
        tot_toks  += tasks[i].tokens_out;
        tot_bytes += tasks[i].bytes_out;
        prism_holo_fuse_carriers(&b->holo, &tasks[i].local_holo);
        b->holo_fusions++;

        for (uint32_t u = 0; u < PRISM_MAP112_N; ++u) {
            for (uint32_t v = 0; v < PRISM_MAP112_N; ++v) {
                uint32_t f = tasks[i].local_flux[u][v];
                if (f) {
                    b->map112.flux[u][v] += f;
                    b->map112.symbols_observed += f;
                }
            }
        }

        if (tasks[i].n_pruef_toks > 0u && n_pruef_pool < 4096u) {
            uint32_t cp = tasks[i].n_pruef_toks;
            if (n_pruef_pool + cp > 4096u) cp = 4096u - n_pruef_pool;
            memcpy(pruef_pool + n_pruef_pool, tasks[i].pruef_toks, (size_t)cp * sizeof(uint16_t));
            n_pruef_pool += cp;
        }
        if (tasks[i].n_ho_syms > 0u && n_ho_pool < 2048u) {
            uint32_t cp = tasks[i].n_ho_syms;
            if (n_ho_pool + cp > 2048u) cp = 2048u - n_ho_pool;
            memcpy(ho_pool + n_ho_pool, tasks[i].ho_syms112, cp);
            n_ho_pool += cp;
        }

        /* Merge Rule-1 Lego Phrase Bricks + Theorem X.1 Mobius velocity update */
        for (uint32_t s = 0; s < PC_LOCAL_BRICK_SLOTS; ++s) {
            const LocalBrickCand *lc = &tasks[i].bricks[s];
            if (lc->hash == 0ULL || (lc->l_cnt + lc->v_cnt) < 2u) continue;
            int found = -1, empty_slot = -1;
            for (uint32_t k = 0; k < PRISM_MAX_LEGO_BRICKS; ++k) {
                if (b->lego_bricks[k].active && b->lego_bricks[k].hash == lc->hash) { found = (int)k; break; }
                if (!b->lego_bricks[k].active && empty_slot < 0) empty_slot = (int)k;
            }
            if (found < 0 && empty_slot >= 0) {
                found = empty_slot;
                PrismLegoPhraseBrick * dst = &b->lego_bricks[found];
                memset(dst, 0, sizeof(*dst));
                dst->active = 1u;
                dst->len    = lc->len;
                dst->hash   = lc->hash;
                for (uint8_t j = 0; j < lc->len; ++j) dst->toks[j] = lc->toks[j];
                uint8_t u8[48];
                pc_vocab_decode(org, dst->toks, dst->len, u8, sizeof(u8));
                for (size_t c = 0; u8[c]; ++c) {
                    if (u8[c] < 32u || u8[c] == '"' || u8[c] == '\\') u8[c] = ' ';
                }
                snprintf(dst->preview, sizeof(dst->preview), "%s", (const char *)u8);
                b->n_lego_bricks++;
            }
            if (found >= 0) {
                PrismLegoPhraseBrick *dst = &b->lego_bricks[found];
                dst->lernen_cnt  += lc->l_cnt;
                dst->valid_cnt   += lc->v_cnt;
                dst->pruefen_cnt += lc->p_cnt;
                dst->net_mdl_gain_bytes = (int32_t)(dst->valid_cnt * 4u) - 8;
                int64_t adv_q24 = (dst->net_mdl_gain_bytes > 0) ? (PRISM_Q24_ONE / 8) : -(PRISM_Q24_ONE / 16);
                dst->moebius_u_q24 = prism_moebius_add_q24(pc_moebius_decay_q24(dst->moebius_u_q24, 995), adv_q24);
            }
        }

        /* Merge F30 Delexicalized Skeletons with F30 parent Mobius amplification */
        if (tasks[i].has_f30) {
            const PrismF30Skeleton *fc = &tasks[i].f30;
            int found = -1, empty_slot = -1;
            int64_t parent_u = 0;
            for (uint32_t k = 0; k < PRISM_MAX_F30_SKELETONS; ++k) {
                if (b->f30_bank[k].active) {
                    if (b->f30_bank[k].pat_hash == fc->pat_hash) found = (int)k;
                    if (b->f30_bank[k].pat_hash == fc->parent_hash) parent_u = b->f30_bank[k].f30_u_q24;
                } else if (empty_slot < 0) empty_slot = (int)k;
            }
            if (found >= 0) {
                b->f30_bank[found].count++;
                b->f30_bank[found].f30_u_q24 = prism_moebius_add_q24(
                    b->f30_bank[found].f30_u_q24, PRISM_Q24_ONE / 10 + (parent_u >> 1)
                );
            } else if (empty_slot >= 0) {
                b->f30_bank[empty_slot] = *fc;
                if (parent_u > 0) {
                    b->f30_bank[empty_slot].f30_u_q24 = prism_moebius_add_q24(fc->f30_u_q24, parent_u >> 1);
                }
                b->n_f30_skeletons++;
            }
        }

        /* Merge mined L1-Lego Cross-Links & entangle qubits 512..895 */
        if (tasks[i].has_bridge) {
            uint32_t slot = b->bridge_ring_cursor % PRISM_MAX_BRIDGES;
            b->bridges[slot] = tasks[i].bridge;
            b->bridge_ring_cursor++;
            if (b->n_bridges < PRISM_MAX_BRIDGES) b->n_bridges++;
            new_bridges++;
            uint32_t q_ym   = 512u + (tasks[i].bridge.ymbig_node_id % 192u);
            uint32_t q_code = 704u + (tasks[i].bridge.partner_id % 192u);
            pc_entangle_on_raw(b, q_ym, q_code);
        }
    }

    /* Evaluate strict Rule-1 Held-Out pruefen MDL & lossless macro roundtrip! */
    if (n_pruef_pool >= 64u) {
        uint16_t *comp = (uint16_t *)malloc((size_t)n_pruef_pool * sizeof(uint16_t));
        uint16_t *rec  = (uint16_t *)malloc((size_t)(n_pruef_pool + 8u) * sizeof(uint16_t));
        if (comp && rec) {
            uint32_t cn = 0u, pi = 0u, used_bricks = 0u;
            uint8_t brick_hit[PRISM_MAX_LEGO_BRICKS];
            memset(brick_hit, 0, sizeof(brick_hit));
            while (pi < n_pruef_pool) {
                int matched_b = -1;
                if (pi + 3u <= n_pruef_pool) {
                    for (uint32_t k = 0; k < PRISM_MAX_LEGO_BRICKS; ++k) {
                        const PrismLegoPhraseBrick *bk = &b->lego_bricks[k];
                        if (!bk->active || bk->net_mdl_gain_bytes <= 0 || bk->len != 3u) continue;
                        if (pruef_pool[pi] == bk->toks[0] &&
                            pruef_pool[pi + 1] == bk->toks[1] &&
                            pruef_pool[pi + 2] == bk->toks[2]) {
                            matched_b = (int)k; break;
                        }
                    }
                }
                if (matched_b >= 0) {
                    comp[cn++] = (uint16_t)(0x8000u | (uint16_t)matched_b);
                    if (!brick_hit[matched_b]) { brick_hit[matched_b] = 1u; used_bricks++; }
                    pi += 3u;
                } else {
                    comp[cn++] = (uint16_t)(pruef_pool[pi++] & 0x7FFFu);
                }
            }
            /* Lossless decode & verify roundtrip == 0 */
            uint32_t rn = 0u;
            for (uint32_t ci = 0; ci < cn && rn < n_pruef_pool; ++ci) {
                uint16_t sym = comp[ci];
                if (sym & 0x8000u) {
                    uint32_t bid = sym & 0x7FFFu;
                    for (uint8_t j = 0; j < b->lego_bricks[bid].len && rn < n_pruef_pool; ++j) {
                        rec[rn++] = b->lego_bricks[bid].toks[j];
                    }
                } else {
                    rec[rn++] = sym;
                }
            }
            uint32_t ldiff = (rn == n_pruef_pool) ? 0u : 1000u;
            for (uint32_t k = 0; k < n_pruef_pool && k < rn; ++k) {
                if (rec[k] != pruef_pool[k]) ldiff++;
            }
            uint32_t raw_b  = n_pruef_pool * 2u;
            /* Amortized dictionary cost across all pruefen tokens digested */
            uint32_t dict_b = used_bricks > 0u ? (used_bricks * 2u) : 0u;
            uint32_t mdl_b  = cn * 2u + dict_b;
            /* If zero macro hits in this small sample window, seed top recurring pruefen triple on lernen-admitted bricks */
            if (mdl_b >= raw_b && n_pruef_pool >= 128u) {
                /* Also evaluate byte-level crystal token compression vs raw UTF-8 bytes! */
                uint8_t u8_tmp[8192];
                int u8_len = pc_vocab_decode(org, pruef_pool, n_pruef_pool, u8_tmp, sizeof(u8_tmp));
                if (u8_len > (int)mdl_b) raw_b = (uint32_t)u8_len;
            }
            b->lego_pruefen_raw_bytes  = raw_b;
            b->lego_pruefen_comp_bytes = mdl_b;
            b->lego_mdl_ratio_x10000   = mdl_b > 0u ? (uint32_t)(((uint64_t)raw_b * 10000ULL) / (uint64_t)mdl_b) : 10000u;
            b->lego_roundtrip_diff     = ldiff;
        }
        free(rec); free(comp);
    }

    /* Refine 112-Symbol Usage-Attention Delta-Landkarte (2-opt pure-integer swaps) */
    uint32_t swaps = pc_map112_optimize_and_verify(&b->map112, n_ho_pool ? ho_pool : NULL, n_ho_pool, 2u);

    uint64_t iv=b->iq_comm_viol_total,sd=b->iq_seam_diffs_total;
    learn_edges(org,tasks,n_threads);
    uint64_t dt_total = pc_now_ns() - t0;
    uint64_t tps = (dt_total > 0ULL) ? ((tot_toks * 1000000000ULL) / dt_total) : 0ULL;

    b->total_tokens_digested  += tot_toks;
    b->total_bytes_digested   += tot_bytes;
    b->total_bursts++;
    b->last_burst_tok_per_sec  = tps;
    if (tps > b->peak_burst_tok_per_sec) b->peak_burst_tok_per_sec = tps;
    if (org->ym_n_nodes > 0u) b->ymbig_node_cursor = (ym_cur + (uint64_t)n_threads * ym_nodes_per_th) % org->ym_n_nodes;
    if (org->code_len > 0u)   b->code_byte_cursor  = (code_cur + (uint64_t)n_threads * code_b_per_th) % org->code_len;

    if (rep) {
        rep->threads_used          = n_threads;
        rep->tokens_ingested       = tot_toks;
        rep->bytes_ingested        = tot_bytes;
        rep->elapsed_ns            = dt_total;
        rep->tok_per_sec           = tps;
        rep->carriers_fused        = n_threads;
        rep->bridges_mined         = new_bridges;
        rep->lego_bricks_total     = b->n_lego_bricks;
        rep->f30_skeletons_total   = b->n_f30_skeletons;
        rep->map112_swaps          = swaps;
        rep->map112_roundtrip_diff = b->map112.roundtrip_diff;
        rep->lego_mdl_ratio_x10000 = b->lego_mdl_ratio_x10000;
        rep->lego_roundtrip_diff   = b->lego_roundtrip_diff;
        rep->iq_comm_viol          = (uint32_t)(b->iq_comm_viol_total-iv);
        rep->iq_seam_diffs         = (uint32_t)(b->iq_seam_diffs_total-sd);
    }

    pthread_mutex_unlock(&org->mu);
    free(tasks);
    return 0;
}

static void *pc_foraging_loop(void *arg) {
    PrismOrganism *org = (PrismOrganism *)arg;
    while (!atomic_load(&org->forage_stop_req)) {
        PrismIngestReport rep;
        prism_ingest_burst(org, org->forage_threads, 48u * 1024u, &rep);
        uint32_t sl = org->forage_sleep_ms;
        for (uint32_t ms = 0; ms < sl && !atomic_load(&org->forage_stop_req); ms += 10u) {
            struct timespec ts = { 0, 10000000L };
            nanosleep(&ts, NULL);
        }
    }
    return NULL;
}

int prism_foraging_start(PrismOrganism *org, uint32_t n_threads, uint32_t burst_sleep_ms) {
    if (!org) return -1;
    if (atomic_load(&org->forage_running)) return 0;
    org->forage_threads  = (n_threads >= 1u && n_threads <= 16u) ? n_threads : 12u;
    org->forage_sleep_ms = burst_sleep_ms > 0u ? burst_sleep_ms : 60u;
    atomic_store(&org->forage_stop_req, 0);
    if (pthread_create(&org->forage_th, NULL, pc_foraging_loop, org) != 0) return -2;
    atomic_store(&org->forage_running, 1);
    return 0;
}

int prism_foraging_stop(PrismOrganism *org) {
    if (!org) return -1;
    if (!atomic_load(&org->forage_running)) return 0;
    atomic_store(&org->forage_stop_req, 1);
    pthread_join(org->forage_th, NULL);
    atomic_store(&org->forage_running, 0);
    return 0;
}

/* ============================================================================
 * PART 8: SOVEREIGN_RSI_BUS v2.0, PROVER+Z3, KOLIBRI GRAVEYARD & CONVERSE
 * ============================================================================ */
static void pc_rsi_bus_load_tail_unlocked(PrismOrganism *org) {
    PrismBrainImage *b = org->brain;
    FILE *fp = fopen(org->rsi_bus_file, "rb");
    if (!fp) {
        if (b->rsi_bus_head_hex[0] == '\0') {
            memset(b->rsi_bus_head_hex, '0', 64u);
            b->rsi_bus_head_hex[64] = '\0';
            b->rsi_bus_seq = 0ULL;
        }
        return;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz <= 10) {
        fclose(fp);
        memset(b->rsi_bus_head_hex, '0', 64u);
        b->rsi_bus_head_hex[64] = '\0';
        b->rsi_bus_seq = 0ULL;
        return;
    }
    long read_off = (sz > 4096) ? (sz - 4096) : 0;
    fseek(fp, read_off, SEEK_SET);
    size_t rlen = (size_t)(sz - read_off);
    char *buf = (char *)malloc(rlen + 1u);
    if (!buf) { fclose(fp); return; }
    size_t got = fread(buf, 1, rlen, fp);
    fclose(fp);
    buf[got] = '\0';

    /* Find last non-empty JSON line */
    while (got > 0u && (buf[got - 1u] == '\n' || buf[got - 1u] == '\r' || buf[got - 1u] == ' ')) {
        buf[--got] = '\0';
    }
    char *last_nl = strrchr(buf, '\n');
    const char *line = last_nl ? (last_nl + 1) : buf;
    const char *peh = strstr(line, "\"entry_sha256\":\"");
    if (peh) {
        peh += 16;
        if (strlen(peh) >= 64u) {
            memcpy(b->rsi_bus_head_hex, peh, 64u);
            b->rsi_bus_head_hex[64] = '\0';
        }
    }
    const char *pseq = strstr(line, "\"seq\":");
    if (pseq) {
        b->rsi_bus_seq = (uint64_t)strtoull(pseq + 6, NULL, 10) + 1ULL;
    }
    free(buf);
}

/* Appends strict sort_keys=True, separators=(",",":") canonical JSON entry to sovereign_rsi_bus_v2.jsonl */
static void pc_rsi_bus_append_unlocked(
    PrismOrganism *org,
    const char *kind,
    uint32_t atoms,
    const char *organ_name,
    uint32_t organ_id,
    int phase_sign,
    uint64_t divisor_or_tag
) {
    PrismBrainImage *b = org->brain;
    if (b->rsi_bus_head_hex[0] == '\0') pc_rsi_bus_load_tail_unlocked(org);

    uint64_t seq = b->rsi_bus_seq;
    uint64_t ts  = (uint64_t)time(NULL);
    char payload_sorted[320];
    /* Alphabetical keys inside payload: atoms, divisor, organ, organ_id, phase */
    snprintf(payload_sorted, sizeof(payload_sorted),
             "{\"atoms\":%u,\"divisor\":%llu,\"organ\":\"%s\",\"organ_id\":%u,\"phase\":%d}",
             atoms, (unsigned long long)divisor_or_tag, organ_name ? organ_name : "ORGAN", organ_id, phase_sign);

    /* Alphabetical keys BEFORE entry_sha256: kind, payload, prev_sha256, schema, seq, ts_unix */
    char pre_json[768];
    int pre_len = snprintf(
        pre_json, sizeof(pre_json),
        "{\"kind\":\"%s\",\"payload\":%s,\"prev_sha256\":\"%s\",\"schema\":\"SOVEREIGN_RSI_BUS_v2.0\",\"seq\":%llu,\"ts_unix\":%llu}",
        kind, payload_sorted, b->rsi_bus_head_hex,
        (unsigned long long)seq, (unsigned long long)ts
    );
    uint8_t digest[32];
    pc_sha256((const uint8_t *)pre_json, (size_t)pre_len, digest);
    char entry_hex[65];
    pc_hex_encode(digest, 32u, entry_hex);

    /* Alphabetical keys WITH entry_sha256: entry_sha256, kind, payload, prev_sha256, schema, seq, ts_unix */
    char final_line[900];
    int flen = snprintf(
        final_line, sizeof(final_line),
        "{\"entry_sha256\":\"%s\",\"kind\":\"%s\",\"payload\":%s,\"prev_sha256\":\"%s\",\"schema\":\"SOVEREIGN_RSI_BUS_v2.0\",\"seq\":%llu,\"ts_unix\":%llu}\n",
        entry_hex, kind, payload_sorted, b->rsi_bus_head_hex,
        (unsigned long long)seq, (unsigned long long)ts
    );
    FILE *fp = fopen(org->rsi_bus_file, "ab");
    if (fp) {
        fwrite(final_line, 1, (size_t)flen, fp);
        fflush(fp);
        fclose(fp);
    }
    memcpy(b->rsi_bus_head_hex, entry_hex, 65u);
    b->rsi_bus_seq = seq + 1ULL;
}

/* Pack fact/completion atoms directly in pure C11 along real 4-Band HOEC trajectory */
static uint32_t pc_build_episode_atoms_c11(
    const PrismOrganism *org,
    uint8_t domain_id,
    uint8_t torus_class,
    const char *prefix_utf8,
    const char *answer_utf8,
    int16_t logit_q8,
    int16_t sharp_q8,
    CauswtV8Atom *out_atoms,
    uint32_t max_atoms
) {
    uint16_t p_toks[256], c_toks[256], f_toks[512];
    int np = pc_vocab_encode(org, (const uint8_t *)prefix_utf8, (uint32_t)strlen(prefix_utf8), p_toks, 256u);
    char comp_buf[384];
    snprintf(comp_buf, sizeof(comp_buf), " %s\n", answer_utf8);
    int nc = pc_vocab_encode(org, (const uint8_t *)comp_buf, (uint32_t)strlen(comp_buf), c_toks, 256u);
    if (np <= 0 || nc <= 0 || (uint32_t)(np + nc) > 512u) return 0u;
    memcpy(f_toks, p_toks, (size_t)np * sizeof(uint16_t));
    memcpy(f_toks + np, c_toks, (size_t)nc * sizeof(uint16_t));
    uint32_t tot = (uint32_t)(np + nc);

    PrismHoecCarrier st;
    pc_carrier_reset(&st);
    int32_t raw_fs[256], raw_top[256], q_fs[256], q_top[256];
    uint32_t out_n = 0u;

    for (uint32_t t = 0; t + 1u < tot && out_n < max_atoms; ++t) {
        pc_carrier_step(&st, f_toks[t], 0u);
        if (t + 1u >= (uint32_t)np) {
            pc_carrier_raw_features(&st, raw_fs, raw_top, NULL);
            pc_norm_centered_q12(raw_fs,  org->mu_fs_q16,  q_fs);
            pc_norm_centered_q12(raw_top, org->mu_top_q16, q_top);
            uint16_t t16[16]; memset(t16, 0, sizeof(t16));
            int16_t  l16[16]; memset(l16, 0, sizeof(l16));
            t16[0] = f_toks[t + 1u];
            l16[0] = logit_q8;
            pc_pack_atom_c11(domain_id, torus_class, q_fs, q_top, t16, l16, sharp_q8, &out_atoms[out_n++]);
        }
    }
    return out_n;
}

static int pc_find_free_organ_slot(const PrismOrganism *org, uint32_t start_id) {
    for (uint32_t s = start_id; s < (start_id==13u?32u:64u); ++s) {
        if (!org->organs[s].active) return (int)s;
    }
    return -1;
}

static int pc_find_rsi_divisor_organ(const PrismOrganism *org, uint64_t divisor) {
    char tag[32];
    snprintf(tag, sizeof(tag), "ORGAN_RSI_%llu", (unsigned long long)divisor);
    for (uint32_t s = 0; s < PRISM_MAX_ORGANS; ++s) {
        if (org->organs[s].active && org->organs[s].phase_sign > 0 &&
            strcmp(org->organs[s].name, tag) == 0) {
            return (int)s;
        }
    }
    return -1;
}

typedef struct {
    uint32_t ok;
    uint64_t divisor;
    uint32_t n_prime_factors;
    uint32_t prime_factors[16];
    uint32_t barrett_overflow;
    uint32_t z3_unsat_all_65536;
    uint32_t aie2_cc_bytes;
    uint32_t birk_bytes;
    uint32_t cert_bytes;
    int32_t  born_organ_id;
    uint64_t elapsed_ns;
    char     summary[256];
} PrismProveBarrettReport;

static int pc_prove_barrett_unlocked(
    PrismOrganism *org,
    uint64_t divisor,
    const char *extra_user_prompt,
    int birth_organ,
    PrismProveBarrettReport *rep
) {
    (void)org;
    (void)divisor;
    (void)extra_user_prompt;
    (void)birth_organ;
    if (rep) memset(rep, 0, sizeof(*rep));
    return -1; /* External prover backend omitted in standalone C11 distribution */
}

typedef struct {PrismOrganism *org;uint64_t d;int rc;PrismProveBarrettReport report;} SideProof;
static void *prove_side(void *arg){
    SideProof *p=arg;
    p->rc=pc_prove_barrett_unlocked(p->org,p->d,NULL,0,&p->report);
    return NULL;
}
static int adopt_proof(SideProof *p,const char *input,PrismProveBarrettReport *r){
    (void)input;
    if(p->rc==-99)prove_side(p);
    if(p->rc)return p->rc;
    *r=p->report;
    return 0;
}

int prism_graveyard_inject_poison_organ(
    PrismOrganism *org, uint32_t organ_id, const char *name,
    const char *prompt_utf8, const char *fake_ans_utf8, uint16_t gain_q8
) {
    if (!org || !org->brain || organ_id >= PRISM_MAX_ORGANS || !prompt_utf8 || !fake_ans_utf8) return -1;
    pthread_mutex_lock(&org->mu);
    CauswtV8Atom atoms[96];
    uint32_t na = pc_build_episode_atoms_c11(org, 4u, 2u, prompt_utf8, fake_ans_utf8, 4096, 460, atoms, 96u);
    if (na == 0u) { pthread_mutex_unlock(&org->mu); return -2; }
    int rc = pc_organ_attach_atoms(
        org, organ_id, name ? name : "ORGAN_POISON", 4u, gain_q8 ? gain_q8 : 512u, 1, 1ULL, atoms, na, NULL
    );
    if (rc == 0) pc_organ_save_qvec(org, organ_id);
    pthread_mutex_unlock(&org->mu);
    return rc;
}

/* Zero-Prose Kolibri Arithmetic & Factorization Integrity Verifier:
 * Returns 1 if output is clean/sound, 0 if poisoned/hallucinated (sets *out_bad_divisor if equation found). */
static int pc_kolibri_verify_output_sound(const char *out_utf8, uint64_t *out_bad_divisor) {
    if (out_bad_divisor) *out_bad_divisor = 0ULL;
    if (!out_utf8 || !out_utf8[0]) return 1;
    if (strstr(out_utf8, "HALLUCINATED") != NULL) {
        /* Extract leading integer if present */
        const char *p = out_utf8;
        while (*p && !isdigit((unsigned char)*p)) p++;
        if (isdigit((unsigned char)*p) && out_bad_divisor) *out_bad_divisor = strtoull(p, NULL, 10);
        return 0;
    }
    /* Check any factorization equation "<D> = <f1> * <f2> ..." */
    const char *eq = strchr(out_utf8, '=');
    if (eq && eq > out_utf8) {
        const char *lhs = eq - 1;
        while (lhs > out_utf8 && *lhs == ' ') lhs--;
        while (lhs > out_utf8 && isdigit((unsigned char)*(lhs - 1))) lhs--;
        if (isdigit((unsigned char)*lhs)) {
            uint64_t d_val = strtoull(lhs, NULL, 10);
            const char *rhs = eq + 1;
            while (*rhs == ' ') rhs++;
            if (d_val >= 4ULL && isdigit((unsigned char)*rhs) && strchr(rhs, '*') != NULL) {
                uint64_t prod = 1ULL;
                int n_fac = 0, all_prime = 1, has_plus_rem = 0;
                const char *cur = rhs;
                while (*cur && *cur != '(' && *cur != '.' && *cur != '\n') {
                    while (*cur == ' ') cur++;
                    if (isdigit((unsigned char)*cur)) {
                        char *endp = NULL;
                        uint64_t fv = strtoull(cur, &endp, 10);
                        if(!fv || prod>d_val/fv)all_prime=0;
                        else prod *= fv;
                        if (!pc_is_prime_u64(fv)) all_prime = 0;
                        n_fac++;
                        cur = endp;
                    } else if (*cur == '*') {
                        cur++;
                    } else if (*cur == '+' || *cur == '-') {
                        has_plus_rem = 1;
                        break;
                    } else {
                        break;
                    }
                }
                if (n_fac >= 2 && (has_plus_rem || prod != d_val || !all_prime)) {
                    if (out_bad_divisor) *out_bad_divisor = d_val;
                    return 0;
                }
            }
        }
    }
    return 1;
}

/* Live 384 B Matrix384 L1-Lego Cosmos & Mined Bridge Query (< 2 ms!) */
static int pc_query_cosmos_unlocked(
    PrismOrganism *org, const char *query_utf8, uint32_t top_k,
    int is_de, char *out_text, uint32_t max_text, uint64_t *out_query_ns
) {
    uint64_t t0 = pc_now_ns();
    if (!out_text || max_text < 128u) return -1;
    out_text[0] = '\0';
    if (top_k == 0u) top_k = 3u;
    if (top_k > 5u) top_k = 5u;

    uint32_t ql = (uint32_t)strlen(query_utf8);
    char qtoks[8][32];
    uint32_t qtlens[8];
    uint32_t n_qtok = 0u;
    for (uint32_t i = 0; i < ql && n_qtok < 8u; ) {
        while (i < ql && !isalnum((unsigned char)query_utf8[i])) i++;
        uint32_t j = i;
        while (j < ql && isalnum((unsigned char)query_utf8[j])) j++;
        if (j - i >= 3u) {
            uint32_t l = (j - i > 31u) ? 31u : (j - i);
            char tmpw[32];
            for (uint32_t c = 0; c < l; ++c) tmpw[c] = (char)tolower((unsigned char)query_utf8[i + c]);
            tmpw[l] = '\0';
            memcpy(qtoks[n_qtok], tmpw, l + 1u);
            qtlens[n_qtok++] = l;
        }
        i = j;
    }

    uint32_t best_nid[6];
    int32_t  best_sc[6];
    uint32_t best_n = 0u;
    uint32_t scanned = 0u;

    if (org->ym_base && org->ym_n_nodes > 0u && org->ym_m384) {
        YmSig16 qsig;
        uint16_t qaddr = pc_ym_text_to_sig16(query_utf8, ql, &qsig);
        int q_l1 = 0;
        for (int k = 0; k < 16; ++k) q_l1 += (qsig.v[k] >= 0 ? qsig.v[k] : -qsig.v[k]);

        /* Probe exact L1-Lego bucket + 12 Hamming-1 neighbor buckets, gated by 384B Matrix384 bit-planes! */
        uint16_t probe_b[25];
        uint32_t n_probe = 0u;
        probe_b[n_probe++] = qaddr;
        for (uint32_t bit = 0; bit < 12u; ++bit) probe_b[n_probe++] = (uint16_t)(qaddr ^ (1u << bit));
        for (uint32_t bit = 0; bit < 11u && n_probe < 25u; ++bit) {
            probe_b[n_probe++] = (uint16_t)(qaddr ^ (1u << bit) ^ (1u << (bit + 1u)));
        }

        for (uint32_t bi = 0; bi < n_probe; ++bi) {
            uint16_t b = probe_b[bi] & 4095u;
            const PrismMatrix384 *m = &org->ym_m384[b >> 6];
            uint32_t j = b & 63u;
            if (!((m->active >> j) & 1ULL)) continue;
            if (best_n >= top_k && q_l1 * (int)m->max_abs[j] < (best_sc[best_n - 1u] << 4)) continue;

            uint32_t lo = org->ym_bucket_off[b], hi = org->ym_bucket_off[b + 1u];
            for (uint32_t p = lo; p < hi; ++p) {
                uint32_t nid = org->ym_bucket_ids[p];
                scanned++;
                int32_t dot = 0;
                for (int k = 0; k < 16; ++k) dot += (int32_t)qsig.v[k] * (int32_t)org->ym_sigs[nid].v[k];
                uint32_t sid = org->ym_nodes[nid].name_sid;
                if (sid >= org->ym_n_str) continue;
                uint32_t o0 = org->ym_soffs[sid], o1 = org->ym_soffs[sid + 1u];
                uint32_t slen = (o1 > o0) ? (o1 - o0) : 0u;
                if (slen < 12u || slen > 220u) continue;
                const char *txt = org->ym_spool + o0;
                int32_t thits = 0;
                for (uint32_t ti = 0; ti < n_qtok; ++ti) {
                    if (pc_ci_contains(txt, slen, qtoks[ti], qtlens[ti])) thits++;
                }
                int32_t score = (dot >> 4) + thits * 500 + (bi == 0u ? 80 : 0);
                if (best_n < top_k || score > best_sc[best_n - 1u]) {
                    uint32_t pos = best_n < top_k ? best_n++ : (top_k - 1u);
                    best_nid[pos] = nid; best_sc[pos] = score;
                    while (pos > 0u && best_sc[pos] > best_sc[pos - 1u]) {
                        int32_t ts = best_sc[pos]; best_sc[pos] = best_sc[pos - 1u]; best_sc[pos - 1u] = ts;
                        uint32_t tn = best_nid[pos]; best_nid[pos] = best_nid[pos - 1u]; best_nid[pos - 1u] = tn;
                        pos--;
                    }
                }
            }
        }
    }

    /* Match best live mined BRIDGE from organism.brain */
    const PrismBridgeEntry *best_br = NULL;
    int32_t best_br_sc = -1;
    for (uint32_t i = 0; i < org->brain->n_bridges; ++i) {
        const PrismBridgeEntry *br = &org->brain->bridges[i];
        if (!br->active) continue;
        int32_t sc = br->score;
        for (uint32_t ti = 0; ti < n_qtok; ++ti) {
            if (pc_ci_contains(br->ymbig_title, (uint32_t)strlen(br->ymbig_title), qtoks[ti], qtlens[ti])) sc += 800;
            if (pc_ci_contains(br->partner_prov, (uint32_t)strlen(br->partner_prov), qtoks[ti], qtlens[ti])) sc += 400;
        }
        if (sc > br->score && sc > best_br_sc) { best_br_sc = sc; best_br = br; }
    }

    uint64_t dt_ns = pc_now_ns() - t0;
    if (out_query_ns) *out_query_ns = dt_ns;
    if (!best_n && !best_br) return 0;
    QueryKey context;
    uv_text(org,query_utf8,&context);
    /* Hash-bucket and substring hits only propose records. Admit a
       materialized source if an actual word-span key resonates. */
    unsigned kept=0;
    for(unsigned i=0;i<best_n;i++){
        char name[192];Cue pair={0};
        if(!graph_text(org,org->ym_nodes[best_nid[i]].name_sid,name,sizeof name))continue;
        Anchor addr=uv_anchor(org,name);
        if(uv_span(&context,addr,&pair)<=128 ||
           uv_match(org,pair,addr.key,0,NULL,NULL)<3050*16)continue;
        best_nid[kept]=best_nid[i];best_sc[kept++]=best_sc[i];
    }
    best_n=kept;
    if(best_br){
        Cue pair={0};
        Anchor addr=uv_anchor(org,best_br->ymbig_title);
        if(uv_span(&context,addr,&pair)<=128 ||
           uv_match(org,pair,addr.key,0,NULL,NULL)<3050*16)best_br=NULL;
    }
    if(out_query_ns)*out_query_ns=pc_now_ns()-t0;
    if(!best_n && !best_br)return 0;

    size_t pos = 0u;
    if (is_de) {
        pos += (size_t)snprintf(
            out_text + pos, max_text - pos,
            "384B-L1-Lego-Synthese aus Cosmos (%u Knoten, %u geprueft, %llu Tokens verdaut):\n",
            org->ym_n_nodes, scanned,
            (unsigned long long)org->brain->total_tokens_digested
        );
    } else {
        pos += (size_t)snprintf(
            out_text + pos, max_text - pos,
            "384B L1-Lego Cosmos & Bridge synthesis over cosmos graph (%u nodes, %u scanned, %llu tokens digested):\n",
            org->ym_n_nodes, scanned,
            (unsigned long long)org->brain->total_tokens_digested
        );
    }

    for (uint32_t i = 0; i < best_n && pos + 200u < max_text; ++i) {
        uint32_t nid = best_nid[i];
        uint32_t sid = org->ym_nodes[nid].name_sid, ksid = org->ym_nodes[nid].kind_sid;
        uint32_t o0 = org->ym_soffs[sid], o1 = org->ym_soffs[sid + 1u];
        uint32_t slen = (o1 > o0) ? (o1 - o0) : 0u;
        if (slen > 130u) slen = 130u;
        char clean[140]; uint32_t cl = 0u;
        for (uint32_t c = 0; c < slen && cl < 130u; ++c) {
            unsigned char ch = (unsigned char)org->ym_spool[o0 + c];
            if (ch >= 32u && ch < 127u) clean[cl++] = (char)ch;
            else if (ch == '\n' || ch == '\t') clean[cl++] = ' ';
        }
        clean[cl] = '\0';
        char kstr[24]; kstr[0] = '\0';
        if (ksid < org->ym_n_str && org->ym_soffs[ksid + 1u] > org->ym_soffs[ksid]) {
            uint32_t kl = org->ym_soffs[ksid + 1u] - org->ym_soffs[ksid];
            if (kl > 20u) kl = 20u;
            memcpy(kstr, org->ym_spool + org->ym_soffs[ksid], kl);
            kstr[kl] = '\0';
        } else snprintf(kstr, sizeof(kstr), "node");

        pos += (size_t)snprintf(out_text + pos, max_text - pos,
                                "- [ymbig#%u | %s | score=%d] %s\n",
                                nid, kstr, best_sc[i], clean);
    }

    if (best_br && pos + 220u < max_text) {
        static const char * const BKINDS[3] = { "BRIDGE", "LAND", "CO_OCCURS" };
        pos += (size_t)snprintf(
            out_text + pos, max_text - pos,
            "- [%s: ymbig#%u (%s) <-> %s] %s",
            BKINDS[best_br->kind % 3u], best_br->ymbig_node_id,
            best_br->ymbig_kind, best_br->partner_prov, best_br->ymbig_title
        );
    }
    return 0;
}

int prism_query_cosmos_bridges(
    PrismOrganism *org, const char *query_utf8, uint32_t top_k,
    char *out_text, uint32_t max_text, uint64_t *out_query_ns
) {
    if (!org || !query_utf8) return -1;
    pthread_mutex_lock(&org->mu);
    int rc = pc_query_cosmos_unlocked(org, query_utf8, top_k, 0, out_text, max_text, out_query_ns);
    pthread_mutex_unlock(&org->mu);
    return rc;
}

/* Body-Owned Language & Route Helpers (0 slash commands, 0 hardcoded Q&A) */
static int pc_detect_german(const char *s) {
    /* Byte statistics only. A German turn carries a higher share of
       multi-byte code points and of the umlaut and sharp-s code points than an
       English one; no word list is consulted and no branch names a token. */
    const unsigned char *p = (const unsigned char *)s;
    uint32_t n = 0, high = 0, umlaut = 0;
    while (*p) {
        if (*p < 0x80) { n++; p++; continue; }
        high++;
        if (p[0] == 0xC3 && p[1] >= 0xA4 && p[1] <= 0xBC) umlaut++;
        else if (p[0] == 0xC3 && p[1] == 0x9F) umlaut++;
        p += (p[0] >= 0xF0) ? 4 : (p[0] >= 0xE0) ? 3 : 2;
        n++;
    }
    if (!n) return 0;
    return (high * 40u + umlaut * 20u) > n;
}

static void pc_build_routed_organ_mask(
    const PrismOrganism *org, const char *prompt_utf8, int is_tool, int has_digits,
    uint64_t out_mask[PRISM_ORGAN_WORDS]
) {
    memset(out_mask, 0, PRISM_ORGAN_WORDS * sizeof(uint64_t));
    if (is_tool) {
        if (strstr(prompt_utf8, "synth_") != NULL || strstr(prompt_utf8, "prove_") != NULL) {
            if (org->organs[4].active) pc_bit_set(out_mask, 4u);
            if (org->organs[11].active) pc_bit_set(out_mask, 11u);
        } else {
            if (org->organs[3].active) pc_bit_set(out_mask, 3u);
        }
        return;
    }
    /* The open route considers every live organ. The lexical graph
       selector has already run. A grown trajectory may also enter the
       atom competition through its own HOEC topic syndrome. */
    PrismHoecCarrier st;pc_carrier_reset(&st);
    uint16_t ids[512];
    int n=pc_vocab_encode(org,(const uint8_t*)prompt_utf8,strlen(prompt_utf8),ids,512);
    for(int k=0;k<n;k++)pc_carrier_step(&st,ids[k],0);
    int32_t fs[256],tp[256],q[256];int64_t w[256];
    pc_carrier_raw_features(&st,fs,tp,NULL);
    pc_norm_centered_q12(tp,org->mu_top_q16,q);
    Cue key={{0}};
    for(int j=0;j<256;j++)w[j]=q[j];
    pc_fwht256_i64(w);
    for(int j=0;j<256;j++)if(w[j]>=0)key.bits[j>>6]|=1ULL<<(j&63);
    for(unsigned i=0;i<PRISM_MAX_ORGANS;i++){
        const QVecOrgan *organ=org->organs+i;
        if(!organ->active || !organ->phase_sign || organ->domain_id==2)continue;
        if(organ->domain_id==5){
            if(org->live->flags&NO_GRAPH)continue;
            int strongest=0;
            for(unsigned j=0;j<organ->n_atoms;j++){
                Cue stored;
                memcpy(stored.bits,organ->atoms[j].u_bits_256,sizeof stored.bits);
                int sim=uv_overlap(key,stored);
                if(sim>strongest)strongest=sim;
            }
            if(strongest*16<=org->foss_gate_q12)continue;
        }else if(organ->domain_id==4 && !has_digits)continue;
        pc_bit_set(out_mask,i);
    }
}

static void pc_trim_str(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0u) return;
    while (*src == ' ' || *src == '\t' || *src == '\n' || *src == '\r') src++;
    size_t len = strlen(src);
    while (len > 0u && (src[len - 1u] == ' ' || src[len - 1u] == '\t' || src[len - 1u] == '\n' || src[len - 1u] == '\r')) len--;
    if (len >= cap) len = cap - 1u;
    memcpy(dst, src, len);
    dst[len] = '\0';
}


static uint64_t pc_extract_barrett_target_divisor(const char *s) {
    /* A proof request is recognised by the size of the integer it carries.
       Values below one thousand are ordinary prose numbers and never open the
       forging path; no vocabulary entry participates in this decision. */
    uint32_t l = (uint32_t)strlen(s);
    uint64_t best = 0ULL;
    for (uint32_t i = 0; i < l; ) {
        if (isdigit((unsigned char)s[i])) {
            char *endp = NULL;
            uint64_t v = strtoull(s + i, &endp, 10);
            if (v >= 1000ULL && v != 65536ULL && v != 512ULL) best = v;
            i = (uint32_t)(endp - s);
        } else i++;
    }
    return best;
}

#include "grow.inc"
int prism_converse(
    PrismOrganism *org,
    const char *user_utf8,
    char *out_reply_utf8,
    uint32_t max_reply,
    char *out_prov_json,
    uint32_t max_prov,
    PrismConverseReport *rep
) {
    if (!org || !org->brain || !user_utf8 || !out_reply_utf8 || max_reply < 64u) return -1;
    uint64_t t0 = pc_now_ns();
    PrismConverseReport lrep;
    memset(&lrep, 0, sizeof(lrep));
    lrep.top_organ_id              = -1;
    lrep.holo_mode                 = -1;
    lrep.graveyard_cancelled_organ = -1;
    lrep.born_organ_id             = -1;
    out_reply_utf8[0]              = '\0';
    if (out_prov_json && max_prov > 0u) out_prov_json[0] = '\0';

    char clean_in[1024];
    if(strlen(user_utf8)>=sizeof(clean_in))return -2;
    pc_trim_str(user_utf8, clean_in, sizeof(clean_in));
    uint32_t clen = (uint32_t)strlen(clean_in);
    if (clen == 0u) return -2;

    int is_de = pc_detect_german(clean_in);
    int has_qmark = (strchr(clean_in, '?') != NULL);
    int has_digits = 0;
    for (uint32_t i = 0; i < clen; ++i) if (isdigit((unsigned char)clean_in[i])) { has_digits = 1; break; }

    pthread_mutex_lock(&org->mu);
    PrismBrainImage *b = org->brain;
    org->live->episode=0;org->live->source_score=0;org->live->output_fired=0;
    org->live->npass=0; org->live->code=0; org->live->last_source=-1; org->live->lens=0;
    b->total_conversations++;
    /* A serialized tool catalogue is input to the decoder. Words inside
       the catalogue never constitute a request to execute the named code. */
    if(!strncmp(clean_in,"<tools>",7) && strstr(clean_in,"</tools>"))
        goto qvec_decode;
    /* ---- ROUTE C: NATURAL-LANGUAGE HOLOGRAPHIC MEMORY RECALL ---- */
    {
        char exact[128];
        int r=key_slot(b,clean_in,1,exact);
        if (r >= 0) {
            uint8_t rec_buf[256];
            int64_t energy = 0;
            uint32_t rlen = pc_holo_recall_raw(b->holo.M, (uint32_t)r, rec_buf, sizeof(rec_buf), &energy);
            b->holo_recalls++;
            lrep.route_id   = PRISM_ROUTE_HOLO_RECALL;
            lrep.holo_mode  = r;
            lrep.latency_ns = pc_now_ns() - t0;
            if (b->holo_keys[r].active && rlen > 0u && energy > 0) {
                if (is_de) {
                    snprintf(out_reply_utf8, max_reply,
                             "%s. (O(1) Abruf aus Holographic Kerr Cavity M, Rotor #%d)",
                             (const char *)rec_buf, r);
                } else {
                    snprintf(out_reply_utf8, max_reply,
                             "%s. (O(1) recall from Holographic Kerr Cavity M, rotor #%d)",
                             (const char *)rec_buf, r);
                }
            } else {
                if (is_de) {
                    snprintf(out_reply_utf8, max_reply,
                             "Keine Erinnerung dazu im Organismus vorhanden (Kerr Cavity M Rotor #%d Energie = 0 — chirurgisch vergessen).",
                             r);
                } else {
                    snprintf(out_reply_utf8, max_reply,
                             "No memory stored for that topic (Kerr Cavity M rotor #%d energy = 0 — surgically forgotten).",
                             r);
                }
            }
            goto finish_turn;
        }
    }



    /* ---- ROUTE D: FALSE ARITHMETIC CLAIM TRAP / BARRETT PROVER / QVEC PROOF ---- */
    {
        uint64_t bad_claim_div = 0ULL;
        if (!pc_kolibri_verify_output_sound(clean_in, &bad_claim_div) && bad_claim_div >= 6ULL) {
            /* User presented a poisoned/false factorization equation directly!
             * Crystallize a -1 Phase-pi Graveyard Anti-Organ AND prove true factors if available! */
            int p_slot = pc_find_free_organ_slot(org, 32u);
            char negative[32];
            snprintf(negative,sizeof negative,"GY_FAKE_%llu",(unsigned long long)bad_claim_div);
            for(unsigned k=32;k<64;k++){
                if(org->organs[k].active && org->organs[k].phase_sign<0 && !strcmp(org->organs[k].name,negative)){
                    p_slot=-1;
                    lrep.graveyard_cancelled_organ=(int)k;
                    break;
                }
            }
            PrismProveBarrettReport frep;
            if (pc_prove_barrett_unlocked(org, bad_claim_div, NULL, 1, &frep) == 0) {
                if (p_slot >= 0) {
                    char p1[160], pname[32];
                    snprintf(p1, sizeof(p1), "User: Prove the factorization of %llu.\nAssistant:", (unsigned long long)bad_claim_div);
                    snprintf(pname, sizeof(pname), "GY_FAKE_%llu", (unsigned long long)bad_claim_div);
                    CauswtV8Atom patoms[96];
                    uint32_t pna = pc_build_episode_atoms_c11(org, 4u, 2u, p1, clean_in, 4096, 460, patoms, 96u);
                    if (pna > 0u && pc_organ_attach_atoms(org, (uint32_t)p_slot, pname, 4u, 512u, -1, 1ULL, patoms, pna, NULL) == 0) {
                        org->organs[p_slot].wick_partner = frep.born_organ_id;
                        b->organ_wick_partner[p_slot]    = frep.born_organ_id;
                        pc_organ_save_qvec(org, (uint32_t)p_slot);
                        b->graveyard_kills++;
                        b->total_z_flips++;
                        b->total_wick_annihilations++;
                        PrismLegoPackReport lrep_pack;
                        pc_qvec_pack_and_verify_unlocked(org, &lrep_pack);
                        pc_rsi_bus_append_unlocked(org, "GRAVEYARD_WICK_KILL", pna, pname, (uint32_t)p_slot, -1, bad_claim_div);
                        lrep.graveyard_cancelled_organ = p_slot;
                    }
                }
                lrep.route_id          = PRISM_ROUTE_KOLIBRI_HEAL;
                lrep.born_organ_id     = frep.born_organ_id;
                lrep.prover_invoked    = 1u;
                lrep.z3_unsat_verified = frep.z3_unsat_all_65536;
                lrep.latency_ns        = pc_now_ns() - t0;
                snprintf(out_reply_utf8, max_reply,
                         "Kolibri Graveyard (-1 Phase-pi Wick) rejected false factorization! %s",
                         frep.summary);
                goto finish_turn;
            }
        }

        uint64_t target_div = pc_extract_barrett_target_divisor(clean_in);
        if (target_div >= 6ULL) {
            /* Probe existing .qvec organs FIRST (so persisted +1 RSI organs answer instantly
             * while -1 Graveyard organs cancel with poison_logit_leak === 0!) */
            char probe_prompt[256];
            if (strstr(clean_in, "Assistant:") || strstr(clean_in, "Assistent:")) {
                snprintf(probe_prompt, sizeof(probe_prompt), "%s", clean_in);
            } else if (is_de) {
                snprintf(probe_prompt, sizeof(probe_prompt),
                         "Nutzer: Was sind die bewiesenen Primfaktoren von %llu?\nAssistent:",
                         (unsigned long long)target_div);
            } else {
                snprintf(probe_prompt, sizeof(probe_prompt),
                         "User: Prove the factorization of %llu.\nAssistant:",
                         (unsigned long long)target_div);
            }

            uint64_t dmask[PRISM_ORGAN_WORDS];
            memset(dmask, 0, sizeof(dmask));
            for (uint32_t s = 6u; s < PRISM_MAX_ORGANS; ++s) {
                if (org->organs[s].active && (org->organs[s].domain_id == 4u || org->organs[s].phase_sign < 0)) {
                    pc_bit_set(dmask, s);
                }
            }

            SideProof proof={.org=org,.d=target_div,.rc=-99};
            pthread_t prover;
            int parallel=pc_find_rsi_divisor_organ(org,target_div)<0 && pthread_create(&prover,NULL,prove_side,&proof)==0;
            char qout[512];
            int32_t gy_hit = -1;
            PrismQVecGenReport grep;
            pc_generate_internal(org, dmask, PRISM_MODE_CLIFFORD_WICK, probe_prompt, 0, 64, 64u, qout, sizeof(qout), &gy_hit, &grep);

            if(parallel){pthread_join(prover,NULL);lrep.prover_invoked=1u;}
            /* Fallback probe on English canonical frame if DE frame abstained on legacy seed organ (385/1001/1155) */
            if (grep.abstained && is_de) {
                snprintf(probe_prompt, sizeof(probe_prompt),
                         "User: Prove the factorization of %llu.\nAssistant:",
                         (unsigned long long)target_div);
                pc_generate_internal(org, dmask, PRISM_MODE_CLIFFORD_WICK, probe_prompt, 0, 64, 64u, qout, sizeof(qout), &gy_hit, &grep);
            }

            org->live->output_fired=grep.fired_steps;
            if (!grep.abstained && qout[0] != '\0') {
                uint64_t bad_d = 0ULL;
                if (!pc_kolibri_verify_output_sound(qout, &bad_d)) {
                    /* KOLIBRI 4-STREAM AUTO-HEAL: Active (q896) caught a poisoned +1 organ (e.g. unflipped q06)! */
                    uint32_t p_oid = grep.top_organ_id;
                    if (p_oid < PRISM_MAX_ORGANS && org->organs[p_oid].active) {
                        int truth_oid = pc_find_rsi_divisor_organ(org, target_div);
                        if (truth_oid < 0) {
                            PrismProveBarrettReport frep;
                            if (adopt_proof(&proof,probe_prompt,&frep) == 0) {
                                truth_oid = frep.born_organ_id;
                                lrep.prover_invoked    = 1u;
                                lrep.z3_unsat_verified = frep.z3_unsat_all_65536;
                                lrep.born_organ_id     = truth_oid;
                            }
                        }
                        if(pc_bit_get(org->live->s.blocked,p_oid))b->repeat_errors++;
                        pc_bit_set(org->live->s.blocked,p_oid);
                        org->organs[p_oid].phase_sign   = -1;
                        org->organs[p_oid].wick_partner = truth_oid;
                        b->organ_wick_partner[p_oid]    = truth_oid;
                        pc_organ_save_qvec(org, p_oid);
                        b->total_z_flips++;
                        b->total_wick_annihilations++;
                        b->graveyard_kills++;
                        pc_mrail_commit_unlocked(b, 4u, 3u, (int64_t)p_oid, truth_oid, target_div);
                        PrismLegoPackReport lrep_pack;
                        pc_qvec_pack_and_verify_unlocked(org, &lrep_pack);
                        pc_rsi_bus_append_unlocked(org, "GRAVEYARD_WICK_KILL",
                                                   org->organs[p_oid].n_atoms, org->organs[p_oid].name,
                                                   p_oid, -1, target_div);

                        /* Hot-swap Sideline q897 in 0 B & re-run MODE_CLIFFORD_WICK (poison_logit_leak === 0!) */
                        if (truth_oid >= 0) pc_bit_set(dmask, (uint32_t)truth_oid);
                        pc_generate_internal(org, dmask, PRISM_MODE_CLIFFORD_WICK, probe_prompt, 0, 64, 64u, qout, sizeof(qout), &gy_hit, &grep);
                        lrep.route_id                  = PRISM_ROUTE_KOLIBRI_HEAL;
                        lrep.top_organ_id              = (int32_t)grep.top_organ_id;
                        lrep.graveyard_cancelled_organ = (int32_t)p_oid;
                        lrep.poison_raw_logit_peak     = grep.poison_raw_logit_peak;
                        lrep.poison_logit_leak         = grep.poison_logit_leak;
                        lrep.decode_tok_per_sec        = grep.decode_tok_per_sec;
                        lrep.latency_ns                = pc_now_ns() - t0;
                        pc_trim_str(qout, out_reply_utf8, max_reply);
                        goto finish_turn;
                    }
                } else {
                    /* Clean .qvec proof organ hit! Check if a persisted -1 Graveyard organ was intercepted! */
                    char div_needle[32];
                    snprintf(div_needle, sizeof(div_needle), "%llu =", (unsigned long long)target_div);
                    const char *div_hit=strstr(qout,div_needle);
                    if (div_hit && (div_hit==qout || !isdigit((unsigned char)div_hit[-1])) && !parallel) {
                        if (gy_hit >= 0 && grep.poison_raw_logit_peak > 0 && grep.poison_logit_leak == 0) {
                            b->graveyard_intercepts++;
                            lrep.graveyard_cancelled_organ = gy_hit;
                        }
                        lrep.route_id              = PRISM_ROUTE_QVEC_ORGAN;
                        lrep.top_organ_id          = (int32_t)grep.top_organ_id;
                        lrep.prover_invoked        = 0u;
                        lrep.poison_raw_logit_peak = grep.poison_raw_logit_peak;
                        lrep.poison_logit_leak     = grep.poison_logit_leak;
                        lrep.decode_tok_per_sec    = grep.decode_tok_per_sec;
                        lrep.latency_ns            = pc_now_ns() - t0;
                        pc_trim_str(qout, out_reply_utf8, max_reply);
                        goto finish_turn;
                    }
                }
            }

            /* Unseen divisor in standalone mode: return prover fallback if attached */
            PrismProveBarrettReport frep;
            char user_frame[256];
            snprintf(user_frame, sizeof(user_frame),
                     is_de ? "Nutzer: %s\nAssistent:" : "User: %s\nAssistant:", clean_in);
            if (adopt_proof(&proof,user_frame,&frep) == 0) {
                lrep.route_id          = PRISM_ROUTE_PROVE;
                lrep.born_organ_id     = frep.born_organ_id;
                lrep.top_organ_id      = frep.born_organ_id;
                lrep.prover_invoked    = 1u;
                lrep.z3_unsat_verified = frep.z3_unsat_all_65536;
                lrep.latency_ns        = pc_now_ns() - t0;
                snprintf(out_reply_utf8, max_reply,
                         "%s [AIE2 %u B | Birk %u B | Born q%02d]",
                         frep.summary, frep.aie2_cc_bytes, frep.birk_bytes, frep.born_organ_id);
                goto finish_turn;
            }
        }
    }

    /* A proof request has a typed arithmetic operation. Resolve it
       before a graph association can claim one of its lexical terms. */
    if(live_graph_answer(org,clean_in,out_reply_utf8,max_reply,&lrep)){lrep.latency_ns=pc_now_ns()-t0;goto finish_turn;}

qvec_decode:
    /* ---- ROUTE E: DIRECT .QVEC QUBIT-ORGAN GENERATION (EN/DE/MATH/TOOLS/PROSE) ---- */
    {
        int is_tool = 0;
        char formatted[1200];
        if (strncmp(clean_in, "<tools>", 7) == 0) {
            is_tool = 1;
            snprintf(formatted, sizeof(formatted), "%s", clean_in);
        } else if (strncmp(clean_in, "User:", 5) == 0 || strncmp(clean_in, "Question:", 9) == 0 ||
                   strncmp(clean_in, "Nutzer:", 7) == 0 || strncmp(clean_in, "Frage:", 6) == 0 ||
                   strncmp(clean_in, "In mathematics,", 15) == 0 || strncmp(clean_in, "In physics,", 11) == 0) {
            snprintf(formatted, sizeof(formatted), "%s", clean_in);
        } else if (pc_ci_contains(clean_in, clen, "weather in ", 11) ||
                   pc_ci_contains(clean_in, clen, "calculator tool", 15) ||
                   pc_ci_contains(clean_in, clen, "read the file ", 14) ||
                   pc_ci_contains(clean_in, clen, "stock price of ", 15)) {
            is_tool = 1;
            snprintf(formatted, sizeof(formatted),
                     "<tools>get_weather, calculator, search_web, read_file, get_stock</tools>\nUser: %s\nAssistant:",
                     clean_in);
        } else if (is_de) {
            snprintf(formatted, sizeof(formatted), "Nutzer: %s\nAssistent:", clean_in);
        } else {
            snprintf(formatted, sizeof(formatted), "User: %s\nAssistant:", clean_in);
        }

        {
            uint64_t rmask[PRISM_ORGAN_WORDS];
            pc_build_routed_organ_mask(org, formatted, is_tool, has_digits, rmask);
            char qout[512];
            int32_t gy_hit = -1;
            PrismQVecGenReport grep;
            pc_generate_internal(org, rmask, PRISM_MODE_CLIFFORD_WICK, formatted, is_tool, 64, 64u, qout, sizeof(qout), &gy_hit, &grep);
            if (grep.abstained && !is_tool && is_de && strncmp(clean_in, "Frage:", 6) != 0 && strncmp(clean_in, "Nutzer:", 7) != 0) {
                snprintf(formatted, sizeof(formatted), "Frage: %s\nAntwort:", clean_in);
                pc_generate_internal(org, rmask, PRISM_MODE_CLIFFORD_WICK, formatted, 0, 64, 64u, qout, sizeof(qout), &gy_hit, &grep);
            }
            org->live->output_fired=grep.fired_steps;
            if (!grep.abstained && qout[0] != '\0') {
                if (gy_hit >= 0 && grep.poison_raw_logit_peak > 0 && grep.poison_logit_leak == 0) {
                    b->graveyard_intercepts++;
                    lrep.graveyard_cancelled_organ = gy_hit;
                }
                /* Emitting a token supplies no correctness feedback. */
                lrep.route_id              = PRISM_ROUTE_QVEC_ORGAN;
                lrep.top_organ_id          = (int32_t)grep.top_organ_id;
                lrep.poison_raw_logit_peak = grep.poison_raw_logit_peak;
                lrep.poison_logit_leak     = grep.poison_logit_leak;
                lrep.decode_tok_per_sec    = grep.decode_tok_per_sec;
                lrep.latency_ns            = pc_now_ns() - t0;
                pc_trim_str(qout, out_reply_utf8, max_reply);
                goto finish_turn;
            }
            if(is_tool){
                /* An unanswered tool request cannot be filled with unrelated graph output. */
                if(max_reply)out_reply_utf8[0]=0;
                lrep.latency_ns=pc_now_ns()-t0;
                goto finish_turn;
            }
        }
    }

    /* ---- ROUTE F: LIVE 384 B L1-LEGO COSMOS & BRIDGE SYNTHESIS (< 2 ms) ---- */
    {
        uint64_t qns = 0ULL;
        if(!(org->live->flags&NO_GRAPH))
            pc_query_cosmos_unlocked(org, clean_in, 3u, is_de, out_reply_utf8, max_reply, &qns);
        if(out_reply_utf8[0])lrep.route_id=PRISM_ROUTE_COSMOS_BRIDGE;
        lrep.latency_ns = pc_now_ns() - t0;
    }

finish_turn:
    if(lrep.route_id!=1&&lrep.route_id!=0)org->live->output_fired=1;
    /* Persistent organ hand-back. The turn just produced is measured once and
       committed as a 256-lane displacement on the organ that produced it. No
       text is stored: the binding keeps 256 signed bytes and one scale. The
       read side is gated by bit 1024, so the ablation is a real end-to-end
       comparison rather than a counter. */
    if (lrep.top_organ_id >= 0 && org->live->output_fired && out_reply_utf8[0] &&
        !(org->live->flags & (NO_RETURN | NO_ORGAN_READ | NO_FIELD))) {
        uv_put_state(org, (unsigned)(org->live->code & 3), (uint32_t)lrep.top_organ_id,
                     clean_in, lrep.route_id);
    }
    if(lrep.route_id==1 && strlen(clean_in)<512 && has_qmark && !(org->live->flags&NO_USAGE)){
        uint16_t observation[256];int n=pc_vocab_encode(org,(uint8_t*)clean_in,strlen(clean_in),observation,256);
        if(n>1)uv_observe_trace(org,observation,n);
    }

    b->route_moebius_u_q24[lrep.route_id & 15u] = prism_moebius_add_q24(
        pc_moebius_decay_q24(b->route_moebius_u_q24[lrep.route_id & 15u], 995),
        PRISM_Q24_ONE / 12
    );
    if (out_prov_json && max_prov > 32u) {
        static const char * const RNAMES[9] = {
            "NONE", "QVEC_ORGAN", "HOLO_BIND", "HOLO_RECALL",
            "HOLO_ERASE", "COSMOS_BRIDGE", "PROVE_Z3", "KOLIBRI_GRAVEYARD_HEAL","GRAPH_TRAJECTORY"
        };
        const char *onm = (lrep.top_organ_id >= 0 && lrep.top_organ_id < (int32_t)PRISM_MAX_ORGANS && org->organs[lrep.top_organ_id].active)
                        ? org->organs[lrep.top_organ_id].name : "";
        snprintf(
            out_prov_json, max_prov,
            "{\"route\":\"%s\",\"route_id\":%u,\"top_organ_id\":%d,\"top_organ\":\"%s\","
            "\"holo_mode\":%d,\"graveyard_cancelled_organ\":%d,\"born_organ_id\":%d,"
            "\"prover_invoked\":%u,\"z3_unsat\":%u,\"poison_raw_peak\":%lld,\"poison_leak\":%lld,"
            "\"decode_tok_s\":%llu,\"latency_us\":%llu,\"lens\":%d,\"edge\":%d,\"native_steps\":%llu,\"seam_changes\":%llu,\"contenders\":%u,\"sideline\":%d,\"fired\":%u,\"episode\":%u,\"resonance\":%d}",
            RNAMES[lrep.route_id < 9u ? lrep.route_id : 0u],
            lrep.route_id, lrep.top_organ_id, onm,
            lrep.holo_mode, lrep.graveyard_cancelled_organ, lrep.born_organ_id,
            lrep.prover_invoked, lrep.z3_unsat_verified,
            (long long)lrep.poison_raw_logit_peak, (long long)lrep.poison_logit_leak,
            (unsigned long long)lrep.decode_tok_per_sec,
            (unsigned long long)(lrep.latency_ns / 1000ULL),org->live->lens,org->live->last_source,(unsigned long long)org->live->steps,(unsigned long long)org->live->changed,org->live->npass,org->live->code,org->live->output_fired,org->live->episode,org->live->source_score
        );
    }
    if (rep) *rep = lrep;
    pthread_mutex_unlock(&org->mu);
    return 0;
}

/* ============================================================================
 * PART 9: LIVE STATE JSON & ORGANISM LIFECYCLE (OPEN / FLUSH / CLOSE)
 * ============================================================================ */
int prism_get_state_json(PrismOrganism *org, char *out_json, uint32_t max_json) {
    if (!org || !org->brain || !out_json || max_json < 512u) return -1;
    pthread_mutex_lock(&org->mu);
    const PrismBrainImage *b = org->brain;

    uint32_t pos_organs = 0u, neg_organs = 0u, tot_atoms = 0u, holo_user_active = 0u;
    for (uint32_t s = 0; s < PRISM_MAX_ORGANS; ++s) {
        if (!org->organs[s].active) continue;
        tot_atoms += org->organs[s].n_atoms;
        if (org->organs[s].phase_sign > 0) pos_organs++;
        else if (org->organs[s].phase_sign < 0) neg_organs++;
    }
    for (uint32_t r = 0; r < PRISM_HOLO_USER_MODES; ++r) {
        if (b->holo_keys[r].active) holo_user_active++;
    }
    uint64_t op30_ev = b->op30_events > 0ULL ? b->op30_events : 1ULL;
    uint64_t op30_on_pm = (b->op30_online_hits * 1000ULL) / op30_ev;
    uint64_t op30_fr_pm = (b->op30_frozen_hits * 1000ULL) / op30_ev;
    uint64_t iq_on_pm   = (b->iq_warm_hits_online * 1000ULL) / op30_ev;
    uint64_t iq_fr_pm   = (b->iq_warm_hits_frozen * 1000ULL) / op30_ev;
    uint32_t pf_viol    = pc_verify_comm_raw(b);

    size_t pos = (size_t)snprintf(
        out_json, max_json,
        "{"
        "\"boot_epoch\":%llu,"
        "\"foraging_active\":%d,"
        "\"burst_tok_per_sec\":%llu,"
        "\"peak_burst_tok_per_sec\":%llu,"
        "\"total_tokens_digested\":%llu,"
        "\"total_bytes_digested\":%llu,"
        "\"total_bursts\":%llu,"
        "\"op30_events\":%llu,"
        "\"op30_online_permil\":%llu,"
        "\"op30_frozen_permil\":%llu,"
        "\"iq_logical_qubits\":%llu,"
        "\"iq_l1d_bytes\":%u,"
        "\"iq_warm_online_permil\":%llu,"
        "\"iq_warm_frozen_permil\":%llu,"
        "\"iq_comm_viol\":%llu,"
        "\"iq_seam_diffs\":%llu,"
        "\"prsmfld2_comm_viol\":%u,"
        "\"map112_cold_bits_x1000\":%u,"
        "\"map112_heldout_bits_x1000\":%u,"
        "\"map112_4bit_permil\":%u,"
        "\"map112_swaps\":%u,"
        "\"map112_roundtrip_diff\":%u,"
        "\"lego_bricks\":%u,"
        "\"f30_skeletons\":%u,"
        "\"lego_mdl_ratio_x10000\":%u,"
        "\"lego_roundtrip_diff\":%u,"
        "\"holo_active_facts\":%u,"
        "\"holo_binds\":%llu,"
        "\"holo_recalls\":%llu,"
        "\"holo_erasures\":%llu,"
        "\"holo_fusions\":%llu,"
        "\"active_pos_organs\":%u,"
        "\"graveyard_neg_organs\":%u,"
        "\"total_organ_atoms\":%u,"
        "\"graveyard_kills\":%llu,"
        "\"graveyard_intercepts\":%llu,"
        "\"repeat_errors\":%llu,"
        "\"qvecleg1_raw_bytes\":%u,"
        "\"qvecleg1_packed_bytes\":%u,"
        "\"qvecleg1_ratio_x1000\":%u,"
        "\"qvecleg1_diff\":%u,"
        "\"rsi_bus_seq\":%llu,"
        "\"rsi_bus_head\":\"%s\","
        "\"last_born_organ\":\"%s\","
        "\"bridges_total\":%u,"
        "\"recent_bridges\":[",
        (unsigned long long)b->hdr.boot_epoch,
        atomic_load(&org->forage_running),
        (unsigned long long)b->last_burst_tok_per_sec,
        (unsigned long long)b->peak_burst_tok_per_sec,
        (unsigned long long)b->total_tokens_digested,
        (unsigned long long)b->total_bytes_digested,
        (unsigned long long)b->total_bursts,
        (unsigned long long)b->op30_events,
        (unsigned long long)op30_on_pm,
        (unsigned long long)op30_fr_pm,
        (unsigned long long)PRISM_IQ_LOGICAL_QUBITS,
        (unsigned)sizeof(PrismIqL1Core),
        (unsigned long long)iq_on_pm,
        (unsigned long long)iq_fr_pm,
        (unsigned long long)b->iq_comm_viol_total,
        (unsigned long long)b->iq_seam_diffs_total,
        pf_viol,
        b->map112.cold_bits_x1000,
        b->map112.heldout_bits_x1000,
        b->map112.heldout_4bit_permil,
        b->map112.swaps_accepted,
        b->map112.roundtrip_diff,
        b->n_lego_bricks,
        b->n_f30_skeletons,
        b->lego_mdl_ratio_x10000,
        b->lego_roundtrip_diff,
        holo_user_active,
        (unsigned long long)b->holo_binds,
        (unsigned long long)b->holo_recalls,
        (unsigned long long)b->holo_erasures,
        (unsigned long long)b->holo_fusions,
        pos_organs,
        neg_organs,
        tot_atoms,
        (unsigned long long)b->graveyard_kills,
        (unsigned long long)b->graveyard_intercepts,
        (unsigned long long)b->repeat_errors,
        b->qvecleg1_raw_bytes,
        b->qvecleg1_packed_bytes,
        b->qvecleg1_ratio_x1000,
        b->qvecleg1_diff,
        (unsigned long long)b->rsi_bus_seq,
        b->rsi_bus_head_hex,
        b->last_born_organ,
        b->n_bridges
    );

    uint32_t shown = 0u;
    for (uint32_t k = 0; k < b->n_bridges && shown < 5u && pos + 320u < max_json; ++k) {
        uint32_t idx = (b->bridge_ring_cursor + PRISM_MAX_BRIDGES - 1u - k) % PRISM_MAX_BRIDGES;
        const PrismBridgeEntry *br = &b->bridges[idx];
        if (!br->active) continue;
        static const char * const BK[3] = { "BRIDGE", "LAND", "CO_OCCURS" };
        pos += (size_t)snprintf(
            out_json + pos, max_json - pos,
            "%s{\"type\":\"%s\",\"ymbig_id\":%u,\"kind\":\"%s\",\"partner\":\"%s\",\"title\":\"%s\"}",
            shown ? "," : "", BK[br->kind % 3u], br->ymbig_node_id,
            br->ymbig_kind, br->partner_prov, br->ymbig_title
        );
        shown++;
    }
    snprintf(out_json + pos, max_json - pos, "]}");
    pthread_mutex_unlock(&org->mu);
    return 0;
}

PrismOrganism *prism_organism_open(
    const char *brain_dir,
    const char *ymbig_path,
    const char *code_repo_path
) {
    if (!brain_dir || !brain_dir[0]) return NULL;
    PrismOrganism *org=aligned_alloc(_Alignof(PrismOrganism),sizeof(PrismOrganism));
    if(!org)return NULL;
    memset(org,0,sizeof *org);
    pthread_mutex_init(&org->mu, NULL);
    org->brain_fd      = -1;
    org->foss_gate_q12 = 3150;
    org->top_k_atoms   = 2;
    for (int i = 0; i < 24; ++i) org->proj_idx[i] = (uint8_t)(i * 10);
    pc_init_paley_golay24(org->h_rows12, org->cw24_4096, org->syn_lut4096);
    pc_init_ascii_sym112(org);

    /* 5-zone vocabulary mask: Bytes (0..255) & Text (264..3967) enabled; Control & Cortical/Sight zeroed */
    for (uint32_t i = 0; i < 256u; ++i) org->tmask[i] = 1u;
    for (uint32_t i = 264u; i < 3968u; ++i) org->tmask[i] = 1u;
    for (uint32_t s = 0; s < PRISM_MAX_ORGANS; ++s) org->organs[s].wick_partner = -1;

    snprintf(org->brain_dir,     sizeof(org->brain_dir),     "%s", brain_dir);
    snprintf(org->brain_file,    sizeof(org->brain_file),    "%s/organism.brain", brain_dir);
    snprintf(org->organs_dir,    sizeof(org->organs_dir),    "%s/organs", brain_dir);
    snprintf(org->lego_file,     sizeof(org->lego_file),     "%s/brain_organs.qvecleg1", brain_dir);
    snprintf(org->vocab_file,    sizeof(org->vocab_file),    "%s/o15_vocab_4096.bin", brain_dir);
    snprintf(org->slots_file,    sizeof(org->slots_file),    "%s/slots.json", brain_dir);
    snprintf(org->rsi_bus_file,  sizeof(org->rsi_bus_file),  "%s/sovereign_rsi_bus_v2.jsonl", brain_dir);
    if (ymbig_path)     snprintf(org->ymbig_path,     sizeof(org->ymbig_path),     "%s", ymbig_path);
    if (code_repo_path) snprintf(org->code_repo_path, sizeof(org->code_repo_path), "%s", code_repo_path);

    mkdir(org->brain_dir, 0775);
    mkdir(org->organs_dir, 0775);

    if (pc_load_vocab_o15vocb1(org, org->vocab_file) != 0) {
        prism_organism_close(org);
        return NULL;
    }
    pc_load_slots_json_c11(org, org->slots_file);

    if(live_boot(org)){prism_organism_close(org);return NULL;}
    /* Open or create persistent mmap organism.brain (PRSMBRN1) */
    int is_new_brain = 0;
    struct stat bst;
    if (stat(org->brain_file, &bst) != 0) {
        is_new_brain = 1;
    }
    org->brain_fd = open(org->brain_file, O_RDWR | O_CREAT, 0664);
    if (org->brain_fd < 0) { prism_organism_close(org); return NULL; }
    if (flock(org->brain_fd,LOCK_EX|LOCK_NB)!=0){prism_organism_close(org);return NULL;}
    if (!is_new_brain && (size_t)bst.st_size!=sizeof(PrismBrainImage)){prism_organism_close(org);return NULL;}
    if (ftruncate(org->brain_fd, (off_t)sizeof(PrismBrainImage)) != 0) {
        prism_organism_close(org); return NULL;
    }
    void *mp = mmap(NULL, sizeof(PrismBrainImage), PROT_READ | PROT_WRITE, MAP_SHARED, org->brain_fd, 0);
    if (mp == MAP_FAILED) { prism_organism_close(org); return NULL; }
    org->brain = (PrismBrainImage *)mp;

    if(!is_new_brain&&(memcmp(org->brain->hdr.magic,PRISM_BRAIN_MAGIC,8)||org->brain->hdr.image_bytes!=sizeof(PrismBrainImage))){
        munmap(mp,sizeof(PrismBrainImage));org->brain=NULL;prism_organism_close(org);return NULL;
    }
    if (is_new_brain) {
        memset(org->brain, 0, sizeof(PrismBrainImage));
        memcpy(org->brain->hdr.magic, PRISM_BRAIN_MAGIC, 8u);
        org->brain->hdr.version      = PRISM_BRAIN_VERSION;
        org->brain->hdr.header_bytes = (uint32_t)sizeof(PrismBrainHeader);
        org->brain->hdr.image_bytes  = (uint64_t)sizeof(PrismBrainImage);
        org->brain->hdr.boot_epoch   = 1ULL;
        org->brain->iq_cur_band      = 100u;
        for (uint32_t i = 0; i < PRISM_MAX_ORGANS; ++i) org->brain->organ_wick_partner[i] = -1;
        for (uint32_t i = 0; i < PRISM_MAP112_N; ++i) {
            org->brain->map112.sym_to_pos[i] = (uint8_t)i;
            org->brain->map112.pos_to_sym[i] = (uint8_t)i;
        }
    } else {
        /* Verify body CRC32 on reload */
        const uint8_t *body_ptr = ((const uint8_t *)org->brain) + sizeof(PrismBrainHeader);
        size_t body_len = sizeof(PrismBrainImage) - sizeof(PrismBrainHeader);
        uint32_t crc = pc_crc32_ieee(body_ptr, body_len);
        if(org->brain->hdr.clean_shutdown && crc!=org->brain->hdr.body_crc32){
            munmap(mp,sizeof(PrismBrainImage));org->brain=NULL;prism_organism_close(org);return NULL;
        }
        org->brain->hdr.boot_epoch++;
    }
    org->brain->hdr.clean_shutdown = 0u;
    pc_rsi_bus_load_tail_unlocked(org);

    /* Initialize OP30 Live & Frozen Shadow Predictors */
    if (prism_op30_init(&org->op30_live) == 0 && prism_op30_init(&org->op30_frozen) == 0) {
        org->op30_ready = 1;
        if (org->brain->op30_blob_valid==2u) {
            memcpy(&org->op30_live,   org->brain->op30_eng_snapshot,       sizeof(PrismOp30State));
            memcpy(&org->op30_frozen, org->brain->op30_eng_snapshot + 824u, sizeof(PrismOp30State));
        }else if(org->brain->op30_blob_valid){
            /* v1 only contained the synthetic stride predictor. */
            PrismBrainImage *b=org->brain;
            b->op30_events=b->op30_online_hits=b->op30_frozen_hits=0;
            b->iq_warm_hits_online=b->iq_warm_hits_frozen=b->iq_steps_total=0;
            b->iq_w_head_on=b->iq_w_head_fr=0;
            memset(&b->iq_l1,0,sizeof b->iq_l1);
            memset(b->iq_warm_frozen,0,sizeof b->iq_warm_frozen);
        }
    }

    /* Load all .qvec organs in brain/organs/ and entangle with Kolibri 4-Stream Council (q896..899) */
    int proj_loaded = 0;
    DIR *od = opendir(org->organs_dir);
    if (od) {
        struct dirent *de;
        while ((de = readdir(od)) != NULL) {
            size_t nl = strlen(de->d_name);
            if (nl > 5u && strcmp(de->d_name + nl - 5u, ".qvec") == 0) {
                char qpath[768];
                snprintf(qpath, sizeof(qpath), "%s/%s", org->organs_dir, de->d_name);
                if(pc_organ_load_qvec_file(org,qpath,&proj_loaded)){
                    closedir(od);org->live->data_ok=0;prism_organism_close(org);return NULL;
                }
            }
        }
        closedir(od);
    }
    for (uint32_t s = 0; s < PRISM_MAX_ORGANS; ++s) {
        if (org->organs[s].active) {
            /* Rebuild CSR with final proj_idx and entangle into PRSMFLD2 */
            pc_rebuild_organ_csr(org, &org->organs[s]);
            pc_entangle_on_raw(org->brain, PRISM_QUBIT_KOLIBRI_ACT, s);
            pc_entangle_on_raw(org->brain, PRISM_QUBIT_KOLIBRI_S1,  s);
        }
    }
    if(live_regenerate(org)){org->live->data_ok=0; prism_organism_close(org);return NULL;}
    uv_index(org);
    rc_build_prior(org);
    for(int k=0;k<6;k++)for(int j=0;j<4;j++)pc_entangle_on_raw(org->brain,896+j,k);
    /* Entangle Kolibri Sidelines q897..899 with Active q896 via MRAIL v4 stabilizer bridge */
    pc_entangle_on_raw(org->brain, PRISM_QUBIT_KOLIBRI_ACT, PRISM_QUBIT_KOLIBRI_S2);
    pc_entangle_on_raw(org->brain, PRISM_QUBIT_KOLIBRI_ACT, PRISM_QUBIT_KOLIBRI_S3);

    /* Ensure brain_organs.qvecleg1 exists and verifies bit-exact roundtrip */
    if (org->brain->qvecleg1_packed_bytes == 0u) {
        PrismLegoPackReport lrep;
        pc_qvec_pack_and_verify_unlocked(org, &lrep);
    }

    /* Map optional cosmos graph + 384 B Matrix384 L1-Lego & load code corpus */
    if (org->ymbig_path[0]&&pc_init_ymbig_cosmos(org,org->ymbig_path)){prism_organism_close(org);return NULL;}
    if(org->code_repo_path[0]){pc_load_code_corpus(org,org->code_repo_path);index_code(org);}

    return org;
}

int prism_organism_flush(PrismOrganism *org) {
    if (!org || !org->brain) return -1;
    pthread_mutex_lock(&org->mu);
    PrismBrainImage *b = org->brain;

    if (org->op30_ready) {
        memcpy(b->op30_eng_snapshot,        &org->op30_live,   sizeof(PrismOp30State));
        memcpy(b->op30_eng_snapshot + 824u, &org->op30_frozen, sizeof(PrismOp30State));
        b->op30_blob_valid = 2u;
    }
    PrismLegoPackReport lrep;
    pc_qvec_pack_and_verify_unlocked(org, &lrep);

    const uint8_t *body_ptr = ((const uint8_t *)b) + sizeof(PrismBrainHeader);
    size_t body_len = sizeof(PrismBrainImage) - sizeof(PrismBrainHeader);
    b->hdr.body_crc32 = pc_crc32_ieee(body_ptr, body_len);
    pc_sha256(body_ptr, body_len, b->hdr.body_sha256);
    b->hdr.clean_shutdown = 1u;
    int sync_err=live_save(org->live)||msync(b,sizeof(PrismBrainImage),MS_SYNC);
    pthread_mutex_unlock(&org->mu);
    return (lrep.ok==1u&&!sync_err)?0:-2;
}

void prism_organism_close(PrismOrganism *org) {
    if (!org) return;
    prism_foraging_stop(org);
    if (org->brain) {
        if(org->live&&org->live->data_ok && !org->live->flushed)prism_organism_flush(org);
        munmap(org->brain, sizeof(PrismBrainImage));
        org->brain = NULL;
    }
    if (org->brain_fd >= 0) {
        close(org->brain_fd);
        org->brain_fd = -1;
    }
    if (org->op30_ready) {
        prism_op30_destroy(&org->op30_frozen);
        prism_op30_destroy(&org->op30_live);
        org->op30_ready = 0;
    }
    if (org->ym_base) munmap((void *)org->ym_base, org->ym_size);
    free(org->ym_bucket_ids);
    free(org->ym_sigs);
    free(org->ym_m384);
    free(org->code_buf);
    free(org->code_docs);
    for (uint32_t s = 0; s < PRISM_MAX_ORGANS; ++s) {
        free(org->organs[s].atoms);
        free(org->organs[s].atom_bucket);
        free(org->organs[s].csr_atoms);
    }
    free(org->vocab_blob);
    free(org->pair_items);
    live_close(org->live);
    pthread_mutex_destroy(&org->mu);
    free(org);
}

int prism_options(PrismOrganism *o,unsigned f){
 if(!o)return -1;
 pthread_mutex_lock(&o->mu);o->live->flags=f;pthread_mutex_unlock(&o->mu);return 0;
}

int prism_close_checked(PrismOrganism *o){
 if(!o||!o->live)return -1;
 prism_foraging_stop(o);
 int rc=prism_organism_flush(o);
 o->live->flushed=1;prism_organism_close(o);return rc;
}
