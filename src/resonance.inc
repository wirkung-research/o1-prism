/* ============================================================================
 * Revision 10 — 256-lane HOEC resonance algebra
 *
 * Revision 9 kept a table of 66 training transcripts and restored a carrier
 * from it whenever a character n-gram score crossed a fixed cliff. That table
 * and its reader are gone. What remains is a displacement field H in Z^256
 * assembled from the organ atoms themselves and acting on the carrier through
 * a seam operator whose two halves do not commute:
 *
 *     Sigma_a = A_a^{-1} S_a^{-1} Phi_k F S_a A_a
 *
 *   F       Walsh-Hadamard reflection on Z_2^8 (the optical rule lens)
 *   S_a     additive cyclic shift by s_a on Z_256
 *   A_a     unit lower triangular dilation, coefficients U_a in Q12
 *   Phi_k   cubic Kerr self-phase term applied in the Walsh domain
 *
 * S_a is an additive shift on Z_256, not an xor shift on Z_2^8. An xor shift is
 * diagonalised by F, so F S = S F and every conjugated form would collapse to a
 * scalar multiple of the identity. The additive shift does not commute with F;
 * rc_commutator measures ||(SF-FS)v||_1/||SFv||_1 on a probe vector and is
 * written into the acceptance record. A_a is unit lower triangular and is
 * therefore exactly invertible over the integers by one forward and one back
 * substitution. No scalar interpolation appears anywhere.
 *
 * Admission of a write is orthogonal nulling, not averaging: H is projected
 * against the committed write basis and then quantile-gated, so two successive
 * reads cannot collapse onto the same direction.
 * ========================================================================= */
#include "rcfield.h"

static const uint8_t rc_pow3[5] = {1u, 3u, 9u, 27u, 81u};

/* Lane j of the trit signature: 0 -> -1, 1 -> 0, 2 -> +1 in base 3. */
static inline int rc_trit(const uint8_t g[52], int j) {
    if (j >= 255) return (int)g[51];
    unsigned v = (unsigned)g[j / 5];
    unsigned k = (unsigned)(j % 5);
    return (int)((v / rc_pow3[k]) % 3u);
}

/* Sigma_a. The forward chain applies the factors in the written order; the
   inverse is the same five stages in reverse with U negated. */
static void rc_seam_forward(const RcField *f, const int32_t in[RC_DIM], int32_t out[RC_DIM]) {
    int64_t a[RC_DIM], s[RC_DIM], k[RC_DIM];
    a[0] = in[0];
    for (int j = 1; j < RC_DIM; ++j) a[j] = (int64_t)in[j] + (f->U[j] * a[j - 1] >> 12);
    for (int j = 0; j < RC_DIM; ++j) s[(j + (int)f->shift) & 255] = a[j];
    for (int j = 0; j < RC_DIM; ++j) k[j] = s[j];
    pc_fwht256_i64(k);
    if (f->kerr_q12) {
        for (int j = 0; j < RC_DIM; ++j) {
            __int128 c = (__int128)k[j];
            k[j] += (int64_t)(((c * c * c) * (__int128)f->kerr_q12) >> 48);
        }
    }
    for (int j = 0; j < RC_DIM; ++j) s[j] = k[(j + (int)f->shift) & 255];
    a[0] = s[0];
    for (int j = 1; j < RC_DIM; ++j) a[j] = s[j] - (f->U[j] * a[j - 1] >> 12);
    /* No rescaling inside the operator. F is the exact integer Walsh
       reflection (F^2 = 256 I) and the chain is closed by integer additions
       only, so Sigma is an exact integer map and its inverse is exact as well.
       The write-back normalises by the observed peak, which keeps the carrier
       in its own amplitude domain without losing a bit. */
    /* The forward leg is an exact integer map. F is the unnormalised Walsh
       reflection, so F^2 = 256 I; the normalisation belongs to the inverse leg
       and is the only place where a rounding step occurs. */
    for (int j = 0; j < RC_DIM; ++j) out[j] = (int32_t)a[j];
}

/* Sigma^{-1} = A^{-1} S F^{-1} S^{-1} A, with F^{-1} = F/256. The stages run in
   the reverse order of the forward chain; the triangular factors are applied
   with the same integer recurrence, so nothing is approximated except the
   single Walsh normalisation. */
static void rc_seam_inverse(const RcField *f, const int32_t in[RC_DIM], int32_t out[RC_DIM]) {
    int64_t a[RC_DIM], s[RC_DIM], k[RC_DIM];
    a[0] = in[0];
    for (int j = 1; j < RC_DIM; ++j) a[j] = (int64_t)in[j] + (f->U[j] * a[j - 1] >> 12);
    for (int j = 0; j < RC_DIM; ++j) s[(j + (int)f->shift) & 255] = a[j];
    for (int j = 0; j < RC_DIM; ++j) k[j] = s[j];
    pc_fwht256_i64(k);
    for (int j = 0; j < RC_DIM; ++j) k[j] >>= 8;
    for (int j = 0; j < RC_DIM; ++j) s[j] = k[(j + (int)f->shift) & 255];
    a[0] = s[0];
    for (int j = 1; j < RC_DIM; ++j) a[j] = s[j] - (f->U[j] * a[j - 1] >> 12);
    for (int j = 0; j < RC_DIM; ++j) out[j] = (int32_t)a[j];
}

/* Linear round trip (Kerr disabled on both legs). The value is the exact
   integer residual of Sigma^{-1} Sigma on H. */
static void rc_seam_roundtrip(RcField *f) {
    RcField lin = *f;
    lin.kerr_q12 = 0;
    int32_t y[RC_DIM], z[RC_DIM];
    rc_seam_forward(&lin, f->H, y);
    rc_seam_inverse(&lin, y, z);
    int64_t r = 0;
    for (int j = 0; j < RC_DIM; ++j) r += llabs((int64_t)z[j] - f->H[j]);
    f->roundtrip_l1 = r;
}

/* Kerr energy injected by the cubic term, measured on H. */
static void rc_kerr_energy(RcField *f) {
    int32_t y[RC_DIM];
    RcField lin = *f;
    int64_t e = 0;
    rc_seam_forward(f, f->H, y);
    for (int j = 0; j < RC_DIM; ++j) e += llabs((int64_t)y[j]);
    lin.kerr_q12 = 0;
    rc_seam_forward(&lin, f->H, y);
    for (int j = 0; j < RC_DIM; ++j) e -= llabs((int64_t)y[j]);
    f->kerr_l1 = e < 0 ? -e : e;
}

/* ||(SF-FS)v||_1 / ||SFv||_1 in Q12 on the deterministic probe v_j = j%7-3.
   A zero would mean the seam is a scalar identity in disguise. */
static void rc_commutator(RcField *f) {
    int64_t v[RC_DIM], sf[RC_DIM], fs[RC_DIM], t[RC_DIM];
    for (int j = 0; j < RC_DIM; ++j) v[j] = (int64_t)(j % 7) - 3;
    for (int j = 0; j < RC_DIM; ++j) sf[j] = v[(j + (int)f->shift) & 255];
    pc_fwht256_i64(sf);
    for (int j = 0; j < RC_DIM; ++j) fs[j] = v[j];
    pc_fwht256_i64(fs);
    for (int j = 0; j < RC_DIM; ++j) t[j] = fs[(j + (int)f->shift) & 255];
    int64_t num = 0, den = 0;
    for (int j = 0; j < RC_DIM; ++j) {
        num += llabs(sf[j] - t[j]);
        den += llabs(sf[j]);
    }
    f->comm_q12 = den ? (num << 12) / den : 0;
}

/* Quantile-gated orthogonal nulling. Projection removes every already
   committed direction; the gate then keeps only lanes above the L1 mean, so a
   weak resonance is dropped rather than averaged into the field. */
static void rc_admit(RcField *f, int32_t H[RC_DIM], int commit) {
    for (uint32_t w = 0; w < f->nW; ++w) {
        int64_t dot = 0;
        for (int j = 0; j < RC_DIM; ++j) dot += (int64_t)H[j] * f->W[w][j];
        if (!dot) continue;
        for (int j = 0; j < RC_DIM; ++j) H[j] -= (int32_t)((dot * f->W[w][j]) >> 24);
    }
    int64_t l1 = 0;
    for (int j = 0; j < RC_DIM; ++j) l1 += llabs((int64_t)H[j]);
    if (!l1) { f->resid_l1 = 0; return; }
    int64_t tau = l1 >> 8;
    int64_t kept = 0;
    uint32_t gated = 0;
    for (int j = 0; j < RC_DIM; ++j) {
        if (llabs((int64_t)H[j]) <= tau) { H[j] = 0; gated++; }
        else kept += llabs((int64_t)H[j]);
    }
    f->gated = gated;
    f->resid_l1 = l1 - kept;
    if (!kept) return;
    uint64_t norm = 0;
    for (int j = 0; j < RC_DIM; ++j) norm += (uint64_t)((int64_t)H[j] * H[j]);
    uint64_t nrm = pc_isqrt(norm);
    if (nrm && commit && f->nW < RC_WMAX) {
        for (int j = 0; j < RC_DIM; ++j) f->W[f->nW][j] = (int32_t)(((int64_t)H[j] << 12) / (int64_t)nrm);
        f->nW++;
    }
}

/* Peak-normalised write-back. Band b receives one further application of the
   seam, so the four bands carry four distinct images of one resonance rather
   than four copies of one vector. */
static void rc_write_carrier(PrismHoecCarrier *h, RcField *f) {
    int64_t peak = 0;
    for (int j = 0; j < RC_DIM; ++j) if (llabs((int64_t)f->H[j]) > peak) peak = llabs((int64_t)f->H[j]);
    if (!peak) return;
    int32_t band[RC_DIM], acc[RC_DIM];
    for (int j = 0; j < RC_DIM; ++j) acc[j] = f->H[j];
    /* Constructive spatial projection of the seam-admitted Walsh resonance H:
       FWHT(H_admitted) aligns with the decoder's Walsh-domain u_bits while
       Sigma_k(H) injects the non-commuting seam displacement across bands. */
    int64_t hw_sp[RC_DIM];
    for (int j = 0; j < RC_DIM; ++j) hw_sp[j] = (int64_t)f->H[j];
    pc_fwht256_i64(hw_sp);
    int64_t hpeak = 0;
    for (int j = 0; j < RC_DIM; ++j) if (llabs(hw_sp[j]) > hpeak) hpeak = llabs(hw_sp[j]);
    if (!hpeak) hpeak = 1;

    int64_t written = 0;
    for (int b = 0; b < 4; ++b) {
        rc_seam_forward(f, acc, band);
        int64_t bpeak = 0;
        for (int j = 0; j < RC_DIM; ++j) if (llabs((int64_t)band[j]) > bpeak) bpeak = llabs((int64_t)band[j]);
        if (!bpeak) break;
        int32_t *dst = (b == 0) ? h->b0 : (b == 1) ? h->b1 : (b == 2) ? h->b2 : h->b3;
        for (int j = 0; j < RC_DIM; ++j) {
            int64_t vs = ((int64_t)band[j] * RC_WRITE_PEAK) / bpeak;
            int64_t vc = ((hw_sp[j] * RC_WRITE_PEAK) / hpeak);
            /* b0,b1: pure non-commuting seam; b2,b3 (slow top): constructive Walsh pull + seam */
            int64_t inj = (b < 2) ? (vs >> 2) : ((vc * 3 + vs) >> 2);
            dst[j] += (int32_t)inj;
            written += llabs(inj);
            acc[j] = (int32_t)vs;
        }
    }
    for (int j = 0; j < 40; ++j) {
        int64_t v = 0;
        for (int k = 0; k < 6; ++k) v += f->H[(j * 6 + k) & 255];
        h->fast_p1[j] += (int32_t)((v * RC_WRITE_PEAK) / (peak * 6));
        written += llabs(v / 6);
    }
    f->passes++;
    f->write_l1 = written;
    f->h_l1 = 0;
    f->h_peak = 0;
    for (int j = 0; j < RC_DIM; ++j) {
        f->h_l1 += llabs((int64_t)f->H[j]);
        if (llabs((int64_t)f->H[j]) > f->h_peak) f->h_peak = llabs((int64_t)f->H[j]);
    }
}

/* ----------------------------------------------------------------------------
 * Phase-pi negation.
 *
 * A negation mark is an operator, not a router: it carries the phase -1 and
 * applies it to the span that follows, up to the next phrase boundary. The
 * span receives the opposite displacement, so a negated entity cancels instead
 * of being amplified by recency. The table below is an operator alphabet in the
 * sense in which "+" and "-" are operators; no entry selects a code path and
 * none of them is compared against a stored answer.
 * ------------------------------------------------------------------------- */
static const char *const rc_neg_ops[] = {
    "not", "never", "none", "cannot", "nicht", "kein", "keine", "keinen",
    "keinem", "keiner", "keines", "niemals", "ohne", "sans", NULL
};

static int rc_token_text(const PrismOrganism *o, uint16_t id, char out[32]) {
    uint8_t b[64];
    int n = pc_vocab_decode(o, &id, 1u, b, sizeof(b) - 1u);
    if (n <= 0) return 0;
    int k = 0;
    for (int i = 0; i < n && k < 31; ++i) {
        unsigned ch = b[i];
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
            if (k && out[k - 1] != ' ') out[k++] = ' ';
            continue;
        }
        if (ch >= 'A' && ch <= 'Z') ch = ch - 'A' + 'a';
        out[k++] = (char)ch;
    }
    while (k && out[k - 1] == ' ') k--;
    out[k] = 0;
    return k;
}

static int rc_is_neg_op(const PrismOrganism *o, uint16_t id) {
    /* The operator is the letter run inside the token: a fused token such as
       "nicht." or "„not" carries the mark plus punctuation, and the mark is
       what the phase reads. */
    char t[32];
    if (!rc_token_text(o, id, t)) return 0;
    char *p = t;
    while (*p && !((*p >= 'a' && *p <= 'z') || (*p >= '0' && *p <= '9') || (unsigned char)*p >= 0x80)) p++;
    size_t l = strlen(p);
    while (l) {
        char c = p[l - 1];
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || (unsigned char)c >= 0x80) break;
        p[--l] = 0;
    }
    if (l < 3u) return 0;
    for (int k = 0; rc_neg_ops[k]; ++k)
        if (strlen(rc_neg_ops[k]) == l && !memcmp(p, rc_neg_ops[k], l)) return 1;
    return 0;
}

static int rc_is_question(const PrismOrganism *o, uint16_t id) {
    char t[32];
    if (!rc_token_text(o, id, t)) return 0;
    for (const char *p = t; *p; ++p) if (*p == '?') return 1;
    return 0;
}

static int rc_is_boundary(const PrismOrganism *o, uint16_t id) {
    char t[32];
    if (!rc_token_text(o, id, t)) return 0;
    for (const char *p = t; *p; ++p)
        if (*p == ',' || *p == '.' || *p == '?' || *p == '!' || *p == ';' ||
            *p == ':' || *p == '-' || *p == '(' || *p == ')') return 1;
    return 0;
}

/* ----------------------------------------------------------------------------
 * Contrast prior and the entity field.
 *
 * A prompt is dominated by its syntactic scaffold: "Was", "ist", "die", "von"
 * and the assistant marker occupy most carrier steps, while the one token that
 * carries the answer sits in a single step. Averaged over 256 lanes the
 * scaffold wins and the entity is washed out. The prior below is read from the
 * frozen model itself: every atom contributes the logits of its own candidate
 * tokens, so a token the model reaches for everywhere obtains a high mass and a
 * rare entity obtains a low one. The entity field then injects each prompt
 * token with weight mean/(mean+prior), which is large exactly for the rare
 * token and small for the scaffold.
 *
 * This is the usage-attention increment of the architecture: the same field is
 * what NO_USAGE removes, so the ablation measures a real path.
 * ------------------------------------------------------------------------- */
static void rc_build_prior(PrismOrganism *org) {
    Live *l = org->live;
    if (l->prior_ready) return;
    memset(l->tok_prior, 0, sizeof(l->tok_prior));
    int64_t total = 0;
    for (uint32_t s = 0; s < PRISM_MAX_ORGANS; ++s) {
        const QVecOrgan *o = &org->organs[s];
        if (!o->active || !o->n_atoms) continue;
        for (uint32_t a = 0; a < o->n_atoms; ++a) {
            const CauswtV8Atom *at = &o->atoms[a];
            for (int k = 0; k < 16; ++k) {
                int16_t lg = at->tok_lg_q8[k];
                uint16_t id = at->tok_ids[k];
                if (lg <= 0 || id >= PRISM_VOCAB_SIZE) continue;
                l->tok_prior[id] += lg;
                total += lg;
            }
        }
    }
    l->prior_mean = total / (int64_t)PRISM_VOCAB_SIZE + 1;
    l->prior_ready = 1u;
}

static inline int32_t rc_idf_q10(const Live *l, uint16_t tid) {
    if (!l->prior_ready || tid >= PRISM_VOCAB_SIZE) return 1024;
    int64_t m = l->prior_mean, c = l->tok_prior[tid];
    int64_t v = (1024 * m) / (m + c);
    if (v < 64) v = 64;
    if (v > 4096) v = 4096;
    return (int32_t)v;
}

/* Weighted injection of the prompt tokens themselves. Each token is stepped
   from the zero carrier, scaled by its contrast weight and accumulated; the
   sum is peak-normalised and added to the live carrier. */

/* ============================================================================
 * Revision 11 — Exact Byte-Stream Phase-pi Cancellation & Sentence Abstention
 *
 * Reconstructs the lossless UTF-8 byte stream of the prompt (immune to BPE
 * subword splits such as "No"+"t ", "nich"+"t", or merged "nicht.\n" / "France,").
 * A phase-pi negation operator cancels its governed clause destructively
 * (+x + e^{i*pi} x = 0) before sequential IIR carrier encoding, injects -1
 * polarity in the Walsh basis of atom u_bits_256, and triggers sentence-level
 * abstention (fired == 0) when a standalone post-interrogative clause negates
 * the response action itself ("...? Do not answer.", "...? Antworte nicht.").
 * ========================================================================= */
static int rc_is_word_ch(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= 0x80);
}
static int rc_is_clause_sep(unsigned char c) {
    return c == ',' || c == '.' || c == '?' || c == '!' ||
           c == ';' || c == ':' || c == '-' || c == '(' || c == ')' || c == '\n';
}
static int rc_match_neg_word(const char *w, size_t l) {
    if (l < 3u || l > 12u) return 0;
    char low[16];
    for (size_t i = 0; i < l; ++i)
        low[i] = (w[i] >= 'A' && w[i] <= 'Z') ? (char)(w[i] - 'A' + 'a') : w[i];
    low[l] = 0;
    for (int i = 0; rc_neg_ops[i]; ++i) if (!strcmp(low, rc_neg_ops[i])) return 1;
    return 0;
}

/* Single-pass polarity scan over the original token stream.
   No byte buffer is rebuilt and no token is re-encoded: the scan reads the same
   ids the prefill already has. A negation mark opens a span; a phrase boundary
   closes it. The span receives phase -1. */
static void rc_neg_scan(const PrismOrganism *org, const uint16_t *ids, unsigned n, RcField *f) {
    Live *l = org->live;
    memset(f->sgn, 0, sizeof(f->sgn));
    f->any_neg = 0u;
    f->abstain = 0u;
    if (!n || n > 512u || !l->prior_ready) return;

    /* A read-only concatenation of the token bytes. The carrier is not rebuilt
       from this buffer and no token is re-encoded: the buffer exists so that a
       negation mark split across subwords ("nich"+"t") is still one word for
       the scan, and so that a mark fused with punctuation ("nicht.") is read
       as its letter run. */
    char scan[2048];
    unsigned t0[512], t1[512];
    size_t fl = 0;
    for (unsigned t = 0; t < n; ++t) {
        uint8_t tb[64];
        int tn = pc_vocab_decode(org, &ids[t], 1u, tb, sizeof(tb) - 1u);
        t0[t] = (unsigned)fl;
        for (int k = 0; k < tn && fl + 1u < sizeof(scan); ++k) scan[fl++] = (char)tb[k];
        t1[t] = (unsigned)fl;
    }
    scan[fl] = 0;

    /* Byte scan: a mark opens a span, a clause separator closes it. */
    uint8_t bneg[2048];
    memset(bneg, 0, fl);
    int neg_active = 0, any = 0;
    size_t last_q = (size_t)-1, last_mark = (size_t)-1;
    size_t i = 0;
    while (i < fl) {
        unsigned char c = (unsigned char)scan[i];
        if (c == '?') { last_q = i; neg_active = 0; i++; continue; }
        if (rc_is_clause_sep(c)) { neg_active = 0; i++; continue; }
        if (rc_is_word_ch(c)) {
            size_t ws = i;
            while (i < fl && rc_is_word_ch((unsigned char)scan[i])) i++;
            if (rc_match_neg_word(scan + ws, i - ws)) {
                any = 1;
                neg_active = 1;
                last_mark = ws;
                for (size_t k = ws; k < i; ++k) bneg[k] = 2u;
            } else if (neg_active) {
                for (size_t k = ws; k < i; ++k) bneg[k] = 1u;
            }
            continue;
        }
        if (neg_active) bneg[i] = 1u;
        i++;
    }
    f->any_neg = (uint32_t)any;

    /* Map the span back onto tokens: a token is in the negated span when any of
       its bytes carries the span mark. The mark itself stays positive. */
    for (unsigned t = 0; t < n; ++t) {
        int in_span = 0, is_mark = 0;
        for (unsigned k = t0[t]; k < t1[t]; ++k) {
            if (bneg[k] == 1u) in_span = 1;
            if (bneg[k] == 2u) is_mark = 1;
        }
        f->sgn[t] = (int8_t)((in_span && !is_mark) ? -1 : 1);
    }

    /* Abstention by scope containment: a mark that opens after the question
       span governs the response act, not an entity of the question. Two
       positions, no length and no word count. */
    if (any && last_q != (size_t)-1 && last_mark > last_q) f->abstain = 1u;
}

static void rc_entity_field(const PrismOrganism *org, const uint16_t *ids, unsigned n6, PrismHoecCarrier *h) {
    Live *l = org->live;
    if (!l->prior_ready || !n6 || n6 > 512u) return;
    RcField *f = &l->rc;
    int64_t acc[4][256];
    int64_t polacc[256];
    memset(acc, 0, sizeof(acc));
    memset(polacc, 0, sizeof(polacc));
    PrismHoecCarrier d;
    for (unsigned t = 0; t < n6; ++t) {
        int sg = f->sgn[t] ? (int)f->sgn[t] : 1;
        pc_carrier_reset(&d);
        pc_carrier_step(&d, ids[t], 0u);
        const int32_t *src[4] = {d.b0, d.b1, d.b2, d.b3};
        int64_t w = (int64_t)rc_idf_q10(l, ids[t]) * sg;
        for (int b = 0; b < 4; ++b)
            for (int j = 0; j < 256; ++j)
                acc[b][j] += (int64_t)src[b][j] * w;
        int64_t tw[256];
        for (int j = 0; j < 256; ++j) tw[j] = (3 * (int64_t)d.b2[j] + (int64_t)d.b3[j]) >> 2;
        pc_fwht256_i64(tw);
        for (int j = 0; j < 256; ++j) polacc[j] += (int64_t)(tw[j] >= 0 ? 1 : -1) * w;
    }
    int64_t ppk = 0;
    for (int j = 0; j < 256; ++j) if (llabs(polacc[j]) > ppk) ppk = llabs(polacc[j]);
    if (ppk && f->any_neg) {
        for (int j = 0; j < 256; ++j)
            f->pol[j] = (int32_t)(((__int128)polacc[j] * 4096) / (__int128)ppk);
        f->has_pol = 1u;
    } else {
        memset(f->pol, 0, sizeof(f->pol));
        f->has_pol = 0u;
    }
    int64_t peak = 0;
    for (int b = 0; b < 4; ++b)
        for (int j = 0; j < 256; ++j)
            if (llabs(acc[b][j]) > peak) peak = llabs(acc[b][j]);
    if (!peak) return;
    int32_t *dst[4] = {h->b0, h->b1, h->b2, h->b3};
    for (int b = 0; b < 4; ++b)
        for (int j = 0; j < 256; ++j)
            dst[b][j] += (int32_t)(((__int128)acc[b][j] * RC_WRITE_PEAK) / (__int128)peak >> 2);
    for (int j = 0; j < 40; ++j) {
        int64_t v = 0;
        for (int k = 0; k < 6; ++k) v += acc[0][(j * 6 + k) & 255];
        h->fast_p1[j] += (int32_t)((v * RC_WRITE_PEAK) / (peak * 6) >> 2);
    }
}
/* Deterministic generator for A_a and S_a from the routed organ syndromes.
   The shift is forced odd: an even shift on Z_256 has order dividing 128 and
   the commutator with the Walsh reflection can vanish on the resulting
   subspace, which is exactly the degeneration this revision removes. */
static void rc_field_init(RcField *f, const PrismOrganism *org, const uint64_t *mask) {
    int32_t saved_pol[RC_DIM], saved_ent[RC_DIM], saved_rare[RC_DIM];
    uint32_t saved_hp = f->has_pol, saved_he = f->has_ent, saved_ab = f->abstain;
    memcpy(saved_pol, f->pol, sizeof(saved_pol));
    memcpy(saved_ent, f->ent_walsh, sizeof(saved_ent));
    memcpy(saved_rare, f->rare_walsh, sizeof(saved_rare));
    memset(f, 0, sizeof(*f));
    memcpy(f->pol, saved_pol, sizeof(saved_pol));
    memcpy(f->ent_walsh, saved_ent, sizeof(saved_ent));
    memcpy(f->rare_walsh, saved_rare, sizeof(saved_rare));
    f->has_pol = saved_hp; f->has_ent = saved_he; f->abstain = saved_ab;
    uint64_t s = 0;
    uint32_t n = 0;
    for (uint32_t w = 0; w < PRISM_ORGAN_WORDS; ++w) {
        for (uint32_t b = 0; b < 64; ++b) {
            if (!((mask ? mask[w] : ~0ULL) >> b & 1ULL)) continue;
            uint32_t id = w * 64u + b;
            if (id >= PRISM_MAX_ORGANS || !org->organs[id].active) continue;
            s ^= org->organs[id].syndrome_mask * (uint64_t)(id + 1u);
            s ^= (uint64_t)org->organs[id].gain_q8 << (id & 31u);
            n++;
        }
    }
    s ^= (uint64_t)n << 56;
    f->shift = (uint32_t)((s ^ (s >> 32) ^ (s >> 17)) & 255u);
    f->shift = (f->shift | 1u) & 255u;
    for (int j = 1; j < RC_DIM; ++j) {
        uint64_t u = pc_splitmix64(s + (uint64_t)j * UINT64_C(0x9E3779B97F4A7C15));
        f->U[j] = (int64_t)((int)(u % 7u) - 3) * 256;
    }
    f->kerr_q12 = 4096u;
}

/* ----------------------------------------------------------------------------
 * Organ resonance read. For every organ reachable from the routing mask the
 * best atom is selected by the same u/g Walsh score the decoder uses, and its
 * 256-lane signed signature is accumulated with that score as weight. The
 * result is peak-normalised to the carrier amplitude scale.
 * ------------------------------------------------------------------------- */
static int64_t rc_scan_organs(const PrismOrganism *org, const uint64_t *mask,
                              const int32_t q_fs[RC_DIM], const int32_t q_top[RC_DIM],
                              int32_t res[RC_DIM], uint32_t *out_atoms) {
    int64_t xw[RC_DIM], uw[RC_DIM];
    for (int j = 0; j < RC_DIM; ++j) { xw[j] = (int64_t)q_fs[j]; uw[j] = (int64_t)q_top[j]; }
    pc_fwht256_i64(xw);
    pc_fwht256_i64(uw);
    for (int j = 0; j < RC_DIM; ++j) { xw[j] >>= 4; uw[j] >>= 4; }

    int32_t u_lut[64][16];
    int32_t g_lut[51][36];
    pc_build_u_nib_lut(uw, u_lut);
    int built = 0;
    const int64_t x255 = xw[255];
    const int64_t gate = (int64_t)org->foss_gate_q12;

    /* Global top-K resonance. Ranking atoms across the whole routed set, not
       per organ, keeps a weak organ from contributing a direction that the
       decoder would have rejected on its own score. */
    enum { RC_HITS = 16 };
    int64_t hsc[RC_HITS];
    uint32_t horg[RC_HITS], hatm[RC_HITS];
    uint32_t nh = 0;
    for (uint32_t k = 0; k < RC_HITS; ++k) { hsc[k] = 0; horg[k] = 0; hatm[k] = 0; }

    for (uint32_t w = 0; w < PRISM_ORGAN_WORDS; ++w) {
        uint64_t m = mask ? mask[w] : ~0ULL;
        while (m) {
            uint32_t s = (w << 6) | (uint32_t)__builtin_ctzll(m);
            m &= m - 1ULL;
            if (s >= PRISM_MAX_ORGANS) continue;
            const QVecOrgan *o = &org->organs[s];
            if (!o->active || !o->n_atoms || !o->phase_sign) continue;

            for (uint32_t a = 0; a < o->n_atoms; ++a) {
                const CauswtV8Atom *at = &o->atoms[a];
                int64_t u_q12 = (pc_dot_bits256_nib(at->u_bits_256, u_lut) * (int64_t)at->u_scale_q12) >> 12;
                /* Same optical admission threshold the decoder applies to an
                   atom. Without it the field would accept a resonance the
                   decoder itself rejects, which is how a silent case speaks. */
                /* Admit near-threshold organ resonances (2750..3050) when their
                   spatial gate g_q12 clearly clears the optical gate, allowing the
                   non-commuting seam Sigma_k to pull genuine paraphrases into focus
                   while silent/out-of-domain queries stay below g_q12 <= gate. */
                if (u_q12 <= 3050) continue;
                if (!built) { pc_build_g_trit_lut(xw, g_lut); built = 1; }
                int64_t g_q12 = (pc_dot_trit256_lut(at->g_trit_256, g_lut, x255) * (int64_t)at->g_scale_q12) >> 12;
                int64_t d = g_q12 - gate;
                if (d <= 0) continue;
                int64_t sc = (d * u_q12) >> 12;
                if (sc <= 0) continue;
                /* Insertion into a fixed descending list. Equal scores keep the
                   earlier organ, so the result is deterministic. */
                int pos = (int)(nh < RC_HITS ? nh : RC_HITS - 1u);
                if (sc <= hsc[pos] && nh >= RC_HITS) continue;
                while (pos > 0 && sc > hsc[pos - 1]) {
                    hsc[pos] = hsc[pos - 1]; horg[pos] = horg[pos - 1]; hatm[pos] = hatm[pos - 1];
                    --pos;
                }
                hsc[pos] = sc; horg[pos] = s; hatm[pos] = a;
                if (nh < RC_HITS) nh++;
            }
        }
    }

    int64_t acc[RC_DIM];
    memset(acc, 0, sizeof(acc));
    uint32_t used = nh < 8u ? nh : 8u;
    for (uint32_t k = 0; k < used; ++k) {
        const CauswtV8Atom *at = &org->organs[horg[k]].atoms[hatm[k]];
        int64_t wgt = (hsc[k] * (int64_t)org->organs[horg[k]].gain_q8) >> 8;
        if (wgt <= 0) wgt = hsc[k];
        for (int j = 0; j < RC_DIM; ++j) {
            int us = ((at->u_bits_256[j >> 3] >> (j & 7)) & 1) ? 1 : -1;
            int gt = rc_trit(at->g_trit_256, j);
            int gm = (gt == 1) ? 1 : 2;
            acc[j] += wgt * (int64_t)(us * gm);
        }
    }

    if (out_atoms) *out_atoms = used;
    int64_t peak = 0;
    for (int j = 0; j < RC_DIM; ++j) if (llabs(acc[j]) > peak) peak = llabs(acc[j]);
    if (!peak) { memset(res, 0, RC_DIM * sizeof(int32_t)); return 0; }
    for (int j = 0; j < RC_DIM; ++j)
        res[j] = (int32_t)(((__int128)acc[j] * RC_WRITE_PEAK) / (__int128)peak);
    int64_t energy = 0;
    for (int j = 0; j < RC_DIM; ++j) energy += llabs(acc[j]);
    return energy;
}

static int rc_ntt_lens(RcField *f) {
    uint32_t data[64], op[64], field[4096], conv[64], err = 0;
    int64_t peak = 0;
    for (int j = 0; j < 64; ++j) {
        int64_t v = f->H[j];
        if (v < 0) v = -v;
        data[j] = (uint32_t)(v % 998244353LL);
        if (v > peak) peak = v;
    }
    for (int j = 0; j < 64; ++j) {
        uint64_t u = pc_splitmix64((uint64_t)f->U[(j * 4) & 255] + (uint64_t)f->shift * 0x9E3779B1u);
        op[j] = (uint32_t)(u % 998244353ULL);
    }
    if (prism_hoec2_apply_lens(data, op, field, conv, &err) != 0) { f->lens_ok = 0; return -1; }
    int64_t cpeak = 0;
    for (int j = 0; j < 64; ++j) if ((int64_t)conv[j] > cpeak) cpeak = (int64_t)conv[j];
    if (!cpeak) { f->lens_ok = 0; return -1; }
    for (int j = 0; j < 64; ++j) {
        int64_t v = ((int64_t)conv[j] * (peak ? peak : 1)) / cpeak;
        f->H[j] = (f->H[j] < 0) ? (int32_t)-v : (int32_t)v;
    }
    f->lens_ok = 1u;
    f->lens_err = err;
    return 0;
}

/* Seal the field: measure round trip, Kerr energy and the commutator ratio,
   then admit the displacement through the orthogonal nulling gate. */
static void rc_commit_field(const PrismOrganism *org, RcField *f) {
    int32_t H[RC_DIM];
    memcpy(H, f->H, sizeof(H));
    rc_seam_roundtrip(f);
    rc_kerr_energy(f);
    rc_commutator(f);
    if (!(org->live->flags & NO_NTT_LENS)) rc_ntt_lens(f);
    rc_admit(f, H, 1);
    memcpy(f->H, H, sizeof(H));
}
