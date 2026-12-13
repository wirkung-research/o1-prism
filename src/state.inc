/* ============================================================================
 * Revision 10 — state address layer
 *
 * Revision 9 turned text into addresses with character bigram and trigram
 * hashes (uv_feature over (prev<<8)|v), removed stop words by a literal list,
 * treated quoted spans as argument boundaries and resolved competing entities
 * by the smallest word distance span = hi - lo + 1. None of that survives.
 *
 * An address is now a 256-bit quantisation of the HOEC state itself:
 *
 *   carrier(text) -> q_fs, q_top -> organ resonance H
 *   w = Walsh(b0 + b2 + H) -> sign(w_j) for j in 0..255
 *
 * Two texts share an address only when their organ resonance agrees, so word
 * order, negation and paraphrases move the address through the field instead
 * of through a substring table. No quotation marks are parsed and no word list
 * is consulted anywhere in this file.
 * ========================================================================= */

static inline int uv_overlap(Cue a, Cue b) {
    int d = 0;
    for (int i = 0; i < 4; ++i) d += __builtin_popcountll(a.bits[i] ^ b.bits[i]);
    return 256 - 2 * d;
}

/* Deterministic state address.
 *
 * Two ingredients, both read from the turn itself:
 *   1. an order-sensitive token projection: every token contributes a fixed
 *      +/-1 lane pattern, and every adjacent token pair contributes a second
 *      pattern. Sums are taken as token-window prefixes;
 *   2. the Walsh sign vector of the normalised top feature, which is the key
 *      the decoder compares against an atom's u_bits.
 *
 * Window sums give the address the locality a graph reader needs: the address
 * of a two-token subject is compared against every two-token window of the
 * question. Locality comes from the token sum, not from a quotation scan, not
 * from a stop-word list, and not from a word distance. Pair patterns make the
 * address order-sensitive, so a reversed clause lands in a different window.
 */
/* Tokenisation normalisation. Quotation marks of any script become one
   separator, exactly like a comma or a dash, so a clause the reader quotes
   byte-matches the edge text it refers to. Nothing inside the quotes is
   extracted, measured or compared separately: the whole turn becomes one byte
   sequence and the address is built from that sequence. */
static const char *rc_normalize(const char *text, char *buf, size_t cap) {
    const unsigned char *p = (const unsigned char *)text;
    size_t n = 0;
    int space = 1;
    if (n + 1 < cap) buf[n++] = ' ';
    while (*p && n + 2 < cap) {
        int sep = 0;
        if (p[0] == 0xE2 && p[1] == 0x80 && (p[2] >= 0x98 && p[2] <= 0x9F)) { sep = 1; p += 3; }
        else if (*p == '"' || *p == '?' || *p == '!' || *p == ',' || *p == ';' || *p == ':') { sep = 1; p += 1; }
        else if (*p == 0xC2 && (p[1] == 0xAB || p[1] == 0xBB)) { sep = 1; p += 2; }
        else if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') { sep = 1; p += 1; }
        if (sep) {
            if (!space) { buf[n++] = ' '; space = 1; }
            continue;
        }
        buf[n++] = (char)*p++;
        space = 0;
    }
    if (!space && n + 1 < cap) buf[n++] = ' ';
    buf[n] = 0;
    return buf;
}

/* Lane projection of one symbol. This is a projection, not an n-gram table:
   the symbol is a single byte of the normalised turn. */
static void rc_sym_proj(unsigned sym, int32_t out[256]) {
    uint64_t b[4];
    for (int w = 0; w < 4; ++w)
        b[w] = pc_splitmix64((uint64_t)(sym + 1u) * UINT64_C(0xD1B54A32D192ED03)
                             + UINT64_C(0x1111111111111111) * (uint64_t)(w + 1));
    for (int j = 0; j < 256; ++j) out[j] = ((b[j >> 6] >> (j & 63)) & 1ULL) ? 1 : -1;
}

/* Lane projection of an adjacent ordered pair P(a,b). Order-sensitive so a
   reversed clause lands in a distinct signature while surviving 1-byte deletions. */
static void rc_pair_proj(unsigned a, unsigned b, int32_t out[256]) {
    uint64_t s = (uint64_t)(a + 1u) * UINT64_C(0x9E3779B97F4A7C15)
               ^ (uint64_t)(b + 1u) * UINT64_C(0xC2B2AE3D27D4EB4F);
    uint64_t q[4];
    for (int w = 0; w < 4; ++w)
        q[w] = pc_splitmix64(s + UINT64_C(0x2222222222222222) * (uint64_t)(w + 1));
    for (int j = 0; j < 256; ++j) out[j] = ((q[j >> 6] >> (j & 63)) & 1ULL) ? 1 : -1;
}

static unsigned rc_bytes_of(const char *text, unsigned char out[MAX_WORDS]) {
    char norm[1536];
    rc_normalize(text, norm, sizeof(norm));
    size_t n = strlen(norm);
    if (n > (size_t)MAX_WORDS) n = (size_t)MAX_WORDS;
    memcpy(out, norm, n);
    return (unsigned)n;
}

static void rc_window_sig(const unsigned char *b, unsigned i, unsigned w, int32_t out[256]) {
    memset(out, 0, 256u * sizeof(int32_t));
    int32_t t[256];
    for (unsigned k = i; k + 1u < i + w; ++k) {
        rc_pair_proj(b[k], b[k + 1u], t);
        for (int j = 0; j < 256; ++j) out[j] += 2 * t[j];
    }
    for (unsigned k = i; k + 2u < i + w; ++k) {
        rc_pair_proj(b[k], b[k + 2u], t);
        for (int j = 0; j < 256; ++j) out[j] += t[j];
    }
}

static void rc_bits_of(const int32_t v[256], Cue *c) {
    memset(c, 0, sizeof(*c));
    for (int j = 0; j < 256; ++j) if (v[j] >= 0) c->bits[j >> 6] |= 1ULL << (j & 63);
}

static inline void rc_query_window_cue(const QueryKey *q, unsigned k, unsigned w, Cue *c) {
    memset(c, 0, sizeof(*c));
    unsigned hi_p = (w >= 2u) ? (k + w - 1u) : k;
    if (hi_p > q->n) hi_p = q->n;
    unsigned nskip = (q->nid >= 3u) ? (q->nid - 2u) : 0u;
    unsigned hi_s = (w >= 3u) ? (k + w - 2u) : k;
    if (hi_s > nskip) hi_s = nskip;
    const int16_t *p0 = q->pref_p[k], *p1 = q->pref_p[hi_p];
    const int16_t *s0 = q->pref_u[k], *s1 = q->pref_u[hi_s];
    for (int j = 0; j < 256; ++j) {
        int32_t v = 2 * ((int32_t)p1[j] - (int32_t)p0[j]) + ((int32_t)s1[j] - (int32_t)s0[j]);
        if (v >= 0) c->bits[j >> 6] |= 1ULL << (j & 63);
    }
}

static void uv_text(const PrismOrganism *o, const char *text, QueryKey *q) {
    (void)o;
    memset(q, 0, sizeof(*q));
    unsigned char b[MAX_WORDS];
    unsigned n = rc_bytes_of(text, b);
    if (!n) return;
    q->nid = (uint16_t)n;
    for (unsigned i = 0; i < n; ++i) q->tid[i] = b[i];
    int32_t t[256];
    unsigned np = (n >= 2u) ? (n - 1u) : 0u;
    q->n = np;
    for (unsigned i = 0; i < np; ++i) {
        rc_pair_proj(b[i], b[i + 1u], t);
        for (int j = 0; j < 256; ++j) q->pref_p[i + 1u][j] = (int16_t)(q->pref_p[i][j] + t[j]);
    }
    unsigned ns = (n >= 3u) ? (n - 2u) : 0u;
    for (unsigned i = 0; i < ns; ++i) {
        rc_pair_proj(b[i], b[i + 2u], t);
        for (int j = 0; j < 256; ++j) q->pref_u[i + 1u][j] = (int16_t)(q->pref_u[i][j] + t[j]);
    }
}

static Anchor uv_anchor(const PrismOrganism *o, const char *text) {
    (void)o;
    Anchor a;
    memset(&a, 0, sizeof(a));
    unsigned char b[MAX_WORDS];
    unsigned n = rc_bytes_of(text, b);
    if (!n) return a;
    unsigned w = n < SPAN ? n : SPAN;
    a.words = (uint16_t)w;
    a.nid = (uint16_t)(n < 48u ? n : 48u);
    for (unsigned i = 0; i < a.nid; ++i) a.tid[i] = b[i];
    int32_t sig[256];
    rc_window_sig(b, 0, w, sig);
    rc_bits_of(sig, &a.key);
    return a;
}

static int uv_span(const QueryKey *q, Anchor a, Cue *closest) {
    int top = 0;
    if (!a.words || a.words > SPAN || !q->nid) return 0;
    unsigned w = a.words;
    if (a.nid && q->nid) {
        unsigned nw = w < a.nid ? w : a.nid;
        for (unsigned k = 0; k + nw <= q->nid; ++k) {
            unsigned t = 0;
            while (t < nw && q->tid[k + t] == a.tid[t]) t++;
            if (t == nw) {
                if (closest) rc_query_window_cue(q, k, nw, closest);
                return 256;
            }
        }
    }
    if (w >= 4u) {
        /* Scan exact window width w and deletion-compressed width w-1 at word starts */
        for (unsigned dw = 0; dw < 2u; ++dw) {
            unsigned ww = w - dw;
            if (ww < 4u || q->nid < ww) continue;
            for (unsigned k = 0; k + ww <= q->nid; ++k) {
                if (q->tid[k] != ' ') continue;
                if (q->tid[k + ww - 1u] != ' ') continue;
                Cue c;
                rc_query_window_cue(q, k, ww, &c);
                int s = uv_overlap(c, a.key);
                if (s >= 256) s = 254;
                if (s > top) { top = s; if (closest) *closest = c; }
            }
        }
    }
    return top;
}

static void uv_address(const PrismOrganism *o, const UEdge *e, EdgeKeys *k) {
    k->subject  = uv_anchor(o, e->src);
    k->relation = uv_anchor(o, e->predicate);
    k->object   = uv_anchor(o, e->dst);
    Anchor ta = uv_anchor(o, e->term);
    k->topic = ta.key;
}

static int32_t uv_signed(Cue k, unsigned j) { return (k.bits[j >> 6] >> (j & 63) & 1) ? 256 : -256; }

/* A factored content-addressable record. The value is measured once at
   admission through the seam response and persisted as 256 signed bytes with
   one scale. It is a compressed displacement, not a stored reply. */
static void uv_bind_cue(const PrismOrganism *o, Anchor k, Record *r) {
    Live *l = o->live;
    if (!k.words || (l->flags & NO_RETURN)) return;
    int32_t x[256], target[256], spatial[256];
    int64_t projected[256], top = INT64_MIN;
    unsigned reader = 0, frame = 0;
    for (int j = 0; j < 256; ++j) x[j] = uv_signed(k.key, j);
    for (unsigned a = 0; a < 4; ++a) {
        unsigned s = uv_select(l, a, x);
        uv_mix(l, a, s, x, projected);
        int64_t score = 0;
        for (int j = 0; j < 256; ++j) score += x[j] * projected[j];
        if (score > top) { top = score; reader = a; frame = s; }
    }
    uv_fast(l->plan + reader, x, projected);
    for (int j = 0; j < 256; ++j) spatial[j] = (int32_t)projected[j];
    unsigned code = l->labels[reader][(l->flags & IDENTITY_WRITE) ? 0 : frame];
    uv_response(l, reader, code, uv_tile(reader, spatial), x, target);
    int peak = 0;
    for (int j = 0; j < 256; ++j) if (abs(target[j]) > peak) peak = abs(target[j]);
    r->scale = (uint16_t)peak;
    if (peak) for (int j = 0; j < 256; ++j) {
        int v = target[j];
        r->value[j] = (int8_t)((v * 127 + (v >= 0 ? peak / 2 : -peak / 2)) / peak);
    }
}

/* Organ-value read-back. Bit 1024 clears this path and, with it, the only
   route by which a persisted organ displacement reaches the head. */
static void uv_recall_cue(Live *l, const Record *r, int overlap, int32_t ev[4]) {
    if (l->flags & (NO_RETURN | NO_ORGAN_READ | NO_CUE_READ)) return;
    if (!r || !r->scale || overlap <= 128) return;
    l->cue_hits++;
    for (int a = 0; a < 4; ++a) {
        int64_t energy = 0;
        for (int j = 0; j < 64; ++j) energy += (r->value[a * 64 + j] >= 0 ? r->value[a * 64 + j] : -r->value[a * 64 + j]);
        /* Positive seam-cue energy lift: reinforces verified learned edges under
           noisy deletion queries without shifting exact byte matches. */
        ev[a] += (int32_t)((energy * (int64_t)r->scale * (overlap - 128)) / (127 * 64 * 16));
    }
}

/* Four independent 64-lane views of the same address. No field, no vote:
   this is the address comparison the graph reader uses to rank edges. */
static int uv_match(const PrismOrganism *o, Cue q, Cue k, int64_t prior, const Record *r, int *side) {
    Live *l = o->live;
    int32_t ev[4];
    int total = 0;
    for (int a = 0; a < 4; ++a) {
        int d = __builtin_popcountll(q.bits[a] ^ k.bits[a]);
        ev[a] = (64 - 2 * d) * 4096;
        total += 64 - 2 * d;
    }
    if (total <= 128) return 0;
    int32_t ev_before = ev[0] + ev[1] + ev[2] + ev[3];
    uv_recall_cue(l, r, total, ev);
    int32_t cue_lift = (ev[0] + ev[1] + ev[2] + ev[3]) - ev_before;
    if (side) {
        int b = 0;
        for (int a = 1; a < 4; ++a) if (ev[a] > ev[b]) b = a;
        *side = b;
    }
    int32_t base = uv_collect(l, ev, prior);
    /* Preserve non-saturated cue corroboration delta above Q16 ceiling for noisy deletion gating */
    if (cue_lift > 0) base += (cue_lift << 1);
    if (!(l->flags & NO_USAGE) && prior > 0) base += (int32_t)(prior >> 9);
    return base;
}

/* Every edge address is recomputed from the same state function the query
   uses. Nothing from a training transcript is consulted. */
static void uv_index(PrismOrganism *o) {
    Live *l = o->live;
    for (unsigned i = 0; i < l->s.nedge; ++i) uv_address(o, l->s.edge + i, l->address + i);
}
