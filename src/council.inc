/* Content retrieval over qualified joins. All candidate states use the
   SAME input prefix. Four physical signed views score the actual residual
   from the prefix to each learned lexical continuation. */
static uint64_t rail_query_key(const PrismOrganism *o,const char *in){
    const Live *l=o->live;
    const UState *s=&l->s;
    uint64_t fields[]={pc_fnv1a64(in,strlen(in)),pc_fnv1a64(s->view,sizeof s->view),
        pc_fnv1a64(s->binding,sizeof s->binding),pc_fnv1a64(s->digest,sizeof s->digest),
        s->raw_edges,s->mutations,l->flags,o->brain->total_bursts};
    return pc_fnv1a64(fields,sizeof fields);
}

/* Topic readers compare the observed successor against all four returns.
   A negative contribution stays negative through native M-Rail reduction. */
static int32_t edge_vote(PrismOrganism *o, const PrismHoecCarrier *start,
                         const char *suffix,int64_t prior,int *reader){
    Live *l=o->live;
    if(l->flags&NO_FIELD){*reader=0;return 0;}
    PrismHoecCarrier next=*start;
    uint16_t ids[256];
    int n=pc_vocab_encode(o,(const uint8_t*)suffix,strlen(suffix),ids,256);
    for(int j=0;j<n;j++)pc_carrier_step(&next,ids[j],0);
    int32_t fs[256],tp[256],q[256],e[4];
    pc_carrier_raw_features(&next,fs,tp,NULL);
    pc_norm_centered_q12(tp,o->mu_top_q16,q);
    *reader=0;
    for(int a=0;a<4;a++){
        int64_t dot=0;
        for(int j=0;j<256;j++)dot+=(int64_t)q[j]*l->head[a][j];
        e[a]=(int32_t)(dot/256);
        if(e[a]>e[*reader])*reader=a;
    }
    return uv_collect(l,e,prior);
}
static void start_readers(PrismOrganism *o,const char *in,PrismHoecCarrier *h){
    uint16_t ids[512];
    int n=pc_vocab_encode(o,(const uint8_t*)in,strlen(in),ids,512);
    pc_carrier_reset(h);
    for(int k=0;k<n;k++)pc_carrier_step(h,ids[k],0);
    int32_t fs[256],tp[256],x[256],y[256];
    pc_carrier_raw_features(h,fs,tp,NULL);
    pc_norm_centered_q12(fs,o->mu_fs_q16,x);
    pc_norm_centered_q12(tp,o->mu_top_q16,y);
    if(!(o->live->flags&NO_FIELD))uv_heads(o,x,y,5);
}
/* Organ-level resonance score of the query. This is the same key the decoder
   compares against an atom's u_bits, so a high score means the routed organ
   really does carry evidence for this turn. It replaces the substring span
   that Revision 9 used to decide whether an edge was about the question. */
static unsigned rc_organ_scores(PrismOrganism *o, const int32_t tp[256], int32_t sc[PRISM_MAX_ORGANS]) {
    int64_t w[256];
    uint64_t key[4] = {0, 0, 0, 0};
    for (int j = 0; j < 256; ++j) w[j] = (int64_t)tp[j];
    pc_fwht256_i64(w);
    for (int j = 0; j < 256; ++j) if (w[j] >= 0) key[j >> 6] |= 1ULL << (j & 63);
    memset(sc, 0, sizeof(int32_t) * PRISM_MAX_ORGANS);
    unsigned n = 0;
    for (unsigned id = 0; id < PRISM_MAX_ORGANS; ++id) {
        const QVecOrgan *organ = o->organs + id;
        if (!organ->active || organ->phase_sign <= 0 || !organ->n_atoms) continue;
        int best = 0;
        for (unsigned t = 0; t < organ->n_atoms; ++t) {
            const uint8_t *u = organ->atoms[t].u_bits_256;
            int dist = 0;
            for (int j = 0; j < 4; ++j) {
                uint64_t x;
                memcpy(&x, u + 8 * j, 8);
                dist += __builtin_popcountll(key[j] ^ x);
            }
            int ov = 256 - 2 * dist;
            if (ov > best) best = ov;
            if (best == 256) break;
        }
        sc[id] = best;
        n++;
    }
    return n;
}

/* Ranked candidate list. Ordering is a measurement of organ resonance plus
   observed edge frequency; correctness is decided later by generating both
   endpoints of the chain and comparing them with the stored edge text. The
   reader never trusts the ranking as evidence by itself. */
static unsigned thematic_list(PrismOrganism *o, const char *in, int *out, unsigned cap) {
    Live *l = o->live;
    UState *s = &l->s;
    if (!s->nedge || (l->flags & NO_GRAPH) || !cap) return 0;
    PrismHoecCarrier st;
    pc_carrier_reset(&st);
    uint16_t ids[512];
    int n = pc_vocab_encode(o, (const uint8_t *)in, strlen(in), ids, 512);
    for (int k = 0; k < n; ++k) pc_carrier_step(&st, ids[k], 0u);
    int32_t fs[256], tp[256], qt[256];
    pc_carrier_raw_features(&st, fs, tp, NULL);
    pc_norm_centered_q12(tp, o->mu_top_q16, qt);
    int32_t sc[PRISM_MAX_ORGANS];
    rc_organ_scores(o, qt, sc);

    int32_t best_sc[16];
    int best_id[16];
    unsigned nb = 0;
    for (unsigned k = 0; k < cap && k < 16u; ++k) { best_sc[k] = -2147483647; best_id[k] = -1; }
    for (unsigned i = 0; i < s->nedge; ++i) {
        const UEdge *e = &s->edge[i];
        if (e->organ == UINT32_MAX || e->organ >= PRISM_MAX_ORGANS) continue;
        int32_t v = sc[e->organ];
        if (e->organ + 1u < PRISM_MAX_ORGANS && sc[e->organ + 1u] > v) v = sc[e->organ + 1u];
        v += (int32_t)(e->hits > 64u ? 64 : e->hits);
        if (nb >= 1u && v <= best_sc[nb - 1u] && nb >= cap) continue;
        unsigned pos = nb < cap ? nb : cap - 1u;
        while (pos > 0 && v > best_sc[pos - 1]) {
            best_sc[pos] = best_sc[pos - 1];
            best_id[pos] = best_id[pos - 1];
            --pos;
        }
        best_sc[pos] = v;
        best_id[pos] = (int)i;
        if (nb < cap) nb++;
    }
    for (unsigned k = 0; k < nb; ++k) out[k] = best_id[k];
    /* An absolute resonance floor. Without it every turn becomes a graph
       question as soon as the brain carries edges, and an open dialogue is
       answered from an unrelated chain. The floor is the same null boundary the
       address layer uses. */
    if (nb && best_sc[0] < 96) nb = 0;
    if (nb) {
        l->npass = nb;
        l->source_score = best_sc[0];
    }
    return nb;
}

static int thematic(PrismOrganism *o,const char *in){
    int cand[1];
    if (!thematic_list(o, in, cand, 1u)) return -1;
    return cand[0];
}

/* Same-state read: withhold the write and M-Rail resume. No atom birth.
   Only ephemeral head buffers and per-process telemetry are updated. */
int prism_preview(PrismOrganism *o,const char *in,unsigned flags){
    if(!o||!in)return -1;
    pthread_mutex_lock(&o->mu);
    Live *l=o->live;
    unsigned saved=l->flags;
    int code=l->code; unsigned n=l->npass;
    uint64_t sig=l->last_sig;
    l->flags=flags|NO_RESUME;
    int idx=thematic(o,in);
    l->flags=saved;l->code=code;l->npass=n;l->last_sig=sig;
    pthread_mutex_unlock(&o->mu);
    return idx;
}
