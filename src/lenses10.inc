/* ============================================================================
 * Revision 10 prefill. Two admissions, one carrier.
 *
 *   stage 1  axis search over the learned seed differences. These are model
 *            model weights, not transcripts, so the search is a read of
 *            the frozen model and nothing else.
 *   stage 2  organ resonance. The 256-lane field H is assembled from the best
 *            atom of every routed organ, sealed by Sigma_a, admitted through
 *            the orthogonal nulling gate and written into the four bands.
 *
 * Stage 2 is gated by NO_ORGAN_READ (bit 1024). With that bit cleared the
 * second stage contributes exactly zero, so the ablation records a real signed
 * end-to-end delta instead of a telemetry counter.
 * ========================================================================= */
static int rc_probe(const PrismOrganism *o, const PrismHoecCarrier *h, const uint64_t *mask, int list) {
    int32_t fs[256], tp[256], x[256], y[256], d[4096] = {0}, s[5];
    int64_t quality = 0;
    pc_carrier_raw_features(h, fs, tp, NULL);
    pc_norm_centered_q12(fs, o->mu_fs_q16, x);
    pc_norm_centered_q12(tp, o->mu_top_q16, y);
    pc_exec_field_step(o, mask, PRISM_MODE_CLIFFORD_WICK, x, y, list, d, s,
                       NULL, NULL, NULL, NULL, NULL, NULL, &quality);
    return (int)quality;
}

static void rc_prefill(const PrismOrganism *org, PrismHoecCarrier *h, const uint64_t *mask, int list,
                       const uint16_t *ids, unsigned nids) {
    Live *l = org->live;
    if ((l->flags & (NO_LENS | NO_FIELD)) || !(mask[0] & 3u)) return;

    int best = rc_probe(org, h, mask, list), win = 0;
    PrismHoecCarrier selected = *h;

    for (int axis = 0; axis < 2; ++axis) {
        for (int sign = -1; sign <= 1; sign += 2) {
            PrismHoecCarrier cand = *h;
            int32_t *x[4] = {cand.b3, cand.b2, cand.b1, cand.b0};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 256; ++j)
                    x[i][j] += sign * l->seed->delta[axis][i][j];
            for (int j = 0; j < 40; ++j) cand.fast_p1[j] += sign * l->seed->prior[axis][j];
            int score = rc_probe(org, &cand, mask, list);
            if (score > best + (best >> 3)) { best = score; selected = cand; win = (axis + 1) * sign; }
        }
    }

    /* Stage 1.5: Contrast entity field (Bit 4 NO_USAGE). Runs BEFORE organ
       resonance scan so the scaffold is already suppressed when the 256D field
       H queries the routed organs. */
    if (!(l->flags & (NO_USAGE | NO_FIELD)) && nids) {
        PrismHoecCarrier cand = selected;
        rc_entity_field(org, ids, nids, &cand);
        if (l->rc.abstain) {
            best = 0; selected = cand; win = 8; l->shifts++;
        } else {
            int score = rc_probe(org, &cand, mask, list);
            if (l->rc.has_pol) {
                /* Re-run Stage 1 axis search on the Phase-pi cancelled carrier */
                PrismHoecCarrier pbest = cand;
                int bscore = score;
                for (int axis = 0; axis < 2; ++axis) {
                    for (int sign = -1; sign <= 1; sign += 2) {
                        PrismHoecCarrier ac = cand;
                        int32_t *x[4] = {ac.b3, ac.b2, ac.b1, ac.b0};
                        for (int i = 0; i < 4; ++i)
                            for (int j = 0; j < 256; ++j)
                                x[i][j] += sign * l->seed->delta[axis][i][j];
                        for (int j = 0; j < 40; ++j) ac.fast_p1[j] += sign * l->seed->prior[axis][j];
                        int sc2 = rc_probe(org, &ac, mask, list);
                        if (sc2 > bscore + (bscore >> 3)) { bscore = sc2; pbest = ac; }
                    }
                }
                best = bscore;
                selected = pbest;
                win = 8;
                l->shifts++;
            } else {
                if (score >= best) {
                    best = score;
                    selected = cand;
                    win = 8;
                    l->shifts++;
                }
                if (l->s.samples > 0u && best > 0) {
                    /* Trained brain: test double-pass contrast focusing (strictly gated by rc_probe > best + best>>3) */
                    PrismHoecCarrier cand2 = cand;
                    rc_entity_field(org, ids, nids, &cand2);
                    int sc2 = rc_probe(org, &cand2, mask, list);
                    if (sc2 > best + (best >> 3)) {
                        best = sc2;
                        selected = cand2;
                        win = 8;
                        l->shifts++;
                    }
                }
            }
        }
    }

    RcField *f = &l->rc;
    rc_field_init(f, org, mask);
    if (!(l->flags & NO_ORGAN_READ)) {
        int32_t fs[256], tp[256], qf[256], qt[256];
        pc_carrier_raw_features(&selected, fs, tp, NULL);
        pc_norm_centered_q12(fs, org->mu_fs_q16, qf);
        pc_norm_centered_q12(tp, org->mu_top_q16, qt);
        uint32_t na = 0;
        int64_t e = rc_scan_organs(org, mask, qf, qt, f->H, &na);
        f->scan_atoms = na;
        f->scan_energy = e;
        if (e) {
            /* Seam view selector (Bit 128 NO_VIEW): when active, try the Clifford
               seam views selected by the 4 readers uv_select(l, a, qt) (including
               corpus-trained view memory l->s.view[a].r) and choose the view whose
               non-commuting seam Sigma_k achieves the highest optical resonance. */
            int32_t H_raw[RC_DIM];
            memcpy(H_raw, f->H, sizeof(H_raw));
            uint32_t base_shift = f->shift;
            int n_views = (l->flags & NO_VIEW) ? 1 : ((l->s.samples > 0u) ? 8 : 4);
            int best_s2 = -1;
            PrismHoecCarrier best_cand = selected;
            RcField best_f = *f;
            for (int a = 0; a < n_views; ++a) {
                RcField tf = *f;
                memcpy(tf.H, H_raw, sizeof(H_raw));
                if (!(l->flags & NO_VIEW)) {
                    int ra = a & 3;
                    unsigned sv = uv_select(l, ra, qt);
                    uint32_t trained_off = 0u;
                    if (a >= 4) {
                        int64_t acc_r = 0;
                        for (int rk = 0; rk < 9; ++rk) acc_r ^= l->s.view[ra].r[rk];
                        trained_off = (uint32_t)(((uint64_t)acc_r >> 11) & 126u);
                    }
                    tf.shift = ((base_shift ^ (sv * 2u) ^ ((uint32_t)ra * 6u) ^ trained_off) | 1u) & 255u;
                }
                rc_commit_field(org, &tf);
                PrismHoecCarrier cand = selected;
                rc_write_carrier(&cand, &tf);
                int score = rc_probe(org, &cand, mask, list);
                if (score > best_s2) {
                    best_s2 = score;
                    best_cand = cand;
                    best_f = tf;
                }
            }
            *f = best_f;
            int margin = (l->s.samples > 0u && !(l->flags & NO_VIEW)) ? 0 : (best >> 4);
            if (best > 0 && best_s2 > best + margin) {
                best = best_s2;
                selected = best_cand;
                win = 7;
                f->accepted = 1u;
                l->shifts++;
            } else {
                f->accepted = 0u;
                memset(f->H, 0, sizeof(f->H));
            }
        }
    } else {
        memset(f->H, 0, sizeof(f->H));
        f->accepted = 0u;
        memset(f->W, 0, sizeof(f->W));
        f->nW = 0;
    }

    l->last_confidence = best;
    l->lens = win;
    if (win) {
        *h = selected;
        pc_mrail_commit_unlocked(org->brain, 1u, 16u, win, best, pc_fnv1a64(h, sizeof *h));
    }
}
