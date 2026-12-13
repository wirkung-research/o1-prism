/*
 * prism_core.h — Unified Zero-FP C11 Sovereign Organism ABI (PRISM Organism)
 *
 * Owner & Author: David Tom Foss / Wirkung Inc. (https://wirku.ng)
 * License: PolyForm-Noncommercial-1.0.0
 *
 * Strictly compiled with:
 *   gcc -O3 -std=c11 -fPIC -shared -mgeneral-regs-only -mno-sse -mno-avx -mpopcnt -mbmi -mbmi2 -pthread
 * Verified: HW_FP === 0, BLAS === 0, Zero-NN standalone C11.
 */
#ifndef PRISM_CORE_H
#define PRISM_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRISM_BRAIN_MAGIC         "PRSMBRN1"
#define PRISM_BRAIN_VERSION       1u

#define PRISM_VOCAB_SIZE          4096u
#define PRISM_MAX_SLOTS           32u
#define PRISM_MAX_PROMPT_TOKS     512u
#define PRISM_MAX_PENDING_TOKS    96u
#define PRISM_MAX_ORGANS          512u
#define PRISM_ORGAN_WORDS         8u    /* 8 * 64 = 512 organ qubits */
#define PRISM_PF_QUBITS           1024u
#define PRISM_PF_WORDS            16u   /* 16 * 64 = 1024 stabilizer qubits */

#define PRISM_QUBIT_KOLIBRI_ACT   896u
#define PRISM_QUBIT_KOLIBRI_S1    897u
#define PRISM_QUBIT_KOLIBRI_S2    898u
#define PRISM_QUBIT_KOLIBRI_S3    899u

#define PRISM_MODE_MOE_ADDITIVE   0u
#define PRISM_MODE_CLIFFORD_WICK  1u

#define PRISM_HOLO_HEADS          4u
#define PRISM_HOLO_DIM            64u
#define PRISM_HOLO_USER_MODES     40u   /* Modes 0..39: associative facts */
#define PRISM_HOLO_CORPUS_MODES   24u   /* Modes 40..63: live 12T corpus discoveries */
#define PRISM_Q24_ONE             16777216LL
#define PRISM_MOEBIUS_MAX_Q24     16775538LL /* 0.9999 * 2^24 */

#define PRISM_IQ_LOGICAL_QUBITS   1000000ULL
#define PRISM_IQ_BAND_Q           64u
#define PRISM_IQ_TOTAL_BANDS      15625u
#define PRISM_IQ_HOT_Q            256u
#define PRISM_IQ_HOT_W            4u
#define PRISM_IQ_WARM_SLOTS       8u

#define PRISM_MAP112_N            112u
#define PRISM_MAX_LEGO_BRICKS     256u
#define PRISM_MAX_F30_SKELETONS   256u
#define PRISM_MAX_BRIDGES         256u

/* Route IDs selected organically by Body-Owned Router */
#define PRISM_ROUTE_QVEC_ORGAN    1u
#define PRISM_ROUTE_HOLO_BIND     2u
#define PRISM_ROUTE_HOLO_RECALL   3u
#define PRISM_ROUTE_HOLO_ERASE    4u
#define PRISM_ROUTE_COSMOS_BRIDGE 5u
#define PRISM_ROUTE_PROVE         6u
#define PRISM_ROUTE_KOLIBRI_HEAL  7u

/* 4,264-Byte Exact L1D 4-Band Optical Hypercodec Carrier (0 B/tok KV) */
typedef struct {
    int32_t  b0[256];
    int32_t  b1[256];
    int32_t  b2[256];
    int32_t  b3[256];
    int32_t  fast_p1[40];
    uint32_t iq_phase_acc;
    uint32_t step_count;
} PrismHoecCarrier;

_Static_assert(sizeof(PrismHoecCarrier) == 4264u, "4-Band HOEC Carrier must be exact 4,264 B");

/* Zero-FP Integer Holographic Kerr Cavity + Carrier Algebra State */
typedef struct {
    PrismHoecCarrier hoec;
    int64_t  depth_z_q24[PRISM_HOLO_DIM];      /* Log-complement evidence z <= 0 */
    int64_t  polarity_rho_q24[PRISM_HOLO_DIM]; /* Hyperbolic rapidity rho */
    int64_t  M[PRISM_HOLO_HEADS][PRISM_HOLO_DIM][PRISM_HOLO_DIM]; /* 4 x 64 x 64 Q24 rotors */
    uint64_t step_count;
} PrismHoloState;

/* Reports */
typedef struct {
    uint32_t threads_used;
    uint64_t tokens_ingested;
    uint64_t bytes_ingested;
    uint64_t elapsed_ns;
    uint64_t tok_per_sec;
    uint32_t carriers_fused;
    uint32_t bridges_mined;
    uint32_t lego_bricks_total;
    uint32_t f30_skeletons_total;
    uint32_t map112_swaps;
    uint32_t map112_roundtrip_diff;
    uint32_t lego_mdl_ratio_x10000;
    uint32_t lego_roundtrip_diff;
    uint32_t iq_comm_viol;
    uint32_t iq_seam_diffs;
} PrismIngestReport;

typedef struct {
    uint64_t logical_qubits;
    uint32_t hot_plus_warm_bytes;
    uint32_t steps_executed;
    uint32_t comm_viol_total;
    uint32_t seam_diffs_total;
    uint32_t q1_hits;
    uint32_t q1_n;
    uint32_t q4_online_hits;
    uint32_t q4_frozen_hits;
    uint32_t q4_n;
    uint32_t warm_hits_online;
    uint32_t warm_hits_frozen;
    uint64_t elapsed_ns;
} PrismIqStepReport;

typedef struct {
    uint32_t n_prompt_toks;
    uint32_t n_gen_toks;
    uint32_t fired_steps;
    uint32_t pointer_copies;
    uint32_t abstained;
    uint32_t top_domain_id;
    uint32_t top_organ_id;
    uint32_t organs_evaluated;
    uint32_t active_atoms;
    uint32_t mode;
    int64_t  poison_raw_logit_peak;
    int64_t  poison_logit_leak;
    uint64_t prefill_ns;
    uint64_t decode_ns;
    uint64_t total_ns;
    uint64_t decode_tok_per_sec;
} PrismQVecGenReport;

typedef struct {
    uint32_t ok;
    uint32_t organ_a;
    uint32_t organ_b;
    uint32_t dst_organ;
    uint64_t syn_a;
    uint64_t syn_b;
    uint64_t syn_and;
    uint32_t atoms_merged;
    uint32_t ai_calls;
    uint32_t comm_viol;
    uint64_t elapsed_ns;
} PrismChimeraReport;

typedef struct {
    uint32_t ok;
    uint32_t n_organs;
    uint32_t total_atoms;
    uint32_t raw_atom_bytes;
    uint32_t packed_bytes;
    uint32_t ratio_x1000;
    uint32_t pruefen_raw_bytes;
    uint32_t pruefen_mdl_bytes;
    uint32_t bit_exact_atom_diff;
    uint32_t bit_exact_byte_diff;
    uint32_t crc_ok;
    uint32_t sha256_ok;
    uint64_t pack_ns;
    uint64_t unpack_ns;
} PrismLegoPackReport;

typedef struct {
    uint32_t route_id;
    int32_t  top_organ_id;
    int32_t  holo_mode;
    int32_t  graveyard_cancelled_organ;
    int32_t  born_organ_id;
    uint32_t prover_invoked;
    uint32_t z3_unsat_verified;
    int64_t  poison_raw_logit_peak;
    int64_t  poison_logit_leak;
    uint64_t decode_tok_per_sec;
    uint64_t latency_ns;
} PrismConverseReport;

typedef struct PrismOrganism PrismOrganism;

/* Lifecycle */
PrismOrganism *prism_organism_open(
    const char *brain_dir,
    const char *ymbig_path,
    const char *code_repo_path
);
int  prism_organism_flush(PrismOrganism *org);
int prism_preview(PrismOrganism *,const char *,unsigned);
int prism_options(PrismOrganism *,unsigned);
int prism_live_json(PrismOrganism *,int,char *,size_t);
int prism_close_checked(PrismOrganism *);
void prism_organism_close(PrismOrganism *org);

/* Zero-FP Holographic Kerr Cavity M & Carrier Fusion */
int  prism_holo_bind(
    PrismOrganism *org,
    uint32_t wh_mode,
    const char *topic_key,
    const uint8_t *val_bytes,
    uint32_t val_len,
    uint8_t lang_de
);
int  prism_holo_recall(
    const PrismOrganism *org,
    uint32_t wh_mode,
    uint8_t *out_bytes,
    uint32_t max_len,
    int64_t *out_energy_q24
);
int  prism_holo_erase_key(PrismOrganism *org, uint32_t wh_mode);
int  prism_holo_fuse_carriers(PrismHoloState *dst_a, const PrismHoloState *src_b);
int  prism_holo_find_topic(const PrismOrganism *org, const char *query_utf8, int include_tombstoned);

/* Theorem X.1 Rational Mobius Usage-Attention (Q24, 0 exp()) */
int64_t prism_moebius_add_q24(int64_t u_q24, int64_t v_q24);
int64_t prism_moebius_odds_q24(int64_t u_q24);

/* 12-Thread > 1M tok/s Real Corpus Ingestion & Continuous Foraging */
int  prism_ingest_burst(
    PrismOrganism *org,
    uint32_t n_threads,
    uint32_t bytes_per_thread,
    PrismIngestReport *rep
);
int  prism_foraging_start(PrismOrganism *org, uint32_t n_threads, uint32_t burst_sleep_ms);
int  prism_foraging_stop(PrismOrganism *org);

/* 20,544 B L1D Infinite Qubit (1,000,000 Qubits) + OP30 Red-Dot + 384 B L1-Lego Cosmos */
int  prism_step_infinite_qubit(PrismOrganism *org, uint32_t n_steps, PrismIqStepReport *rep);
int  prism_op30_selftest(void);
int  prism_query_cosmos_bridges(
    PrismOrganism *org,
    const char *query_utf8,
    uint32_t top_k,
    char *out_text,
    uint32_t max_text,
    uint64_t *out_query_ns
);

/* QVec Organ Field, Clifford Stabilizers, Zero-AI Chimera, Prover+Z3, Graveyard, QVECLEG1 */
int  prism_qvec_generate(
    PrismOrganism *org,
    uint64_t mask_lo,
    uint32_t mode,
    const char *prompt_utf8,
    int is_tool,
    char *out_utf8,
    uint32_t max_utf8,
    PrismQVecGenReport *rep
);
int  prism_qvec_eval_prose_null(
    PrismOrganism *org,
    const char *prose_utf8,
    uint32_t *out_fired,
    int32_t *out_max_u,
    int32_t *out_max_g
);
int  prism_chimera_synthesize(
    PrismOrganism *org,
    uint32_t org_a,
    uint32_t org_b,
    uint32_t dst_org,
    const char *dst_name,
    PrismChimeraReport *rep
);
int  prism_graveyard_inject_poison_organ(
    PrismOrganism *org,
    uint32_t organ_id,
    const char *name,
    const char *prompt_utf8,
    const char *fake_ans_utf8,
    uint16_t gain_q8
);
int  prism_qvec_pack_and_verify(PrismOrganism *org, PrismLegoPackReport *rep);
int  prism_field_clifford_cz(PrismOrganism *org, uint32_t u, uint32_t v);
uint64_t prism_field_clifford_local_comp(PrismOrganism *org, uint32_t u);
uint32_t prism_field_verify_comm(const PrismOrganism *org);

/* Exact 64x64 2D-NTT Optical Rule Lens over F_998244353 */
#define PRISM_NTT_N    64u
#define PRISM_NTT_MOD  998244353u
#define PRISM_NTT_PRIM 3u

uint32_t prism_modpow(uint32_t base, uint32_t exp);
void     prism_ntt64(uint32_t a[PRISM_NTT_N], int invert);
int      prism_hoec2_apply_lens(
    const uint32_t data[PRISM_NTT_N],
    const uint32_t op[PRISM_NTT_N],
    uint32_t out_field[PRISM_NTT_N * PRISM_NTT_N],
    uint32_t out_conv[PRISM_NTT_N],
    uint32_t *out_max_err
);

/* Autonomous Body-Owned Plain-Text Conversation & Live Telemetry JSON */
int  prism_converse(
    PrismOrganism *org,
    const char *user_utf8,
    char *out_reply_utf8,
    uint32_t max_reply,
    char *out_prov_json,
    uint32_t max_prov,
    PrismConverseReport *rep
);
int  prism_get_state_json(PrismOrganism *org, char *out_json, uint32_t max_json);

#ifdef __cplusplus
}
#endif

#endif /* PRISM_CORE_H */
