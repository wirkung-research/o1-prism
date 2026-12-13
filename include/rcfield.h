/* Revision 10 — seam field layout. Shared by live.h and resonance.inc so that
   the live organism owns one field instead of allocating per call. */
#pragma once
#include <stdint.h>

enum { RC_DIM = 256, RC_WMAX = 8, RC_WRITE_PEAK = 3072 };

typedef struct {
    int32_t  H[RC_DIM];          /* live displacement, Q12                */
    int32_t  W[RC_WMAX][RC_DIM]; /* committed orthonormal write basis     */
    int64_t  U[RC_DIM];          /* unit lower triangular generator, Q12  */
    uint32_t nW, passes, gated, shift, kerr_q12, accepted, scan_atoms, lens_ok, lens_err;
    int32_t  pol[RC_DIM];        /* signed polarity field, Q10      */
    uint32_t has_pol;
    int32_t  ent_walsh[RC_DIM];
    int32_t  rare_walsh[RC_DIM];
    uint32_t has_ent;
    uint32_t abstain;
    uint32_t any_neg;
    int8_t   sgn[512];
    int64_t  h_l1, h_peak, resid_l1, write_l1, comm_q12, kerr_l1, roundtrip_l1, scan_energy;
} RcField;
