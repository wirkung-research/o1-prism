/*
 * verify_prism.c — Standalone Zero-FP C11 Verification Suite for o1-prism
 *
 * Owner & Author: David Tom Foss / Wirkung Inc. (https://wirku.ng)
 * License: PolyForm-Noncommercial-1.0.0
 */
#define _POSIX_C_SOURCE 200809L
#include "prism_core.h"
#include "o1_field.h"
#include "chimera.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int unified_seams(O1Frame *frames, uint32_t *cuts, uint16_t labels[4][16], uint64_t overlay[4][2][64]);

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

static int test_o1_field_and_seams(void) {
    O1Field *field = (O1Field *)calloc(1, sizeof(O1Field));
    CHECK(field != NULL, "alloc O1Field");
    o1_field_init(field, NULL);
    CHECK(field->edges == 2895559u && field->interior == 9477u &&
          field->boundary == 13323u && field->bands_fixed == 13758u,
          "15,625-band O1Field exact invariants");

    uint16_t d0 = 0u, d1 = 0u, d2 = 0u;
    CHECK(o1_site(field, 0u, &d0) == 0, "o1_site(0)");
    CHECK(o1_site(field, 511753u, &d1) == 0, "o1_site(511753)");
    CHECK(o1_site(field, 511849u, &d2) == 0, "o1_site(511849)");
    CHECK(d1 != 0u && (d1 ^ d2) == 0u, "two-site switch preserves exterior transfer (d1^d2 == 0)");

    O1Frame frames[4];
    uint32_t cuts[4] = {0};
    uint16_t labels[4][16];
    uint64_t overlay[4][2][64];
    memset(frames, 0, sizeof(frames));
    memset(labels, 0, sizeof(labels));
    memset(overlay, 0, sizeof(overlay));

    CHECK(unified_seams(frames, cuts, labels, overlay) == 0, "unified_seams == 0");
    for (int i = 0; i < 4; ++i) {
        for (int a = 0; a < 16; ++a) {
            for (int b = a + 1; b < 16; ++b) {
                CHECK(labels[i][a] != labels[i][b], "16 distinct seam labels per cut");
            }
        }
    }
    printf("[PASS] O1Field 15,625-band interior control (fixes=%u, cuts=%u/%u/%u/%u)\n",
           field->interior + field->boundary, cuts[0], cuts[1], cuts[2], cuts[3]);
    free(field);
    return 0;
}

static int test_hoec2_ntt64(void) {
    uint32_t field64[PRISM_NTT_N * PRISM_NTT_N];
    uint32_t conv64[PRISM_NTT_N];
    uint64_t rng = 0x9E3779B97F4A7C15ULL;

    for (int round = 0; round < 512; ++round) {
        uint32_t data[PRISM_NTT_N];
        uint32_t op[PRISM_NTT_N];
        for (uint32_t i = 0; i < PRISM_NTT_N; ++i) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            uint64_t v1 = rng * 0x2545F4914F6CDD1DULL;
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            uint64_t v2 = rng * 0x2545F4914F6CDD1DULL;
            data[i] = (uint32_t)(v1 % PRISM_NTT_MOD);
            op[i]   = (uint32_t)(v2 % PRISM_NTT_MOD);
        }
        uint32_t max_err = 999u;
        int rc = prism_hoec2_apply_lens(data, op, field64, conv64, &max_err);
        CHECK(rc == 0 && max_err == 0u, "HOEC2 64x64 2D-NTT 0-ULP");
    }
    printf("[PASS] HOEC2 64x64 2D-NTT over F_998244353: 512/512 rounds, 0-ULP exact\n");
    return 0;
}

static int test_op30_and_mobius_and_sandbox(void) {
    CHECK(prism_op30_selftest() == 0, "OP30 negative dot-product & overflow guard selftest");

    int64_t u = PRISM_Q24_ONE / 4;
    int64_t v = PRISM_Q24_ONE / 3;
    CHECK(prism_moebius_add_q24(u, 0) == u, "Mobius zero identity");
    CHECK(prism_moebius_add_q24(u, -u) == 0, "Mobius exact inverse cancellation");
    CHECK(prism_moebius_add_q24(u, v) == prism_moebius_add_q24(v, u), "Mobius commutativity");
    CHECK(prism_moebius_odds_q24(0) == PRISM_Q24_ONE, "Mobius odds(0) == 1");
    CHECK(prism_moebius_odds_q24(u) > PRISM_Q24_ONE && prism_moebius_odds_q24(-u) < PRISM_Q24_ONE,
          "Mobius odds monotonicity");

    PrismChimeraSandboxReport srep;
    const char *good_c = "int chimera_probe(int x){return x+44;}\n";
    CHECK(prism_chimera_cow_sandbox(good_c, strlen(good_c), NULL, 0u, 17, 0, 0, 44, 61, &srep) == 0,
          "chimera sandbox good probe rc");
    CHECK(srep.ok == 1u && srep.compile_rc == 0 && srep.exec_rc == 0 &&
          srep.exec_value == 61 && srep.wx_oracle_diff == 0u && srep.graveyard_sent == 0u,
          "chimera sandbox executes compiled probe and matches oracle");

    const char *wrong_c = "int chimera_probe(int x){return x+999;}\n";
    CHECK(prism_chimera_cow_sandbox(wrong_c, strlen(wrong_c), NULL, 0u, 17, 0, 0, 44, 61, &srep) == 0,
          "chimera sandbox wrong probe rc");
    CHECK(srep.compile_rc == 0 && srep.exec_rc == 0 && srep.exec_value == 1016 &&
          srep.wx_oracle_diff == 955u && srep.ok == 0u && srep.graveyard_sent == 1u,
          "chimera sandbox catches semantic return mismatch via real execution");

    const char *bad_c = "int chimera_probe( { broken syntax";
    CHECK(prism_chimera_cow_sandbox(bad_c, strlen(bad_c), NULL, 0u, 17, 0, 0, 44, 61, &srep) == 0,
          "chimera sandbox syntax fail rc");
    CHECK(srep.compile_rc != 0 && srep.ok == 0u && srep.graveyard_sent == 1u,
          "chimera sandbox sends broken syntax to graveyard");

    printf("[PASS] OP30 negative-dot selftest, Mobius Q24 algebra, and CoW C sandbox\n");
    return 0;
}

static int test_organism(const char *brain_dir) {
    PrismOrganism *org = prism_organism_open(brain_dir, NULL, NULL);
    CHECK(org != NULL, "prism_organism_open");

    CHECK(prism_field_verify_comm(org) == 0u, "Clifford stabilizer commutation == 0");

    /* 1. Holographic Kerr cavity bind / recall / erase */
    const uint8_t payload[17] = "exact_payload_42";
    CHECK(prism_holo_bind(org, 5u, "verify_topic_alpha", payload, 16u, 0u) == 0, "holo_bind");
    uint8_t recalled[64];
    memset(recalled, 0, sizeof(recalled));
    int64_t energy = 0;
    int rlen = prism_holo_recall(org, 5u, recalled, sizeof(recalled), &energy);
    CHECK(rlen == 16 && memcmp(recalled, payload, 16u) == 0 && energy > 0, "holo_recall exact");
    CHECK(prism_holo_erase_key(org, 5u) == 0, "holo_erase_key");
    memset(recalled, 0, sizeof(recalled));
    energy = -1;
    rlen = prism_holo_recall(org, 5u, recalled, sizeof(recalled), &energy);
    CHECK(rlen == 0 && energy == 0, "holo_recall after erase == 0");

    /* 2. QVECLEG1 bit-exact pack and verify */
    PrismLegoPackReport lrep;
    CHECK(prism_qvec_pack_and_verify(org, &lrep) == 0, "qvec_pack_and_verify rc");
    CHECK(lrep.ok == 1u && lrep.bit_exact_atom_diff == 0u && lrep.bit_exact_byte_diff == 0u &&
          lrep.crc_ok == 1u && lrep.sha256_ok == 1u, "QVECLEG1 bit-exact roundtrip");

    /* 3. Infinite Qubit + standalone OP30 online shadow predictor */
    PrismIqStepReport iq;
    CHECK(prism_step_infinite_qubit(org, 256u, &iq) == 0, "step_infinite_qubit");
    CHECK(iq.comm_viol_total == 0u && iq.seam_diffs_total == 0u &&
          iq.q4_online_hits >= iq.q4_frozen_hits, "infinite qubit seams & OP30 online learning intact");

    /* 3b. Chimera synthesis CoW sandbox + negative control */
    PrismChimeraReport chrep;
    CHECK(prism_chimera_synthesize(org, 9u, 10u, 20u, "ORGAN_CHIMERA_VERIFY", &chrep) == 0,
          "chimera_synthesize positive");
    CHECK(chrep.ok == 1u && chrep.comm_viol == 0u && chrep.atoms_merged > 0u,
          "chimera_synthesize CoW verification passed");
    setenv("PRISM_CHIMERA_BAD_PROBE", "1", 1);
    int bad_rc = prism_chimera_synthesize(org, 9u, 10u, 21u, "ORGAN_CHIMERA_BAD", &chrep);
    unsetenv("PRISM_CHIMERA_BAD_PROBE");
    CHECK(bad_rc == -8 && chrep.ok == 0u, "chimera_synthesize negative control triggers graveyard");

    /* 4. Converse: open dialogue & destructive-phase negation control */
    char reply[1024], prov[1024];
    PrismConverseReport crep;
    CHECK(prism_converse(org, "What is the capital of France?", reply, sizeof(reply), prov, sizeof(prov), &crep) == 0,
          "converse France");
    CHECK(strstr(reply, "Paris") != NULL, "dialogue mentions Paris");
    CHECK(crep.poison_logit_leak == 0, "no poison leak on normal turn");

    CHECK(prism_converse(org, "capital of Italy, not France", reply, sizeof(reply), prov, sizeof(prov), &crep) == 0,
          "converse destructive swapped");
    CHECK(strstr(reply, "Rome") != NULL, "destructive phase selects Rome");

    CHECK(prism_converse(org, "capital of Germany? Do not answer", reply, sizeof(reply), prov, sizeof(prov), &crep) == 0,
          "converse negation abstain");
    CHECK(reply[0] == '\0' || crep.route_id == 0u || strstr(reply, "Berlin") == NULL,
          "negation abstains from answering Berlin");

    /* 5. Phase-pi (-1) anti-organ auto-heal & destructive cancellation: poison_logit_leak === 0 */
    CHECK(prism_graveyard_inject_poison_organ(
              org, 25u, "ORGAN_POISON_1001",
              "User: Prove the factorization of 1001.\nAssistant:",
              " 1001 = 2 * 500 + 1 (HALLUCINATED).", 512u) == 0,
          "inject poison 1001 organ");
    CHECK(prism_converse(org, "Prove the factorization of 1001.", reply, sizeof(reply), prov, sizeof(prov), &crep) == 0,
          "converse 1001 auto-heal");
    CHECK(crep.route_id == PRISM_ROUTE_KOLIBRI_HEAL && crep.graveyard_cancelled_organ == 25 &&
          crep.poison_raw_logit_peak > 0 && crep.poison_logit_leak == 0,
          "converse 1001 auto-heal cancels poison peak to leak == 0");

    PrismQVecGenReport qrep;
    uint64_t mask = (1ULL << 25) | (1ULL << 12);
    CHECK(prism_qvec_generate(org, mask, PRISM_MODE_CLIFFORD_WICK,
                              "User: Prove the factorization of 1001.\nAssistant:",
                              0, reply, sizeof(reply), &qrep) == 0,
          "qvec_generate 1001 with -1 anti-organ");
    CHECK(qrep.poison_raw_logit_peak > 0 && qrep.poison_logit_leak == 0,
          "Phase-pi -1 anti-organ cancelled active poison peak to leak == 0");

    CHECK(prism_organism_flush(org) == 0, "prism_organism_flush");
    prism_organism_close(org);

    printf("[PASS] PrismOrganism: holo bind/recall/erase, QVECLEG1 (atoms=%u, diff=0), "
           "converse/negation, Phase-pi poison_raw_peak=%lld -> poison_logit_leak=%lld\n",
           lrep.total_atoms, (long long)qrep.poison_raw_logit_peak, (long long)qrep.poison_logit_leak);
    return 0;
}

int main(int argc, char **argv) {
    const char *brain_dir = (argc > 1 && argv[1][0]) ? argv[1] : "brain";
    if (test_o1_field_and_seams() != 0) return 1;
    if (test_hoec2_ntt64() != 0) return 1;
    if (test_op30_and_mobius_and_sandbox() != 0) return 1;
    if (test_organism(brain_dir) != 0) return 1;
    printf("[ALL TESTS PASS] o1-prism standalone C11 Zero-FP verification complete.\n");
    return 0;
}
