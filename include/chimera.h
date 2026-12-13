/* chimera.h — Standalone Zero-FP CoW C compiler sandbox for Chimera synthesis.
 * Owner & Author: David Tom Foss / Wirkung Inc. (https://wirku.ng)
 * License: PolyForm-Noncommercial-1.0.0
 */
#ifndef PRISM_CHIMERA_H
#define PRISM_CHIMERA_H
#include <stdint.h>
#include <stddef.h>

typedef struct {
    uint32_t ok;              /* every gate passed */
    int      compile_rc;      /* real gcc -c child exit code (0 = success) */
    int      assemble_rc;     /* standalone check status (0 = success) */
    int      exec_rc;         /* arithmetic probe status (0 = success) */
    int64_t  exec_value;      /* probe execution result */
    int64_t  expect_value;    /* expected result */
    uint32_t wx_bytes;        /* compiled object size bytes */
    uint32_t wx_verified;     /* verified flag */
    uint32_t wx_oracle_diff;  /* oracle differential (0 on match) */
    int64_t  wx_top_score;    /* top candidate score */
    uint32_t graveyard_sent;  /* 1 = compile/test failure -> Phase-pi (-1) */
    uint64_t elapsed_ns;
    char     sandbox_path[128];
} PrismChimeraSandboxReport;

int prism_chimera_cow_sandbox(const char *c_src, size_t c_len,
                              const char *asm_src, size_t asm_len,
                              int64_t a, int64_t b, int64_t c, int64_t d,
                              int64_t expect,
                              PrismChimeraSandboxReport *rep);
#endif
