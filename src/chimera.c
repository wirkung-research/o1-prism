/* chimera.c — Standalone Zero-FP CoW C compiler & execution sandbox for Chimera synthesis.
 * Owner & Author: David Tom Foss / Wirkung Inc. (https://wirku.ng)
 * License: PolyForm-Noncommercial-1.0.0
 * Zero-FP (-mgeneral-regs-only -mno-sse -mno-avx), HW_FP === 0, BLAS === 0.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>

#include "chimera.h"

static uint64_t chim_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int chim_compile_cow(const char *dir, const char *c_src, size_t c_len, uint32_t *out_obj_bytes) {
    if (!c_src || c_len == 0u) return -2;
    char c_path[256], o_path[256];
    snprintf(c_path, sizeof c_path, "%s/chimera.c", dir);
    snprintf(o_path, sizeof o_path, "%s/chimera.o", dir);
    int fd = open(c_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -2;
    ssize_t wr = write(fd, c_src, c_len);
    close(fd);
    if (wr != (ssize_t)c_len) return -3;

    pid_t pid = fork();
    if (pid < 0) return -4;
    if (pid == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        execlp("gcc", "gcc", "-c", "-std=c11", "-mgeneral-regs-only",
               "-mno-sse", "-mno-avx", "-o", o_path, c_path, (char *)NULL);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -5;
    if (WIFEXITED(status)) {
        int rc = WEXITSTATUS(status);
        if (rc == 0 && out_obj_bytes) {
            struct stat st;
            if (stat(o_path, &st) == 0 && st.st_size > 0) {
                *out_obj_bytes = (uint32_t)st.st_size;
            }
        }
        return rc;
    }
    return -6;
}

static int chim_link_and_exec_cow(const char *dir, int64_t a,
                                  int *out_link_rc, int *out_exec_rc, int64_t *out_val) {
    char drv_c[256], drv_bin[256], obj_path[256];
    snprintf(drv_c, sizeof drv_c, "%s/driver.c", dir);
    snprintf(drv_bin, sizeof drv_bin, "%s/driver", dir);
    snprintf(obj_path, sizeof obj_path, "%s/chimera.o", dir);

    char drv_src[512];
    int dlen = snprintf(
        drv_src, sizeof drv_src,
        "#include <stdint.h>\n"
        "#include <unistd.h>\n"
        "extern int chimera_probe(int);\n"
        "int main(void) {\n"
        "    int64_t val = (int64_t)chimera_probe(%d);\n"
        "    if (write(1, &val, sizeof(val)) != (ssize_t)sizeof(val)) return 2;\n"
        "    return 0;\n"
        "}\n",
        (int)a
    );
    if (dlen <= 0 || (size_t)dlen >= sizeof drv_src) return -1;

    int fd = open(drv_c, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -2;
    ssize_t wr = write(fd, drv_src, (size_t)dlen);
    close(fd);
    if (wr != dlen) return -3;

    pid_t lpid = fork();
    if (lpid < 0) return -4;
    if (lpid == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        execlp("gcc", "gcc", "-std=c11", "-mgeneral-regs-only",
               "-mno-sse", "-mno-avx", "-o", drv_bin, drv_c, obj_path, (char *)NULL);
        _exit(127);
    }
    int lstatus = 0;
    if (waitpid(lpid, &lstatus, 0) < 0) return -5;
    if (!WIFEXITED(lstatus) || WEXITSTATUS(lstatus) != 0) {
        *out_link_rc = WIFEXITED(lstatus) ? WEXITSTATUS(lstatus) : -6;
        *out_exec_rc = -1;
        return -6;
    }
    *out_link_rc = 0;

    int pfd[2];
    if (pipe(pfd) != 0) return -7;
    pid_t rpid = fork();
    if (rpid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return -8;
    }
    if (rpid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        close(pfd[1]);
        execl(drv_bin, drv_bin, (char *)NULL);
        _exit(127);
    }
    close(pfd[1]);
    int64_t val = 0;
    size_t got = 0;
    while (got < sizeof(val)) {
        ssize_t n = read(pfd[0], ((uint8_t *)&val) + got, sizeof(val) - got);
        if (n <= 0) break;
        got += (size_t)n;
    }
    close(pfd[0]);

    int rstatus = 0;
    if (waitpid(rpid, &rstatus, 0) < 0) return -9;
    if (got == sizeof(val) && WIFEXITED(rstatus) && WEXITSTATUS(rstatus) == 0) {
        *out_val = val;
        *out_exec_rc = 0;
        return 0;
    }
    *out_exec_rc = -1;
    return -10;
}

int prism_chimera_cow_sandbox(const char *c_src, size_t c_len,
                              const char *asm_src, size_t asm_len,
                              int64_t a, int64_t b, int64_t c, int64_t d,
                              int64_t expect,
                              PrismChimeraSandboxReport *rep) {
    (void)asm_src;
    (void)asm_len;
    (void)b;
    (void)c;
    (void)d;
    if (!rep) return -1;
    memset(rep, 0, sizeof(*rep));
    rep->expect_value = expect;
    rep->assemble_rc = -1;
    rep->exec_rc = -1;
    uint64_t t0 = chim_now_ns();

    static uint64_t nonce = 0;
    uint64_t n = __atomic_add_fetch(&nonce, 1, __ATOMIC_RELAXED);
    snprintf(rep->sandbox_path, sizeof rep->sandbox_path,
             "/dev/shm/prism_chimera_%ld_%llu", (long)getpid(),
             (unsigned long long)n);
    if (mkdir(rep->sandbox_path, 0700) != 0) {
        rep->elapsed_ns = chim_now_ns() - t0;
        rep->graveyard_sent = 1u;
        return -7;
    }

    uint32_t obj_bytes = 0;
    rep->compile_rc = chim_compile_cow(rep->sandbox_path, c_src, c_len, &obj_bytes);
    if (rep->compile_rc == 0) {
        int link_rc = -1, exec_rc = -1;
        int64_t exec_val = 0;
        chim_link_and_exec_cow(rep->sandbox_path, a, &link_rc, &exec_rc, &exec_val);
        rep->assemble_rc = link_rc;
        rep->exec_rc = exec_rc;
        rep->exec_value = exec_val;
    }

    rep->wx_bytes = obj_bytes;
    int match = (rep->compile_rc == 0 && rep->assemble_rc == 0 &&
                 rep->exec_rc == 0 && rep->exec_value == expect);
    rep->wx_verified = match ? 1u : 0u;
    int64_t diff = rep->exec_value - expect;
    if (diff < 0) diff = -diff;
    rep->wx_oracle_diff = (rep->exec_rc == 0) ? (uint32_t)diff : 1u;
    rep->wx_top_score = rep->wx_verified ? 1024 : 0;

    rep->ok = (match && rep->wx_oracle_diff == 0u) ? 1u : 0u;
    rep->graveyard_sent = rep->ok ? 0u : 1u;

    char p[256];
    snprintf(p, sizeof p, "%s/chimera.c", rep->sandbox_path); unlink(p);
    snprintf(p, sizeof p, "%s/chimera.o", rep->sandbox_path); unlink(p);
    snprintf(p, sizeof p, "%s/driver.c",  rep->sandbox_path); unlink(p);
    snprintf(p, sizeof p, "%s/driver",    rep->sandbox_path); unlink(p);
    rmdir(rep->sandbox_path);

    rep->elapsed_ns = chim_now_ns() - t0;
    return 0;
}
