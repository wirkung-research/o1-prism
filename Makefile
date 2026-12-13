CC       := gcc
CFLAGS   := -DPRISM_HOME=\"$(abspath .)\" -Iinclude -Isrc -O3 -funroll-loops -std=c11 \
            -mgeneral-regs-only -mno-sse -mno-avx -mpopcnt -mbmi -mbmi2 -pthread \
            -Wall -Wextra -Werror -Wno-unused-function
LDFLAGS  := -lz -lpthread

CORE_SRCS := src/prism_core.c src/seam.c src/seed.c src/chimera.c src/hoec2_ntt64.c
CORE_HDRS := include/prism_core.h include/o1_field.h include/seed.h include/live.h \
             include/rcfield.h include/chimera.h
CORE_INCS := $(wildcard src/*.inc)

TARGET    := libprism_core.so
TEST_BIN  := tests/verify_prism

.PHONY: all test verify clean

all: $(TARGET) $(TEST_BIN) verify

$(TARGET): $(CORE_SRCS) $(CORE_HDRS) $(CORE_INCS)
	$(CC) $(CFLAGS) -fPIC -shared $(CORE_SRCS) -o $(TARGET) $(LDFLAGS)

$(TEST_BIN): tests/verify_prism.c $(TARGET)
	$(CC) $(CFLAGS) tests/verify_prism.c -L. -Wl,-rpath,'$$ORIGIN/..' -lprism_core $(LDFLAGS) -o $(TEST_BIN)

test: $(TARGET) $(TEST_BIN)
	@set -e; \
	tmp_brain=$$(mktemp -d /tmp/o1_prism_test.XXXXXX); \
	trap 'rm -rf "$$tmp_brain"' EXIT; \
	cp -R brain/* "$$tmp_brain/"; \
	PRISM_UNIFIED_HOME="$(abspath .)" ./$(TEST_BIN) "$$tmp_brain"

verify: $(TARGET) $(TEST_BIN)
	@for bin in $(TARGET) $(TEST_BIN); do \
		hw_fp=$$(objdump -d "$$bin" | awk -F'\t' 'NF>=3{split($$3,a," "); print a[1]}' | grep -Eic '^(f(ld|st|add|sub|mul|div|com|chs|abs|sqrt|sin|cos)|v?(add|sub|mul|div|sqrt|min|max|fmadd|fmsub|cvt|comi|ucomi|mov)[sp][sd]$$)' || true); \
		blas=$$(nm -u "$$bin" 2>/dev/null | grep -Eic 'cblas_|dgemm_|LAPACKE_|openblas|libblas' || true); \
		echo "[ZERO-FP GATE] $$bin: HW_FP=$$hw_fp BLAS=$$blas"; \
		test "$$hw_fp" -eq 0 && test "$$blas" -eq 0; \
	done

clean:
	rm -f $(TARGET) $(TEST_BIN) *.o src/*.o tests/*.o
