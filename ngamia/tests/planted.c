// Backends load only from what the program names, and never a CPU backend at run time. The library given is named like
// a CPU backend and leaves a marker file when anything loads it; each case asserts the C layer's answer and that the
// marker is absent. Usage: ngamia-test-planted <planted library> <scratch directory>
#include "ngamia.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef NGAMIA_TEST_BACKENDS_LINKED
#    define EXPECT_INIT NGAMIA_OK
#else
#    define EXPECT_INIT NGAMIA_E_NO_BACKEND
#endif

static int  passes = 0, fails = 0;
static char marker[4096];

static void check(const char * name, int ok, const char * detail) {
    printf("%s %s: %s\n", ok ? "PASS" : "FAIL", name, detail);
    fflush(stdout);
    if (ok) {
        passes++;
    } else {
        fails++;
    }
}

// Whether the planted library ran since the last call; the marker is removed for the next case.
static int planted_ran(void) {
    const int ran = access(marker, F_OK) == 0;
    remove(marker);
    return ran;
}

static int copy_file(const char * from, const char * to) {
    FILE * in  = fopen(from, "rb");
    FILE * out = in != NULL ? fopen(to, "wb") : NULL;
    char   buf[65536];
    size_t n;
    int    ok = out != NULL;
    while (ok && (n = fread(buf, 1, sizeof buf, in)) > 0) {
        ok = fwrite(buf, 1, n, out) == n;
    }
    if (in != NULL) {
        fclose(in);
    }
    if (out != NULL) {
        ok = fclose(out) == 0 && ok;
    }
    return ok;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: ngamia-test-planted <planted library> <scratch directory>\n");
        return 2;
    }
    char planted[4096], empty[4096], library[4096], detail[512];
    snprintf(planted, sizeof planted, "%s/planted.XXXXXX", argv[2]);
    snprintf(empty, sizeof empty, "%s/empty.XXXXXX", argv[2]);
    if (mkdtemp(planted) == NULL || mkdtemp(empty) == NULL) {
        fprintf(stderr, "cannot make directories under %s\n", argv[2]);
        return 2;
    }
    snprintf(library, sizeof library, "%s/libggml-cpu-planted.so", planted);
    snprintf(marker, sizeof marker, "%s/MARKER", planted);
    if (!copy_file(argv[1], library) || setenv("NGAMIA_PLANT_MARKER", marker, 1) != 0) {
        fprintf(stderr, "cannot plant %s in %s\n", argv[1], planted);
        return 2;
    }
    planted_ran();

    size_t n = 99;
    setenv("GGML_BACKEND_PATH", library, 1);
    ngamia_status st = ngamia_backends_load_dir(empty, &n);
    unsetenv("GGML_BACKEND_PATH");
    int ran = planted_ran();
    snprintf(detail, sizeof detail, "status %d, loaded %zu, planted library %s", st, n, ran ? "ran" : "did not run");
    check("a named directory while GGML_BACKEND_PATH names a library is refused with NGAMIA_E_AMBIENT_BACKEND",
          st == NGAMIA_E_AMBIENT_BACKEND && n == 0 && !ran, detail);

    n = 99;
    st = ngamia_backends_load_dir(planted, &n);
    ran = planted_ran();
    snprintf(detail, sizeof detail, "status %d, loaded %zu, planted library %s", st, n, ran ? "ran" : "did not run");
    check("a named directory holding a CPU backend library loads nothing from it and never opens it",
          st == NGAMIA_OK && n == 0 && !ran, detail);

    ggml_backend_reg_t reg = (ggml_backend_reg_t) 1;
    st = ngamia_backend_load_file(library, &reg);
    ran = planted_ran();
    snprintf(detail, sizeof detail, "status %d, registry %s, planted library %s", st, reg == NULL ? "none" : "SET",
             ran ? "ran" : "did not run");
    check("a CPU backend library named as a file is refused with NGAMIA_E_UNSUPPORTED and never opened",
          st == NGAMIA_E_UNSUPPORTED && reg == NULL && !ran, detail);

    if (chdir(planted) != 0) {
        fprintf(stderr, "cannot enter %s\n", planted);
        return 2;
    }
    st = ngamia_init();
    ran = planted_ran();
    snprintf(detail, sizeof detail, "status %d (expected %d), planted library %s", st, EXPECT_INIT, ran ? "ran" : "did not run");
    check("initialisation from the planted library's directory searches nothing", st == EXPECT_INIT && !ran, detail);

    remove(library);
    rmdir(planted);
    rmdir(empty);
    printf("summary: %d pass, %d fail\n", passes, fails);
    return fails == 0 ? 0 : 1;
}
