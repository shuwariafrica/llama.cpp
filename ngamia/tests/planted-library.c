// A library named like a ggml CPU backend, as one planted in a writable directory would be: its constructor runs the
// moment anything loads it, and leaves the marker file NGAMIA_PLANT_MARKER names.
#include <stdio.h>
#include <stdlib.h>

__attribute__((constructor)) static void planted(void) {
    const char * marker = getenv("NGAMIA_PLANT_MARKER");
    FILE * f = fopen(marker != NULL ? marker : "PLANTED-LIBRARY-RAN", "w");
    if (f != NULL) {
        fputs("the planted library ran\n", f);
        fclose(f);
    }
}

int ggml_backend_score(void) { return 1000; }
