// gguf-deq: dump selected tensors of a GGUF as raw f32 (row-major, ne0 fastest).
// usage: gguf-deq model.gguf outdir name1 [name2 ...]   (names ending '.' match as prefixes)
// writes outdir/<name with / -> _>.f32  + outdir/index.txt lines: name \t ggml_type \t ne0 ne1 ne2 ne3
#include "gguf.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf outdir name...\n", argv[0]); return 1; }
    struct gguf_init_params p = { 0 };
    p.no_alloc = true;
    struct gguf_context * g = gguf_init_from_file(argv[1], p);
    if (!g) { fprintf(stderr, "open failed\n"); return 1; }
    int fd = open(argv[1], O_RDONLY);
    struct stat st; fstat(fd, &st);
    uint8_t * base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    size_t data_off = gguf_get_data_offset(g);
    mkdir(argv[2], 0755);
    char idx[4096]; snprintf(idx, sizeof idx, "%s/index.txt", argv[2]);
    FILE * fi = fopen(idx, "w");
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    if (!cpu) { fprintf(stderr, "no cpu backend\n"); return 1; }
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

    int nt = gguf_get_n_tensors(g);
    for (int i = 0; i < nt; i++) {
        const char * name = gguf_get_tensor_name(g, i);
        int want = 0;
        for (int a = 3; a < argc; a++) {
            size_t l = strlen(argv[a]);
            if (argv[a][l-1] == '.') { if (strncmp(name, argv[a], l) == 0) want = 1; }
            else if (strcmp(name, argv[a]) == 0) want = 1;
        }
        if (!want) continue;
        enum ggml_type type = gguf_get_tensor_type(g, i);
        const int64_t * ne = gguf_get_tensor_ne(g, i);
        int nd = 1; while (nd < GGML_MAX_DIMS - 1 && ne[nd] != 1) nd++;

        struct ggml_init_params hp = { .mem_size = 1u << 20, .mem_buffer = NULL, .no_alloc = true };
        struct ggml_context * ictx = ggml_init(hp);
        struct ggml_tensor * t = ggml_new_tensor(ictx, type, nd, ne);
        ggml_set_name(t, name);
        ggml_backend_buffer_t inb = ggml_backend_alloc_ctx_tensors_from_buft(ictx, buft);
        if (!inb) { fprintf(stderr, "in buf failed %s\n", name); return 1; }
        ggml_backend_tensor_set(t, base + data_off + gguf_get_tensor_offset(g, i), 0, ggml_nbytes(t));

        struct ggml_context * octx = ggml_init(hp);
        struct ggml_tensor * f = ggml_cast(octx, t, GGML_TYPE_F32);
        ggml_backend_buffer_t outb = ggml_backend_alloc_ctx_tensors_from_buft(octx, buft);
        if (!outb) { fprintf(stderr, "out buf failed %s\n", name); return 1; }
        struct ggml_cgraph * gf = ggml_new_graph_custom(octx, 4, false);
        ggml_build_forward_expand(gf, f);
        enum ggml_status rc = ggml_backend_graph_compute(cpu, gf);
        if (rc != GGML_STATUS_SUCCESS) { fprintf(stderr, "cast failed for %s\n", name); return 1; }

        int64_t n = ggml_nelements(t);
        float * host = malloc((size_t) n * 4);
        ggml_backend_tensor_get(f, host, 0, (size_t) n * 4);
        char path[4096];
        snprintf(path, sizeof path, "%s/%s.f32", argv[2], name);
        for (char * q = path + strlen(argv[2]) + 1; *q; q++) if (*q == '/') *q = '_';
        FILE * fo = fopen(path, "w");
        fwrite(host, 4, (size_t) n, fo);
        fclose(fo);
        fprintf(fi, "%s\t%d\t%ld %ld %ld %ld\n", name, (int)type,
                (long)t->ne[0], (long)t->ne[1], (long)t->ne[2], (long)t->ne[3]);
        fprintf(stderr, "dumped %s [%ld,%ld,%ld,%ld]\n", name,
                (long)t->ne[0], (long)t->ne[1], (long)t->ne[2], (long)t->ne[3]);
        free(host);
        ggml_backend_buffer_free(inb);
        ggml_backend_buffer_free(outb);
        ggml_free(ictx);
        ggml_free(octx);
    }
    fclose(fi);
    return 0;
}
