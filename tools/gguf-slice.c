// gguf-slice: keep transformer layers [0, K) of a qwen3moe-style GGUF.
// Copies all KV metadata (patching <arch>.block_count to K) and the tensors
// token_embd / output_norm / output / blk.{0..K-1}.*.
// usage: gguf-slice in.gguf out.gguf K
#include "gguf.h"
#include "ggml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

static int keep_tensor(const char * name, int K) {
    if (strcmp(name, "token_embd.weight") == 0 || strcmp(name, "output_norm.weight") == 0
        || strcmp(name, "output.weight") == 0) return 1;
    if (strncmp(name, "blk.", 4) == 0) return atoi(name + 4) < K;
    return 0;
}

int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s in.gguf out.gguf K\n", argv[0]); return 1; }
    const char * in = argv[1], * outp = argv[2];
    int K = atoi(argv[3]);

    struct gguf_init_params p = { 0 };
    p.no_alloc = true;
    struct gguf_context * g = gguf_init_from_file(in, p);
    if (!g) { fprintf(stderr, "open failed\n"); return 1; }

    int fd = open(in, O_RDONLY);
    struct stat st; fstat(fd, &st);
    uint8_t * base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); return 1; }
    size_t data_off = gguf_get_data_offset(g);

    struct gguf_context * o = gguf_init_empty();

    int nkv = gguf_get_n_kv(g);
    for (int i = 0; i < nkv; i++) {
        const char * key = gguf_get_key(g, i);
        enum gguf_type t = gguf_get_kv_type(g, i);
        const void * v = (t == GGUF_TYPE_ARRAY || t == GGUF_TYPE_STRING) ? NULL : gguf_get_val_data(g, i);
        switch (t) {
            case GGUF_TYPE_UINT8:  gguf_set_val_u8(o, key, *(const uint8_t *)v); break;
            case GGUF_TYPE_INT8:   gguf_set_val_i8(o, key, *(const int8_t *)v); break;
            case GGUF_TYPE_UINT16: gguf_set_val_u16(o, key, *(const uint16_t *)v); break;
            case GGUF_TYPE_INT16:  gguf_set_val_i16(o, key, *(const int16_t *)v); break;
            case GGUF_TYPE_UINT32: gguf_set_val_u32(o, key, *(const uint32_t *)v); break;
            case GGUF_TYPE_INT32:  gguf_set_val_i32(o, key, *(const int32_t *)v); break;
            case GGUF_TYPE_FLOAT32:gguf_set_val_f32(o, key, *(const float *)v); break;
            case GGUF_TYPE_UINT64: gguf_set_val_u64(o, key, *(const uint64_t *)v); break;
            case GGUF_TYPE_INT64:  gguf_set_val_i64(o, key, *(const int64_t *)v); break;
            case GGUF_TYPE_FLOAT64:gguf_set_val_f64(o, key, *(const double *)v); break;
            case GGUF_TYPE_BOOL:   gguf_set_val_bool(o, key, *(const bool *)v); break;
            case GGUF_TYPE_STRING: gguf_set_val_str(o, key, gguf_get_val_str(g, i)); break;
            case GGUF_TYPE_ARRAY: {
                enum gguf_type et = gguf_get_arr_type(g, i);
                size_t n = gguf_get_arr_n(g, i);
                if (et == GGUF_TYPE_STRING) {
                    const char * * strs = malloc(n * sizeof(char *));
                    for (size_t k = 0; k < n; k++) strs[k] = gguf_get_arr_str(g, i, k);
                    gguf_set_arr_str(o, key, strs, n);
                    free(strs);
                } else {
                    gguf_set_arr_data(o, key, et, gguf_get_arr_data(g, i), n);
                }
            } break;
            default: fprintf(stderr, "unhandled kv type %d for %s\n", t, key); return 1;
        }
    }

    // patch <arch>.block_count
    for (int i = 0; i < nkv; i++) {
        const char * key = gguf_get_key(g, i);
        const char * dot = strstr(key, ".block_count");
        if (dot) {
            char patched[160];
            size_t len = dot - key;
            if (len >= sizeof patched - 16) len = sizeof patched - 16;
            memcpy(patched, key, len); patched[len] = 0;
            strncat(patched, ".block_count", sizeof patched - strlen(patched) - 1);
            if (gguf_get_kv_type(g, i) == GGUF_TYPE_INT32) gguf_set_val_i32(o, patched, K);
            else gguf_set_val_u32(o, patched, (uint32_t) K);
            fprintf(stderr, "patched %s = %d\n", patched, K);
        }
    }

    struct ggml_init_params dp = { .mem_size = 64u << 20, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context * dctx = ggml_init(dp);

    int nt = gguf_get_n_tensors(g);
    int kept = 0;
    size_t bytes = 0;
    for (int i = 0; i < nt; i++) {
        const char * name = gguf_get_tensor_name(g, i);
        if (!keep_tensor(name, K)) continue;
        enum ggml_type type = gguf_get_tensor_type(g, i);
        const int64_t * ne = gguf_get_tensor_ne(g, i);
        int n_dims = 1; while (n_dims < GGML_MAX_DIMS - 1 && ne[n_dims] != 1) n_dims++;
        struct ggml_tensor * t = ggml_new_tensor(dctx, type, n_dims, ne);
        ggml_set_name(t, name);
        gguf_add_tensor(o, t);
        gguf_set_tensor_data(o, name, base + data_off + gguf_get_tensor_offset(g, i));
        bytes += gguf_get_tensor_size(g, i);
        kept++;
    }
    fprintf(stderr, "kept %d / %d tensors, %.2f GiB -> %s\n", kept, nt, bytes / 1073741824.0, outp);
    if (!gguf_write_to_file(o, outp, false)) { fprintf(stderr, "write failed\n"); return 1; }
    return 0;
}
