// qwen3moe-ggml.cpp — C0 spike driver: a from-scratch qwen3moe forward built ONLY on
// raw ggml (no libllama), to prove the family-graph muscle for the strata C2 port.
//
// Graph follows strata-relevant patterns copied 1:1 from llama.cpp tip b11960:
//   src/models/qwen3moe.cpp          (layer order, q/k per-head RMSNorm BEFORE rope)
//   src/llama-graph.cpp build_moe_ffn(router -> soft_max -> argsort_top_k -> get_rows
//                                     weights -> sum_rows + f16-min clamp -> div ->
//                                     mul_mat_id -> swiglu_split -> mul weights ->
//                                     8 sequential view-adds)
//   FA layouts per ggml.h (q [d,n,h] permuted, res [d,h,n] !! permuted !!, v !! not transposed !!)
// Numerics: everything f32 except f16 KV + quantized weights (IQ4_XS). Incremental KV,
// token-at-a-time (like a decode step; prefill = repeated decode steps).
//
// Usage:
//   qwen3moe-ggml --model M.gguf [--prompt-text T | --prompt-file F] \
//       --n-predict N --tokens-out tokens.bin --logits-out logits.f32 [--tokenize-only]
//
// Outputs: tokens.bin = i32 [1 (BOS-included prefix len) ... then n new]? — see code:
//   tokens.bin: i32 count, i32 prompt_ids[count], i32 n_new, i32 new_ids[n_new]
//   logits.f32: for each generated step i (i=0..n_new-1): f32[vocab] logits AT position
//               len(prompt)+i-1 (i.e. the distribution that produced new_ids[i]).
//   Plus stdout JSON summary.

#include "ggml.h"
#include "gguf.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdarg>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

static void die(const char * fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "FATAL: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap); exit(1);
}

// ------------------------------------------------------------------ gpt2 byte-level codec
// Standard gpt-2 bytes_to_unicode map (identity except the 3 byte ranges).
struct ByteCodec {
    std::vector<uint32_t> byte2cp; // 256 pseudo codepoints
    std::unordered_map<uint32_t, uint8_t> cp2byte;
    ByteCodec() {
        int n = 0;
        std::vector<bool> is_printable(256, false);
        for (int b = 0; b < 256; b++) if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) is_printable[b] = true;
        byte2cp.resize(256);
        for (int b = 0; b < 256; b++) byte2cp[b] = is_printable[b] ? (uint32_t) b : (uint32_t) (n += 1) + 255; // canonical shift
        for (int b = 0; b < 256; b++) cp2byte[byte2cp[b]] = (uint8_t) b;
    }
    // utf8 string -> pseudo codepoint string
    std::u32string encode(const std::string & s) const {
        std::u32string out;
        size_t i = 0;
        while (i < s.size()) {
            uint32_t cp = 0xFFFD;
            size_t need = 0;
            uint8_t c = (uint8_t) s[i];
            if (c < 0x80) { cp = c; need = 1; }
            else if ((c >> 5) == 0x6 && i + 1 < s.size()) { cp = ((c & 0x1F) << 6) | ((uint8_t) s[i+1] & 0x3F); need = 2; }
            else if ((c >> 4) == 0xE && i + 2 < s.size()) { cp = ((c & 0x0F) << 12) | (((uint8_t) s[i+1] & 0x3F) << 6) | ((uint8_t) s[i+2] & 0x3F); need = 3; }
            else if ((c >> 3) == 0x1E && i + 3 < s.size()) { cp = ((c & 0x07) << 18) | (((uint8_t) s[i+1] & 0x3F) << 12) | (((uint8_t) s[i+2] & 0x3F) << 6) | ((uint8_t) s[i+3] & 0x3F); need = 4; }
            else { need = 1; }
            if (cp <= 0xFF && cp != 0xFFFD) {
                for (size_t k = 0; k < need; k++) out.push_back(byte2cp[(uint8_t) s[i+k]]);
            } else {
                out.push_back(cp); // real multibyte cp passes through
            }
            i += need;
        }
        return out;
    }
    std::string decode_cps(const std::u32string & cps) const {
        std::string out;
        std::vector<uint8_t> bytes;
        for (uint32_t cp : cps) {
            auto it = cp2byte.find(cp);
            if (it != cp2byte.end()) bytes.push_back(it->second);
            else { // emit as utf8
                if (cp < 0x80) bytes.push_back((uint8_t) cp);
                else if (cp < 0x800) { bytes.push_back(0xC0 | cp >> 6); bytes.push_back(0x80 | (cp & 0x3F)); }
                else if (cp < 0x10000) { bytes.push_back(0xE0 | cp >> 12); bytes.push_back(0x80 | ((cp >> 6) & 0x3F)); bytes.push_back(0x80 | (cp & 0x3F)); }
                else { bytes.push_back(0xF0 | cp >> 18); bytes.push_back(0x80 | ((cp >> 12) & 0x3F)); bytes.push_back(0x80 | ((cp >> 6) & 0x3F)); bytes.push_back(0x80 | (cp & 0x3F)); }
            }
        }
        out.assign((const char *) bytes.data(), bytes.size());
        return out;
    }
};

// ------------------------------------------------------------------ qwen2 pre-tokenizer
// qwen2 pattern (llama.cpp, tokenizer.ggml.pre == "qwen2"):
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
//  ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// Hand scanner over the PSEUDO-codepoint string (gpt2 byte-level: non-printable byte b
// maps into [0x100,0x142]; printable bytes keep their value). Classes MUST be evaluated
// in pseudo space: pseudo-space is U+0120, pseudo-\n U+010A, pseudo-\r U+010D, pseudo-\t
// U+0109 (the raw chars never appear after the codec). Multibyte cp outside the pseudo
// range approximates \p{L}.
static bool is_pseudo_cp(uint32_t c) { return c >= 0x100 && c <= 0x142; }
static bool is_letter_cp(uint32_t c) {
    if (c <= 0x7F) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    return !is_pseudo_cp(c); // real multibyte unicode treated as letter
}
static bool is_digit_cp(uint32_t c) { return c >= '0' && c <= '9'; }
static bool is_nl_cp(uint32_t c)    { return c == 0x10A || c == 0x10D; } // pseudo \n, \r
static bool is_space_cp(uint32_t c) { return c == 0x120 || c == 0x109 || is_nl_cp(c); } // \s

static std::vector<std::u32string> qwen2_split(const std::u32string & s) {
    static const char32_t * contr[] = { U"'s", U"'t", U"'re", U"'ve", U"'m", U"'ll", U"'d" };
    std::vector<std::u32string> out;
    size_t i = 0, n = s.size();
    auto push = [&](size_t a, size_t b) { if (b > a) out.push_back(s.substr(a, b - a)); };
    auto letters = [&](size_t j) { size_t k = j; while (k < n && is_letter_cp(s[k])) k++; return k; };
    while (i < n) {
        // 1. contractions (case-insensitive): (?i:'s|'t|'re|'ve|'m|'ll|'d)
        bool hit = false;
        for (const char32_t * con : contr) {
            size_t cl = 0; while (con[cl]) cl++;
            if (i + cl <= n) {
                bool ok = true;
                for (size_t k = 0; k < cl; k++) {
                    char32_t a = s[i+k], b = con[k];
                    if (a >= 'A' && a <= 'Z') a += 32;
                    if (a != b) { ok = false; break; }
                }
                if (ok) { push(i, i + cl); i += cl; hit = true; break; }
            }
        }
        if (hit) continue;
        // 2. \p{L}+
        if (is_letter_cp(s[i])) { size_t j = letters(i); push(i, j); i = j; continue; }
        // 3. [^\r\n\pL\pN]? \p{L}+  (prefix may be pseudo-space/punct, never newline)
        if (!is_nl_cp(s[i]) && !is_letter_cp(s[i]) && !is_digit_cp(s[i]) && i + 1 < n && is_letter_cp(s[i+1])) {
            size_t j = letters(i + 1); push(i, j); i = j; continue;
        }
        // 4. \p{N}{1,3}
        if (is_digit_cp(s[i])) { size_t j = i; while (j < n && is_digit_cp(s[j]) && j - i < 3) j++; push(i, j); i = j; continue; }
        // 5. " ?[^\s\pL\pN]+[\r\n]*"  (the ` ?` is a literal pseudo-space only)
        {
            size_t j = i;
            if (s[j] == 0x120) j++;
            size_t k = j; while (k < n && !is_space_cp(s[k]) && !is_letter_cp(s[k]) && !is_digit_cp(s[k])) k++;
            if (k > j) { while (k < n && is_nl_cp(s[k])) k++; push(i, k); i = k; continue; }
        }
        // 6. \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_space_cp(s[i])) {
            size_t j = i; while (j < n && is_space_cp(s[j])) j++;   // maximal ws run
            size_t last_nl = SIZE_MAX;
            for (size_t k = i; k < j; k++) if (is_nl_cp(s[k])) last_nl = k;
            if (last_nl != SIZE_MAX) { push(i, last_nl + 1); i = last_nl + 1; } // \s*[\r\n]+: up to last newline
            else if (j >= n) { push(i, j); i = j; }                 // \s+(?!\S) at end of input
            else if (j - i > 1) { push(i, j - 1); i = j - 1; }      // \s+(?!\S): drop last ws char
            else { push(i, j); i = j; }                             // \s+ single char
            continue;
        }
        // 7. fallback single char
        push(i, i + 1); i++;
    }
    return out;
}

// ------------------------------------------------------------------ tokenizer
struct Tokenizer {
    std::vector<std::string> tokens;              // id -> raw token string (utf8)
    std::unordered_map<std::string, int> tok2id;
    std::vector<float> scores;
    std::unordered_map<uint64_t, int> ranks;      // pack(pair of pseudo-cps) -> rank? we use string pairs
    std::unordered_map<std::string, int> merge_ranks; // "a b" -> rank
    ByteCodec codec;
    bool add_bos = false;
    int32_t bos_id = -1;
    std::vector<std::string> specials;            // e.g. 

    static uint64_t pack2(uint32_t a, uint32_t b) { return ((uint64_t) a << 32) | b; }

    static std::string utf8cps(const std::u32string & cps) {
        std::string out;
        for (uint32_t cp : cps) {
            if (cp < 0x80) out += (char) cp;
            else if (cp < 0x800) { out += (char) (0xC0 | cp >> 6); out += (char) (0x80 | (cp & 0x3F)); }
            else if (cp < 0x10000) { out += (char) (0xE0 | cp >> 12); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
            else { out += (char) (0xF0 | cp >> 18); out += (char) (0x80 | ((cp >> 12) & 0x3F)); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
        }
        return out;
    }

    std::vector<int> bpe_piece(const std::u32string & piece) const {
        if (piece.empty()) return {};
        auto whole = tok2id.find(utf8cps(piece));
        if (whole != tok2id.end()) return { whole->second };
        std::vector<std::u32string> syms;
        for (uint32_t c : piece) syms.push_back(std::u32string(1, c));
        while (syms.size() > 1) {
            int best_rank = INT32_MAX; size_t best_i = 0;
            for (size_t i = 0; i + 1 < syms.size(); i++) {
                std::string key = utf8cps(syms[i]) + " " + utf8cps(syms[i + 1]);
                auto r = merge_ranks.find(key);
                if (r != merge_ranks.end() && r->second < best_rank) { best_rank = r->second; best_i = i; }
            }
            if (best_rank == INT32_MAX) break;
            syms[best_i] += syms[best_i + 1];
            syms.erase(syms.begin() + best_i + 1);
        }
        std::vector<int> ids;
        for (auto & sym : syms) {
            auto j = tok2id.find(utf8cps(sym));
            if (j != tok2id.end()) ids.push_back(j->second);
            else fprintf(stderr, "WARN: symbol not in vocab: %s\n", utf8cps(sym).c_str());
        }
        return ids;
    }

    // split text on special-token boundaries; specials matched literally, emitted as ids
    std::vector<int> encode(const std::string & text) const {
        std::vector<int> ids;
        if (add_bos && bos_id >= 0) ids.push_back(bos_id);
        size_t i = 0;
        std::string seg;
        auto flush = [&]() {
            if (!seg.empty()) {
                std::u32string ps = codec.encode(seg);
                for (auto & piece : qwen2_split(ps)) {
                    auto pids = bpe_piece(piece);
                    ids.insert(ids.end(), pids.begin(), pids.end());
                }
                seg.clear();
            }
        };
        while (i < text.size()) {
            bool sp = false;
            for (const auto & s : specials) {
                if (text.compare(i, s.size(), s) == 0) {
                    flush();
                    auto it = tok2id.find(s);
                    if (it == tok2id.end()) die("special %s not in vocab", s.c_str());
                    ids.push_back(it->second);
                    i += s.size(); sp = true; break;
                }
            }
            if (sp) continue;
            seg += text[i++];
        }
        flush();
        return ids;
    }

    std::string decode_token(int id) const {
        const std::string & raw = tokens[id];
        // vocab stores pseudo-unicode (HF byte-level); reconstruct original bytes
        std::u32string cps;
        const unsigned char * p = (const unsigned char *) raw.data(); size_t n = raw.size(), i = 0;
        while (i < n) {
            uint32_t cp; int len;
            if (p[i] < 0x80) { cp = p[i]; len = 1; }
            else if ((p[i] >> 5) == 6) { cp = (p[i] & 0x1F) << 6; len = 2; }
            else if ((p[i] >> 4) == 14) { cp = (uint32_t)(p[i] & 0x0F) << 12; len = 3; }
            else { cp = (uint32_t)(p[i] & 0x07) << 18; len = 4; }
            for (int k = 1; k < len && i + k < n; k++) cp |= (uint32_t) (p[i + k] & 0x3F) << (6 * (len - 1 - k));
            cps.push_back(cp); i += len;
        }
        return codec.decode_cps(cps);
    }
};

// ------------------------------------------------------------------ gguf meta helpers
static uint32_t gg_get_u32(gguf_context * g, const char * k, uint32_t dflt) {
    int i = gguf_find_key(g, k); if (i < 0) return dflt;
    return (uint32_t) gguf_get_val_u32(g, i);
}
static float gg_get_f32(gguf_context * g, const char * k, float dflt) {
    int i = gguf_find_key(g, k); if (i < 0) return dflt;
    return gguf_get_val_f32(g, i);
}

int main(int argc, char ** argv) {
    std::string model, prompt_text, tokens_out, logits_out;
    if (const char * e = getenv("PROMPT_FILE")) { std::ifstream f(e); prompt_text.assign(std::istreambuf_iterator<char>(f), {}); }
    int n_predict = 32;
    bool tokenize_only = false;
    int dump_prefix = 0; // >0: run forward over the first N prompt ids and dump their logits
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--model") model = next();
        else if (a == "--prompt-text") prompt_text = next();
        else if (a == "--n-predict") n_predict = atoi(next().c_str());
        else if (a == "--tokens-out") tokens_out = next();
        else if (a == "--logits-out") logits_out = next();
        else if (a == "--tokenize-only") tokenize_only = true;
        else if (a == "--dump-prefix") dump_prefix = atoi(argv[++i]);
        else die("bad arg %s", a.c_str());
    }
    if (model.empty()) die("--model required");

    // ---- open gguf, mmap
    gguf_context * g = gguf_init_from_file(model.c_str(), {});
    if (!g) die("gguf open failed");
    FILE * fp = fopen(model.c_str(), "rb");
    fseek(fp, 0, SEEK_END); long fsz = ftell(fp); fclose(fp);
    int fd = open(model.c_str(), O_RDONLY);
    uint8_t * base = (uint8_t *) mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) die("mmap failed");
    const size_t data_off = gguf_get_data_offset(g);

    // ---- hyperparams
    const int n_layer  = gg_get_u32(g, "qwen3moe.block_count", 0); // must exist
    const int n_embd   = gg_get_u32(g, "qwen3moe.embedding.length", 2048);
    const int n_head   = gg_get_u32(g, "qwen3moe.attention.head_count", 32);
    const int n_kv     = gg_get_u32(g, "qwen3moe.attention.head_count_kv", 4);
    const int head_k   = (int) gg_get_u32(g, "qwen3moe.attention.key_length", n_embd / n_head);
    const int head     = head_k; // qwen3 asserts head_k == head_v == n_rot
    const int n_ff_exp = gg_get_u32(g, "qwen3moe.expert_feed_forward_length", 768);
    const int n_exp    = gg_get_u32(g, "qwen3moe.expert_count", 128);
    const int n_exp_us = gg_get_u32(g, "qwen3moe.expert_used_count", 8);
    const float rms_eps = gg_get_f32(g, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    const float rope_base = gg_get_f32(g, "qwen3moe.rope.freq_base", 1000000.0f);
    const int n_ctx    = 4096;
    fprintf(stderr, "hparams: L=%d embd=%d heads=%d/%d head=%d ffexp=%d exp=%d/%d eps=%g base=%g\n",
            n_layer, n_embd, n_head, n_kv, head, n_ff_exp, n_exp, n_exp_us, rms_eps, rope_base);

    // ---- tokenizer from gguf meta
    Tokenizer tok;
    {
        int i = gguf_find_key(g, "tokenizer.ggml.tokens");
        int n = gguf_get_arr_n(g, i);
        tok.tokens.resize(n);
        for (int k = 0; k < n; k++) tok.tokens[k] = gguf_get_arr_str(g, i, k);
        for (size_t k = 0; k < tok.tokens.size(); k++) tok.tok2id[tok.tokens[k]] = (int) k;
        i = gguf_find_key(g, "tokenizer.ggml.scores");
        if (i >= 0) { int an = gguf_get_arr_n(g, i); tok.scores.resize(an); const float * sc = (const float *) gguf_get_arr_data(g, i); for (int k = 0; k < an; k++) tok.scores[k] = sc[k]; }
        i = gguf_find_key(g, "tokenizer.ggml.merges");
        if (i >= 0) {
            int an = gguf_get_arr_n(g, i);
            tok.merge_ranks.reserve((size_t) an * 2);
            for (int k = 0; k < an; k++) {
                std::string m = gguf_get_arr_str(g, i, k);
                if (m.find(' ') != std::string::npos) tok.merge_ranks.emplace(std::move(m), k);
            }
        }
        i = gguf_find_key(g, "tokenizer.ggml.add_bos_token");
        if (i >= 0) tok.add_bos = gguf_get_val_bool(g, i);
        i = gguf_find_key(g, "tokenizer.ggml.bos_token_id");
        if (i >= 0) tok.bos_id = (int32_t) gguf_get_val_u32(g, i);
        i = gguf_find_key(g, "tokenizer.ggml.tokens.special");
        if (i >= 0) { int an = gguf_get_arr_n(g, i); for (int k = 0; k < an; k++) tok.specials.push_back(gguf_get_arr_str(g, i, k)); }
    }
    if (tokenize_only) {
        auto ids = tok.encode(prompt_text);
        printf("%zu\n", ids.size());
        for (size_t k = 0; k < std::min<size_t>(ids.size(), 30); k++) printf("%d ", ids[k]);
        printf("\n");
        return 0;
    }
    auto prompt_ids = tok.encode(prompt_text);
    fprintf(stderr, "prompt tokens: %zu\n", prompt_ids.size());
    if (dump_prefix > 0) {
        // minimal forward setup duplicate is not worth it; handled after run_step defined via flag below
    }

    // ---- weights context (host-filled, then migrated to GPU)
    // This GGUF stores experts as FUSED 3D tensors (blk.N.ffn_gate_exps.weight,
    // dims [n_embd, n_ff_exp, n_exp]), NOT per-expert .0/.1/.N tensors. Load as-is.
    std::unordered_map<std::string, ggml_tensor *> W;
    size_t total = 0;
    struct WDesc { std::string name; int n_dims; int64_t ne[4]; enum ggml_type type; };
    std::vector<WDesc> descs;
    auto find_meta = [&](const std::string & nm) -> int { return gguf_find_tensor(g, nm.c_str()); };
    auto vocab_n = (int64_t) gguf_get_arr_n(g, gguf_find_key(g, "tokenizer.ggml.tokens"));
    // role -> ne mapping, cross-checked against gguf_get_tensor_size
    auto add = [&](const std::string & name, std::vector<int64_t> ne) {
        int ti = find_meta(name);
        if (ti < 0) { fprintf(stderr, "MISSING TENSOR %s\n", name.c_str()); return; }
        WDesc d; d.name = name;
        d.type = (enum ggml_type) gguf_get_tensor_type(g, ti);
        d.n_dims = (int) ne.size();
        for (int k = 0; k < 4; k++) d.ne[k] = k < (int) ne.size() ? ne[k] : 1;
        int64_t n = 1; for (auto x : ne) n *= x;
        size_t expect = (size_t) ggml_row_size(d.type, n);
        if (expect != gguf_get_tensor_size(g, ti))
            die("shape mismatch %s: ne given %ld elems -> %zu B, gguf says %zu B", name.c_str(), (long) n, expect, gguf_get_tensor_size(g, ti));
        descs.push_back(d);
    };
    add("token_embd.weight", { n_embd, vocab_n });
    add("output_norm.weight", { n_embd });
    add("output.weight", { n_embd, vocab_n });
    for (int l = 0; l < n_layer; l++) {
        char b[64]; snprintf(b, sizeof b, "blk.%d.", l);
        std::string p = b;
        add(p + "attn_norm.weight", { n_embd });
        add(p + "attn_q.weight",  { n_embd, head * n_head });
        add(p + "attn_k.weight",  { n_embd, head * n_kv });
        add(p + "attn_v.weight",  { n_embd, head * n_kv });
        add(p + "attn_q_norm.weight", { head });
        add(p + "attn_k_norm.weight", { head });
        add(p + "attn_output.weight", { head * n_head, n_embd });
        add(p + "ffn_norm.weight", { n_embd });
        add(p + "ffn_gate_inp.weight", { n_embd, n_exp });
        add(p + "ffn_gate_exps.weight", { n_embd, n_ff_exp, n_exp });
        add(p + "ffn_up_exps.weight",   { n_embd, n_ff_exp, n_exp });
        add(p + "ffn_down_exps.weight", { n_ff_exp, n_embd, n_exp });
    }
    for (auto & d : descs) {
        int64_t n = 1; for (int k = 0; k < d.n_dims; k++) n *= d.ne[k];
        total += (size_t) ggml_row_size(d.type, n);
    }
    size_t kv_bytes = (size_t) n_layer * 2 * ggml_row_size(GGML_TYPE_F16, (int64_t) head * n_kv * n_ctx);
    fprintf(stderr, "weights bytes: %.2f GiB, KV: %.2f GiB\n", total / 1073741824.0, kv_bytes / 1073741824.0);

    ggml_init_params ip{};
    ip.mem_size = 64ull << 20;   // headers only (no_alloc: data lives on the device buffer)
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    ggml_context * wctx = ggml_init(ip);
    if (!wctx) die("ggml_init failed");
    std::vector<ggml_tensor *> kv_k(n_layer), kv_v(n_layer);
    for (auto & d : descs) {
        ggml_tensor * t =
            d.n_dims == 1 ? ggml_new_tensor_1d(wctx, d.type, d.ne[0]) :
            d.n_dims == 2 ? ggml_new_tensor_2d(wctx, d.type, d.ne[0], d.ne[1]) :
                            ggml_new_tensor_3d(wctx, d.type, d.ne[0], d.ne[1], d.ne[2]);
        ggml_set_name(t, d.name.c_str());
        W[d.name] = t;
    }
    for (int l = 0; l < n_layer; l++) {
        // llama layout: rows are positions, columns = [h0 d0..d127 | h1 ...] (n_embd_gqa)
        ggml_tensor * k = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, head * n_kv, n_ctx);
        ggml_tensor * v = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, head * n_kv, n_ctx);
        ggml_format_name(k, "kcache.%d", l); ggml_format_name(v, "vcache.%d", l);
        kv_k[l] = k; kv_v[l] = v;
    }
    // ---- backends
    ggml_backend_load_all();
    bool cpu_only = getenv("DRV_CPU") != nullptr;
    ggml_backend_dev_t gpu_dev = nullptr;
    ggml_backend_t gpu = nullptr;
    if (!cpu_only) {
        gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!gpu_dev) die("no GPU device found");
        gpu = ggml_backend_dev_init(gpu_dev, nullptr);
        if (!gpu) die("GPU init failed");
    }
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    if (!cpu) die("no CPU backend");
    if (gpu) fprintf(stderr, "gpu backend: %s\n", ggml_backend_name(gpu));
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, gpu ? gpu : cpu);
    if (!wbuf) die("alloc of weights failed (free VRAM first)");
    fprintf(stderr, "weights + KV buffers on %s; filling from mmap...\n", gpu ? "GPU" : "CPU");
    // fill device tensors directly (mmap -> H2D per tensor)
    for (auto & d : descs) {
        ggml_tensor * t = W[d.name];
        int ti = find_meta(d.name);
        int64_t off = gguf_get_tensor_offset(g, ti);
        ggml_backend_tensor_set(t, base + data_off + off, 0, ggml_nbytes(t));
    }
    {
        std::vector<uint8_t> zeros;
        for (int l = 0; l < n_layer; l++) {
            zeros.assign(ggml_nbytes(kv_k[l]), 0);
            ggml_backend_tensor_set(kv_k[l], zeros.data(), 0, zeros.size());
            ggml_backend_tensor_set(kv_v[l], zeros.data(), 0, zeros.size());
        }
    }
    fprintf(stderr, "weights + KV on GPU\n");
    ggml_backend_t backs[2];
    int n_backs = 0;
    if (gpu) backs[n_backs++] = gpu;
    backs[n_backs++] = cpu;
    ggml_backend_sched_t sched = ggml_backend_sched_new(backs, nullptr, n_backs, 4096, false, false);

    // ---- graph build per step
    auto getw = [&](const std::string & n) -> ggml_tensor * { auto it = W.find(n); if (it == W.end()) die("missing tensor %s", n.c_str()); return it->second; };

    ggml_cgraph * gf = nullptr;

    // stage dump for the layer-0 hand-diff (DRV_DUMP0=<dir>): only at pos <= 1
    bool dump0 = getenv("DRV_DUMP0") != nullptr;
    struct DbgEnt { std::string name; ggml_tensor * dst; ggml_context * pc; ggml_backend_buffer_t buf; size_t nb; };

    // ---- run
    auto run_step = [&](int32_t token, int32_t pos, std::vector<float> * out_logits)->int32_t {
        ggml_backend_sched_reset(sched);
        ggml_init_params sip{ 256ull << 20, nullptr, true };
        ggml_context * c = ggml_init(sip);
        // (graph built inside c)
        ggml_tensor * inp = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1); ggml_set_input(inp);
        ggml_tensor * pos_t = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1); ggml_set_input(pos_t);
        ggml_tensor * cur = ggml_get_rows(c, getw("token_embd.weight"), inp);
        ggml_tensor * inpL = cur;
        const float kq_scale = 1.0f / sqrtf((float) head);
        ggml_cgraph * gf2 = ggml_new_graph_custom(c, 8192, false);
        gf = gf2;
        std::vector<DbgEnt> dbg;
        auto DBG = [&](const char * nm, ggml_tensor * t) {
            if (!dump0 || pos > 1) return;
            ggml_init_params pp{ 1u << 20, nullptr, true };
            ggml_context * pc = ggml_init(pp);
            ggml_tensor * d = ggml_new_tensor_4d(pc, t->type, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(pc, cpu);
            if (!b) die("dbg buf alloc failed");
            dbg.push_back({ nm, d, pc, b, ggml_nbytes(t) });
            ggml_build_forward_expand(gf2, ggml_cpy(c, t, d));
        };
        for (int il = 0; il < n_layer; il++) {
            std::string p = "blk." + std::to_string(il) + ".";
            if (il == 0) DBG("emb", inpL);
            ggml_tensor * rn = ggml_rms_norm(c, inpL, rms_eps);
            ggml_tensor * normed = ggml_mul(c, rn, getw(p + "attn_norm.weight"));
            if (il == 0) { DBG("rms", rn); DBG("w_attn_norm", getw(p + "attn_norm.weight")); }
            ggml_tensor * q = ggml_reshape_3d(c, ggml_mul_mat(c, getw(p + "attn_q.weight"), normed), head, n_head, 1);
            ggml_tensor * k = ggml_reshape_3d(c, ggml_mul_mat(c, getw(p + "attn_k.weight"), normed), head, n_kv, 1);
            ggml_tensor * v = ggml_reshape_3d(c, ggml_mul_mat(c, getw(p + "attn_v.weight"), normed), head, n_kv, 1);
            if (il == 0) { DBG("q_raw", q); DBG("k_raw", k); }
            q = ggml_mul(c, ggml_rms_norm(c, q, rms_eps), ggml_reshape_3d(c, getw(p + "attn_q_norm.weight"), head, 1, 1));
            k = ggml_mul(c, ggml_rms_norm(c, k, rms_eps), ggml_reshape_3d(c, getw(p + "attn_k_norm.weight"), head, 1, 1));
            ggml_tensor * q_pre = q, * k_pre = k;
            // llama-model.cpp rope-type switch: QWEN3MOE is in the NEOX list ("pairs offset by n_rot/2")
            q = ggml_rope_ext(c, q, pos_t, nullptr, head, GGML_ROPE_TYPE_NEOX, n_ctx, rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            k = ggml_rope_ext(c, k, pos_t, nullptr, head, GGML_ROPE_TYPE_NEOX, n_ctx, rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor * kc = kv_k[il], * vc = kv_v[il];
            // store token row: k [d,hkv,1] -> [d*hkv,1] view -> cache row at pos
            ggml_tensor * krow = ggml_view_2d(c, k, head * n_kv, 1, k->nb[2], 0);
            ggml_tensor * vrow = ggml_view_2d(c, v, head * n_kv, 1, v->nb[2], 0);
            ggml_tensor * kview = ggml_view_2d(c, kc, head * n_kv, 1, kc->nb[1], (int64_t) pos * kc->nb[1]);
            ggml_tensor * vview = ggml_view_2d(c, vc, head * n_kv, 1, vc->nb[1], (int64_t) pos * vc->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(c, krow, kview));
            ggml_build_forward_expand(gf, ggml_cpy(c, vrow, vview));
            // FA inputs: view cache [d, h_kv, n_kv, 1] -> permute to FA [d, n_kv, h_kv]
            // view_4d(ctx, a, ne0..ne3, nb1, nb2, nb3, offset) — nb0 implicit
            ggml_tensor * kc_full = ggml_view_4d(c, kc, head, n_kv, pos + 1, 1,
                                        ggml_row_size(kc->type, head),
                                        ggml_row_size(kc->type, head * n_kv),
                                        ggml_row_size(kc->type, (int64_t) head * n_kv * n_ctx), 0);
            ggml_tensor * vc_full = ggml_view_4d(c, vc, head, n_kv, pos + 1, 1,
                                        ggml_row_size(vc->type, head),
                                        ggml_row_size(vc->type, head * n_kv),
                                        ggml_row_size(vc->type, (int64_t) head * n_kv * n_ctx), 0);
            if (il == 0 && getenv("DRV_DEBUG")) fprintf(stderr, "kc ne[%ld,%ld] nb[%ld,%ld] nbytes=%zu type=%d pos=%d\n",
                (long)kc->ne[0], (long)kc->ne[1], (long)kc->nb[0], (long)kc->nb[1], ggml_nbytes(kc), kc->type, pos);
            ggml_tensor * kf = ggml_permute(c, kc_full, 0, 2, 1, 3);
            ggml_tensor * vf = ggml_permute(c, vc_full, 0, 2, 1, 3);
            if (il == 0 && getenv("DRV_DEBUG")) fprintf(stderr, "FA q ne[%d,%d,%d] nb[%ld,%ld,%ld] t=%d | k ne[%d,%d,%d] nb[%ld,%ld,%ld] t=%d\n",
                q->ne[0], q->ne[1], q->ne[2], (long) q->nb[0], (long) q->nb[1], (long) q->nb[2], q->type,
                kf->ne[0], kf->ne[1], kf->ne[2], (long) kf->nb[0], (long) kf->nb[1], (long) kf->nb[2], kf->type);
            ggml_tensor * attn = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), kf, vf, nullptr, kq_scale, 0.0f, 0.0f);
            ggml_prec_set_acc(attn, GGML_PREC_F32);
            attn = ggml_reshape_2d(c, attn, attn->ne[0] * attn->ne[1], attn->ne[2] * attn->ne[3]);
            cur = ggml_add(c, ggml_mul_mat(c, getw(p + "attn_output.weight"), attn), inpL);
            ggml_tensor * n2 = ggml_mul(c, ggml_rms_norm(c, cur, rms_eps), getw(p + "ffn_norm.weight"));
            ggml_tensor * probs = ggml_soft_max(c, ggml_mul_mat(c, getw(p + "ffn_gate_inp.weight"), n2));
            ggml_tensor * ids = ggml_argsort_top_k(c, probs, n_exp_us);
            ggml_tensor * weights = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, n_exp, 1), ids);
            weights = ggml_reshape_2d(c, weights, n_exp_us, 1);
            ggml_tensor * wsum = ggml_clamp(c, ggml_sum_rows(c, weights), 6.103515625e-5f, INFINITY);
            weights = ggml_reshape_3d(c, ggml_div(c, weights, wsum), 1, n_exp_us, 1);
            ggml_tensor * n3 = ggml_reshape_3d(c, n2, n_embd, 1, 1);
            ggml_tensor * up = ggml_mul_mat_id(c, getw(p + "ffn_up_exps.weight"), n3, ids);
            ggml_tensor * gt = ggml_mul_mat_id(c, getw(p + "ffn_gate_exps.weight"), n3, ids);
            ggml_tensor * act = ggml_swiglu_split(c, gt, up);
            ggml_tensor * wexp = ggml_mul(c, ggml_mul_mat_id(c, getw(p + "ffn_down_exps.weight"), act, ids), weights);
            ggml_tensor * moe = ggml_view_2d(c, wexp, n_embd, 1, wexp->nb[2], 0);
            for (int e = 1; e < n_exp_us; e++) moe = ggml_add(c, moe, ggml_view_2d(c, wexp, n_embd, 1, wexp->nb[2], (int64_t) e * wexp->nb[1]));
            inpL = ggml_add(c, moe, cur);
            if (il == 0) {
                DBG("normed", normed); DBG("q_pre", q_pre); DBG("k_pre", k_pre); DBG("v", v);
                DBG("q_rope", q); DBG("k_rope", k); DBG("attn", attn); DBG("cur", cur);
                DBG("n2", n2); DBG("probs", probs); DBG("ids", ids); DBG("weights", weights);
                DBG("moe", moe); DBG("inpL_out", inpL);
            }
        }
        // FINAL RESIDUAL = inpL (cur + moe). Using `cur` here would silently drop the
        // last layer's MoE contribution — the bug that broke p2/p3 parity (found 2026-12-03
        // via ref-forward stage diff on the K=1 slice).
        cur = ggml_mul(c, ggml_rms_norm(c, inpL, rms_eps), getw("output_norm.weight"));
        ggml_tensor * logits = ggml_mul_mat(c, getw("output.weight"), cur);
        DBG("out_normed", cur); DBG("logits", logits);
        ggml_build_forward_expand(gf, logits);
        ggml_backend_sched_alloc_graph(sched, gf);
        int32_t tvals[1] = { token }, pvals[1] = { pos };
        ggml_backend_tensor_set(inp, tvals, 0, 4);
        ggml_backend_tensor_set(pos_t, pvals, 0, 4);
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) die("graph compute failed at pos %d", pos);
        if (!dbg.empty()) {
            const char * dd = getenv("DRV_DUMP0");
            for (auto & e : dbg) {
                char path[512]; snprintf(path, sizeof path, "%s/p%d_%s.bin", dd, (int) pos, e.name.c_str());
                std::ofstream f(path, std::ios::binary); f.write((const char *) e.dst->data, e.nb);
                ggml_backend_buffer_free(e.buf); ggml_free(e.pc);
            }
        }
        int vocab = tok.tokens.size();
        std::vector<float> lg(vocab);
        ggml_backend_tensor_get(logits, lg.data(), 0, (size_t) vocab * 4);
        int best = 0;
        for (int i = 1; i < vocab; i++) if (lg[i] > lg[best]) best = i;
        if (out_logits) *out_logits = std::move(lg);
        ggml_free(c);
        return best;
    };

    if (dump_prefix > 0) {
        // dump per-position logits for the first dump_prefix prompt tokens (rows = f32[vocab])
        std::vector<float> lgp;
        for (size_t i = 0; i < (size_t) dump_prefix && i < prompt_ids.size(); i++) {
            lgp.clear();
            run_step(prompt_ids[i], (int32_t) i, &lgp);
            if (!logits_out.empty()) { std::ofstream f(logits_out, std::ios::app); f.write((char *) lgp.data(), lgp.size() * 4); }
            int best = 0; for (int v = 1; v < (int) vocab_n; v++) if (lgp[v] > lgp[best]) best = v;
            fprintf(stderr, "pos %zu top1=%d\n", i, best);
        }
        printf("{\"dump_prefix\": %d, \"vocab\": %d}\n", dump_prefix, (int) vocab_n);
        return 0;
    }
    // feed prompt token by token. The logits AT the last prompt token predict the first
    // new token, and its argmax IS the first new token. Seed generation from THAT, not
    // from an early prompt position (the previous bug: `next` was set once from token[0]).
    std::vector<int32_t> new_ids;
    std::vector<float> all_logits;
    int vocab = tok.tokens.size();
    int32_t pos = 0;
    std::vector<float> lg;
    int32_t next = 0;
    for (size_t i = 0; i < prompt_ids.size(); i++) {
        if (pos >= n_ctx) die("ctx overflow");
        bool last = (i + 1 == prompt_ids.size());
        next = run_step(prompt_ids[i], pos++, last ? &lg : nullptr);
    }
    for (int i = 0; i < n_predict; i++) {
        new_ids.push_back(next);
        all_logits.insert(all_logits.end(), lg.begin(), lg.end());
        if (i < 12) fprintf(stderr, "out[%d] = %d '%s'\n", i, next, tok.tokens[next].c_str());
        if (i + 1 < n_predict) {
            if (pos >= n_ctx) die("ctx overflow");
            lg.clear();
            next = run_step(next, pos++, &lg);
        }
    }
    // tokens.bin: [prompt_len, prompt_ids..., n_new, new_ids...]
    if (!tokens_out.empty()) {
        std::vector<int32_t> blob; blob.push_back((int32_t) prompt_ids.size());
        for (auto x : prompt_ids) blob.push_back(x);
        blob.push_back((int32_t) new_ids.size());
        for (auto x : new_ids) blob.push_back(x);
        std::ofstream f(tokens_out, std::ios::binary); f.write((char *) blob.data(), blob.size() * 4);
    }
    if (!logits_out.empty()) {
        std::ofstream f(logits_out, std::ios::binary); f.write((char *) all_logits.data(), all_logits.size() * 4);
    }
    printf("{\"prompt_len\": %zu, \"n_new\": %zu, \"vocab\": %d}\n", prompt_ids.size(), new_ids.size(), vocab);
    return 0;
}
