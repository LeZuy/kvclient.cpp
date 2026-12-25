#include "kvclient.h"
#include "kvc_chunk.h"
#include "kvc_prefill.h"
#include "kvc_seq_state.h"
#include "kvc_seq_state_io.h"

#include <filesystem>

struct kvc_kv_state { 
    kvc_seq_state st; 
    std::vector<llama_token> tokens;
};

namespace {
    thread_local std::string g_last_error;

    int32_t set_error(const std::string & msg) {
        g_last_error = msg;
        return -1;
    }
    bool valid_layer (const kvc_kv_state * st, int32_t il) {
        return st && il >= 0 && (size_t) il < st->st.layers.size();
    }   
} // namespace

kvc_kv_state * kvc_state_export (llama_context * ctx, llama_seq_id seq_id) {
    if (!ctx) return nullptr;

    auto * s = new kvc_kv_state;
    if (!kvc_seq_state_export(ctx, seq_id, s->st)) {
        delete s;
        return nullptr;
    }
    return s; 
}

void kvc_state_import(struct llama_context * ctx, llama_seq_id seq, kvc_kv_state * st) {
    if (!kvc_seq_state_import(ctx, seq, st->st)) { return; }
}

void kvc_kv_state_free(kvc_kv_state * st) { delete st; }

uint32_t kvc_kv_state_n_cells(const kvc_kv_state * st) { return st ? st->st.cells.size() : 0; }
uint32_t kvc_kv_state_n_layer(const kvc_kv_state * st) { return st ? (uint32_t) st->st.layers.size() : 0; }

llama_pos kvc_kv_state_pos(const kvc_kv_state * st, uint32_t row) {
    if (!st || row >= st->st.cells.size()) return -1;
    return st->st.cells[row].pos;
}

int64_t kvc_kv_state_n_embd_k(const kvc_kv_state * st, int32_t il) {
    return valid_layer(st, il) ? st->st.layers[il].k.n_embd : 0;
}

int64_t kvc_kv_state_n_embd_v(const kvc_kv_state * st, int32_t il) {
    if (!valid_layer(st, il) || !st->st.layers[il].v.present()) return 0;
    return st->st.layers[il].v.n_embd;
}

int32_t kvc_kv_state_get_k(const kvc_kv_state * st, int32_t il, float * dst, size_t n) {
    if (!valid_layer(st, il) || !dst) return set_error("get_k: bad argument");
    const auto k = kvc_seq_state_get_k_f32(st->st, il);
    if (n < k.size()) return set_error("get_k: dst too small, need " + std::to_string(k.size()));
    std::copy(k.begin(), k.end(), dst);
    return 0;
}

int32_t kvc_kv_state_get_v(const kvc_kv_state * st, int32_t il, float * dst, size_t n) {
    if (!valid_layer(st, il) || !dst) return set_error("get_v: bad argument");
    if (!st->st.layers[il].v.present()) return set_error("get_v: layer has no V");
    const auto v = kvc_seq_state_get_v_f32(st->st, il);
    if (n < v.size()) return set_error("get_v: dst too small, need " + std::to_string(v.size()));
    std::copy(v.begin(), v.end(), dst);
    return 0;
}

int32_t kvc_kv_state_set_k(kvc_kv_state * st, int32_t il, const float * src, size_t n) {
    if (!valid_layer(st, il) || !src) return set_error("set_k: bad argument");
    const size_t need = (size_t) st->st.cells.size() * st->st.layers[il].k.n_embd;
    if (n != need) return set_error("set_k: n must be " + std::to_string(need));
    if (!kvc_seq_state_set_k_f32(st->st, il, src))  return set_error("set_k: conversion failed");
    return 0;
}

int32_t kvc_kv_state_set_v(kvc_kv_state * st, int32_t il, const float * src, size_t n) {
    if (!valid_layer(st, il) || !src) return set_error("set_v: bad argument");
    if (!st->st.layers[il].v.present()) return set_error("set_v: layer has no V");
    const size_t need = (size_t) st->st.cells.size() * st->st.layers[il].v.n_embd;
    if (n != need) return set_error("set_v: n must be " + std::to_string(need));
    if (!kvc_seq_state_set_v_f32(st->st, il, src))  return set_error("set_v: conversion failed");
    return 0;
}

int32_t kvc_model_profile(const llama_model * model, char * buf, size_t buf_size) {
    if (!model) return set_error("model is NULL");
    char desc[128];
    llama_model_desc(model, desc, sizeof(desc));
    return snprintf(buf, buf_size, "%s|n_params=%llu|size=%llu", desc,
                    (unsigned long long) llama_model_n_params(model), (unsigned long long) llama_model_size(model));
}

int32_t kvc_kv_state_save(const kvc_kv_state * st, const char * path, const char * profile,
                               const llama_token * tokens, size_t n_tokens) {
    if (!st || !path) return set_error("save: st or path is NULL");
    if (tokens && n_tokens != st->st.cells.size()) return set_error("save: n_tokens must equal n_cells");
    kvc_gguf_meta meta;
    if (profile) meta.profile = profile;
    if (tokens)  meta.tokens.assign(tokens, tokens + n_tokens);
    std::string err;
    if (!kvc_seq_state_save_gguf(path, st->st, &meta, &err)) return set_error("save " + std::string(path) + ": " + err);
    return 0;
}

kvc_kv_state * kvc_kv_state_load(const char * path, const char * expect_profile) {
    if (!path) { set_error("load: path is NULL"); return nullptr; }
    auto * s = new kvc_kv_state;
    kvc_gguf_meta meta;
    std::string err;
    if (!kvc_seq_state_load_gguf(path, s->st, &meta, expect_profile, &err)) {
        set_error("load " + std::string(path) + ": " + err);
        delete s;
        return nullptr;
    }
    s->tokens = std::move(meta.tokens);
    return s;
}

size_t kvc_kv_state_n_tokens(const kvc_kv_state * st) { return st ? st->tokens.size() : 0; }

static std::filesystem::path chunk_path(const char * dir, const std::string & h) {
    return std::filesystem::path(dir) / h.substr(0, 2) / (h + ".gguf");
}

int32_t kvc_kv_state_save_chunks(kvc_kv_state * st, const char * dir, const char * profile, const llama_token * tokens, size_t n_tokens) {
    if (!st || !dir || !profile || !tokens) return set_error("save_chunks: bad argument");
    if (n_tokens != st->st.cells.size())    return set_error("save_chunks: n_tokens must equal n_cells");
    if (!kvc_seq_state_sort_by_pos(st->st)) return set_error("save_chunks: positions are not 0..n-1");

    int32_t n_new = 0;
    for (const auto & id : kvc_hash_chain(tokens, (uint32_t) n_tokens, profile, HASH_SEED)) {
        const auto path = chunk_path(dir, id.hash);
        std::error_code ec;
        if (std::filesystem::exists(path, ec)) continue;
        std::filesystem::create_directories(path.parent_path(), ec);
        std::string err;
        if (!kvc_chunk_save_gguf(path.string(), st->st, id, tokens, &err)) return set_error("save_chunks: " + err);
        ++n_new;
    }
    return n_new;
}

kvc_kv_state * kvc_kv_state_load_chunks(const char * dir, const char * profile, const llama_token * tokens, size_t n_tokens) {
    if (!dir || !profile || !tokens) { set_error("load_chunks: bad argument"); return nullptr; }
    auto * s = new kvc_kv_state;
    std::string h = HASH_SEED;
    for (uint32_t pos = 0; pos < n_tokens; ) {
        kvc_chunk_id best;
        for (uint32_t l = 0; l < 31 && pos % (1u << l) == 0 && (size_t) pos + (1u << l) <= n_tokens; ++l) {
            const kvc_interval iv{ l, pos >> l };
            const std::string  hl = kvc_hash_chunk(h, iv, profile, tokens);
            std::error_code ec;
            if (std::filesystem::exists(chunk_path(dir, hl), ec)) best = { iv, hl, h, profile };
        }
        std::string err;
        if (best.hash.empty()) break;
        if (!kvc_chunk_append_gguf(chunk_path(dir, best.hash).string(), s->st, best, tokens, &err)) {
            set_error("load_chunks: " + err);
            break;
        }
        pos += best.iv.size();
        h = best.hash;
    }
    s->tokens.assign(tokens, tokens + s->st.cells.size());
    return s;
}

const llama_token * kvc_kv_state_tokens(const kvc_kv_state * st) {
    return st && !st->tokens.empty() ? st->tokens.data() : nullptr;
}

struct kvc_chunk_store { std::string dir, profile; };

static int32_t chunk_restore(llama_context * ctx, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens, void * ud) {
    const auto * c = static_cast<const kvc_chunk_store *>(ud);
    kvc_kv_state * st = kvc_kv_state_load_chunks(c->dir.c_str(), c->profile.c_str(), tokens, n_tokens);
    if (!st) {
        fprintf(stderr, "[kvc] load failed: %s\n", kvc_last_error());
        return -1;
    }
    const int32_t m = (int32_t) kvc_kv_state_n_cells(st);
    if (m > 0) {
        kvc_state_import(ctx, seq, st);
    }
    kvc_kv_state_free(st);
    return m;
}

static int32_t chunk_publish(llama_context * ctx, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens, void * ud) {
    const auto * c = static_cast<const kvc_chunk_store *>(ud);
    kvc_kv_state * st = kvc_state_export(ctx, seq);
    if (!st) {
        return -1;
    }
    const int32_t n_new = kvc_kv_state_save_chunks(st, c->dir.c_str(), c->profile.c_str(), tokens, n_tokens);
    kvc_kv_state_free(st);
    if (n_new < 0) {
        fprintf(stderr, "[kvc] save failed: %s\n", kvc_last_error());
        return -1;
    }
    return 0;
}

kvc_chunk_store * kvc_chunk_store_init(const llama_model * model, const char * dir) {
    char profile[512];
    if (!dir || kvc_model_profile(model, profile, sizeof(profile)) < 0) return nullptr;
    return new kvc_chunk_store{ dir, profile };
}
void kvc_chunk_store_free(kvc_chunk_store * store) { delete store; }

kvc_params kvc_chunk_store_params(kvc_chunk_store * store) {
    return { chunk_restore, chunk_publish, store };
}

const char * kvc_last_error(void) { return g_last_error.c_str(); }