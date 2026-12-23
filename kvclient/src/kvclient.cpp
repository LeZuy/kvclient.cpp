#include "kvclient.h"

#include "kvc_seq_state.h"

struct kvc_kv_state { kvc_seq_state st; };

namespace {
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

void kvc_kv_state_free(kvc_kv_state * st) {
    delete st;
}