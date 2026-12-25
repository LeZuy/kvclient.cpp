#include "kvc_prefill.h"

#include "ggml.h"

#include <algorithm>

struct kvc_context {
    llama_context   * ctx    = nullptr;
    llama_batch_ext * batch  = nullptr;
    kvc_params        params = {};
};

static void seq_clear(llama_context * ctx, llama_seq_id seq) {
    llama_memory_seq_rm(llama_get_memory(ctx), seq, -1, -1);
}

kvc_params kvc_default_params(void) {
    return { nullptr, nullptr, nullptr };
}

kvc_context * kvc_init(llama_context * ctx, kvc_params params) {
    if (!ctx || !llama_get_memory(ctx)) {
        return nullptr;
    }
    const llama_model * model = llama_get_model(ctx);
    if (llama_model_has_encoder(model) || llama_model_is_recurrent(model) || llama_model_is_hybrid(model)) {
        return nullptr;
    }
    auto * kvc = new kvc_context;
    kvc->ctx    = ctx;
    kvc->batch  = llama_batch_ext_init(ctx);
    kvc->params = params;
    return kvc;
}

void kvc_free(kvc_context * kvc) {
    if (kvc) {
        llama_batch_ext_free(kvc->batch);
        delete kvc;
    }
}

static int32_t restore_prefix(kvc_context * kvc, llama_seq_id seq, const llama_token * tokens, int32_t n) {
    if (!kvc->params.restore) {
        return 0;
    }
    llama_memory_t mem = llama_get_memory(kvc->ctx);

    int32_t m = kvc->params.restore(kvc->ctx, seq, tokens, n, kvc->params.user_data);

    m = std::min(m, n - 1);

    const bool ok = m > 0
        && llama_memory_seq_rm(mem, seq, m, -1)
        && llama_memory_seq_pos_min(mem, seq) == 0
        && llama_memory_seq_pos_max(mem, seq) == m - 1;
    if (!ok) {
        seq_clear(kvc->ctx, seq);
        return 0;
    }
    return m;
}

static int32_t compute_range(kvc_context * kvc, llama_seq_id seq, const llama_token * tokens, int32_t p0, int32_t n) {
    const int32_t n_batch = (int32_t) llama_n_batch(kvc->ctx);

    for (int32_t i = p0; i < n; ) {
        const int32_t end = std::min(n, i + n_batch);

        llama_batch_ext_clear(kvc->batch);
        for (; i < end; ++i) {
            const int32_t idx = llama_batch_ext_add_token(kvc->batch, seq, tokens[i]);
            if (idx < 0) {
                return -1;
            }
            const llama_pos pos = i;
            llama_batch_ext_set_pos(kvc->batch, idx, &pos);
            if (i == n - 1) {
                llama_batch_ext_set_output_logits(kvc->batch, idx, true);
            }
        }

        const int32_t rc = llama_process(kvc->ctx, LLAMA_PROCESS_TYPE_DECODE, kvc->batch);
        if (rc != 0) {
            return rc;
        }
    }
    llama_synchronize(kvc->ctx);
    return 0;
}

int32_t kvc_prefill(kvc_context * kvc, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens, kvc_prefill_result * result) {
    if (!kvc || !tokens || n_tokens <= 0 || seq < 0 || seq >= (llama_seq_id) llama_n_seq_max(kvc->ctx)) {
        return -1;
    }

    seq_clear(kvc->ctx, seq);

    const int64_t t0 = ggml_time_us();
    const int32_t m  = restore_prefix(kvc, seq, tokens, n_tokens);
    const int64_t t1 = ggml_time_us();
    const int32_t rc = compute_range(kvc, seq, tokens, m, n_tokens);
    const int64_t t2 = ggml_time_us();

    if (rc != 0) {
        seq_clear(kvc->ctx, seq);
        return rc;
    }
    if (result) {
        * result = { m, n_tokens - m, t1 - t0, t2 - t1 };
    }
    return 0;
}

int32_t kvc_publish(kvc_context * kvc, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens) {

    if (!kvc || !tokens || n_tokens <= 0 || seq < 0 || seq >= (llama_seq_id) llama_n_seq_max(kvc->ctx)) 
        return -1;
    
    if (llama_memory_seq_pos_max(llama_get_memory(kvc->ctx), seq) < n_tokens - 1) 
        return -1;
    
    return kvc->params.publish ? kvc->params.publish(kvc->ctx, seq, tokens, n_tokens, kvc->params.user_data) : 0;
}