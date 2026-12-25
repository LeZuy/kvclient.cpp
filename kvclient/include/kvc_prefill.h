#ifndef KVC_PREFILL_H
#define KVC_PREFILL_H

#include <stdbool.h>
#include <stdint.h>

#include "llama.h"

#ifndef KVC_API
#    define KVC_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

    typedef int32_t (*kvc_restore_fn)(struct llama_context * ctx, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens, void * user_data);

    typedef int32_t (*kvc_publish_fn)(struct llama_context * ctx, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens, void * user_data);

    typedef struct kvc_params {
        kvc_restore_fn restore;     
        kvc_publish_fn publish;     
        void         * user_data;
    } kvc_params;

    typedef struct kvc_context kvc_context;

    KVC_API kvc_params kvc_default_params(void);

    KVC_API kvc_context * kvc_init(struct llama_context * ctx, kvc_params params);
    KVC_API void          kvc_free(kvc_context * kvc);

    typedef struct kvc_prefill_result {
        int32_t n_restored;     
        int32_t n_computed;     
        int64_t t_restore_us;
        int64_t t_compute_us;
    } kvc_prefill_result;

    KVC_API int32_t kvc_prefill(kvc_context * kvc, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens, kvc_prefill_result * result);

    KVC_API int32_t kvc_publish(kvc_context * kvc, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens);

#ifdef __cplusplus
}
#endif

#endif // KVC_PREFILL_H