#ifndef KVC_H
#define KVC_H

#include "llama.h"

#ifdef KVC_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef KVC_BUILD
#            define KVC_API __declspec(dllexport)
#        else
#            define KVC_API __declspec(dllimport)
#        endif
#    else
#        define KVC_API __attribute__ ((visibility ("default")))
#    endif
#else
#    define KVC_API
#endif

#include "kvc-prefill.h"

#ifdef __cplusplus
extern "C" {
#endif

    typedef struct kvc_chunk_store kvc_chunk_store;
    KVC_API kvc_chunk_store * kvc_chunk_store_init  (const struct llama_model * model, const char * dir);
    KVC_API kvc_chunk_store * kvc_chunk_store_init_net(const struct llama_model * model, const char * dir, const char * cluster_file, uint32_t self);
    KVC_API void kvc_chunk_store_print_stats(const kvc_chunk_store * store);

    typedef struct kvc_store_stats {
        uint64_t bytes_get, bytes_put;
        uint64_t n_exist, n_get, n_get_fail, n_put_fail;
    } kvc_store_stats;
    
    KVC_API kvc_store_stats kvc_chunk_store_get_stats(const kvc_chunk_store * store);

    KVC_API void kvc_chunk_store_free  (kvc_chunk_store * store);
    KVC_API kvc_params kvc_chunk_store_params(kvc_chunk_store * store);

    typedef struct kvc_kv_state kvc_kv_state;

    KVC_API kvc_kv_state * kvc_state_export (struct llama_context * ctx, llama_seq_id seq);

    KVC_API void kvc_state_import (struct llama_context * ctx, llama_seq_id seq, kvc_kv_state * st);

    KVC_API void kvc_kv_state_free (kvc_kv_state * st);
    
    KVC_API uint32_t kvc_kv_state_n_cells (const kvc_kv_state * st);

    KVC_API uint32_t kvc_kv_state_n_layer (const kvc_kv_state * st);
    
    KVC_API llama_pos kvc_kv_state_pos (const kvc_kv_state * st, uint32_t row);

    KVC_API int64_t kvc_kv_state_n_embd_k (const kvc_kv_state * st, int32_t il);
  
    KVC_API int64_t kvc_kv_state_n_embd_v (const kvc_kv_state * st, int32_t il);
    
    KVC_API int32_t kvc_kv_state_get_k (const kvc_kv_state * st, int32_t il, float * dst, size_t n);
    
    KVC_API int32_t kvc_kv_state_get_v (const kvc_kv_state * st, int32_t il, float * dst, size_t n);
    
    KVC_API int32_t kvc_kv_state_set_k (kvc_kv_state * st, int32_t il, const float * src, size_t n);
    
    KVC_API int32_t kvc_kv_state_set_v (kvc_kv_state * st, int32_t il, const float * src, size_t n);

    KVC_API int32_t kvc_model_profile (const struct llama_model * model, char * buf, size_t buf_size);

    KVC_API int32_t kvc_kv_state_save (const kvc_kv_state * st, const char * path, const char * profile, const llama_token * tokens, size_t n_tokens);

    KVC_API kvc_kv_state * kvc_kv_state_load (const char * path, const char * expect_profile);

    KVC_API int32_t kvc_kv_state_save_chunks (kvc_kv_state * st, const char * dir, const char * profile, const llama_token * tokens, size_t n_tokens);

    KVC_API kvc_kv_state * kvc_kv_state_load_chunks (const char * dir, const char * profile, const llama_token * tokens, size_t n_tokens);

    KVC_API static int32_t chunk_restore(struct llama_context * ctx, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens, void * ud);

    KVC_API static int32_t chunk_publish(struct llama_context * ctx, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens, void * ud);
    
    KVC_API size_t kvc_kv_state_n_tokens (const kvc_kv_state * st);

    KVC_API const llama_token * kvc_kv_state_tokens (const kvc_kv_state * st);
    
    KVC_API const char * kvc_last_error (void);
    
#ifdef __cplusplus
}
#endif

#endif //KVC_H