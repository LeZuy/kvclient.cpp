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

#ifdef __cplusplus
extern "C" {
#endif

    typedef struct kvc_kv_state kvc_kv_state;

    KVC_API kvc_kv_state * kvc_state_export(struct llama_context * ctx, llama_seq_id seq);

    KVC_API void kvc_state_import(struct llama_context * ctx, llama_seq_id seq, kvc_kv_state * st);

    KVC_API void kvc_kv_state_free(kvc_kv_state * st);

#ifdef __cplusplus
}
#endif

#endif //KVC_H