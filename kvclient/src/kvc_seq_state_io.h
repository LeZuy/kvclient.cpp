#pragma once

#include "kvc_seq_state.h"

#include <string>
#include <vector>

constexpr uint32_t KVC_GGUF_VERSION = 1;

struct kvc_gguf_meta {
    std::string profile;
    std::vector<llama_token> tokens;
};

bool kvc_seq_state_save_gguf(const char * path, const kvc_seq_state & st, const kvc_gguf_meta * meta, std::string * err = nullptr);

bool kvc_seq_state_load_gguf(const char * path, kvc_seq_state & st, kvc_gguf_meta * meta_out, const char * expect_profile = nullptr, std::string * err = nullptr);

bool kvc_seq_state_import_any_vtrans(llama_context * ctx, llama_seq_id seq, kvc_seq_state & st);