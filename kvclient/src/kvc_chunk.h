#pragma once

#include "kvc_seq_state.h"

#include <string>
#include <vector>

extern "C" {
#include "sha256.h"
}

const std::string HASH_SEED(64, '0');

// I(l, i) 0-based: [i * 2^l, (i + 1) * 2^l)
struct kvc_interval {
    uint32_t l = 0;
    uint32_t i = 0;
    uint32_t size()  const { return 1u << l; }
    uint32_t begin() const { return i << l; }
    uint32_t end()   const { return begin() + size(); }
};

struct kvc_chunk_id {
    kvc_interval iv;
    std::string  hash;    // h_j,     64 hex
    std::string  prev;    // h_{j-1}, 64 hex
    std::string  profile; // (m, p)
};

std::vector<kvc_interval> kvc_dyadic(uint32_t n);

bool kvc_seq_state_sort_by_pos(kvc_seq_state & st);

bool kvc_chunk_save_gguf(const std::string & path, const kvc_seq_state & st, const kvc_chunk_id & id, const llama_token * tokens, std::string * err = nullptr);

bool kvc_chunk_append_gguf(const std::string & path, kvc_seq_state & st, const kvc_chunk_id & id, const llama_token * tokens, std::string * err = nullptr);

std::vector<kvc_chunk_id> kvc_hash_chain(const llama_token * tokens, uint32_t n, const std::string & profile, const std::string & seed);

std::string kvc_hash_chunk(const std::string & prev, kvc_interval iv, const std::string & profile, const llama_token * tokens);