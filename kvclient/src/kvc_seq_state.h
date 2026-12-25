#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "llama.h"
#include "ggml.h"

static constexpr uint32_t io_magic = 0xaf143cd8;

struct kvc_seq_state_cell {
    llama_pos pos = 0;
    std::vector<llama_seq_id> seq_ids;
    llama_pos llama_cell_ext_x = 0, llama_cell_ext_y = 0; //see: src/llama-kv-cells.h
    llama_token  llama_cell_ext_tok = LLAMA_TOKEN_NULL; 
};

struct kvc_seq_state_tensor {
    ggml_type type = GGML_TYPE_COUNT;
    int64_t n_embd = 0;
    int64_t row_size = 0;
    std::vector<uint8_t> data; // n_cells * row_size byte
    bool present() const { return type != GGML_TYPE_COUNT; }
    const   uint8_t * row(uint32_t r) const   { return data.data() + (size_t) r * row_size; }
            uint8_t * row(uint32_t r)         { return data.data() + (size_t) r * row_size; }
};

struct kvc_seq_state_layer {
    kvc_seq_state_tensor k;
    kvc_seq_state_tensor v;
};

struct kvc_seq_state {
    uint32_t magic = io_magic;
    llama_seq_id seq_id = -1;
    uint32_t     n_stream = 1;
    // same with llama_kv_cache:  true if llama_kv_cell_ext holds information
    bool has_ext = false;

    std::vector<kvc_seq_state_cell> cells;

    // same with llama_kv_cache
    uint32_t v_trans = 0;
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;
    std::vector<kvc_seq_state_layer> layers;

    // uint32_t n_cells() const { return (uint32_t) cells.size(); }
    int find_row(llama_pos pos) const; // -1 if null
};

bool kvc_seq_state_has_cell_ext(const llama_model * model);

bool kvc_seq_state_parse(const uint8_t * src, size_t size, kvc_seq_state & st, int has_ext = -1);

size_t kvc_seq_state_encoded_get_size(const kvc_seq_state & st);

std::vector<uint8_t> kvc_seq_state_encode(const kvc_seq_state & st);

bool kvc_seq_state_export(llama_context * ctx, llama_seq_id seq, kvc_seq_state & st);

bool kvc_seq_state_import(llama_context * ctx, llama_seq_id seq, const kvc_seq_state & st);

std::vector<float> kvc_seq_state_get_k_f32(const kvc_seq_state & st, int il);
std::vector<float> kvc_seq_state_get_v_f32(const kvc_seq_state & st, int il);
bool kvc_seq_state_set_k_f32(kvc_seq_state & st, int il, const float * src);
bool kvc_seq_state_set_v_f32(kvc_seq_state & st, int il, const float * src);