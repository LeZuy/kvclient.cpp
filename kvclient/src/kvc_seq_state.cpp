#include "kvc_seq_state.h"

#include <cstring>

namespace {

    struct state_reader {
        const   uint8_t *   buff;
        size_t              size;
        size_t              offset = 0;
        std::string         err;
        size_t remaining() const { return size - offset; }
        bool   done()      const { return offset == size; }

        template <class T> 
        bool get(T & value) {
            static_assert(std::is_trivially_copyable_v<T>);
            if (remaining() < sizeof(T)) return eof(sizeof(T));
            memcpy(&value, buff + offset, sizeof(T));
            offset += sizeof(T);
            return true;
        }

        bool bytes(void * dst, uint64_t sz) {
            if (sz > remaining()) return eof(sz);
            memcpy(dst, buff + offset, sz);
            offset += sz;
            return true;
        }

        // zero-copy
        const uint8_t * take(uint64_t sz) {                   
            if (sz > remaining()) { eof(sz); return nullptr; }
            const uint8_t * p = buff + offset;
            offset += sz;
            return p;
        }

        // count * elem byte
        const uint8_t * take_n(uint64_t count, uint64_t elem) {
            if (elem != 0 && count > remaining() / elem) { eof(count); return nullptr; }
            return take(count * elem);
        }

        bool fail(const std::string & msg) {
            err = msg + " (offset " + std::to_string(offset) + ")";
            return false;
        }

        // wrap error context 
        bool wrap(const std::string & ctx) {
            err = ctx + ": " + err;
            return false;
        }

    private:
        bool eof(uint64_t need) {
            err = "eof at offset " + std::to_string(offset) 
                + " (need " + std::to_string(need) 
                + " bytes, remaining " 
                + std::to_string(remaining()) + ")";
            return false;
        }

    };

    struct state_writer {
        std::vector<uint8_t> & out;
        
        template <class T> void put(const T & value) { 
            static_assert(std::is_trivially_copyable_v<T>);
            bytes(&value, sizeof(T)); 
        }

        void bytes(const void * p, size_t sz) {
            const uint8_t * s = (const uint8_t *) p;
            out.insert(out.end(), s, s + sz);
        }
    };

    bool valid_ggml_type(int32_t t) { 
        return t >= 0 && t < GGML_TYPE_COUNT 
            && ggml_type_size((ggml_type) t) > 0 
            && ggml_blck_size((ggml_type) t) > 0;
    }

    bool read_rows(state_reader & rd, uint32_t n, kvc_seq_state_tensor & t) {
        int32_t type = -1;
        uint64_t row_size = 0;
        if (!rd.get(type) || !rd.get(row_size)) return rd.wrap("header");
        if (!valid_ggml_type(type)) return rd.fail("invalid type " + std::to_string(type));
        if (row_size == 0 || row_size % ggml_type_size((ggml_type) type) != 0) return rd.fail("invalid row_size " + std::to_string(row_size));

        const uint8_t * p = rd.take_n(n, row_size);
        if (!p) return rd.wrap("data");

        t.type = (ggml_type) type;
        t.row_size = row_size;
        t.n_embd = (int64_t) (row_size / ggml_type_size(t.type)) * ggml_blck_size(t.type);
        t.data.assign(p, p + (size_t) n * row_size);
        return true;
    } 

    bool read_vtrans(state_reader & rd, uint32_t n_cells, kvc_seq_state_tensor & t) {
        int32_t  type    = -1;
        uint32_t el_size = 0;
        uint32_t n_embd  = 0;
        if (!rd.get(type) || !rd.get(el_size) || !rd.get(n_embd)) return rd.wrap("header");
        if (!valid_ggml_type(type) || ggml_blck_size((ggml_type) type) != 1 || el_size != ggml_type_size((ggml_type) type)) {
            return rd.fail("invalid type " + std::to_string(type) + " / el_size " + std::to_string(el_size));
        }
        if (n_embd == 0) return rd.fail("n_embd = 0");

        const uint8_t * src = rd.take_n((uint64_t) n_embd * n_cells, el_size);
        if (!src) return rd.wrap("data");

        t.type     = (ggml_type) type;
        t.n_embd   = n_embd;
        t.row_size = (uint64_t) n_embd * el_size;
        t.data.resize((size_t) n_cells * t.row_size);

        // src[(d*n_cells + r)*el] -> data[(r*n_embd + d)*el]
        for (uint32_t d = 0; d < n_embd; ++d) {
            for (uint32_t r = 0; r < n_cells; ++r) {
                memcpy(t.data.data() + ((size_t) r * n_embd + d) * el_size, src + ((size_t) d * n_cells + r) * el_size, el_size);
            }
        }
        return true;
    }

    bool parse_impl(const uint8_t * src, size_t size, bool has_ext, kvc_seq_state & st){
        st = {};
        st.has_ext = has_ext;

        state_reader rd{src, size};
        auto bail = [&](const std::string & ctx) { rd.wrap(ctx); return false; };

        // header
        if (!rd.get(st.magic)) bail("header");
        if (st.magic != io_magic) { rd.fail("bad magic"); return bail("header"); }

        if (!rd.get(st.seq_id) || !rd.get(st.n_stream)) return bail("header");
        
        if (st.n_stream != 1) { rd.fail("n_stream != 1 (need kv_unified)"); return bail("header"); }

        uint32_t n_cells = 0;
        if (!rd.get(n_cells)) return bail("cell_count");
        if (n_cells == 0) { 
            if (!rd.done()) return bail("cell_count"); 
            return true;
        }

        // meta
        st.cells.resize(n_cells);
        for (uint32_t r = 0; r < n_cells; ++r) {
            auto & c = st.cells[r];
            const std::string ctx = "meta[" + std::to_string(r) + "]";
            uint32_t n_seq_id = 0;
            if (!rd.get(c.pos) || !rd.get(n_seq_id)) return bail(ctx);
            if (has_ext && (!rd.get(c.llama_cell_ext_x) || !rd.get(c.llama_cell_ext_y) || !rd.get(c.llama_cell_ext_tok)))
                return bail(ctx + "ext");
            const uint8_t * p = rd.take_n(n_seq_id, sizeof(llama_seq_id));
            if (!p) return bail(ctx + "seq_ids");
            c.seq_ids.resize(n_seq_id);
            memcpy(c.seq_ids.data(), p, (size_t) n_seq_id * sizeof(llama_seq_id)); 
        }

        // data
        uint32_t n_layer = 0;
        if (!rd.get(st.v_trans) || !rd.get(n_layer) || 
            !rd.get(st.n_rot_k) || !rd.get(st.n_rot_v)) 
                return bail("data header");

        if (st.v_trans > 1) { 
            rd.fail("v_trans = " + std::to_string(st.v_trans)); 
            return bail("data header"); 
        }
        
        if (n_layer == 0 || n_layer > 4096) { 
            rd.fail("n_layer = " + std::to_string(n_layer));
            return bail("data header"); 
        }

        st.layers.resize (n_layer);
        for(uint32_t l; l < n_layer; ++l)
            if (!read_rows(rd, n_cells, st.layers[l].k))
                return bail("layer " + std::to_string(l) + " k");

        std::vector<kvc_seq_state_tensor> vs;
        while (!rd.done()) {
            if (vs.size() >= n_layer) { rd.fail("more v blocks than layers"); return bail("v"); }
            vs.emplace_back();
            const bool ok = st.v_trans ? read_vtrans(rd, n_cells, vs.back()) : read_rows(rd, n_cells, vs.back());
            if (!ok) return bail("layer " + std::to_string(vs.size() - 1) + (st.v_trans ? " v^t" : " v"));
        }
        
        if (!vs.empty() && vs.size() != n_layer) {
            rd.fail(std::to_string(vs.size()) + "/" + std::to_string(n_layer) + " layers have v, cannot map v blocks to layers");
            return bail("v");
        }

        for (size_t l = 0; l < vs.size(); ++l) 
            st.layers[l].v = std::move(vs[l]);

        return true;
    }

    std::vector<float> to_f32(const kvc_seq_state_tensor & t, uint32_t N) {
        std::vector<float> out((size_t) N * t.n_embd);
        if (!t.present() || N == 0) return out;
        if (t.type == GGML_TYPE_F32) {
            memcpy(out.data(), t.data.data(), out.size() * sizeof(float));
            return out;
        }
        const auto * traits = ggml_get_type_traits(t.type);
        for (uint32_t r = 0; r < N; ++r) {
            traits->to_float(t.row(r), out.data() + (size_t) r * t.n_embd, t.n_embd);
        }
        return out;
    }

    bool from_f32(kvc_seq_state_tensor & t, uint32_t N, const float * src) {
        if (!t.present()) return false;
        // ggml_quantize_chunk xử lý cả f32/f16/bf16 lẫn kiểu lượng tử hoá
        const size_t n = ggml_quantize_chunk(t.type, src, t.data.data(), 0, N, t.n_embd, nullptr);
        return n == (size_t) N * t.row_size;
    }
} // namespace :: kvc_seq_state

bool model_meta_u32(const llama_model * model, const std::string & key, uint32_t & out) {
    char buf[32];
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) < 0) return false;
    char * end = nullptr;
    const unsigned long v = strtoul(buf, &end, 10);
    if (end == buf) return false;
    out = (uint32_t) v;
    return true;
}

bool kvc_seq_state_has_cell_ext(const llama_model * model) {
    
    const llama_rope_type rt = llama_model_rope_type(model);

    if (rt == LLAMA_ROPE_TYPE_MROPE || rt == GGML_ROPE_TYPE_IMROPE) return true;

    char arch[64];
    if(llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 0) return false;

    uint32_t ngram_size = 0;
    uint32_t heads_per_ngram = 0;
    model_meta_u32(model, std::string(arch) + ".ple.ngram_size", ngram_size);
    model_meta_u32(model, std::string(arch) + ".ple.heads_per_ngram", heads_per_ngram);
    return ngram_size > 1 && heads_per_ngram > 0;
}


bool kvc_seq_state_parse(const uint8_t * src, size_t size, kvc_seq_state & st, int has_ext) {
    std::string e;
    bool ok;
    if(has_ext >= 0)  ok = parse_impl(src, size, has_ext != 0, st);
    else {
        ok = parse_impl(src, size, false, st);
        if (!ok) {
            std::string e2;
            ok = parse_impl(src, size, true, st);
            if (!ok) e = "has_ext=0: | has_ext=1: ";
        }
    }
    return ok;
}

size_t kvc_seq_state_encoded_get_size(const kvc_seq_state & st) {
    const size_t n_cells = st.cells.size();
    size_t s = 16; // magic, seq_id, n_stream, cell_count 
    if (n_cells == 0) return s; 
    for (const auto & c : st.cells)
        s += 4 + 4 + (st.has_ext? 12 : 0) + sizeof(llama_seq_id) * c.seq_ids.size();
    s += 16; // v_trans, n_layer, n_rot_k, n_rot_v
    for (const auto & l : st.layers) s += 12 + n_cells * l.k.row_size;
    for (const auto & l : st.layers) 
        if (l.v.present()) s += 12 + n_cells * l.v.row_size; // header v, v^T
    return s;
}

std::vector<uint8_t> kvc_seq_state_encode(const kvc_seq_state & st) {
    std::vector<uint8_t> out;
    out.reserve(kvc_seq_state_encoded_get_size(st));
    state_writer w{out};
    const uint32_t n_cells = st.cells.size();

    w.put(st.magic);
    w.put(st.seq_id);
    w.put(st.n_stream);
    w.put(n_cells);
    if (n_cells == 0) return out;

    for (const auto & c : st.cells) {
        w.put(c.pos);
        w.put((uint32_t) c.seq_ids.size());
        if (st.has_ext) {
            w.put(c.llama_cell_ext_x);
            w.put(c.llama_cell_ext_y);
            w.put(c.llama_cell_ext_tok);
        }
        w.bytes(c.seq_ids.data(), c.seq_ids.size() * sizeof(llama_seq_id));
    }

    w.put(st.v_trans);
    w.put((uint32_t) st.layers.size());
    w.put(st.n_rot_k);
    w.put(st.n_rot_v);

    for (const auto & l : st.layers) {
        w.put((int32_t) l.k.type);
        w.put(l.k.row_size);
        w.bytes(l.k.data.data(), l.k.data.size());
    }
    for (const auto & l : st.layers) {
        const auto & v = l.v;
        if (!v.present()) continue;
        w.put((int32_t) v.type);
        if (!st.v_trans) {
            w.put(v.row_size);
            w.bytes(v.data.data(), v.data.size());
            continue;
        }
        const uint32_t el_size = (uint32_t) ggml_type_size(v.type);
        w.put(el_size);
        w.put((uint32_t) v.n_embd);
        const size_t base = out.size();
        out.resize(base + (size_t) v.n_embd * n_cells * el_size);
        for (int64_t d = 0; d < v.n_embd; ++d) {
            for (uint32_t r = 0; r < n_cells; ++r) {
                memcpy(out.data() + base + ((size_t) d * n_cells + r) * el_size, v.data.data() + ((size_t) r * v.n_embd + d) * el_size, el_size);
            }
        }
    }
    return out;
}

bool kvc_seq_state_export(llama_context * ctx, llama_seq_id seq, kvc_seq_state & st) {
    const size_t size = llama_state_seq_get_size(ctx, seq);
    std::vector<uint8_t> blob(size);
    if (llama_state_seq_get_data(ctx, blob.data(), size, seq) != size) {
        // if (err) *err = "llama_state_seq_get_data() failed";
        return false;
    }
    const int has_ext = kvc_seq_state_has_cell_ext(llama_get_model(ctx)) ? 1 : 0;
    return kvc_seq_state_parse(blob.data(), size, st, has_ext);
}

bool kvc_seq_state_import(llama_context * ctx, llama_seq_id seq, const kvc_seq_state & st) {
    const auto blob = kvc_seq_state_encode(st);
    return llama_state_seq_set_data(ctx, blob.data(), blob.size(), seq) == blob.size();
}

std::vector<float> kvc_seq_state_get_k_f32(const kvc_seq_state & st, int il) { return to_f32(st.layers.at(il).k, st.cells.size()); }
std::vector<float> kvc_seq_state_get_v_f32(const kvc_seq_state & st, int il) { return to_f32(st.layers.at(il).v, st.cells.size()); }

bool kvc_seq_state_set_k_f32(kvc_seq_state & st, int il, const float * src) { return from_f32(st.layers.at(il).k, st.cells.size(), src); }
bool kvc_seq_state_set_v_f32(kvc_seq_state & st, int il, const float * src) { return from_f32(st.layers.at(il).v, st.cells.size(), src); }