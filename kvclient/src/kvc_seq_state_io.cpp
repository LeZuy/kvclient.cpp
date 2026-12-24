#include "kvc_seq_state_io.h"

#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <memory>

namespace {
    
    struct gguf_deleter { void operator()(gguf_context * c) const { gguf_free(c); } };
    struct ggml_deleter { void operator()(ggml_context * c) const { ggml_free(c); } };
    using gguf_ptr = std::unique_ptr<gguf_context, gguf_deleter>;
    using ggml_ptr = std::unique_ptr<ggml_context, ggml_deleter>;

    bool set_err(std::string * err, const std::string & msg) {
        if (err) *err = msg;
        return false;
    }

    std::string layer_name(uint32_t l, const char * kv) {
        return "blk." + std::to_string(l) + "." + kv;
    }

    ggml_tensor * wrap(ggml_context * gctx, const std::string & name, ggml_type type, int64_t ne0, int64_t ne1, const void * data) {
        ggml_tensor * t = ggml_new_tensor_2d(gctx, type, ne0, ne1);
        ggml_set_name(t, name.c_str());
        t->data = const_cast<void *>(data);
        return t;
    }

    bool get_u32(const gguf_context * g, const char * key, uint32_t & out, std::string * err = nullptr) {
        const int64_t id = gguf_find_key(g, key);
        if (id < 0) return set_err(err, std::string("missing key ") + key);
        if (gguf_get_kv_type(g, id) != GGUF_TYPE_UINT32) return set_err(err, std::string("key ") + key + " is not u32");
        out = gguf_get_val_u32(g, id);
        return true;
    }

    bool get_i32(const gguf_context * g, const char * key, int32_t & out, std::string * err = nullptr) {
        const int64_t id = gguf_find_key(g, key);
        if (id < 0) return set_err(err, std::string("missing key ") + key);
        if (gguf_get_kv_type(g, id) != GGUF_TYPE_INT32) return set_err(err, std::string("key ") + key + " is not i32");
        out = gguf_get_val_i32(g, id);
        return true;
    }

    bool get_bool(const gguf_context * g, const char * key, bool & out, std::string * err = nullptr) {
        const int64_t id = gguf_find_key(g, key);
        if (id < 0) return set_err(err, std::string("missing key ") + key);
        if (gguf_get_kv_type(g, id) != GGUF_TYPE_BOOL) return set_err(err, std::string("key ") + key + " is not bool");
        out = gguf_get_val_bool(g, id);
        return true;
    }

    std::string get_str_opt(const gguf_context * g, const char * key) {
        const int64_t id = gguf_find_key(g, key);
        if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_STRING) return "";
        return gguf_get_val_str(g, id);
    }

    const ggml_tensor * get_tensor(ggml_context * gctx, const std::string & name, ggml_type type, int64_t ne0, int64_t ne1, std::string * err = nullptr) {
        const ggml_tensor * t = ggml_get_tensor(gctx, name.c_str());
        if (!t) { set_err(err, "missing tensor " + name); return nullptr; }
        if (t->type != type || t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != 1 || t->ne[3] != 1) {
            set_err(err, "tensor " + name + ": expected " + ggml_type_name(type) + " [" + std::to_string(ne0) + ", " +
                        std::to_string(ne1) + "], got " + ggml_type_name(t->type) + " [" + std::to_string(t->ne[0]) + ", " +
                        std::to_string(t->ne[1]) + "]");
            return nullptr;
        }
        return t;
    }

    struct file_deleter { void operator()(FILE * f) const { fclose(f); } };
    using file_ptr = std::unique_ptr<FILE, file_deleter>;

    bool read_tensor_data(FILE * f, const gguf_context * g, const std::string & name, void * dst, size_t nbytes, std::string * err = nullptr) {
        const int64_t id = gguf_find_tensor(g, name.c_str());
        if (id < 0) return set_err(err, "missing tensor " + name);
        if (gguf_get_tensor_size(g, id) != nbytes) return set_err(err, "tensor " + name + ": bad size");
        const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
        if (fseek(f, (long) off, SEEK_SET) != 0 || fread(dst, 1, nbytes, f) != nbytes) {
            return set_err(err, "tensor " + name + ": read failed");
        }
        return true;
    }

    bool read_kv_tensor(FILE * f, const gguf_context * g, ggml_context * gctx, const std::string & name, uint32_t N,
                        kvc_seq_state_tensor & out, std::string * err = nullptr) {
        const ggml_tensor * t = ggml_get_tensor(gctx, name.c_str());
        if (!t) return set_err(err, "missing tensor " + name);
        if (t->ne[1] != N || t->ne[2] != 1 || t->ne[3] != 1) return set_err(err, "tensor " + name + ": bad shape");
        out.type     = t->type;
        out.n_embd   = t->ne[0];
        out.row_size = ggml_row_size(t->type, t->ne[0]);
        out.data.resize((size_t) N * out.row_size);
        if (!read_tensor_data(f, g, name, out.data.data(), out.data.size(), err)) return false;
        if (!ggml_validate_row_data(out.type, out.data.data(), out.data.size())) return set_err(err, "tensor " + name + ": invalid data");
        return true;
    }

} // namespace

bool kvc_seq_state_save_gguf(const char * path, const kvc_seq_state & st, const kvc_gguf_meta * meta, std::string * err) {
    const uint32_t N = st.cells.size();
    const uint32_t L = (uint32_t) st.layers.size();

    if (meta && !meta->tokens.empty() && meta->tokens.size() != N) {
        return set_err(err, "meta.tokens has " + std::to_string(meta->tokens.size()) + " entries, expected " + std::to_string(N));
    }
    for (uint32_t r = 0; r < N; ++r) {
        if (st.cells[r].seq_ids.size() > 1) return set_err(err, "cell with several seq_ids is not supported");
    }

    gguf_ptr g(gguf_init_empty());
    gguf_set_val_str (g.get(), "general.type", "kvc.kv_state");
    gguf_set_val_u32 (g.get(), "kvc.version",  KVC_GGUF_VERSION);
    gguf_set_val_i32 (g.get(), "kvc.seq_id",   st.seq_id);
    gguf_set_val_u32 (g.get(), "kvc.n_cells",  N);
    gguf_set_val_u32 (g.get(), "kvc.n_layer",  L);
    gguf_set_val_u32 (g.get(), "kvc.v_trans",  st.v_trans);
    gguf_set_val_u32 (g.get(), "kvc.n_rot_k",  st.n_rot_k);
    gguf_set_val_u32 (g.get(), "kvc.n_rot_v",  st.n_rot_v);
    gguf_set_val_bool(g.get(), "kvc.has_ext",  st.has_ext);
    if (meta && !meta->profile.empty()) gguf_set_val_str(g.get(), "kvc.profile", meta->profile.c_str());

    if (N == 0) {
        if (!gguf_write_to_file(g.get(), path, false)) return set_err(err, std::string("cannot write ") + path);
        return true;
    }

    const size_t n_tensors = 3 + 2 * (size_t) L;
    ggml_init_params ip = { n_tensors * ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true };
    ggml_ptr gctx(ggml_init(ip));

    std::vector<int32_t> pos(N);
    std::vector<int32_t> ext;
    for (uint32_t r = 0; r < N; ++r) pos[r] = st.cells[r].pos;
    gguf_add_tensor(g.get(), wrap(gctx.get(), "kvc.pos", GGML_TYPE_I32, N, 1, pos.data()));

    if (st.has_ext) {
        ext.resize(3 * (size_t) N);
        for (uint32_t r = 0; r < N; ++r) {
            ext[3 * r + 0] = st.cells[r].llama_cell_ext_x;
            ext[3 * r + 1] = st.cells[r].llama_cell_ext_y;
            ext[3 * r + 2] = st.cells[r].llama_cell_ext_tok;
        }
        gguf_add_tensor(g.get(), wrap(gctx.get(), "kvc.ext", GGML_TYPE_I32, 3, N, ext.data()));
    }
    if (meta && !meta->tokens.empty()) {
        gguf_add_tensor(g.get(), wrap(gctx.get(), "kvc.tokens", GGML_TYPE_I32, N, 1, meta->tokens.data()));
    }

    for (uint32_t l = 0; l < L; ++l) {
        const auto & k = st.layers[l].k;
        gguf_add_tensor(g.get(), wrap(gctx.get(), layer_name(l, "k"), k.type, k.n_embd, N, k.data.data()));
    }
    for (uint32_t l = 0; l < L; ++l) {
        const auto & v = st.layers[l].v;
        if (!v.present()) continue;
        gguf_add_tensor(g.get(), wrap(gctx.get(), layer_name(l, "v"), v.type, v.n_embd, N, v.data.data()));
    }

    if (!gguf_write_to_file(g.get(), path, false)) return set_err(err, std::string("cannot write ") + path);
    return true;
}

bool kvc_seq_state_load_gguf(const char * path, kvc_seq_state & st, kvc_gguf_meta * meta_out,
                             const char * expect_profile, std::string * err) {
    st = {};
    ggml_context * raw = nullptr;
    gguf_init_params ip = { true, &raw };
    gguf_ptr g(gguf_init_from_file(path, ip));
    ggml_ptr gctx(raw);
    if (!g) return set_err(err, std::string("cannot read gguf ") + path);
    file_ptr f(fopen(path, "rb"));
    if (!f) return set_err(err, std::string("cannot open ") + path);

    if (get_str_opt(g.get(), "general.type") != "kvc.kv_state") return set_err(err, "not a kvc.kv_state file");

    uint32_t version = 0, N = 0, L = 0;
    if (!get_u32(g.get(), "kvc.version", version, err)) return false;
    if (version != KVC_GGUF_VERSION) return set_err(err, "unsupported kvc.version " + std::to_string(version));

    const std::string profile = get_str_opt(g.get(), "kvc.profile");
    if (expect_profile && *expect_profile && profile != expect_profile) {
        return set_err(err, "profile mismatch: file '" + profile + "', expected '" + expect_profile + "'");
    }

    if (!get_i32 (g.get(), "kvc.seq_id",  st.seq_id,  err)) return false;
    if (!get_u32 (g.get(), "kvc.n_cells", N,          err)) return false;
    if (!get_u32 (g.get(), "kvc.n_layer", L,          err)) return false;
    if (!get_u32 (g.get(), "kvc.v_trans", st.v_trans, err)) return false;
    if (!get_u32 (g.get(), "kvc.n_rot_k", st.n_rot_k, err)) return false;
    if (!get_u32 (g.get(), "kvc.n_rot_v", st.n_rot_v, err)) return false;
    if (!get_bool(g.get(), "kvc.has_ext", st.has_ext, err)) return false;
    if (st.v_trans > 1) return set_err(err, "bad kvc.v_trans");

    if (meta_out) {
        meta_out->profile = profile;
        meta_out->tokens.clear();
    }
    if (N == 0) return true;
    if (L == 0) return set_err(err, "kvc.n_layer = 0");

    //cells
    std::vector<int32_t> pos(N);
    if (!get_tensor(gctx.get(), "kvc.pos", GGML_TYPE_I32, N, 1, err)) return false;
    if (!read_tensor_data(f.get(), g.get(), "kvc.pos", pos.data(), N * sizeof(int32_t), err)) return false;
    st.cells.resize(N);
    for (uint32_t r = 0; r < N; ++r) {
        st.cells[r].pos     = pos[r];
        st.cells[r].seq_ids = { st.seq_id };                   
    }
    if (st.has_ext) {
        std::vector<int32_t> ext(3 * (size_t) N);
        if (!get_tensor(gctx.get(), "kvc.ext", GGML_TYPE_I32, 3, N, err)) return false;
        if (!read_tensor_data(f.get(), g.get(), "kvc.ext", ext.data(), ext.size() * sizeof(int32_t), err)) return false;
        const int32_t * e = ext.data();
        for (uint32_t r = 0; r < N; ++r) {
            st.cells[r].llama_cell_ext_x   = e[3 * r + 0];
            st.cells[r].llama_cell_ext_y   = e[3 * r + 1];
            st.cells[r].llama_cell_ext_tok = e[3 * r + 2];
        }
    }
    if (meta_out && gguf_find_tensor(g.get(), "kvc.tokens") >= 0) {
        if (!get_tensor(gctx.get(), "kvc.tokens", GGML_TYPE_I32, N, 1, err)) return false;
        meta_out->tokens.resize(N);
        if (!read_tensor_data(f.get(), g.get(), "kvc.tokens", meta_out->tokens.data(), N * sizeof(int32_t), err)) return false;
    }

    //k, v data
    st.layers.resize(L);
    uint32_t n_v = 0;
    for (uint32_t l = 0; l < L; ++l) {
        if (!read_kv_tensor(f.get(), g.get(), gctx.get(), layer_name(l, "k"), N, st.layers[l].k, err)) return false;
        if (gguf_find_tensor(g.get(), layer_name(l, "v").c_str()) >= 0) {
            if (!read_kv_tensor(f.get(), g.get(), gctx.get(), layer_name(l, "v"), N, st.layers[l].v, err)) return false;
            ++n_v;
        }
    }
    if (n_v != 0 && n_v != L) return set_err(err, "only some layers have V");
    return true;
}

bool kvc_seq_state_import_any_vtrans(llama_context * ctx, llama_seq_id seq, kvc_seq_state & st) {
    if (kvc_seq_state_import(ctx, seq, st)) return true;
    st.v_trans ^= 1;                                   
    if (kvc_seq_state_import(ctx, seq, st)) return true;
    st.v_trans ^= 1;
    return false;
}