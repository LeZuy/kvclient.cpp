#include "kvc_chunk.h"

#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>

extern "C" {
#include "sha256.h"
}

namespace {
    struct gguf_del { void operator()(gguf_context * c) const { gguf_free(c); } };
    struct ggml_del { void operator()(ggml_context * c) const { ggml_free(c); } };
    struct file_del { void operator()(FILE * f)         const { fclose(f); } };

    bool fail(std::string * err, const std::string & msg) { if (err) *err = msg; return false; }

    std::string tname(size_t il, const char * kv) { return "blk." + std::to_string(il) + "." + kv; }

    bool seek_to(FILE * f, uint64_t off) {
#ifdef _WIN32
        return _fseeki64(f, (int64_t) off, SEEK_SET) == 0;
#else
        return fseeko(f, (off_t) off, SEEK_SET) == 0;
#endif
    }

    bool u32(const gguf_context * g, const char * key, uint32_t & out) {
        const int64_t id = gguf_find_key(g, key);
        if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_UINT32) return false;
        out = gguf_get_val_u32(g, id);
        return true;
    }

    std::string str(const gguf_context * g, const char * key) {
        const int64_t id = gguf_find_key(g, key);
        return id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_STRING ? "" : gguf_get_val_str(g, id);
    }
        void sha_u32(sha256_t & c, uint32_t v) {
        const uint8_t b[4] = { (uint8_t) v, (uint8_t) (v >> 8), (uint8_t) (v >> 16), (uint8_t) (v >> 24) };
        sha256_update(&c, b, sizeof(b));
    }

    bool unhex(const std::string & s, uint8_t out[SHA256_DIGEST_SIZE]) {
        if (s.size() != 2 * SHA256_DIGEST_SIZE) return false;
        for (size_t k = 0; k < s.size(); ++k) {
            const char c = s[k];
            int v;
            if      (c >= '0' && c <= '9') v = c - '0';
            else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
            else return false;
            out[k / 2] = (uint8_t) (k % 2 ? out[k / 2] | v : v << 4);
        }
        return true;
    }
}

std::string kvc_hash_chunk(const std::string & prev, kvc_interval iv, const std::string & profile, const llama_token * tokens) {
    uint8_t d[SHA256_DIGEST_SIZE];
    if (!unhex(prev, d)) return "";

    sha256_t c;
    sha256_init(&c);
    sha256_update(&c, (const unsigned char *) "KVC2", 4);
    sha256_update(&c, d, sizeof(d));
    sha_u32(c, iv.l);
    sha_u32(c, iv.i);
    sha_u32(c, (uint32_t) profile.size());
    sha256_update(&c, (const unsigned char *) profile.data(), profile.size());
    for (uint32_t r = iv.begin(); r < iv.end(); ++r) sha_u32(c, (uint32_t) tokens[r]);
    sha256_final(&c, d);

    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(2 * sizeof(d));
    for (uint8_t b : d) { out += hex[b >> 4]; out += hex[b & 15]; }
    return out;
}

std::vector<kvc_chunk_id> kvc_hash_chain(const llama_token * tokens, uint32_t n, const std::string & profile, const std::string & seed) {
    std::vector<kvc_chunk_id> out;
    std::string prev = seed;
    for (const auto & iv : kvc_dyadic(n)) {
        std::string h = kvc_hash_chunk(prev, iv, profile, tokens);
        if (h.empty()) return {};
        out.push_back({ iv, h, prev, profile });
        prev = std::move(h);
    }
    return out;
}

std::vector<kvc_interval> kvc_dyadic(uint32_t n) {
    std::vector<kvc_interval> out;
    uint32_t pos = 0;
    for (int l = 31; l >= 0; --l) {
        if (!(n >> l & 1)) continue;
        out.push_back({ (uint32_t) l, pos >> l });
        pos += 1u << l;
    }
    return out;
}

bool kvc_seq_state_sort_by_pos(kvc_seq_state & st) {
    const size_t N = st.cells.size();
    std::vector<uint32_t> ord(N);
    std::iota(ord.begin(), ord.end(), 0u);
    std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return st.cells[a].pos < st.cells[b].pos; });
    bool sorted = true;
    for (size_t r = 0; r < N; ++r) {
        if (st.cells[ord[r]].pos != (llama_pos) r) return false;
        sorted = sorted && ord[r] == r;
    }
    if (sorted) return true;

    std::vector<kvc_seq_state_cell> cells(N);
    for (size_t r = 0; r < N; ++r) cells[r] = st.cells[ord[r]];
    st.cells = std::move(cells);
    for (auto & l : st.layers) {
        for (auto * t : { &l.k, &l.v }) {
            if (!t->present()) continue;
            std::vector<uint8_t> d(t->data.size());
            for (size_t r = 0; r < N; ++r) memcpy(d.data() + r * t->row_size, t->row(ord[r]), t->row_size);
            t->data = std::move(d);
        }
    }
    return true;
}

bool kvc_chunk_save_gguf(const std::string & path, const kvc_seq_state & st, const kvc_chunk_id & id, 
    const llama_token * tokens, std::string * err) {
    const uint32_t p0 = id.iv.begin(), n = id.iv.size();
    if (id.iv.end() > st.cells.size() || st.layers.empty()) return fail(err, "interval outside state");
    if (st.has_ext) return fail(err, "cell ext (M-RoPE / PLE) not supported");
    for (uint32_t r = p0; r < p0 + n; ++r) {
        if (st.cells[r].pos != (llama_pos) r) return fail(err, "state not sorted by pos");
    }

    std::unique_ptr<gguf_context, gguf_del> g(gguf_init_empty());
    gguf_set_val_str(g.get(), "general.type",       "kvc.chunk");
    gguf_set_val_str(g.get(), "kvc.profile",        id.profile.c_str());
    gguf_set_val_str(g.get(), "kvc.chunk.hash",     id.hash.c_str());
    gguf_set_val_str(g.get(), "kvc.chunk.prev",     id.prev.c_str());
    gguf_set_val_u32(g.get(), "kvc.chunk.level",    id.iv.l);
    gguf_set_val_u32(g.get(), "kvc.chunk.index",    id.iv.i);
    gguf_set_val_u32(g.get(), "kvc.n_layer",        (uint32_t) st.layers.size());
    gguf_set_val_u32(g.get(), "kvc.n_rot_k",        st.n_rot_k);
    gguf_set_val_u32(g.get(), "kvc.n_rot_v",        st.n_rot_v);

    ggml_init_params ip = { (1 + 2 * st.layers.size()) * ggml_tensor_overhead(), nullptr,  true };
    std::unique_ptr<ggml_context, ggml_del> gctx(ggml_init(ip));
    auto add = [&](const std::string & name, ggml_type type, int64_t ne0, int64_t ne1, const void * data) {
        ggml_tensor * t = ggml_new_tensor_2d(gctx.get(), type, ne0, ne1);
        ggml_set_name(t, name.c_str());
        t->data = const_cast<void *>(data);
        gguf_add_tensor(g.get(), t);
    };

    add("kvc.tokens", GGML_TYPE_I32, n, 1, tokens + p0);
    for (size_t il = 0; il < st.layers.size(); ++il) {
        const auto & l = st.layers[il];
        add(tname(il, "k"), l.k.type, l.k.n_embd, n, l.k.row(p0));
        if (l.v.present()) add(tname(il, "v"), l.v.type, l.v.n_embd, n, l.v.row(p0));
    }

    const std::string tmp = path + ".tmp";
    std::error_code ec;
    if (!gguf_write_to_file(g.get(), tmp.c_str(), false)) {
        std::filesystem::remove(tmp, ec);
        return fail(err, "cannot write " + tmp);
    }
    std::filesystem::rename(tmp, path, ec);
    return ec ? fail(err, "rename: " + ec.message()) : true;
}

bool kvc_chunk_append_gguf(const std::string & path, kvc_seq_state & st, const kvc_chunk_id & id, const llama_token * tokens, std::string * err) {
    const uint32_t p0 = id.iv.begin(), n = id.iv.size();
    if (st.cells.size() != p0) return fail(err, "chunk does not start at the end of state");

    ggml_context * raw = nullptr;
    gguf_init_params ip = { true, &raw };
    std::unique_ptr<gguf_context, gguf_del> g(gguf_init_from_file(path.c_str(), ip));
    std::unique_ptr<ggml_context, ggml_del> gctx(raw);
    std::unique_ptr<FILE, file_del> f(fopen(path.c_str(), "rb"));
    if (!g || !f) return fail(err, "cannot read " + path);

    uint32_t l = 0, i = 0, L = 0, rk = 0, rv = 0;
    if (str(g.get(), "general.type") != "kvc.chunk" ) return fail(err, "not a kvc.chunk");
    if (str(g.get(), "kvc.profile") != id.profile) return fail(err, "profile mismatch");
    if (str(g.get(), "kvc.chunk.hash") != id.hash || str(g.get(), "kvc.chunk.prev") != id.prev) return fail(err, "hash mismatch");
    if (!u32(g.get(), "kvc.chunk.level", l) || !u32(g.get(), "kvc.chunk.index", i) || l != id.iv.l || i != id.iv.i) return fail(err, "interval mismatch");
    if (!u32(g.get(), "kvc.n_layer", L) || !u32(g.get(), "kvc.n_rot_k", rk) || !u32(g.get(), "kvc.n_rot_v", rv)) return fail(err, "missing key");
    if (L == 0 || L > 4096) return fail(err, "bad n_layer");
    if (p0 > 0 && (L != st.layers.size() || rk != st.n_rot_k || rv != st.n_rot_v)) return fail(err, "layout differs from previous chunk");

    auto read = [&](const std::string & name, void * dst, size_t nbytes) {
        const int64_t t = gguf_find_tensor(g.get(), name.c_str());
        return t >= 0 && gguf_get_tensor_size(g.get(), t) == nbytes
            && seek_to(f.get(), (uint64_t) gguf_get_data_offset(g.get()) + gguf_get_tensor_offset(g.get(), t))
            && fread(dst, 1, nbytes, f.get()) == nbytes;
    };

    std::vector<llama_token> tok(n);
    if (!read("kvc.tokens", tok.data(), n * sizeof(llama_token))) return fail(err, "bad kvc.tokens");
    if (memcmp(tok.data(), tokens + p0, n * sizeof(llama_token)) != 0) return fail(err, "tokens differ from query");

    std::vector<kvc_seq_state_layer> layers = p0 ? std::vector<kvc_seq_state_layer>() : std::vector<kvc_seq_state_layer>(L);
    auto & dst = p0 ? st.layers : layers;
    auto rollback = [&](const std::string & msg) {
        if (p0) for (auto & x : st.layers) for (auto * t : { &x.k, &x.v }) t->data.resize((size_t) p0 * t->row_size);
        return fail(err, msg);
    };
    for (uint32_t il = 0; il < L; ++il) {
        for (const char * kv : { "k", "v" }) {
            const std::string name = tname(il, kv);
            auto & t = *kv == 'k' ? dst[il].k : dst[il].v;
            const ggml_tensor * m = ggml_get_tensor(gctx.get(), name.c_str());
            if (!m) {
                if (*kv == 'k' || t.present()) return rollback("missing tensor " + name);
                continue;
            }
            if (m->ne[1] != n || m->ne[2] != 1 || m->ne[3] != 1) return rollback("bad shape " + name);
            if (p0 == 0) {
                t.type     = m->type;
                t.n_embd   = m->ne[0];
                t.row_size = ggml_row_size(m->type, m->ne[0]);
            } else if (t.type != m->type || t.n_embd != m->ne[0]) {
                return rollback("type/shape differs from previous chunk: " + name);
            }
            const size_t nb = (size_t) n * t.row_size;
            t.data.resize((size_t) p0 * t.row_size + nb);
            if (!read(name, t.row(p0), nb) || !ggml_validate_row_data(t.type, t.row(p0), nb)) return rollback("bad data " + name);
        }
    }

    if (p0 == 0) {
        st = {};
        st.seq_id  = 0;
        st.n_rot_k = rk;
        st.n_rot_v = rv;
        st.layers  = std::move(layers);
    }
    for (uint32_t r = p0; r < p0 + n; ++r) {
        kvc_seq_state_cell c;
        c.pos     = (llama_pos) r;
        c.seq_ids = { st.seq_id };
        st.cells.push_back(std::move(c));
    }
    return true;
}