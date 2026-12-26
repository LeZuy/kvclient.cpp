// Replays one request sequence (from prepare_squad.py) in several cache modes and writes one CSV line per request.
//
//   none          every prompt is computed from scratch
//   local         each user keeps the whole KV of its own prompts and reuses the longest common prefix, token by token
//   kvclient      dyadic chunks, own directory + the other nodes (user i is node i of the cluster file)
//   local-dyadic  kvclient without the network: shows what chunking alone costs compared with "local"
//
// The model is loaded once. Requests run one after another, so they never compete for the CPU.
// Every mode starts with empty caches and sees the same requests in the same order.

#include "kvclient.h"
#include "ggml.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

typedef std::vector<llama_token> tokens_t;

// a shorter match costs more to load than to compute
static const int32_t LOCAL_MIN_MATCH = 16;

struct request {
    int user = 0, doc = 0, shared = 0, p_shared = 0, n_docs = 0;
    std::string prompt;
    tokens_t tokens;
    int32_t n_ceiling = 0; // longest prefix seen in any earlier request: what an ideal shared cache would reuse
};

// ---- input ----

// Reads the flat objects written by prepare_squad.py: integer or string values, \uXXXX only below 0x80.
static request parse_line(const std::string & s) {
    request r;
    size_t p = 0;
    auto bad  = [&]() { return std::runtime_error("bad JSON near column " + std::to_string(p + 1)); };
    auto skip = [&]() { while (p < s.size() && strchr(" \t\r", s[p])) ++p; };
    auto eat  = [&](char c) { skip(); if (p >= s.size() || s[p] != c) throw bad(); ++p; };
    auto str  = [&]() {
        std::string out;
        eat('"');
        while (p < s.size() && s[p] != '"') {
            if (s[p] != '\\') { out += s[p++]; continue; }
            if (++p >= s.size()) throw bad();
            const char c = s[p++];
            switch (c) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    const long v = p + 4 <= s.size() ? strtol(s.substr(p, 4).c_str(), nullptr, 16) : 0x80;
                    if (v >= 0x80) throw bad();
                    out += (char) v;
                    p += 4;
                    break;
                }
                default: out += c;
            }
        }
        eat('"');
        return out;
    };
    eat('{');
    for (;;) {
        const std::string key = str();
        eat(':');
        skip();
        if (p < s.size() && s[p] == '"') {
            const std::string v = str();
            if (key == "prompt") r.prompt = v;
        } else {
            char * end = nullptr;
            const int v = (int) strtol(s.c_str() + p, &end, 10);
            if (end == s.c_str() + p) throw bad();
            p = (size_t) (end - s.c_str());
            if      (key == "user")     r.user     = v;
            else if (key == "doc")      r.doc      = v;
            else if (key == "shared")   r.shared   = v;
            else if (key == "p_shared") r.p_shared = v;
            else if (key == "n_docs")   r.n_docs   = v;
        }
        skip();
        if (p < s.size() && s[p] == ',') { ++p; continue; }
        eat('}');
        break;
    }
    if (r.prompt.empty() || r.user < 0) throw std::runtime_error("missing prompt or bad user");
    return r;
}

static int32_t common_prefix(const tokens_t & a, const tokens_t & b) {
    const size_t n = std::min(a.size(), b.size());
    return (int32_t) (std::mismatch(a.begin(), a.begin() + n, b.begin()).first - a.begin());
}

static std::vector<request> load_requests(const std::string & path, const llama_vocab * vocab, size_t limit) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<request> out;
    std::string line;
    while (out.size() < limit && std::getline(in, line)) {
        if (line.empty()) continue;
        request r = parse_line(line);
        const int n = -llama_tokenize(vocab, r.prompt.c_str(), (int32_t) r.prompt.size(), nullptr, 0, true, false);
        r.tokens.resize(std::max(n, 0));
        if (n <= 1 || llama_tokenize(vocab, r.prompt.c_str(), (int32_t) r.prompt.size(), r.tokens.data(), n, true, false) != n) {
            throw std::runtime_error("cannot tokenize a prompt");
        }
        for (const auto & q : out) r.n_ceiling = std::max(r.n_ceiling, common_prefix(q.tokens, r.tokens));
        r.n_ceiling = std::min(r.n_ceiling, n - 1); // the last token is always computed, for its logits
        out.push_back(std::move(r));
    }
    if (out.empty()) throw std::runtime_error("no request in " + path);
    return out;
}

// ---- LOCAL: whole KV objects, matched token by token ----

struct local_cache {
    std::string dir;
    std::string profile;
    struct entry { tokens_t tokens; std::string path; };
    std::vector<entry> entries;
};

static int32_t local_restore(llama_context * ctx, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens, void * ud) {
    auto * c = (local_cache *) ud;
    const tokens_t q(tokens, tokens + n_tokens);
    const local_cache::entry * best = nullptr;
    int32_t m = LOCAL_MIN_MATCH - 1;
    for (const auto & e : c->entries) {
        const int32_t k = common_prefix(e.tokens, q);
        if (k > m) { m = k; best = &e; }
    }
    if (!best) return 0;
    kvc_kv_state * st = kvc_kv_state_load(best->path.c_str(), c->profile.c_str());
    if (!st) {
        fprintf(stderr, "[local] %s\n", kvc_last_error());
        return -1;
    }
    kvc_state_import(ctx, seq, st);
    kvc_kv_state_free(st);
    return m; // kvc_prefill removes the cells after m
}

static int32_t local_publish(llama_context * ctx, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens, void * ud) {
    auto * c = (local_cache *) ud;
    local_cache::entry e{ tokens_t(tokens, tokens + n_tokens), c->dir + "/" + std::to_string(c->entries.size()) + ".gguf" };
    for (const auto & old : c->entries) if (old.tokens == e.tokens) return 0;
    kvc_kv_state * st = kvc_state_export(ctx, seq);
    if (!st) return -1;
    const int32_t rc = kvc_kv_state_save(st, e.path.c_str(), c->profile.c_str(), tokens, n_tokens);
    kvc_kv_state_free(st);
    if (rc != 0) {
        fprintf(stderr, "[local] %s\n", kvc_last_error());
        return -1;
    }
    c->entries.push_back(std::move(e));
    return 0;
}

// ---- one user in one mode ----

struct user_cache {
    local_cache       local;
    kvc_chunk_store * store = nullptr;
    kvc_context     * kvc   = nullptr;

    user_cache(llama_context * ctx, const std::string & mode, const std::string & dir, const std::string & cluster, int user) {
        kvc_params params = kvc_default_params();
        if (mode != "none") fs::create_directories(dir);
        if (mode == "local") {
            char profile[512];
            kvc_model_profile(llama_get_model(ctx), profile, sizeof(profile));
            local.dir     = dir;
            local.profile = profile;
            params = { local_restore, local_publish, &local };
        } else if (mode != "none") {
            store = mode == "kvclient" ? kvc_chunk_store_init_net(llama_get_model(ctx), dir.c_str(), cluster.c_str(), (uint32_t) user)
                                       : kvc_chunk_store_init    (llama_get_model(ctx), dir.c_str());
            if (!store) throw std::runtime_error(kvc_last_error());
            params = kvc_chunk_store_params(store);
        }
        kvc = kvc_init(ctx, params);
        if (!kvc) throw std::runtime_error("this model is not supported by kvc");
    }
    ~user_cache() { kvc_free(kvc); kvc_chunk_store_free(store); }
    user_cache(const user_cache &) = delete;
    user_cache & operator=(const user_cache &) = delete;
};

static llama_token argmax_token(llama_context * ctx, int32_t n_vocab) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    return logits ? (llama_token) (std::max_element(logits, logits + n_vocab) - logits) : -1;
}

struct options {
    std::string model = "./models/qwen2.5-3b-f16.gguf", workload, out, work, cluster, modes = "none,local,kvclient";
    int threads = 4, ngl = 99;
    size_t limit = SIZE_MAX;
};

static void run_mode(llama_context * ctx, const options & opt, const std::string & mode, const std::vector<request> & reqs, FILE * csv) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const bool    net     = mode == "kvclient";
    const char  * rtt     = net ? getenv("KVC_SIM_RTT_MS") : nullptr, * mbps = net ? getenv("KVC_SIM_MBPS") : nullptr;
    const fs::path root   = fs::path(opt.work) / mode;
    if (fs::exists(root)) throw std::runtime_error(root.string() + " already exists: every run must start with empty caches");

    std::vector<std::unique_ptr<user_cache>> users;
    int64_t sum_ttft = 0, sum_restored = 0, sum_tokens = 0;

    for (size_t i = 0; i < reqs.size(); ++i) {
        const request & r = reqs[i];
        const int32_t   n = (int32_t) r.tokens.size();
        if ((size_t) r.user >= users.size()) users.resize(r.user + 1);
        auto & u = users[r.user];
        if (!u) u = std::make_unique<user_cache>(ctx, mode, (root / ("user" + std::to_string(r.user))).string(), opt.cluster, r.user);

        const kvc_store_stats s0 = kvc_chunk_store_get_stats(u->store);
        kvc_prefill_result pr = {};
        if (kvc_prefill(u->kvc, 0, r.tokens.data(), n, &pr) != 0) throw std::runtime_error("prefill failed");
        const llama_token first = argmax_token(ctx, n_vocab);
        const kvc_store_stats s1 = kvc_chunk_store_get_stats(u->store);

        const int64_t t0 = ggml_time_us();
        if (kvc_publish(u->kvc, 0, r.tokens.data(), n) != 0) throw std::runtime_error("publish failed (disk full?)");
        const int64_t t_publish = ggml_time_us() - t0;
        const kvc_store_stats s2 = kvc_chunk_store_get_stats(u->store);

        const int64_t ttft = pr.t_restore_us + pr.t_compute_us;
        fprintf(csv, "%s,%d,%d,%s,%s,%d,%zu,%d,%d,%d,%d,%d,%d,%d,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%llu,%llu,%d\n",
                mode.c_str(), r.p_shared, r.n_docs, mbps ? mbps : "", rtt ? rtt : "", opt.threads,
                i, r.user, r.doc, r.shared, n, r.n_ceiling, pr.n_restored, pr.n_computed,
                pr.t_restore_us / 1e3, pr.t_compute_us / 1e3, ttft / 1e3, t_publish / 1e3,
                (s1.bytes_get - s0.bytes_get) / 1e6, (s2.bytes_put - s1.bytes_put) / 1e6,
                (unsigned long long) (s1.n_get - s0.n_get),
                (unsigned long long) (s2.n_get_fail - s0.n_get_fail + s2.n_put_fail - s0.n_put_fail), (int) first);
        fflush(csv);

        sum_ttft += ttft; sum_restored += pr.n_restored; sum_tokens += n;
        fprintf(stderr, "[%s] %zu/%zu user %d: %d tokens, restored %d (ceiling %d), %.0f ms\n",
                mode.c_str(), i + 1, reqs.size(), r.user, n, pr.n_restored, r.n_ceiling, ttft / 1e3);
    }
    printf("%-12s mean prefill %8.1f ms, %5.1f%% of tokens restored\n", mode.c_str(),
           sum_ttft / 1e3 / reqs.size(), 100.0 * sum_restored / sum_tokens);
    fflush(stdout);
    users.clear();
    std::error_code ec;
    fs::remove_all(root, ec); // created above, by this run
}

static int usage(const char * prog) {
    fprintf(stderr, "usage: %s --workload file.jsonl --out file.csv --work <empty local dir> [-m model.gguf] [-t threads] [-ngl n]\n"
                    "          [--modes none,local,kvclient[,local-dyadic]] [--cluster file] [--limit n_requests]\n"
                    "environment: KVC_SIM_RTT_MS, KVC_SIM_MBPS (emulated network of the kvclient mode)\n", prog);
    return 1;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    options opt;
    for (int i = 1; i < argc; i += 2) {
        const std::string a = argv[i];
        if (i + 1 >= argc) return usage(argv[0]);
        const char * v = argv[i + 1];
        if      (a == "-m")         opt.model    = v;
        else if (a == "-t")         opt.threads  = atoi(v);
        else if (a == "-ngl")       opt.ngl      = atoi(v);
        else if (a == "--workload") opt.workload = v;
        else if (a == "--out")      opt.out      = v;
        else if (a == "--work")     opt.work     = v;
        else if (a == "--cluster")  opt.cluster  = v;
        else if (a == "--modes")    opt.modes    = v;
        else if (a == "--limit")    opt.limit    = (size_t) std::max(1, atoi(v));
        else return usage(argv[0]);
    }
    if (opt.workload.empty() || opt.out.empty() || opt.work.empty() || opt.threads < 1) return usage(argv[0]);

    std::vector<std::string> modes;
    for (size_t p = 0; p <= opt.modes.size(); ) {
        const size_t q = std::min(opt.modes.find(',', p), opt.modes.size());
        modes.push_back(opt.modes.substr(p, q - p));
        const std::string & m = modes.back();
        if (m != "none" && m != "local" && m != "local-dyadic" && m != "kvclient") return usage(argv[0]);
        if (m == "kvclient" && opt.cluster.empty()) { fprintf(stderr, "mode kvclient needs --cluster\n"); return 1; }
        p = q + 1;
    }

    // hide llama.cpp's info messages, keep warnings and errors
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    }, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = opt.ngl;
    llama_model * model = llama_model_load_from_file(opt.model.c_str(), mp);
    if (!model) { fprintf(stderr, "cannot load %s\n", opt.model.c_str()); return 1; }

    int rc = 0;
    llama_context * ctx = nullptr;
    const std::string part = opt.out + ".part"; // renamed when complete, so a killed job leaves no file that looks finished
    FILE * csv = nullptr;
    try {
        const auto reqs = load_requests(opt.workload, llama_model_get_vocab(model), opt.limit);
        size_t n_max = 0;
        for (const auto & r : reqs) n_max = std::max(n_max, r.tokens.size());

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = (uint32_t) n_max + 1;
        cp.n_batch         = cp.n_ctx;
        cp.n_threads       = opt.threads;
        cp.n_threads_batch = opt.threads;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("cannot create the llama_context");

        csv = fopen(part.c_str(), "w");
        if (!csv) throw std::runtime_error("cannot write " + part);
        fprintf(csv, "mode,p_shared,n_docs,mbps,rtt_ms,threads,req,user,doc,shared,n_tokens,n_ceiling,n_restored,n_computed,"
                     "t_restore_ms,t_compute_ms,t_prefill_ms,t_publish_ms,mb_get,mb_put,n_get,n_net_fail,first_token\n");

        { // warm-up: page in the model, not recorded
            user_cache warm(ctx, "none", "", "", 0);
            kvc_prefill(warm.kvc, 0, reqs[0].tokens.data(), (int32_t) reqs[0].tokens.size(), nullptr);
        }
        for (const auto & m : modes) run_mode(ctx, opt, m, reqs, csv);

        const bool ok = fclose(csv) == 0;
        csv = nullptr;
        if (!ok) throw std::runtime_error("cannot write " + part);
        fs::rename(part, opt.out);
    } catch (const std::exception & e) {
        fprintf(stderr, "kvc-bench: %s\n", e.what());
        rc = 1;
    }
    if (csv) fclose(csv);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return rc;
}
