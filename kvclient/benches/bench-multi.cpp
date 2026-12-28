#include "coord.h"
#include "kvc-network.h"
#include "kvclient.h"
#include "relay.h"
#include "ggml.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

typedef std::vector<llama_token> tokens_t;

static const int32_t LOCAL_MIN_MATCH = 16;

struct request {
    int user = 0, doc = 0, shared = 0, p_shared = 0, n_docs = 0;
    std::string prompt;
    tokens_t tokens;
    int32_t n_ceiling = 0; 
};

//  input 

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

// local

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
    return m; // remove cells after m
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

// one user in one mode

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
    std::string probe, label = "-", relay, net_log, coord = "127.0.0.1:20999", token = "kvc-bench";
    int threads = 4, ngl = 99, rank = 0, ranks = 1;
    size_t limit = SIZE_MAX;
};

static std::string machine_name() {
    if (const char * name = getenv("SLURMD_NODENAME")) return name;
    char b[256] = {};
    gethostname(b, sizeof(b) - 1);
    return std::string(b).substr(0, strcspn(b, "."));
}

static std::string cluster_file(const options & opt, int user) {
    std::string s = opt.cluster;
    const size_t p = s.find("{user}");
    return p == std::string::npos ? s : s.replace(p, 6, std::to_string(user));
}

static std::string field(const std::string & csv_line, int k) {
    size_t p = 0;
    while (k-- > 0) p = csv_line.find(',', p) + 1;
    return csv_line.substr(p, csv_line.find(',', p) - p);
}

// ---- log exist, get, put ----

struct net_log {
    FILE * f = nullptr;
    std::vector<kvc_net_event> events;
    std::vector<kvc_grid> views; 
    const options & opt;

    explicit net_log(const options & opt) : opt(opt) {
        if (opt.net_log.empty()) return;
        f = fopen(opt.net_log.c_str(), "w");
        if (!f) throw std::runtime_error("cannot write " + opt.net_log);
        fprintf(f, "req,call,start,user,op,node,from,to,path,via,chunk,bytes,ms,result\n");
        kvc_net_client::trace = [this](const kvc_net_event & e) { events.push_back(e); };
    }
    ~net_log() { kvc_net_client::trace = nullptr; if (f) fclose(f); }
    net_log(const net_log &) = delete;
    net_log & operator=(const net_log &) = delete;

    void write(size_t req) {
        for (const auto & e : events) {
            if (e.self >= views.size()) views.resize(e.self + 1);
            kvc_grid & g = views[e.self];
            if (g.peers.empty()) kvc_grid_load(cluster_file(opt, (int) e.self), g);

            const std::string & own = g.peers[e.self].host, & dialed = g.peers[e.node].host;
            const bool same = e.node % opt.ranks == e.self % opt.ranks, relayed = same && dialed != own;
            const time_t sec = (time_t) (e.t_start_us / 1000000);
            char t[32];
            strftime(t, sizeof(t), "%Y-%m-%dT%H:%M:%S", localtime(&sec));
            fprintf(f, "%zu,%llu,%s.%06d,%u,%s,%u,%s,%s,%s,%s,%.16s,%llu,%.3f,%s\n", req, (unsigned long long) e.call, t, (int) (e.t_start_us % 1000000),
                    e.self, e.op, e.node, own.c_str(), same ? own.c_str() : dialed.c_str(),
                    e.local ? "local" : relayed ? "relay" : same ? "loopback" : "network", relayed ? dialed.c_str() : "",
                    e.hash.c_str(), (unsigned long long) e.bytes, e.t_us / 1e3, e.result);
        }
        events.clear();
        if (f) fflush(f);
    }
};

// one request -> one CSV line
static std::string run_request(llama_context * ctx, const options & opt, const std::string & mode, user_cache & u, const request & r, size_t i) {
    const bool    net  = mode == "kvclient";
    const char  * rtt  = net ? getenv("KVC_SIM_RTT_MS") : nullptr, * mbps = net ? getenv("KVC_SIM_MBPS") : nullptr;
    const int32_t n    = (int32_t) r.tokens.size();

    const kvc_store_stats s0 = kvc_chunk_store_get_stats(u.store);
    kvc_prefill_result pr = {};
    if (kvc_prefill(u.kvc, 0, r.tokens.data(), n, &pr) != 0) throw std::runtime_error("prefill failed");
    const llama_token first = argmax_token(ctx, llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))));
    const kvc_store_stats s1 = kvc_chunk_store_get_stats(u.store);

    const int64_t t0 = ggml_time_us();
    if (kvc_publish(u.kvc, 0, r.tokens.data(), n) != 0) throw std::runtime_error("publish failed (disk full?)");
    const int64_t t_publish = ggml_time_us() - t0;
    const kvc_store_stats s2 = kvc_chunk_store_get_stats(u.store);

    const int64_t ttft = pr.t_restore_us + pr.t_compute_us;
    fprintf(stderr, "[%s] request %zu user %d: %d tokens, restored %d (ceiling %d), %.0f ms\n",
            mode.c_str(), i, r.user, n, pr.n_restored, r.n_ceiling, ttft / 1e3);

    char b[1024];
    snprintf(b, sizeof(b), "%s,%d,%d,%s,%s,%d,%zu,%d,%d,%d,%d,%d,%d,%d,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%llu,%llu,%d,%s",
             mode.c_str(), r.p_shared, r.n_docs, mbps ? mbps : "", rtt ? rtt : "", opt.threads,
             i, r.user, r.doc, r.shared, n, r.n_ceiling, pr.n_restored, pr.n_computed,
             pr.t_restore_us / 1e3, pr.t_compute_us / 1e3, ttft / 1e3, t_publish / 1e3,
             (s1.bytes_get - s0.bytes_get) / 1e6, (s2.bytes_put - s1.bytes_put) / 1e6,
             (unsigned long long) (s1.n_get - s0.n_get),
             (unsigned long long) (s2.n_get_fail - s0.n_get_fail + s2.n_put_fail - s0.n_put_fail), (int) first, machine_name().c_str());
    return b;
}

static const char * CSV_HEADER = "mode,p_shared,n_docs,mbps,rtt_ms,threads,req,user,doc,shared,n_tokens,n_ceiling,n_restored,n_computed,"
                                 "t_restore_ms,t_compute_ms,t_prefill_ms,t_publish_ms,mb_get,mb_put,n_get,n_net_fail,first_token,machine\n";

static void run_mode(llama_context * ctx, const options & opt, coord & co, const std::string & mode, const std::vector<request> & reqs, FILE * csv, net_log & log) {
    const fs::path root = fs::path(opt.work) / mode;
    if (fs::exists(root)) throw std::runtime_error(root.string() + " already exists: every run must start with empty caches");

    std::vector<std::unique_ptr<user_cache>> users;
    auto run = [&](size_t i) {
        const int user = reqs[i].user;
        if ((size_t) user >= users.size()) users.resize(user + 1);
        if (!users[user]) users[user] = std::make_unique<user_cache>(ctx, mode, (root / ("user" + std::to_string(user))).string(), cluster_file(opt, user), user);
        const std::string line = run_request(ctx, opt, mode, *users[user], reqs[i], i);
        log.write(i);
        return line;
    };
    auto mine = [&](size_t i) { return reqs[i].user % co.ranks == co.rank; };

    const bool one_at_a_time = mode == "kvclient";
    std::vector<std::string> lines(reqs.size());
    if (!one_at_a_time) for (size_t i = 0; i < reqs.size(); ++i) if (mine(i)) lines[i] = run(i);

    double sum_ttft = 0, sum_restored = 0, sum_tokens = 0;
    for (size_t i = 0; i < reqs.size(); ++i) {
        if (one_at_a_time && mine(i)) lines[i] = run(i);
        const std::string line = co.turn(reqs[i].user % co.ranks, lines[i]);
        if (!csv) continue;
        fprintf(csv, "%s\n", line.c_str());
        fflush(csv);
        sum_tokens   += atof(field(line, 10).c_str());
        sum_restored += atof(field(line, 12).c_str());
        sum_ttft     += atof(field(line, 16).c_str());
    }
    if (csv) {
        printf("%-12s mean prefill %8.1f ms, %5.1f%% of tokens restored\n", mode.c_str(), sum_ttft / reqs.size(), 100 * sum_restored / sum_tokens);
        fflush(stdout);
    }
    users.clear();
    std::error_code ec;
    fs::remove_all(root, ec); 
}

//  network measurement 

static double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const double x = (v.size() - 1) * p / 100;
    const size_t i = (size_t) x;
    return i + 1 == v.size() ? v[i] : v[i] + (v[i + 1] - v[i]) * (x - i);
}

static void run_probe(const options & opt, coord & co) {
    static const size_t BYTES = 19 << 20;
    static const int    ROUNDS = 10, N_RTT = 50, N_COPY = 3;
    kvc_grid grid;
    std::string err;
    if (!kvc_grid_load(cluster_file(opt, co.rank), grid, &err)) throw std::runtime_error(err);
    if (grid.k1 != 1 || grid.k2 < (uint32_t) co.ranks) throw std::runtime_error("the probe needs a 1 x n grid with a node on each machine");
    const uint32_t neighbour = (uint32_t) (co.rank + co.ranks);
    const int      targets   = co.ranks + (grid.peers.size() >= 2 * (size_t) co.ranks);
    const bool     relayed   = targets > co.ranks && grid.peers[neighbour].host != grid.peers[co.rank].host;
    auto node_of = [&](int to) { return to < co.ranks ? (uint32_t) to : neighbour; };
    const fs::path dir = fs::path(opt.work) / "probe";
    fs::create_directories(dir);
    const std::string src = (dir / "src").string(), dst = (dir / "dst").string();
    {
        std::string data(BYTES, 0);
        uint32_t x = 1u + (uint32_t) co.rank;
        for (char & c : data) { x = x * 1664525u + 1013904223u; c = (char) (x >> 24); }
        std::ofstream(src, std::ios::binary) << data;
    }
    auto timed = [](auto && f) { const int64_t t = ggml_time_us(); f(); return (double) (ggml_time_us() - t); };
    auto name  = [&](int to, int k) {
        char b[65];
        snprintf(b, sizeof(b), "%016llx%048d", (unsigned long long) node_of(to), co.rank * 1000 + k);
        return std::string(b);
    };

    char start[32];
    const time_t now = time(nullptr);
    strftime(start, sizeof(start), "%Y-%m-%dT%H:%M:%S%z", localtime(&now));

    struct samples { std::vector<double> rtt, put, get; };
    std::vector<samples> mine(targets);
    kvc_net_client net(grid, (uint32_t) co.rank, 5000);
    for (int round = 0; round < ROUNDS; ++round) {
        for (int from = 0; from < co.ranks; ++from) {
            for (int to = 0; from == co.rank && to < targets; ++to) {
                if (to == from) continue;
                samples & s = mine[to];
                bool ok = true;
                net.exist({ name(to, 0) });
                for (int k = 0; k < N_RTT; ++k) s.rtt.push_back(timed([&] { net.exist({ name(to, 0) }); }) / 1e3);
                for (int k = round * N_COPY; k < (round + 1) * N_COPY; ++k) {
                    s.put.push_back(BYTES * 8.0 / timed([&] { ok = net.put(name(to, k), src) && ok; }));
                    s.get.push_back(BYTES * 8.0 / timed([&] { ok = net.get(name(to, k), dst) && ok; }));
                }
                if (!ok) throw std::runtime_error("PUT or GET failed on node " + std::to_string(node_of(to)) + " (" + grid.peers[node_of(to)].host + ":" + grid.peers[node_of(to)].port + ")");
            }
            co.turn(from, "");
        }
    }

    FILE * csv = nullptr;
    if (co.rank == 0) {
        csv = fopen(opt.probe.c_str(), "a");
        if (!csv) throw std::runtime_error("cannot write " + opt.probe);
        fseek(csv, 0, SEEK_END);
        if (ftell(csv) == 0) {
            fprintf(csv, "when,start,path,from,to,rtt_p5_ms,rtt_p50_ms,rtt_p95_ms,put_p5_mbps,put_p50_mbps,put_p95_mbps,get_p5_mbps,get_p50_mbps,get_p95_mbps\n");
        }
        printf("%-15s %-15s | %-23s | %-23s | %-23s\n", "", "", "RTT ms", "PUT Mbit/s", "GET Mbit/s");
        printf("%-15s %-15s | %7s %7s %7s | %7s %7s %7s | %7s %7s %7s\n", "from", "to", "p5", "p50", "p95", "p5", "p50", "p95", "p5", "p50", "p95");
    }
    for (int from = 0; from < co.ranks; ++from) {
        for (int to = 0; to < targets; ++to) {
            if (to == from) continue;
            const samples & s = mine[to];
            std::string line;
            if (from == co.rank) {
                char b[512];
                snprintf(b, sizeof(b), "%s,%s,%s,%s,%s,%.3f,%.3f,%.3f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f",
                         opt.label.c_str(), start, to < co.ranks ? "network" : relayed ? "relay" : "loopback",
                         grid.peers[from].host.c_str(), grid.peers[to == co.ranks ? from : to].host.c_str(),
                         percentile(s.rtt, 5), percentile(s.rtt, 50), percentile(s.rtt, 95),
                         percentile(s.put, 5), percentile(s.put, 50), percentile(s.put, 95),
                         percentile(s.get, 5), percentile(s.get, 50), percentile(s.get, 95));
                line = b;
            }
            line = co.turn(from, line);
            if (!csv) continue;
            fprintf(csv, "%s\n", line.c_str());
            printf("%-15s %-15s", field(line, 3).c_str(), field(line, 4).c_str());
            for (int k = 5; k < 14; ++k) printf("%s%7s", (k - 5) % 3 ? " " : " | ", field(line, k).c_str());
            printf("  %s\n", field(line, 2).c_str());
        }
    }
    if (csv && fclose(csv) != 0) throw std::runtime_error("cannot write " + opt.probe);
    fs::remove_all(dir);
}

static int usage(const char * prog) {
    fprintf(stderr, "usage: %s --workload file.jsonl --out file.csv --work <empty local dir> [-m model.gguf] [-t threads] [-ngl n]\n"
                    "          [--modes none,local,kvclient[,local-dyadic]] [--cluster file] [--limit n_requests]\n"
                    "          [--net-log file.csv: one line per EXIST, GET and PUT exchange of the kvclient mode]\n"
                    "       several machines: add --rank r --ranks M --coord host:port [--token word] on each of them\n"
                    "       %s --probe file.csv --cluster file --work dir [--label before] [--rank ...]: only measures the network, appends\n"
                    "       %s --relay host:port=host:port[,...]: forwards TCP connections, until killed\n"
                    "environment: KVC_SIM_RTT_MS, KVC_SIM_MBPS (emulated network of the kvclient mode)\n", prog, prog, prog);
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
        else if (a == "--probe")    opt.probe    = v;
        else if (a == "--net-log")  opt.net_log  = v;
        else if (a == "--relay")    opt.relay    = v;
        else if (a == "--label")    opt.label    = v;
        else if (a == "--rank")     opt.rank     = atoi(v);
        else if (a == "--ranks")    opt.ranks    = atoi(v);
        else if (a == "--coord")    opt.coord    = v;
        else if (a == "--token")    opt.token    = v;
        else if (a == "--limit")    opt.limit    = (size_t) std::max(1, atoi(v));
        else return usage(argv[0]);
    }
    const size_t colon = opt.coord.rfind(':');
    if (!opt.relay.empty()) {
        try { relay::run(opt.relay); } catch (const std::exception & e) { fprintf(stderr, "kvc-bench: %s\n", e.what()); }
        return 1;
    }
    if (opt.work.empty() || opt.threads < 1 || opt.ranks < 1 || opt.rank < 0 || opt.rank >= opt.ranks || colon == std::string::npos) return usage(argv[0]);
    if (opt.probe.empty() ? opt.workload.empty() || opt.out.empty() : opt.cluster.empty()) return usage(argv[0]);

    std::vector<std::string> modes;
    for (size_t p = 0; p <= opt.modes.size(); ) {
        const size_t q = std::min(opt.modes.find(',', p), opt.modes.size());
        modes.push_back(opt.modes.substr(p, q - p));
        const std::string & m = modes.back();
        if (m != "none" && m != "local" && m != "local-dyadic" && m != "kvclient") return usage(argv[0]);
        if (m == "kvclient" && opt.cluster.empty()) { fprintf(stderr, "mode kvclient needs --cluster\n"); return 1; }
        p = q + 1;
    }

    coord co;
    try {
        co.open(opt.rank, opt.ranks, opt.coord.substr(0, colon), opt.coord.substr(colon + 1), opt.token, 300);
        if (!opt.probe.empty()) { run_probe(opt, co); return 0; }
    } catch (const std::exception & e) {
        fprintf(stderr, "kvc-bench (rank %d): %s\n", opt.rank, e.what());
        return 1;
    }

    // hide llama.cpp messages, keep warnings and errors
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
    const std::string part = opt.out + ".part"; 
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

        if (opt.rank == 0) {
            csv = fopen(part.c_str(), "w");
            if (!csv) throw std::runtime_error("cannot write " + part);
            fputs(CSV_HEADER, csv);
        }

        { 
            user_cache warm(ctx, "none", "", "", 0);
            kvc_prefill(warm.kvc, 0, reqs[0].tokens.data(), (int32_t) reqs[0].tokens.size(), nullptr);
        }
        net_log log(opt);
        for (const auto & m : modes) run_mode(ctx, opt, co, m, reqs, csv, log);

        if (csv) {
            const bool ok = fclose(csv) == 0;
            csv = nullptr;
            if (!ok) throw std::runtime_error("cannot write " + part);
            fs::rename(part, opt.out);
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "kvc-bench (rank %d): %s\n", opt.rank, e.what());
        rc = 1;
    }
    if (csv) fclose(csv);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return rc;
}
