#include "kvc-network.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_map>

#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

    constexpr size_t   HASH_BYTES = 32;
    constexpr size_t   REQ_BYTES  = 56; // magic 4 | op 4 | hash 32 | nonce 8 | len 8
    constexpr size_t   REP_BYTES  = 12; // status 4 | len 8
    constexpr uint32_t MAGIC      = 0x3143564b; // "KVC1"
    constexpr size_t   IO_BUF     = 1 << 20;

    enum op_t : uint32_t {
        OP_EXIST = 1,
        OP_GET   = 2,
        OP_PUT   = 3, // from publisher: store, advertise, replicate 
        OP_REPL  = 4, // from contact node: store only
        OP_ADV   = 5, // from contact node: hash  published in this column
        OP_PUT_LOCAL = 6, 
    };

    enum status_t : uint32_t {
        ST_NO   = 0, // not here / refused
        ST_YES  = 1, // here / stored
        ST_SEND = 2, // PUT, REPL: send the payload now; PUT_LOCAL: place the file now
    };

    int64_t now_us() {
        using namespace std::chrono;
        return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
    }

    bool set_err(std::string * err, const std::string & msg) { if (err) *err = msg; return false; }

    // integers are little-endian on the wire
    void     put_u32(uint8_t * p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = (uint8_t) (v >> 8 * i); }
    void     put_u64(uint8_t * p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = (uint8_t) (v >> 8 * i); }
    uint32_t get_u32(const uint8_t * p) { uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= (uint32_t) p[i] << 8 * i; return v; }
    uint64_t get_u64(const uint8_t * p) { uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= (uint64_t) p[i] << 8 * i; return v; }

    bool unhex(const std::string & s, uint8_t * out) {
        if (s.size() != 2 * HASH_BYTES) return false;
        auto digit = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; };
        for (size_t i = 0; i < HASH_BYTES; ++i) {
            const int a = digit(s[2 * i]), b = digit(s[2 * i + 1]);
            if (a < 0 || b < 0) return false;
            out[i] = (uint8_t) (a << 4 | b);
        }
        return true;
    }

    std::string to_hex(const uint8_t * p) {
        static const char d[] = "0123456789abcdef";
        std::string s;
        for (size_t i = 0; i < HASH_BYTES; ++i) { s += d[p[i] >> 4]; s += d[p[i] & 15]; }
        return s;
    }

    struct fd_t {
        int fd = -1;
        explicit fd_t(int fd = -1) : fd(fd) {}
        ~fd_t() { if (fd >= 0) close(fd); }
        fd_t(const fd_t &) = delete;
        fd_t & operator=(const fd_t &) = delete;
    };

    bool send_all(int fd, const void * data, size_t n) {
        const char * p = (const char *) data;
        while (n > 0) {
            const ssize_t k = send(fd, p, n, MSG_NOSIGNAL);
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) return false;
            p += k; n -= (size_t) k;
        }
        return true;
    }

    bool recv_all(int fd, void * data, size_t n) {
        char * p = (char *) data;
        while (n > 0) {
            const ssize_t k = recv(fd, p, n, 0);
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) return false;
            p += k; n -= (size_t) k;
        }
        return true;
    }

    bool send_req(int fd, op_t op, const std::string & hash, uint64_t nonce = 0, uint64_t len = 0) {
        uint8_t b[REQ_BYTES];
        put_u32(b, MAGIC);
        put_u32(b + 4, op);
        if (!unhex(hash, b + 8)) return false;
        put_u64(b + 40, nonce);
        put_u64(b + 48, len);
        return send_all(fd, b, sizeof(b));
    }

    bool send_rep(int fd, status_t s, uint64_t len = 0) {
        uint8_t b[REP_BYTES];
        put_u32(b, s);
        put_u64(b + 4, len);
        return send_all(fd, b, sizeof(b));
    }

    bool recv_rep(int fd, uint32_t & s, uint64_t & len) {
        uint8_t b[REP_BYTES];
        if (!recv_all(fd, b, sizeof(b))) return false;
        s   = get_u32(b);
        len = get_u64(b + 4);
        return true;
    }

    bool send_file(int fd, FILE * f, uint64_t len) {
        std::vector<char> buf(IO_BUF);
        while (len > 0) {
            const size_t k = fread(buf.data(), 1, (size_t) std::min<uint64_t>(len, buf.size()), f);
            if (k == 0 || !send_all(fd, buf.data(), k)) return false;
            len -= k;
        }
        return true;
    }

    // Reads len bytes from the socket into path (write to a private name, then rename).
    // sock_ok = false: the stream is broken and the connection must be closed.
    bool recv_file(int fd, const std::string & path, uint64_t len, bool & sock_ok) {
        std::error_code ec;
        fs::create_directories(fs::path(path).parent_path(), ec);
        const std::string tmp = kvc_tmp_path(path);
        FILE * f = fopen(tmp.c_str(), "wb");
        bool file_ok = f != nullptr;
        sock_ok = true;
        std::vector<char> buf(IO_BUF);
        while (len > 0) {
            const size_t k = (size_t) std::min<uint64_t>(len, buf.size());
            if (!recv_all(fd, buf.data(), k)) { sock_ok = false; break; }
            // after a disk error keep draining, so that the connection stays usable
            if (file_ok && fwrite(buf.data(), 1, k, f) != k) file_ok = false;
            len -= k;
        }
        if (f && fclose(f) != 0) file_ok = false;
        if (file_ok && sock_ok) {
            fs::rename(tmp, path, ec);
            if (!ec) return true;
        }
        fs::remove(tmp, ec);
        return false;
    }

    // Makes the chunk file src appear as dst on the same machine. Chunk files are never modified, so a hard link is enough;
    // a copy is only needed between two file systems.
    bool place_file(const std::string & src, const std::string & dst) {
        std::error_code ec;
        fs::create_directories(fs::path(dst).parent_path(), ec);
        fs::create_hard_link(src, dst, ec);
        if (!ec || ec == std::errc::file_exists) return true;
        const std::string tmp = kvc_tmp_path(dst);
        fs::copy_file(src, tmp, ec);
        if (!ec) fs::rename(tmp, dst, ec);
        if (!ec) return true;
        std::error_code ec2;
        fs::remove(tmp, ec2);
        return false;
    }

    int dial(const kvc_peer & p, int timeout_ms) {
        addrinfo hints = {}, * res = nullptr;
        hints.ai_family   = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(p.host.c_str(), p.port.c_str(), &hints, &res) != 0) return -1;
        int fd = -1;
        for (addrinfo * a = res; a; a = a->ai_next) {
            fd = socket(a->ai_family, a->ai_socktype | SOCK_CLOEXEC, a->ai_protocol);
            if (fd < 0) continue;
            const int fl = fcntl(fd, F_GETFL);
            fcntl(fd, F_SETFL, fl | O_NONBLOCK);
            int rc = connect(fd, a->ai_addr, a->ai_addrlen);
            if (rc != 0 && errno == EINPROGRESS) {
                pollfd pfd = { fd, POLLOUT, 0 };
                int e = 0;
                socklen_t el = sizeof(e);
                if (poll(&pfd, 1, timeout_ms) == 1 && getsockopt(fd, SOL_SOCKET, SO_ERROR, &e, &el) == 0 && e == 0) rc = 0;
            }
            if (rc == 0) {
                fcntl(fd, F_SETFL, fl);
                const int one = 1;
                setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                // limits silence, not the whole transfer: a large chunk may take longer than timeout_ms
                const timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
                setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
                break;
            }
            close(fd);
            fd = -1;
        }
        freeaddrinfo(res);
        return fd;
    }

    enum class put_result { fail, refused, dup, stored };

    // place_at: for OP_PUT_LOCAL, where the node expects the file
    put_result put_file(int fd, op_t op, const std::string & hash, uint64_t nonce, const std::string & path, const std::string & place_at = "") {
        std::unique_ptr<FILE, int (*)(FILE *)> f(fopen(path.c_str(), "rb"), fclose);
        std::error_code ec;
        const uint64_t len = fs::file_size(path, ec);
        uint32_t s = 0;
        uint64_t n = 0;
        if (!f || ec) return put_result::refused;
        if (!send_req(fd, op, hash, nonce, len) || !recv_rep(fd, s, n)) return put_result::fail;
        if (s == ST_YES)  return put_result::dup;
        if (s != ST_SEND) return put_result::refused;
        const bool sent = op == OP_PUT_LOCAL ? send_rep(fd, place_file(path, place_at) ? ST_YES : ST_NO) : send_file(fd, f.get(), len);
        if (!sent || !recv_rep(fd, s, n)) return put_result::fail;
        return s == ST_YES ? put_result::stored : put_result::refused;
    }

} // namespace

// grid 

uint32_t kvc_grid::map(const std::string & hash) const {
    return (uint32_t) (std::stoull(hash.substr(0, 16), nullptr, 16) % k2);
}

std::vector<uint32_t> kvc_grid::cell(uint32_t r, uint32_t c) const {
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < peers.size(); ++i) {
        if (row(i) == r && col(i) == c) out.push_back(i);
    }
    return out;
}

std::vector<uint32_t> kvc_grid::replica_rows(const std::string & hash, uint64_t nonce, uint32_t own_row) const {
    std::vector<uint32_t> rows;
    for (uint32_t r = 0; r < k1; ++r) if (r != own_row) rows.push_back(r);
    std::mt19937_64 rng(std::stoull(hash.substr(16, 16), nullptr, 16) ^ nonce);
    for (size_t i = rows.size(); i > 1; --i) std::swap(rows[i - 1], rows[rng() % i]);
    rows.resize(std::min<size_t>(rows.size(), r - 1));
    return rows;
}

bool kvc_grid_load(const std::string & path, kvc_grid & g, std::string * err) {
    g = {};
    std::ifstream in(path);
    if (!in) return set_err(err, "cannot open " + path);
    std::string line;
    bool has_grid = false;
    while (std::getline(in, line)) {
        std::istringstream ss(line.substr(0, line.find('#')));
        std::string a, b;
        if (!(ss >> a)) continue;
        if (a == "grid") {
            if (!(ss >> g.k1 >> g.k2 >> g.r)) return set_err(err, "bad grid line");
            has_grid = true;
        } else {
            if (!(ss >> b)) return set_err(err, "bad node line: " + line);
            std::string dir;
            ss >> dir; // optional
            g.peers.push_back({ a, b, dir });
        }
    }
    if (!has_grid) return set_err(err, "missing line: grid <k1> <k2> <r>");
    if (g.k1 == 0 || g.k2 == 0 || g.r == 0 || g.r > g.k1) return set_err(err, "need k1, k2 >= 1 and 1 <= r <= k1");
    if (g.peers.size() < (uint64_t) g.k1 * g.k2) return set_err(err, "fewer nodes than cells: some cells would be empty");
    return true;
}

std::string kvc_store_path(const std::string & dir, const std::string & hash) {
    return (fs::path(dir) / hash.substr(0, 2) / (hash + ".gguf")).string();
}

std::string kvc_tmp_path(const std::string & path) {
    static const uint64_t id = (uint64_t) std::random_device{}() << 32 | std::random_device{}();
    static std::atomic<uint64_t> n{ 0 };
    return path + "." + std::to_string(id) + "." + std::to_string(n++) + ".tmp";
}

// client 

struct kvc_net_client::conn {
    int     fd         = -1;
    int64_t down_until = 0;
    ~conn() { if (fd >= 0) close(fd); }
};

kvc_net_client::kvc_net_client(kvc_grid g, uint32_t self, int timeout_ms, int retry_ms)
    : grid(std::move(g)), self(self), timeout_ms(timeout_ms), retry_ms(retry_ms) {
    for (size_t i = 0; i < grid.peers.size(); ++i) conns.push_back(std::make_unique<conn>());
}

kvc_net_client::~kvc_net_client() = default;

kvc_net_client::conn * kvc_net_client::connect_to(uint32_t node) {
    conn * c = conns[node].get();
    if (c->fd >= 0) return c;
    if (now_us() < c->down_until) return nullptr;
    c->fd = dial(grid.peers[node], timeout_ms);
    if (c->fd < 0) { drop(node); return nullptr; }
    return c;
}

void kvc_net_client::drop(uint32_t node) {
    conn * c = conns[node].get();
    if (c->fd >= 0) close(c->fd);
    c->fd = -1;
    c->down_until = now_us() + (int64_t) retry_ms * 1000;
}

int64_t kvc_net_client::pace(int64_t t0_us, int round_trips, uint64_t bytes) const {
    double us = sim_rtt_ms * 1000 * round_trips;
    if (sim_mbps > 0) us += bytes * 8.0 / sim_mbps;
    const int64_t left = t0_us + (int64_t) us - now_us();
    if (left <= 0) return 0;
    std::this_thread::sleep_for(std::chrono::microseconds(left));
    return left;
}

std::function<void(const kvc_net_event &)> kvc_net_client::trace;

void kvc_net_client::record(const char * op, const char * result, uint32_t node, const std::string & hash, uint64_t bytes, int64_t t0_us) {
    if (!trace) return;
    using namespace std::chrono;
    const int64_t t_us = now_us() - t0_us;
    const int64_t wall = duration_cast<microseconds>(system_clock::now().time_since_epoch()).count();
    events.push_back({ op, result, self, node, 0, hash, bytes, wall - t_us, !grid.peers[node].dir.empty(), t_us });
}

void kvc_net_client::flush_events(int64_t slept_us) {
    if (events.empty()) return;
    static uint64_t n_call = 0;
    ++n_call;
    for (auto & e : events) {
        e.call  = n_call;
        if (!e.local) e.t_us += slept_us; // emulated network
        trace(e);
    }
    events.clear();
}

std::vector<uint32_t> kvc_net_client::contact(const std::string & hash) const {
    return grid.cell(grid.row(self), grid.map(hash));
}

std::vector<uint32_t> kvc_net_client::exist(const std::vector<std::string> & hashes) {
    const int64_t t0 = now_us();
    std::vector<uint32_t> yes(hashes.size(), 0);
    bool remote = false;

    // send every probe first, then collect: one round trip for the whole batch
    struct probe { size_t i; int64_t t0; };
    std::vector<std::vector<probe>> sent(grid.peers.size());
    for (size_t i = 0; i < hashes.size(); ++i) {
        for (uint32_t node : contact(hashes[i])) {
            const int64_t t1 = now_us();
            if (!grid.peers[node].dir.empty()) {
                std::error_code ec;
                const bool here = fs::exists(kvc_store_path(grid.peers[node].dir, hashes[i]), ec);
                yes[i] += here;
                record("EXIST", here ? "yes" : "no", node, hashes[i], 0, t1);
                continue;
            }
            remote = true;
            conn * c = connect_to(node);
            if (!c || !send_req(c->fd, OP_EXIST, hashes[i])) {
                if (c) drop(node);
                record("EXIST", "fail", node, hashes[i], 0, t1);
                continue;
            }
            sent[node].push_back({ i, t1 });
            ++st.n_exist;
        }
    }
    for (uint32_t node = 0; node < sent.size(); ++node) {
        for (const auto & [i, t1] : sent[node]) {
            uint32_t s = 0;
            uint64_t len = 0;
            const bool ok = conns[node]->fd >= 0 && recv_rep(conns[node]->fd, s, len);
            if (!ok && conns[node]->fd >= 0) drop(node);
            if (ok && s == ST_YES) { ++yes[i]; ++st.n_yes; }
            record("EXIST", !ok ? "fail" : s == ST_YES ? "yes" : "no", node, hashes[i], 0, t1);
        }
    }
    flush_events(remote ? pace(t0, 1, 0) : 0);
    st.t_exist_us += now_us() - t0;
    return yes;
}

bool kvc_net_client::get(const std::string & hash, const std::string & path) {
    const int64_t t0 = now_us();
    bool ok = false;
    // one holder at a time: the paper asks the whole cell at once to resist Byzantine nodes,
    // which on a trusted cluster would only multiply the traffic
    for (uint32_t node : contact(hash)) {
        const int64_t t1 = now_us();
        if (!grid.peers[node].dir.empty()) {
            const std::string src = kvc_store_path(grid.peers[node].dir, hash);
            std::error_code ec;
            const uint64_t len = fs::file_size(src, ec);
            const bool here = !ec, got = here && place_file(src, path);
            record("GET", got ? "yes" : here ? "fail" : "no", node, hash, got ? len : 0, t1);
            if (!got) continue;
            flush_events(0);
            return true;
        }
        conn * c = connect_to(node);
        uint32_t s = 0;
        uint64_t len = 0;
        if (!c || !send_req(c->fd, OP_GET, hash) || !recv_rep(c->fd, s, len)) {
            if (c) drop(node);
            record("GET", "fail", node, hash, 0, t1);
            continue;
        }
        if (s != ST_YES) { record("GET", "no", node, hash, 0, t1); continue; }
        bool sock_ok = true;
        ok = recv_file(c->fd, path, len, sock_ok);
        if (!sock_ok) drop(node);
        record("GET", ok ? "yes" : "fail", node, hash, ok ? len : 0, t1);
        if (ok) { st.bytes_get += len; break; }
    }
    ok ? ++st.n_get : ++st.n_get_fail;
    std::error_code ec;
    flush_events(pace(t0, 1, ok ? fs::file_size(path, ec) : 0));
    st.t_get_us += now_us() - t0;
    return ok;
}

bool kvc_net_client::put(const std::string & hash, const std::string & path) {
    const int64_t t0 = now_us();
    const uint64_t nonce = std::random_device{}() | (uint64_t) std::random_device{}() << 32;
    const uint64_t bytes0 = st.bytes_put;
    bool ok = false, remote = false;
    for (uint32_t node : contact(hash)) {
        const int64_t t1 = now_us();
        const std::string & dir = grid.peers[node].dir;
        const bool local = !dir.empty();
        remote = remote || !local;
        // also for the own node: it keeps the accounts (capacity, publications); only a few bytes go over loopback
        conn * c = connect_to(node);
        if (!c) { record("PUT", "fail", node, hash, 0, t1); continue; }
        std::error_code ec;
        const put_result r = put_file(c->fd, local ? OP_PUT_LOCAL : OP_PUT, hash, nonce, path, local ? kvc_store_path(dir, hash) : "");
        record("PUT", r == put_result::stored ? "stored" : r == put_result::dup ? "dup" : r == put_result::refused ? "refused" : "fail",
               node, hash, r == put_result::stored ? fs::file_size(path, ec) : 0, t1);
        switch (r) {
            case put_result::stored: ok = true; if (!local) { ++st.n_put; st.bytes_put += fs::file_size(path, ec); } break;
            case put_result::dup:    ok = true; if (!local) ++st.n_put_dup; break;
            case put_result::refused: break; // full or disk error: the node still serves EXIST and GET
            case put_result::fail:   drop(node); break;
        }
    }
    if (!ok) ++st.n_put_fail;
    flush_events(remote ? pace(t0, st.bytes_put > bytes0 ? 2 : 1, st.bytes_put - bytes0) : 0);
    st.t_put_us += now_us() - t0;
    return ok;
}

// server

namespace {

    struct node_server {
        const kvc_grid & grid;
        const uint32_t   self;
        const std::string dir;
        const uint64_t   cap;

        std::mutex mu;
        std::unordered_map<std::string, uint64_t> n_pub; // publications seen in this column
        uint64_t used = 0;

        // advertisements and replicas are sent in the background, so a publisher never waits for them
        std::mutex q_mu;
        std::condition_variable q_cv;
        std::deque<std::function<void()>> queue;

        node_server(const kvc_grid & g, uint32_t self, std::string dir, uint64_t cap) : grid(g), self(self), dir(std::move(dir)), cap(cap) {}

        void scan() {
            std::error_code ec;
            for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                if (!it->is_regular_file(ec)) continue;
                if (it->path().extension() == ".tmp") { std::error_code e2; fs::remove(it->path(), e2); continue; }
                used += it->file_size(ec);
                n_pub[it->path().stem().string()] = 1;
            }
        }

        void post(std::function<void()> f) {
            { std::lock_guard<std::mutex> lk(q_mu); queue.push_back(std::move(f)); }
            q_cv.notify_one();
        }

        void background() {
            for (;;) {
                std::function<void()> f;
                {
                    std::unique_lock<std::mutex> lk(q_mu);
                    q_cv.wait(lk, [&] { return !queue.empty(); });
                    f = std::move(queue.front());
                    queue.pop_front();
                }
                f();
            }
        }

        void publish_followup(const std::string & hash, uint64_t nonce, bool repeat) {
            const uint32_t r = grid.row(self), c = grid.col(self);
            for (uint32_t i = 0; i < grid.peers.size(); ++i) {
                if (i == self || grid.col(i) != c) continue;
                fd_t s(dial(grid.peers[i], 1000));
                uint32_t st = 0;
                uint64_t len = 0;
                if (s.fd >= 0 && send_req(s.fd, OP_ADV, hash)) recv_rep(s.fd, st, len);
            }
            if (!repeat) return;
            for (uint32_t row : grid.replica_rows(hash, nonce, r)) {
                for (uint32_t i : grid.cell(row, c)) {
                    fd_t s(dial(grid.peers[i], 5000));
                    if (s.fd >= 0) put_file(s.fd, OP_REPL, hash, nonce, kvc_store_path(dir, hash));
                }
            }
        }

        // returns false when the connection must be closed
        bool handle_put(int fd, op_t op, const std::string & hash, uint64_t nonce, uint64_t len) {
            const std::string path = kvc_store_path(dir, hash);
            std::error_code ec;
            bool stored = fs::exists(path, ec), sock_ok = true;
            if (stored) {
                sock_ok = send_rep(fd, ST_YES);
            } else {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (cap && (len > cap || used > cap - len)) return send_rep(fd, ST_NO);
                    used += len;
                }
                if (!send_rep(fd, ST_SEND)) sock_ok = false;
                else if (op == OP_PUT_LOCAL) {
                    uint32_t s = 0;
                    uint64_t n = 0;
                    sock_ok = recv_rep(fd, s, n);
                    stored  = fs::exists(path, ec);
                }
                else stored = recv_file(fd, path, len, sock_ok);
                if (!stored) { std::lock_guard<std::mutex> lk(mu); used -= len; }
                if (sock_ok) sock_ok = send_rep(fd, stored ? ST_YES : ST_NO);
            }
            if ((op == OP_PUT || op == OP_PUT_LOCAL) && stored) {
                bool repeat;
                { std::lock_guard<std::mutex> lk(mu); repeat = n_pub[hash]++ > 0; }
                if (grid.k1 > 1) post([=, this]{ publish_followup(hash, nonce, repeat); });
            }
            return sock_ok;
        }

        void serve(int fd_raw) {
            fd_t fd(fd_raw);
            uint8_t b[REQ_BYTES];
            while (recv_all(fd.fd, b, sizeof(b)) && get_u32(b) == MAGIC) {
                const uint32_t    op    = get_u32(b + 4);
                const std::string hash  = to_hex(b + 8); // always 64 hex digits: cannot escape dir
                const uint64_t    nonce = get_u64(b + 40), len = get_u64(b + 48);
                std::error_code ec;
                bool ok = false;
                if (op == OP_EXIST) {
                    ok = send_rep(fd.fd, fs::exists(kvc_store_path(dir, hash), ec) ? ST_YES : ST_NO);
                } else if (op == OP_GET) {
                    const std::string path = kvc_store_path(dir, hash);
                    std::unique_ptr<FILE, int (*)(FILE *)> f(fopen(path.c_str(), "rb"), fclose);
                    const uint64_t size = f ? fs::file_size(path, ec) : 0;
                    ok = !f || ec ? send_rep(fd.fd, ST_NO) : send_rep(fd.fd, ST_YES, size) && send_file(fd.fd, f.get(), size);
                } else if (op == OP_PUT || op == OP_PUT_LOCAL || op == OP_REPL) {
                    ok = handle_put(fd.fd, (op_t) op, hash, nonce, len);
                } else if (op == OP_ADV) {
                    { std::lock_guard<std::mutex> lk(mu); ++n_pub[hash]; }
                    ok = send_rep(fd.fd, ST_YES);
                }
                if (!ok) break;
            }
        }
    };

} // namespace

int kvc_node_run(const kvc_grid & grid, uint32_t self, const std::string & dir, uint64_t cap_bytes, std::string * err) {
    if (self >= grid.peers.size()) { set_err(err, "self is not in the cluster file"); return -1; }
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) { set_err(err, "cannot create " + dir + ": " + ec.message()); return -1; }

    addrinfo hints = {}, * res = nullptr;
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    // bind to the address in the cluster file, not to every interface
    if (getaddrinfo(grid.peers[self].host.c_str(), grid.peers[self].port.c_str(), &hints, &res) != 0) {
        set_err(err, "cannot resolve " + grid.peers[self].host);
        return -1;
    }
    fd_t ls(socket(res->ai_family, res->ai_socktype | SOCK_CLOEXEC, 0));
    const int one = 1;
    setsockopt(ls.fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    const bool ok = bind(ls.fd, res->ai_addr, res->ai_addrlen) == 0 && listen(ls.fd, 128) == 0;
    freeaddrinfo(res);
    if (!ok) { set_err(err, "cannot listen on " + grid.peers[self].host + ":" + grid.peers[self].port + ": " + strerror(errno)); return -1; }

    node_server srv(grid, self, dir, cap_bytes);
    srv.scan();
    std::thread([&srv] { srv.background(); }).detach();
    fprintf(stderr, "[kvc-node %u] cell (%u, %u), %s:%s, %s, %.2f GB used\n", self, grid.row(self), grid.col(self),
            grid.peers[self].host.c_str(), grid.peers[self].port.c_str(), dir.c_str(), srv.used / 1e9);

    for (;;) {
        const int fd = accept4(ls.fd, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd < 0) {
            if (errno != EINTR) std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
        std::thread([&srv, fd] { srv.serve(fd); }).detach();
    }
}
