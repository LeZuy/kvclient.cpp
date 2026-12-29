#include "kvc-network.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

static int n_fail = 0;
#define CHECK(x) do { if (!(x)) { ++n_fail; printf("  FAIL line %d: %s\n", __LINE__, #x); } } while (0)

static std::string slurp(const std::string & p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }
static void spit(const std::string & p, const std::string & d) { std::ofstream(p, std::ios::binary) << d; }
static void msleep(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

static std::string fake_hash(uint64_t i) {
    char b[65];
    uint64_t x = (i + 1) * 0x9e3779b97f4a7c15ull; // splitmix64: SHA-256 is uniform, so the fake must be too
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x ^= x >> 31;
    snprintf(b, sizeof(b), "%016llx%016llx%032llx", (unsigned long long) x, (unsigned long long) (x ^ (x >> 29)), (unsigned long long) i);
    return b;
}

struct cluster {
    std::string root, file;
    std::vector<pid_t> pids;
    kvc_grid grid;
    std::string bin, cap;

    cluster(const std::string & bin, int port, int n, int K1, int K2, int R, const std::string & cap = "0") : bin(bin), cap(cap) {
        char t[] = "/tmp/kvc-test-XXXXXX";
        root = mkdtemp(t);
        file = root + "/cluster.txt";
        std::ofstream f(file);
        f << "grid " << K1 << " " << K2 << " " << R << "\n";
        for (int i = 0; i < n; ++i) f << "127.0.0.1 " << port + i << "\n";
        f.close();
        std::string err;
        if (!kvc_grid_load(file, grid, &err)) { printf("%s\n", err.c_str()); exit(1); }
        pids.resize(n);
        for (int i = 0; i < n; ++i) start(i);
        msleep(400);
    }
    void start(int i) {
        const std::string self = std::to_string(i), dir = root + "/n" + self;
        if ((pids[i] = fork()) == 0) {
            if (!freopen(getenv("KVC_LOG") ? getenv("KVC_LOG") : "/dev/null", "a", stderr)) _exit(1);
            execl(bin.c_str(), bin.c_str(), "--cluster", file.c_str(), "--self", self.c_str(), "--dir", dir.c_str(), "--cap-gb", cap.c_str(), (char *) nullptr);
            _exit(127);
        }
    }
    void stop(int i) { if (pids[i] > 0) { kill(pids[i], SIGKILL); waitpid(pids[i], nullptr, 0); pids[i] = 0; } }
    int copies(const std::string & h) const {
        int n = 0;
        for (size_t i = 0; i < pids.size(); ++i) n += fs::exists(kvc_store_path(root + "/n" + std::to_string(i), h));
        return n;
    }
    ~cluster() { for (size_t i = 0; i < pids.size(); ++i) stop(i); fs::remove_all(root); }
};

int main(int argc, char ** argv) {
    if (argc < 2) return 1;
    const std::string bin = argv[1];
    const int port = argc > 2 ? atoi(argv[2]) : 17000;
    std::string big(20 << 20, 0);
    for (size_t i = 0; i < big.size(); ++i) big[i] = (char) (i * 2654435761u >> 13);

    {
        printf("grid 1x20: every node sees every chunk\n");
        cluster c(bin, port, 20, 1, 20, 1);
        const std::string src = c.root + "/src", dst = c.root + "/dst";
        std::vector<std::string> hs;
        kvc_net_client a(c.grid, 0);
        for (int i = 0; i < 100; ++i) {
            hs.push_back(fake_hash(i));
            spit(src, "chunk " + std::to_string(i));
            CHECK(a.put(hs.back(), src));
        }
        hs.push_back(fake_hash(1000)); //  unpublished
        int seen = 0;
        for (int n = 1; n < 20; ++n) {
            kvc_net_client b(c.grid, n);
            const auto y = b.exist(hs);
            for (int i = 0; i < 100; ++i) seen += y[i] == 1;
            CHECK(y[100] == 0);
            CHECK(b.get(hs[n], dst) && slurp(dst) == "chunk " + std::to_string(n));
        }
        CHECK(seen == 1900);
        CHECK(!a.get(hs[100], dst + "x") && !fs::exists(dst + "x"));

        const std::string hb = fake_hash(5000);
        spit(src, big);
        CHECK(a.put(hb, src));
        CHECK(a.put(hb, src) && a.stats().n_put_dup == 1);
        kvc_net_client b(c.grid, 7);
        CHECK(b.get(hb, dst) && slurp(dst) == big);
        printf("  20 MB: put %.1f ms, get %.1f ms (loopback)\n", (double) a.stats().t_put_us / 1000, (double) b.stats().t_get_us / 1000);

        printf("20 publishers, same chunk, same time\n");
        const std::string hc = fake_hash(6000);
        std::vector<std::thread> th;
        for (int n = 0; n < 20; ++n) th.emplace_back([&, n] { kvc_net_client p(c.grid, n); p.put(hc, src); });
        for (auto & t : th) t.join();
        CHECK(c.copies(hc) == 1);
        CHECK(b.get(hc, dst) && slurp(dst) == big);

        printf("5 of 20 nodes dead\n");
        for (int i = 0; i < 5; ++i) c.stop(i);
        kvc_net_client d(c.grid, 9);
        const auto t0 = std::chrono::steady_clock::now();
        const auto y = d.exist(hs);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        int alive = 0, expect = 0;
        for (int i = 0; i < 100; ++i) { alive += y[i]; expect += c.grid.map(hs[i]) >= 5; }
        CHECK(alive == expect);
        printf("  %d/100 chunks still found, 101 probes in %.1f ms\n", alive, ms);

        printf("node restarts with its data; hung node costs one timeout\n");
        c.start(0);
        msleep(300);
        kvc_net_client e(c.grid, 9, 300);
        int back = 0, on0 = 0;
        const auto y2 = e.exist(hs);
        for (int i = 0; i < 100; ++i) if (c.grid.map(hs[i]) == 0) { ++on0; back += y2[i]; }
        CHECK(on0 > 0 && back == on0);
        kill(c.pids[6], SIGSTOP);
        kvc_net_client f(c.grid, 9, 300);
        const auto t1 = std::chrono::steady_clock::now();
        f.exist(hs);
        f.exist(hs);
        const double ms2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        CHECK(ms2 > 250 && ms2 < 600);
        printf("  two batches with a hung node: %.0f ms (timeout 300)\n", ms2);
        kill(c.pids[6], SIGCONT);
    }
    {
        printf("grid 4x5, R = 4: first publication in one row, repeat reaches the column\n");
        cluster c(bin, port + 100, 20, 4, 5, 4);
        const std::string src = c.root + "/src", h = fake_hash(42);
        spit(src, "x");
        auto rows_seeing = [&] { int n = 0; for (int r = 0; r < 4; ++r) { kvc_net_client q(c.grid, r * 5); n += q.exist({ h })[0]; } return n; };
        kvc_net_client a(c.grid, 0), b(c.grid, 5);
        CHECK(a.put(h, src));
        msleep(300);
        CHECK(c.copies(h) == 1 && rows_seeing() == 1);
        CHECK(b.put(h, src)); // another row recompute
        msleep(500);
        CHECK(c.copies(h) == 4 && rows_seeing() == 4);
    }
    {
        printf("grid 4x5, R = 2: a repeat adds exactly one replica\n");
        cluster c(bin, port + 200, 20, 4, 5, 2);
        const std::string src = c.root + "/src", h = fake_hash(43);
        spit(src, "x");
        kvc_net_client a(c.grid, 0);
        a.put(h, src); msleep(300);
        a.put(h, src); msleep(300);
        CHECK(c.copies(h) == 2);
    }
    {
        printf("full node refuses, but still serves\n");
        cluster c(bin, port + 300, 2, 1, 2, 1, "0.03"); // 30 MB
        const std::string src = c.root + "/src";
        spit(src, big);
        std::vector<std::string> same;
        for (int i = 0; same.size() < 2; ++i) if (c.grid.map(fake_hash(i)) == 0) same.push_back(fake_hash(i));
        kvc_net_client a(c.grid, 0);
        CHECK(a.put(same[0], src));
        CHECK(!a.put(same[1], src));
        CHECK(a.exist(same) == (std::vector<uint32_t>{ 1, 0 }));
    }
    {
        printf("own node: files are placed directly, the node keeps the accounts\n");
        cluster c(bin, port + 400, 2, 1, 2, 1, "0.05"); // 50 MB
        kvc_grid view = c.grid;
        view.peers[0].dir = c.root + "/n0";
        const std::string src = c.root + "/src", dst = c.root + "/dst";
        spit(src, big);
        std::vector<std::string> own, other;
        for (int i = 0; own.size() < 4 || other.size() < 1; ++i) (c.grid.map(fake_hash(i)) == 0 ? own : other).push_back(fake_hash(i));
        std::vector<std::string> log;
        kvc_net_client::trace = [&](const kvc_net_event & e) { log.push_back(std::string(e.op) + " " + e.result + (e.local ? " local " : " net ") + std::to_string(e.bytes)); };
        kvc_net_client a(view, 0), b(c.grid, 1);
        CHECK(a.exist({ own[0], other[0] }) == (std::vector<uint32_t>{ 0, 0 }));
        CHECK(!a.get(own[0], dst) && !fs::exists(dst));

        // linked
        CHECK(a.put(own[0], src) && fs::hard_link_count(src) == 2);         

        // dup
        CHECK(a.put(own[0], src) && fs::hard_link_count(src) == 2);          

        // others see it over TCP
        CHECK(b.exist({ own[0] })[0] == 1 && b.get(own[0], dst) && slurp(dst) == big); 

        // another user publishes on same node
        CHECK(b.put(own[1], dst));                                           
        CHECK(a.exist({ own[1] })[0] == 1 && a.get(own[1], dst + "2") && slurp(dst + "2") == big);

        // 2 x 20 MB used of 50: the third is refused
        CHECK(!a.put(own[2], src) && a.exist({ own[2] })[0] == 0);           
        CHECK(a.put(other[0], src));

        // network only
        CHECK(a.stats().n_put == 1 && a.stats().bytes_put == big.size() && a.stats().n_get == 0 && a.stats().n_exist == 1); 
        CHECK(log[0] == "EXIST no local 0" && log[1] == "EXIST no net 0" && log[2] == "GET no local 0");
        CHECK(log[3] == "PUT stored local " + std::to_string(big.size()) && log[4] == "PUT dup local 0");
        kvc_net_client::trace = nullptr;
        kvc_net_client s(view, 0);

        // slow network must not slow down node
        s.emulate(100, 1);                                                   
        s.exist({ own[1] }); s.get(own[1], dst + "3"); s.put(own[1], src);
        const double ms = (s.stats().t_exist_us + s.stats().t_get_us + s.stats().t_put_us) / 1000.0;
        CHECK(ms < 50);
    }
    printf(n_fail ? "%d FAILED\n" : "all passed\n", n_fail);
    return n_fail != 0;
}
