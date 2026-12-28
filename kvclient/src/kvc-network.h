#pragma once

// PUT / GET / EXIST between machines, on a k1 x k2 grid (paper V-C).
// This layer only sees (hash, opaque bytes): it does not depend on llama.cpp.

#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

struct kvc_peer {
    std::string host;
    std::string port;
    std::string dir;  
};

struct kvc_grid {
    uint32_t k1 = 1, k2 = 1, r = 1;
    std::vector<kvc_peer> peers;

    uint32_t row(uint32_t node) const { return node / k2 % k1; }
    uint32_t col(uint32_t node) const { return node % k2; }

    uint32_t              map (const std::string & hash) const;     // chunk -> column
    std::vector<uint32_t> cell(uint32_t r, uint32_t c) const;       

    std::vector<uint32_t> replica_rows(const std::string & hash, uint64_t nonce, uint32_t own_row) const;
};

bool kvc_grid_load(const std::string & path, kvc_grid & grid, std::string * err = nullptr);

std::string kvc_store_path(const std::string & dir, const std::string & hash);

std::string kvc_tmp_path(const std::string & path);

struct kvc_net_stats {
    uint64_t n_exist = 0, n_yes = 0;
    uint64_t n_get = 0, n_get_fail = 0, bytes_get = 0;
    uint64_t n_put = 0, n_put_dup = 0, n_put_fail = 0, bytes_put = 0;
    int64_t  t_exist_us = 0, t_get_us = 0, t_put_us = 0;
};

// One message exchange with one node, for logging.
struct kvc_net_event {
    const char * op;           
    const char * result;       
    uint32_t     self, node;  
    uint64_t     call;        
    std::string  hash;
    uint64_t     bytes;        
    int64_t      t_start_us;   
    bool         local;
    int64_t      t_us;         
};

class kvc_net_client {
public:
    kvc_net_client(kvc_grid grid, uint32_t self, int timeout_ms = 1000, int retry_ms = 30000);
    ~kvc_net_client();

    std::vector<uint32_t> exist(const std::vector<std::string> & hashes);

    bool get(const std::string & hash, const std::string & path);

    bool put(const std::string & hash, const std::string & path);

    void emulate(double rtt_ms, double mbps) { sim_rtt_ms = rtt_ms; sim_mbps = mbps; }

    const kvc_net_stats & stats() const { return st; }

    static std::function<void(const kvc_net_event &)> trace;

private:
    struct conn;
    conn * connect_to(uint32_t node);
    void   drop(uint32_t node);
    std::vector<uint32_t> contact(const std::string & hash) const;

    kvc_grid grid;
    uint32_t self;
    int      timeout_ms, retry_ms;
    std::vector<std::unique_ptr<conn>> conns;
    kvc_net_stats st;
    double sim_rtt_ms = 0, sim_mbps = 0;
    int64_t pace(int64_t t0_us, int round_trips, uint64_t bytes) const; // returns the time slept

    std::vector<kvc_net_event> events; // of the current call
    void record(const char * op, const char * result, uint32_t node, const std::string & hash, uint64_t bytes, int64_t t0_us);
    void flush_events(int64_t slept_us);
};

int kvc_node_run(const kvc_grid & grid, uint32_t self, const std::string & dir, uint64_t cap_bytes, std::string * err = nullptr);
