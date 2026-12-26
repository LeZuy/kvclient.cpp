#include "kvc-chunk.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <assert.h>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <utility>
#include <vector>

using intervals = std::vector<kvc_interval>;

static const std::string PROFILE = "qwen2.5-3b-f16";

static bool same(const intervals & a, const intervals & b) {
    if (a.size() != b.size()) return false;
    for (size_t j = 0; j < a.size(); ++j) if (a[j].l != b[j].l || a[j].i != b[j].i) return false;
    return true;
}

static std::vector<llama_token> make_tokens(uint32_t n) {
    std::vector<llama_token> t(n);
    for (uint32_t r = 0; r < n; ++r) t[r] = (llama_token) ((r * 7919u + 13u) % 151936u);
    return t;
}

static std::vector<kvc_chunk_id> chain(const std::vector<llama_token> & t, uint32_t n) {
    return kvc_hash_chain(t.data(), n, PROFILE, HASH_SEED);
}

static size_t n_shared(const std::vector<kvc_chunk_id> & a, const std::vector<kvc_chunk_id> & b) {
    size_t j = 0;
    while (j < a.size() && j < b.size() && a[j].hash == b[j].hash) ++j;
    return j;
}

// dyadic
static void test_dyadic_known() {
    assert(kvc_dyadic(0).empty());
    assert(same(kvc_dyadic(1),  { {0, 0} }));
    assert(same(kvc_dyadic(8),  { {3, 0} }));
    assert(same(kvc_dyadic(7),  { {2, 0}, {1, 2}, {0, 6} }));            // [0,4) [4,6) [6,7)
    assert(same(kvc_dyadic(13), { {3, 0}, {2, 2}, {0, 12} }));           // [0,8) [8,12) [12,13)
    assert(same(kvc_dyadic(46), { {5, 0}, {3, 4}, {2, 10}, {1, 22} }));  // [0,32) [32,40) [40,44) [44,46)
}

// [0, n)
static void check_cover(uint32_t n) {
    uint64_t pos = 0;
    int64_t  prev_l = 32;
    for (const auto & iv : kvc_dyadic(n)) {
        assert(iv.l < prev_l);
        assert(((uint64_t) iv.i << iv.l) == pos);
        assert(iv.begin() == pos && iv.end() - iv.begin() == iv.size());
        prev_l = iv.l;
        pos += (uint64_t) 1 << iv.l;
    }
    assert(pos == n);
}

static void test_dyadic_cover() {
    for (uint32_t n = 0; n <= 5000; ++n) check_cover(n);
    for (uint32_t n : { 0x7fffffffu, 0x80000000u, 0x80000001u, 0xffffffffu }) check_cover(n);
}

// load_chunks (FIND) tries every level l with pos % 2^l == 0 and pos + 2^l <= n.
// The largest such level must be the chunk that save_chunks (PUSH) stored.
static void test_dyadic_matches_find() {
    for (uint32_t n = 1; n <= 2000; ++n) {
        intervals greedy;
        for (uint32_t pos = 0; pos < n; ) {
            uint32_t best = 0;
            for (uint32_t l = 0; l < 31 && pos % (1u << l) == 0 && pos + (1u << l) <= n; ++l) best = l;
            greedy.push_back({ best, pos >> best });
            pos += 1u << best;
        }
        assert(same(greedy, kvc_dyadic(n)));
    }
}

// hash

// Computed independently with Python hashlib:
//   sha256("KVC2" | prev (32 byte) | u32 l | u32 i | u32 len(profile) | profile | u32 token...), u32 little-endian
// If the hash format changes on purpose, bump "KVC2" and update these three values.
static void test_hash_golden() {
    const std::vector<llama_token> t = { 1, -1, 0, 151643, 0x01020304, 7, INT32_MAX, INT32_MIN, 9, 10, 11 };
    const auto c = chain(t, 11);
    assert(c.size() == 3);
    assert(c[0].hash == "588be12aa1ae9a705aa099ed6080ff8304b51e67b0d5bdcaca2d6ec85e212666");
    assert(c[1].hash == "8afce1333a3db757e051d276f778beed9db03ae957f712480a4ce79a8de43cd2");
    assert(c[2].hash == "25a89e94abfe97c2e1ba5ddb5aede948822f91c93546e6e53519a087aec35491");
}

static void test_hash_inputs() {
    const auto t = make_tokens(16);
    const kvc_interval iv{ 2, 1 }; // [4, 8)
    const std::string h = kvc_hash_chunk(HASH_SEED, iv, PROFILE, t.data());
    assert(h.size() == 64 && h.find_first_not_of("0123456789abcdef") == std::string::npos);
    assert(h == kvc_hash_chunk(HASH_SEED, iv, PROFILE, t.data()));

    // token in [4, 8)
    for (uint32_t r = 0; r < 16; ++r) {
        auto u = t;
        u[r] ^= 1;
        assert((kvc_hash_chunk(HASH_SEED, iv, PROFILE, u.data()) != h) == (r >= 4 && r < 8));
    }
    auto swapped = t;
    std::swap(swapped[4], swapped[5]);
    assert(kvc_hash_chunk(HASH_SEED, iv, PROFILE, swapped.data()) != h);

    // same tokens at another position or level: different KV, so the hash must differ
    const std::vector<llama_token> flat(16, 42);
    std::set<std::string> seen;
    for (const kvc_interval & x : intervals{ {0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 0}, {2, 1} }) {
        seen.insert(kvc_hash_chunk(HASH_SEED, x, PROFILE, flat.data()));
    }
    assert(seen.size() == 6);

    assert(kvc_hash_chunk(HASH_SEED, iv, "qwen2.5-3b-q8", t.data()) != h);
    assert(kvc_hash_chunk(HASH_SEED, iv, "", t.data()) != h);
    assert(kvc_hash_chunk(std::string(63, '0') + "1", iv, PROFILE, t.data()) != h);
    assert(kvc_hash_chunk("1" + std::string(63, '0'), iv, PROFILE, t.data()) != h);
}

static void test_hash_bad_prev() {
    const auto t = make_tokens(8);
    const std::string z63(63, '0');
    for (const std::string & bad : { std::string(), z63, z63 + "00", z63 + "g", z63 + "A", z63 + " " }) {
        assert(kvc_hash_chunk(bad, { 0, 0 }, PROFILE, t.data()).empty());
        assert(kvc_hash_chain(t.data(), 8, PROFILE, bad).empty());
    }
}

// chain

static void test_chain_links() {
    const auto t = make_tokens(300);
    assert(chain(t, 0).empty());
    for (uint32_t n = 1; n <= 300; ++n) {
        const auto c  = chain(t, n);
        const auto iv = kvc_dyadic(n);
        assert(c.size() == iv.size());
        std::string prev = HASH_SEED;
        for (size_t j = 0; j < c.size(); ++j) {
            assert(c[j].iv.l == iv[j].l && c[j].iv.i == iv[j].i);
            assert(c[j].prev == prev);
            assert(c[j].profile == PROFILE);
            assert(c[j].hash == kvc_hash_chunk(prev, iv[j], PROFILE, t.data()));
            prev = c[j].hash;
        }
    }
}

// Change token r: chunks before r keep their hash, chunk holding r and all later ones change.
static void test_chain_propagation() {
    const auto t = make_tokens(46);
    const auto a = chain(t, 46);
    for (uint32_t r = 0; r < 46; ++r) {
        auto u = t;
        u[r] ^= 1;
        const auto b = chain(u, 46);
        assert(a.size() == b.size());
        for (size_t j = 0; j < a.size(); ++j) {
            assert((a[j].hash == b[j].hash) == (a[j].iv.end() <= r));
        }
    }
    auto other = kvc_hash_chain(t.data(), 46, "other", HASH_SEED);
    assert(other.size() == a.size() && n_shared(a, other) == 0);
}

// Two prompts with common prefix different lengths.
static void test_chain_shared_prefix() {
    const auto t = make_tokens(64);
    assert(n_shared(chain(t, 12), chain(t, 13)) == 2); // 8+4 | 8+4+1: all 12 tokens shared
    assert(n_shared(chain(t, 40), chain(t, 46)) == 2); // 32+8 | 32+8+4+2
    assert(n_shared(chain(t, 12), chain(t, 14)) == 2); // 8+4 | 8+4+2
    // not a bug: 15 = 8+4+2+1 but 16 = 16, no chunk is shared.
    assert(n_shared(chain(t, 15), chain(t, 16)) == 0);
}

int main() {
    test_dyadic_known();
    test_dyadic_cover();
    test_dyadic_matches_find();
    test_hash_golden();
    test_hash_inputs();
    test_hash_bad_prev();
    test_chain_links();
    test_chain_propagation();
    test_chain_shared_prefix();

    printf("test_kvc_chunk: all tests passed\n");
    return 0;
}
