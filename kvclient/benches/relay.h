#pragma once

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>


// A plain TCP relay. 
// Communication between two users on same machine
// have to re-enter by the real network card.

namespace relay {

    struct socket_t {
        int fd;
        explicit socket_t(int fd) : fd(fd) {}
        ~socket_t() { if (fd >= 0) close(fd); }
        socket_t(const socket_t &) = delete;
        socket_t & operator=(const socket_t &) = delete;
    };
    typedef std::shared_ptr<socket_t> socket_ptr;

    inline void pump(socket_ptr from, socket_ptr to) {
        std::vector<char> buf(256 << 10);
        for (;;) {
            const ssize_t n = recv(from->fd, buf.data(), buf.size(), 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            for (ssize_t p = 0; p < n; ) {
                const ssize_t k = send(to->fd, buf.data() + p, (size_t) (n - p), MSG_NOSIGNAL);
                if (k < 0 && errno == EINTR) continue;
                if (k <= 0) { shutdown(from->fd, SHUT_RDWR); shutdown(to->fd, SHUT_RDWR); return; }
                p += k;
            }
        }
        shutdown(to->fd, SHUT_WR);
    }

    // spec: host:port=target_host:target_port[,...]
    inline void run(const std::string & spec) {
        auto address = [](const std::string & s) { //  keep addrinfo 
            const size_t c = s.rfind(':');
            addrinfo hints = {}, * res = nullptr;
            hints.ai_family   = AF_INET;
            hints.ai_socktype = SOCK_STREAM;
            if (c == std::string::npos || getaddrinfo(s.substr(0, c).c_str(), s.substr(c + 1).c_str(), &hints, &res) != 0) {
                throw std::runtime_error("bad relay address: " + s);
            }
            return res;
        };
        const int one = 1;
        std::vector<std::thread> threads;
        for (size_t p = 0; p <= spec.size(); ) {
            const size_t q = std::min(spec.find(',', p), spec.size());
            const std::string s = spec.substr(p, q - p);
            const size_t e = s.find('=');
            if (e == std::string::npos) throw std::runtime_error("bad relay: " + s);
            const addrinfo * from = address(s.substr(0, e)), * to = address(s.substr(e + 1));
            const int ls = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
            setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            if (bind(ls, from->ai_addr, from->ai_addrlen) != 0 || listen(ls, 64) != 0) {
                throw std::runtime_error("relay cannot listen on " + s.substr(0, e) + ": " + strerror(errno));
            }
            threads.emplace_back([ls, to, one] {
                for (;;) {
                    auto a = std::make_shared<socket_t>(accept4(ls, nullptr, nullptr, SOCK_CLOEXEC));
                    if (a->fd < 0) { usleep(50000); continue; }
                    auto b = std::make_shared<socket_t>(socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0));
                    if (connect(b->fd, to->ai_addr, to->ai_addrlen) != 0) continue; // closes a: dead node
                    setsockopt(a->fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                    setsockopt(b->fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                    std::thread(pump, a, b).detach();
                    std::thread(pump, b, a).detach();
                }
            });
            p = q + 1;
        }
        for (auto & t : threads) t.join();
    }

}