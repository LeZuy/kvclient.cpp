#pragma once

#include <chrono>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

class coord {
    public:
        int rank = 0, ranks = 1;

        coord() = default;
        coord(const coord &) = delete;
        coord & operator=(const coord &) = delete;
        ~coord() { for (int fd : fds) if (fd >= 0) close(fd); }

        void open(int rank, int ranks, const std::string & host, const std::string & port, const std::string & token, int timeout_s) {
            this->rank  = rank;
            this->ranks = ranks;
            if (ranks == 1) return;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
            auto late = [&] { return std::chrono::steady_clock::now() > deadline; };

            addrinfo hints = {}, * res = nullptr;
            hints.ai_family   = AF_INET;
            hints.ai_socktype = SOCK_STREAM;
            if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0) throw std::runtime_error("cannot resolve " + host);

            const int one = 1;
            if (rank == 0) {
                fds.assign(ranks, -1);
                const int ls = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
                setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
                const bool ok = bind(ls, res->ai_addr, res->ai_addrlen) == 0 && listen(ls, 64) == 0;
                freeaddrinfo(res);
                if (!ok) { close(ls); throw std::runtime_error("cannot listen on " + host + ":" + port + ": " + strerror(errno)); }
                const timeval tv = { 1, 0 };
                setsockopt(ls, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                for (int n = 1; n < ranks; ) {
                    if (late()) { close(ls); throw std::runtime_error("only " + std::to_string(n) + " of " + std::to_string(ranks) + " machines are here"); }
                    const int fd = accept4(ls, nullptr, nullptr, SOCK_CLOEXEC);
                    if (fd < 0) continue;
                    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                    int r = -1;
                    try {
                        const std::string hello = recv_line(fd);
                        if (hello.compare(0, token.size() + 1, token + " ") == 0) r = atoi(hello.c_str() + token.size() + 1);
                    } catch (const std::exception &) {}
                    if (r < 1 || r >= ranks || fds[r] >= 0) { close(fd); continue; }
                    fds[r] = fd;
                    setup(fd);
                    ++n;
                }
                close(ls);
                for (int r = 1; r < ranks; ++r) send_line(fds[r], "ok");
            } else {
                int fd = -1;
                for (;;) {
                    fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
                    if (connect(fd, res->ai_addr, res->ai_addrlen) == 0) break;
                    close(fd);
                    if (late()) { freeaddrinfo(res); throw std::runtime_error("cannot reach rank 0 at " + host + ":" + port + ": " + strerror(errno)); }
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                }
                freeaddrinfo(res);
                fds.assign(1, fd);
                setup(fd);
                send_line(fd, token + " " + std::to_string(rank));
                recv_line(fd);
            }
        }

        std::string turn(int owner, const std::string & line) {
            if (ranks == 1) return line;
            if (rank == 0) {
                const std::string out = owner == 0 ? line : recv_line(fds[owner]);
                for (int r = 1; r < ranks; ++r) send_line(fds[r], "ok");
                return out;
            }
            if (owner == rank) send_line(fds[0], line);
            recv_line(fds[0]);
            return "";
        }

    private:
        // rank 0: one per rank; others: only fds[0]
        std::vector<int> fds; 

        static void setup(int fd) {
            const int one = 1;
            const timeval off = { 0, 0 }; 
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &off, sizeof(off));
            setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        }

        static void send_line(int fd, std::string s) {
            s += '\n';
            for (size_t p = 0; p < s.size(); ) {
                const ssize_t k = send(fd, s.data() + p, s.size() - p, MSG_NOSIGNAL);
                if (k < 0 && errno == EINTR) continue;
                if (k <= 0) throw std::runtime_error("lost the connection to another machine");
                p += (size_t) k;
            }
        }

        static std::string recv_line(int fd) {
            std::string s;
            for (char c; ; ) {
                const ssize_t k = recv(fd, &c, 1, 0);
                if (k < 0 && errno == EINTR) continue;
                if (k <= 0 || s.size() > 4096) throw std::runtime_error("lost the connection to another machine");
                if (c == '\n') return s;
                s += c;
            }
        }
};
