#include "kvc_network.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char ** argv) {
    std::string cluster, dir;
    long self = -1;
    double cap_gb = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        if      (!strcmp(argv[i], "--cluster")) cluster = argv[i + 1];
        else if (!strcmp(argv[i], "--self"))    self    = atol(argv[i + 1]);
        else if (!strcmp(argv[i], "--dir"))     dir     = argv[i + 1];
        else if (!strcmp(argv[i], "--cap-gb"))  cap_gb  = atof(argv[i + 1]);
    }
    if (cluster.empty() || dir.empty() || self < 0) {
        fprintf(stderr, "usage: %s --cluster <file> --self <index> --dir <local dir> [--cap-gb <n>]\n", argv[0]);
        return 1;
    }
    kvc_grid grid;
    std::string err;
    if (!kvc_grid_load(cluster, grid, &err) || kvc_node_run(grid, (uint32_t) self, dir, (uint64_t) (cap_gb * 1e9), &err) != 0) {
        fprintf(stderr, "kvc-node: %s\n", err.c_str());
        return 1;
    }
    return 0;
}
