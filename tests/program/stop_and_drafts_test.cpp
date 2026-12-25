// tests/program/stop_and_drafts_test.cpp - which request a STOP line is for, and a window's drafts copied from a shorter
// buffer (CPU only).
#include "draft_copy.hpp"
#include "stop_line.hpp"

#include <atomic>
#include <cstdio>
#include <vector>

using namespace basalt::program::serve;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)
}  // namespace

int main() {
    std::atomic<bool> stop{false};
    CHECK(takes_stop("STOP", stop) && stop);                       // for the request that runs
    CHECK(!takes_stop("TRACE", stop) && stop);                     // no request's line: the STOP stays
    CHECK(!takes_stop("BSTOP 1", stop) && stop);
    CHECK(!takes_stop("SLEEP", stop) && stop);
    CHECK(!takes_stop("", stop) && stop);
    for (const char* line : {"GEN 8 1,2", "GENI 8 f 1,2", "GENT 8 3", "SGEN 0 8 1", "SGENT 0 8 3", "BGEN 1 8 1", "BGENI 1 8 f 1"}) {
        stop = true;
        CHECK(!takes_stop(line, stop) && !stop);                   // a STOP read before it was for an earlier request
        CHECK(takes_stop("STOP", stop) && stop);                   // one read after it is for it, begun or not
    }

    const std::vector<int32_t> one = {7}, many = {1, 2, 3, 4};
    std::vector<int32_t> w(16, -1);
    CHECK(copy_drafts(w.data(), 16, one.data(), one.size()) == 1 && w[0] == -1 && w[1] == 7 && w[2] == -1);
    w.assign(16, -1);
    CHECK(copy_drafts(w.data(), 4, many.data(), many.size()) == 3 && w[1] == 1 && w[3] == 3 && w[4] == -1);
    w.assign(16, -1);
    CHECK(copy_drafts(w.data(), 1, many.data(), many.size()) == 0 && w[1] == -1);
    CHECK(copy_drafts(w.data(), 0, many.data(), many.size()) == 0);
    std::printf("stop_and_drafts_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail != 0;
}
