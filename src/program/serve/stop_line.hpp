// src/program/serve/stop_line.hpp - which request a STOP line is for (from Lapilli v0.16, c6e11ae2).
#pragma once

#include <string>

namespace basalt::program::serve {

/// `line`, as the input thread reads it, told to the STOP flag. A STOP sets it and goes no further (true). A request's line
/// (GEN, SGEN, BGEN and their kinds) clears it: a STOP read before it was for an earlier request, one read after it is for
/// this one, even while the command thread is still busy after the one before and has not begun it. The server sends a
/// request's line only after the DONE of the one it stopped, so no STOP still wanted is cleared.
template <class Flag>
bool takes_stop(const std::string& line, Flag& stop) {
    if (line == "STOP") {
        stop = true;
        return true;
    }
    const size_t at = !line.empty() && (line[0] == 'S' || line[0] == 'B') ? 1 : 0;
    if (line.compare(at, 3, "GEN") == 0) stop = false;
    return false;
}

}  // namespace basalt::program::serve
