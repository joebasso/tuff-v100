// src/program/serve/draft_copy.hpp - the draft rows of a verify window, copied from a buffer of drafts (from Lapilli v0.16,
// f1f8dd8f).
//
// The buffers hold max_window() entries, but a quality gate's teacher-forced window (score=, ppl_t=) can be
// max_verify_window() rows: on Mistral 5 without a drafter, 16 rows against a buffer of 1. The gate writes its forced tokens
// over every row after the copy, so only the read past the buffer mattered.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::program::serve {

/// window[1 .. T) = src[0 .. T - 1), at most `src_n` of them: rows past the source keep what they held. Returns how many
/// rows it wrote.
inline int copy_drafts(int32_t* window, int T, const int32_t* src, size_t src_n) {
    const int n = T <= 1 ? 0 : (size_t) (T - 1) < src_n ? T - 1 : (int) src_n;
    for (int i = 1; i <= n; ++i) window[(size_t) i] = src[(size_t) i - 1];
    return n;
}

}  // namespace basalt::program::serve
