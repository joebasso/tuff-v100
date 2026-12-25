// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/dense16.hpp"
#include "basalt/kernels/strata.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"


#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <chrono>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {


constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kRamKept = 2560 * kMiB;   // RAM left free beside the file homes' buffers: the serving guard's 2,048 MiB and some
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// The latent rows as the chunk's experts read them.
size_t lat_bytes(const Geometry& g, int64_t rows) {
    return g.compact ? bk::compact_latent_bytes(rows, g.n_latent) : mx::act_bytes(rows, g.n_latent);
}

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    bk::dense16_close(blas_);
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_, file_copied_[0], file_copied_[1]})
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : pass_ev_)
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (file_copy_) cudaStreamDestroy(file_copy_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches, and the other way: its experts are copied card to card in one hop in
    // place of two through the bounce. Peer access is enabled here for each pair that allows it.
    direct_.assign(peers.size(), 0);
    const auto reach = [&](int from, int to) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
            cudaGetLastError();
            return false;
        }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        cudaGetLastError();
        cudaSetDevice(cur);
        return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
    };
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = reach(m_.device(), peers[c]->device()) && reach(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::init(std::string& err) {
    const char* why = "";
    blas_ = bk::dense16_open(&why);
    if (!blas_) {
        err = std::string("the prompt's dense products: ") + why;
        return false;
    }
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&file_copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_, &file_copied_[0], &file_copied_[1]})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    for (cudaEvent_t& e : pass_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's pass events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    return open_bounce(err);
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows) {
    const int64_t R = rows, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, context, nullptr, &sum);
    sum += (uint64_t) R * wide * 2 + bk::kDense16Scratch;
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += lat_bytes(g, R);
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += (uint64_t) R * g.n_embd * 2;
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context) {
    return buffer_bytes(g, context, kHomeChunk) + kMargin;
}

uint64_t PromptPath::work_bytes(int rows) const { return buffer_bytes(m_.geo(), m_.context(), rows); }

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xq_ = a((size_t) R * wide * 2);   // fp16 rows, or the MXFP8 planes, which are smaller
    dense_scr_ = a(bk::kDense16Scratch);
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4), eb_.exp = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    xq_lat_ = a(lat_bytes(g, R));
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    return cudaSuccess;
}

void PromptPath::free_all() {
    // a stopped read can leave one layer's file read and its copies out: they land before their memory goes
    if (files_.reads) {
        std::string e;
        files_.reads->wait(e);
    }
    if (file_copy_) cudaStreamSynchronize(file_copy_);
    if (files_.host) cudaFreeHost(files_.host);
    files_ = Files{};
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    pass_streams_.clear();
    pass_io_.clear();
    hold_ = false;
}

int PromptPath::pass_limit() const { return kPassChunks; }

void PromptPath::use(int s) {
    w_->streams = pass_streams_[(size_t) s];
    w_->io = pass_io_[(size_t) s];
}

// BASALT_M5_PROMPT_TRACE (a diagnostic, unset in service): where a chunked read's host time goes, one line a read. For
// the file homes that is the wait for a layer's read (or, from the mapped file, the copy calls, which block while the
// pages come in) and for the buffer half its read goes to.
namespace {
struct PromptTrace {
    const bool on = std::getenv("BASALT_M5_PROMPT_TRACE") != nullptr;
    double begin = 0, pinned = 0, file = 0, slowest = 0, room = 0;
    long long n_pinned = 0, n_file = 0, b_pinned = 0, b_file = 0;
    std::chrono::steady_clock::time_point began;
    static std::chrono::steady_clock::time_point now() { return std::chrono::steady_clock::now(); }
    static double ms(std::chrono::steady_clock::time_point a) { return std::chrono::duration<double, std::milli>(now() - a).count(); }
};
PromptTrace trace;
}  // namespace

const ChunkWindow& ChunkWindow::get() {
    static const ChunkWindow on = [] {
        ChunkWindow c;
        const char* v = std::getenv("BASALT_M5_CHUNK_WINDOW");
        if (!v) return c;
        std::stringstream list(v);
        for (std::string part; std::getline(list, part, ',');) {
            const bool all = part == "all";
            bool known = all || part == "none";
            const auto take = [&](const char* name, bool& flag) {
                if (all || part == name) flag = known = true;
            };
            take("dense", c.dense), take("experts", c.experts), take("bf16", c.bf16), take("attn", c.attn), take("gdp", c.gdp);
            if (part == "fp8") c.fp8 = known = true;
            if (!known) basalt::log::warn("basalt mistral5", "BASALT_M5_CHUNK_WINDOW: no part \"%s\"", part.c_str());
        }
        basalt::log::info("basalt mistral5", "prompt chunks on the window's kernels: dense %d, experts %d, bf16 %d, attn %d, gdp %d; dense on MXFP8 inputs %d",
                          c.dense, c.experts, c.bf16, c.attn, c.gdp, c.fp8);
        return c;
    }();
    return on;
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    const auto trace_t0 = PromptTrace::now();
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto fallback = [&] {
        free_all();
        if (!restore_tier(st, err)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    // the streams of the chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them)
    uint64_t extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (rows + rows_ - 1) / rows_) - 1) * rows_ * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        const uint64_t need = own + extra + 2 * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need);
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        const uint64_t need = tier->free_floor() + own + 2 * (uint64_t) most * slot;
        const uint64_t spare = free_b > need ? free_b - need : 0;
        pass = (int) std::min<uint64_t>({(uint64_t) kMaxPass, 1 + spare / (rows_ * pass_row_bytes(g)),
                                        (uint64_t) ((rows + rows_ - 1) / rows_)});
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    cudaError_t status = alloc_all();
    stage_n_ = most;
    if (status == cudaSuccess && most > 0) {
        const size_t bytes = 2 * (size_t) most * slot + 4096;   // zeroed past the last blob: the products read past it
        status = cudaMalloc((void**) &staging_, bytes);
        if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, bytes, copy_);
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) core::device_take(bufs_, (size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) core::device_take(bufs_, (size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (pass_cap() > 1)
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_);
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0, nf = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                const ExpertLayer& el = m_.pack().experts[(size_t) l];
                Staged x{k++, tier->host_blob(l, e), g.compact ? el.bytes[(size_t) e] : el.blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (x.host && !x.batch) x.fk = nf++, x.off = tier->file_offset(l, e);
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->peer_card_index(l), x.bk = nb++;
                }
                ram_[(size_t) l].push_back(x);
            }
            if (g.compact) {   // each matrix's address carries its codec
                const ExpertLayer& el = m_.pack().experts[(size_t) l];
                up[(size_t) l * NE + e] = dev + bk::strata_tag(el.up_type[(size_t) e]);
                dn[(size_t) l * NE + e] = dev + el.up_bytes[(size_t) e] + bk::strata_tag(el.down_type[(size_t) e]);
                continue;
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    open_files();
    if (staging_) {   // the staging's zeros land before the file homes do
        cudaEventRecord(copied_[0], copy_);
        cudaStreamWaitEvent(file_copy_, copied_[0], 0);
    }
    began_ = true;
    if (trace.on) {
        trace.begin = PromptTrace::ms(trace_t0);
        trace.pinned = trace.file = trace.slowest = trace.room = 0;
        trace.n_pinned = trace.n_file = trace.b_pinned = trace.b_file = 0;
        trace.began = PromptTrace::now();
    }
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    const auto t0 = PromptTrace::now();
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    cudaStreamSynchronize(file_copy_);
    const double sync = PromptTrace::ms(t0), read = trace.on ? PromptTrace::ms(trace.began) : 0;
    const auto t1 = PromptTrace::now();
    free_all();
    const bool ok = restore_tier(st, err);
    if (trace.on)
        basalt::log::info("basalt mistral5", "prompt trace: begin %.0f ms; read %.0f ms, in it the host in %lld pinned copies "
                          "(%lld MiB) %.0f ms, %lld file experts (%lld MiB) %.0f ms (slowest %.1f ms) and %.0f ms for their buffers, last sync %.0f ms; end %.0f ms",
                          trace.begin, read, trace.n_pinned, trace.b_pinned >> 20, trace.pinned, trace.n_file, trace.b_file >> 20,
                          trace.file, trace.slowest, trace.room, sync, PromptTrace::ms(t1));
    return ok;
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + (staging_ ? 2 * (uint64_t) stage_n_ * m_.stage_slot() + 4096 : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
    bool no_room = false;
    if (!tier->reclaim(err, true, &no_room)) {
        if (!no_room) return false;
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
        err.clear();
    }
    tier->grow();
    if (!m_.experts()->prompt_begin(st, err)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are all on one card; where it reaches the main card they go card to card (below)
    int card = -1;
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) {
            card = x.card;
            break;
        }
    const bool direct = card >= 0 && !direct_.empty() && direct_[(size_t) card];
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    if (card >= 0 && !direct) {
        cudaSetDevice(m_.tier()->peers()[(size_t) card]->device());
        cudaStreamWaitEvent(bounce_.st[(size_t) card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[(size_t) card]);
        cudaEventRecord(bounce_.out[(size_t) card * 2 + b], bounce_.st[(size_t) card]);
        cudaSetDevice(m_.device());
    }
    // the RAM homes in one call; the file homes come by land(), or from the mapped file here when there is no reader
    if (!files_.reads) copy_mapped(l, copy_);
    for (const Staged& x : ram_[(size_t) l]) {
        if (!x.batch) continue;
        batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    }
    if (trace.on)
        for (const size_t n : batch_len_) ++trace.n_pinned, trace.b_pinned += (long long) n;
    const auto t_pinned = PromptTrace::now();
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    if (trace.on) trace.pinned += PromptTrace::ms(t_pinned);
    if (direct) {   // one hop: the second card's memory into the staging, on the main card's copy stream
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToDevice, copy_);
    } else if (card >= 0) {
        cudaStreamWaitEvent(copy_, bounce_.out[(size_t) card * 2 + b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(bounce_slot(b, x.bk));
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(copied_[b], copy_);
}

// The file homes' reader and its two halves of page-locked memory, for a read that has any and a machine with the RAM.
void PromptPath::open_files() {
    int most = 0;
    for (const std::vector<Staged>& layer : ram_) {
        int n = 0;
        for (const Staged& x : layer) n += x.fk >= 0;
        most = std::max(most, n);
    }
    if (most == 0) return;
    files_.n = most;
    files_.stride = (m_.stage_slot() + 4095) / 4096 * 4096 + 4096;
    const uint64_t bytes = 2 * (uint64_t) most * files_.stride, free_b = platform::available_memory();
    std::string why;
    if (free_b < bytes + kRamKept) {
        why = "only " + std::to_string(free_b >> 20) + " MiB of RAM free";
    } else if (cudaHostAlloc((void**) &files_.host, bytes, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        files_.host = nullptr;
        why = "cannot pin " + std::to_string(bytes >> 20) + " MiB";
    } else {
        files_.reads = std::make_unique<core::FileReads>();
        const core::ExpertTier* tier = m_.tier();
        if (files_.reads->open(tier->pack_path(), tier->pack_fd(), why)) return;
    }
    files_.reads.reset();
    if (files_.host) cudaFreeHost(files_.host);
    files_ = Files{};
    basalt::log::warn("basalt mistral5", "the prompt copies its file experts from the mapped pack, slowly: %s", why.c_str());
}

// Starts the read of the next layer with file homes, once the one before was handed over. Its half of the buffer is free
// when the copies of the layer before in it have landed.
void PromptPath::read_ahead() {
    if (!files_.reads || files_.reading >= 0) return;
    const int NL = m_.geo().n_moe;
    std::vector<core::FileReads::Blob> blobs;
    for (; files_.next < NL && blobs.empty(); ++files_.next) {
        const int l = files_.next, b = l & 1;
        for (const Staged& x : ram_[(size_t) l])
            if (x.fk >= 0) blobs.push_back({x.off, x.bytes, file_place(b, x)});
        if (blobs.empty()) continue;
        const auto t0 = PromptTrace::now();
        cudaEventSynchronize(file_copied_[b]);
        if (trace.on) trace.room += PromptTrace::ms(t0);
        files_.reading = l;
    }
    if (!blobs.empty()) files_.reads->start(blobs);
}

// Layer `l`'s file homes to the staging, before its first products: the read is waited for, the copies are queued.
void PromptPath::land(int l) {
    if (!files_.reads || files_.landed == l) return;
    files_.landed = l;
    const std::vector<Staged>& layer = ram_[(size_t) l];
    if (std::none_of(layer.begin(), layer.end(), [](const Staged& x) { return x.fk >= 0; })) return;
    const int b = l & 1;
    const auto t0 = PromptTrace::now();
    std::string err = "its read was not started";
    const bool ok = files_.reading == l && files_.reads->wait(err);
    if (files_.reading == l) files_.reading = -1;
    if (trace.on) {
        const double t = PromptTrace::ms(t0);
        trace.file += t, trace.slowest = std::max(trace.slowest, t);
    }
    cudaStreamWaitEvent(file_copy_, done_[b], 0);
    if (ok) {
        for (const Staged& x : layer) {
            if (x.fk < 0) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * m_.stage_slot());
            batch_src_.push_back(file_place(b, x));
            batch_len_.push_back(x.bytes);
            if (trace.on) ++trace.n_file, trace.b_file += (long long) x.bytes;
        }
        flush_copies(cudaMemcpyHostToDevice, file_copy_);
    } else {
        basalt::log::warn("basalt mistral5", "layer %d's file experts come from the mapped pack: %s", l, err.c_str());
        copy_mapped(l, file_copy_);
    }
    cudaEventRecord(file_copied_[b], file_copy_);
}

// Layer `l`'s file homes from the mapped pack, a call each: the call blocks while the pages come in.
void PromptPath::copy_mapped(int l, cudaStream_t st) {
    for (const Staged& x : ram_[(size_t) l]) {
        if (x.fk < 0) continue;
        const auto t0 = PromptTrace::now();
        cudaMemcpyAsync(staging_ + ((size_t) (l & 1) * stage_n_ + x.k) * m_.stage_slot(), x.host, x.bytes, cudaMemcpyHostToDevice, st);
        if (!trace.on) continue;
        const double t = PromptTrace::ms(t0);
        trace.file += t, trace.slowest = std::max(trace.slowest, t);
        ++trace.n_file, trace.b_file += (long long) x.bytes;
    }
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    if (!staging_) return;
    cudaEventRecord(done_[0], st);   // the chunk before's last reads of the staging come first
    cudaEventRecord(done_[1], st);
    if (files_.reading >= 0) {   // a pass stopped half way left a read out
        std::string e;
        files_.reads->wait(e);
    }
    files_.next = 0, files_.reading = files_.landed = -1;
    read_ahead();
    for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue(l);
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

// y = x . m^T from fp16 rows x; y fp32, or fp16 with `half`.
void PromptPath::dense(const Mx8& m, const void* x, int rows, void* y, bool half, cudaStream_t st) {
    auto it = shift_.find(m.w);
    if (it == shift_.end()) it = shift_.emplace(m.w, bk::dense16_shift(m.w, m.rows, m.K, st)).first;
    if (!bk::dense16(blas_, m.w, m.rows, m.K, it->second, (const uint16_t*) x, rows, y, half, m.rows, dense_scr_, st))
        throw std::runtime_error("mistral5 prompt: cuBLAS refused a dense product");
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    if (!ChunkWindow::get().fp8) {
        bk::dense16_half(x, (uint16_t*) xq_, (size_t) rows * m.K, st);
        dense(m, xq_, rows, y, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, m.K, m.K, xq_, st);
    mx::Product p = one(m, xq_, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    if (!ChunkWindow::get().fp8) {   // H stays fp16 in the experts' hidden rows, which hold more than rows * n_ff of them
        bk::dense16_half(x, (uint16_t*) xq_, (size_t) rows * up.K, st);
        dense(up, xq_, rows, eb_.xq_h, true, st);
        bk::dense16_relu2((uint16_t*) eb_.xq_h, (size_t) rows * up.rows, m_.geo().clamp, st);
        dense(down, eb_.xq_h, rows, y, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, up.K, up.K, xq_, st);
    mx::Product u = one(up, xq_, rows);
    u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, rows, y, ld_y, false, st);
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    bk::f32_to_bf16_bulk(x, xb_, n, st);
    gemm_xb(lat_down, g.n_latent, E, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, false, st);
    bf16_lo(x, xb_, n, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, b.exp, st);
    mx::plan_blocks(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::latent(const float* lat, int rows, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    if (m_.geo().compact) {
        bk::compact_latent(lat, rows, LT, xq_lat_, st);
        return;
    }
    mx::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
}

void PromptPath::experts(int l, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (staging_) {
        land(l);
        cudaStreamWaitEvent(st, copied_[l & 1], 0);
        if (files_.reads) cudaStreamWaitEvent(st, file_copied_[l & 1], 0);
    }
    const auto* blobs = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
    if (g.compact) {   // in slices: the fp16 rows between the two matrices take twice the bytes the MXFP8 ones do
        const int k = g.n_used;
        const int most = std::max(1, (int) (ExpertBufs::hidden_bytes(g, rows_) / ((size_t) k * g.n_ff_exp * 2)));
        const int parts = (rows + most - 1) / most, slice = (rows + parts - 1) / parts;
        for (int r = 0; r < rows; r += slice) {
            bk::CompactProducts p;
            p.rows = std::min(slice, rows - r), p.row0 = r, p.k = k, p.n_expert = NE;
            bk::moe_sort(ids + (size_t) r * k, p.rows, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, eb_.exp, st);
            mx::plan_blocks(eb_.bounds, NE, eb_.blk, st);
            p.up = blobs, p.dn = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE);
            p.planes = xq_lat_, p.plane_rows = rows;
            p.bounds = eb_.bounds, p.blk = eb_.blk, p.tok = eb_.tok, p.dst = eb_.dst, p.exp = eb_.exp;
            p.blocks = mx::max_blocks((int64_t) p.rows * k, NE);
            p.lt = g.n_latent, p.ff = g.n_ff_exp, p.cap = g.clamp;
            p.h = eb_.xq_h, p.out = out + (size_t) r * k * g.n_latent;
            bk::compact_products(p, st);
        }
    } else if (ChunkWindow::get().experts) {
        bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
        bk::native_expert_gateless(L, g.clamp);
        const Work& w = *w_;
        const int k = g.n_used;
        for (int r = 0; r < rows; r += kRows) {
            const int n = std::min(kRows, rows - r), pairs = n * k;
            bk::native_quantize_q8_1(w.lat + (size_t) r * g.n_latent, w.exq, g.n_latent, n, st);
            bk::moe_plan(ids + (size_t) r * k, n, k, NE, blobs, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, st);
            bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, NE), pairs, w.exq,
                                      w.ex_scr, out + (size_t) r * k * g.n_latent, st);
        }
    } else {
        expert_products(g, eb_, blobs, reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), xq_lat_, rows, ids,
                        rows, (int64_t) rows * g.n_used, out, st);
    }
    if (staging_ && !hold_) {   // only the last chunk releases the layer's staging
        cudaEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
    if (staging_) read_ahead();
}

}  // namespace basalt::models::mistral5
