// Mistral 5 chunk buffers. On the V100 the text server uses windows
// instead, so memory stays available to the resident experts.
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "basalt/core/file_reads.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

namespace basalt::kernels {
struct RouterArgs;
}

namespace basalt::models::mistral5 {

class Session;
struct Work;

/// The device buffers of a run of routed-expert products over up to max_pairs (row, slot) pairs.
struct ExpertBufs {
    void* sort_scr = nullptr;
    int32_t *bounds = nullptr, *tok = nullptr, *dst = nullptr, *exp = nullptr, *blk = nullptr;   // [n_expert + 1], [max_pairs] x 3, [n_expert + 1]
    void* xq_h = nullptr;   // MXFP8 planes of H [max_pairs][n_ff_exp]
    /// The MXFP8 hidden planes shared with the dense MLP and the mixer's projection.
    static size_t hidden_bytes(const Geometry& g, int rows);
};

/// The routed experts of `rows` rows' choices ids [rows][n_used] (a negative id: a pair another card computes, left out)
/// over the layer's blobs (device tables [n_expert] of the up and down matrices' addresses): the pairs sorted by expert,
/// the up product (W4A8) on the rows of xq_lat (MXFP8 planes of lat_rows latent rows, gathered by token) with the
/// squared ReLU into H's MXFP8 planes in its epilogue, the down product's FP32 rows to out [pair = row * n_used + slot]
/// [n_latent]. The buffers hold max_pairs pairs (rows * n_used at least) and size the products' grids.
void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st);

/// The parts of a prompt chunk that run on the window's kernels, kRows rows a call. In service: none; the MXFP8 products and
/// the MLPs take fp16 inputs on the tensor cores (dense16.hpp: closer to FP32 than either way below, and faster). Before that
/// they ran on the window's Q8_1 inputs (dense), as the tensor cores' E4M3 inputs (fp8) made those products' error several times a window's, and
/// moved the tokens after prompts over 900 tokens further from the reference (KL 0.0106 against 0.0088; 0.0088 with
/// dense here). BASALT_M5_CHUNK_WINDOW (a diagnostic) names the parts instead: a comma list of fp8, dense, experts (on Q8_1
/// inputs), bf16 (the BF16 products and the router, on FP32 inputs), attn (the attention's chunked merge), gdp (the
/// DeltaProduct's step-by-step scan), or all, or none (every part on the chunk's own kernels).
struct ChunkWindow {
    bool dense = false, experts = false, bf16 = false, attn = false, gdp = false, fp8 = false;
    static const ChunkWindow& get();
};

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static constexpr int kHomeChunk = 8192;   // the chunk held beside the tier and elastic KV (as DeepSeek/ERNIE hold 8192)
    static constexpr int kMinChunk = 512;
    static constexpr int kPassAhead = 4;      // the blocks of a pass the host launches ahead of the card (Session::prefill_step)

    explicit PromptPath(Mistral5Model& m);
    ~PromptPath();
    bool init(std::string& err);
    /// The device bytes it keeps for good (the rest is borrowed while prompts are read).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }
    /// The device bytes of the prompt path's work buffers for a chunk of `rows` rows, beside its margin.
    static uint64_t buffer_bytes(const Geometry& g, int64_t context, int rows);
    /// The free device bytes held for at least kHomeChunk rows' buffers and margin (wider chunks use extra room).
    static uint64_t reserve_bytes(const Geometry& g, int64_t context);

    /// Before a read of `rows` more rows: the tier lends the room, the buffers (for up to kMaxChunk of them) and the
    /// staging open and the experts' tables are written. Nothing when already begun with buffers that wide.
    /// On a memory shortage, restore the tier and set windows for the rest of this read.
    bool begin(cudaStream_t st, int rows, bool& windows, std::string& err);
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// A pass: up to pass_cap() chunks of chunk_rows() rows, each with its own streams and rows (use), run block by
    /// block, so every chunk of the pass reads each layer's staged experts and those off the card are copied in once a
    /// pass rather than once a chunk. 1 when no expert is off the card or there is no room beside the buffers.
    int pass_cap() const { return (int) pass_streams_.size(); }
    /// The most chunks of a read handed to the path at once, so at most that many rows (times kMaxChunk) to begin().
    int pass_limit() const;
    /// The work's streams and rows to chunk `s` of the pass.
    void use(int s);
    /// Keep each layer's staging after its experts run: every chunk of a pass but its last.
    void hold(bool h) { hold_ = h; }
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err);
    bool began() const { return began_; }
    /// The device bytes the open buffers and staging hold (0 when not begun): room the prompt already took.
    uint64_t held_bytes() const;
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// The mark of a pass's progress, i < kPassAhead.
    cudaEvent_t pass_event(int i) const { return pass_ev_[i]; }
    /// The first two MoE layers' staging copies, at a chunk's start.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores.
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][down.rows] = relu2(x . up^T) . down^T (the squared ReLU with the model's soft clamp): H goes from the up
    /// product's epilogue to MXFP8 planes, never to FP32 rows.
    void mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The router and the latent projection of the rows' normed inputs `x` [rows][n_embd]: x rounded to BF16 once for
    /// both products (lat [rows][n_latent] = x . lat_down^T); the router's scores from x's BF16 split hi + lo (two
    /// products, near-FP32), then its choice (ids, rw) as kernels::router_select makes it.
    void route(const float* x, int rows, const uint16_t* router, const float* bias, const basalt::kernels::RouterArgs& ra,
               const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st);
    /// A MoE layer's latent rows `lat` [rows][n_latent] rounded to its experts' MXFP8 input planes (lat_planes()).
    void latent(const float* lat, int rows, cudaStream_t st);
    const void* lat_planes() const { return xq_lat_; }
    /// The routed experts of MoE layer `l` on the planes latent() wrote: choices `ids` [rows][k] (expert_products) into
    /// `out` [rows * k][n_latent] (row r * k + slot); then the layer's staging is free for the layer two after it.
    void experts(int l, const int32_t* ids, int rows, float* out, cudaStream_t st);

private:
    void gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, bool accumulate,
                 cudaStream_t st);
    void plan_rows(int rows, cudaStream_t st);
    void dense(const Mx8& m, const void* x, int rows, void* y, bool half, cudaStream_t st);
    prefill::mxfp8::Product one(const Mx8& m, const void* act, int rows) const;
    void issue(int l);
    cudaError_t alloc_all();
    bool restore_tier(cudaStream_t st, std::string& err);
    void free_all();
    uint64_t work_bytes(int R) const;

    Mistral5Model& m_;
    std::unique_ptr<Work> w_;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    std::vector<void*> bufs_;
    bool began_ = false;
    int rows_ = 0;                      // the open buffers' rows
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    // the buffers of the products
    int32_t *bounds1_ = nullptr, *blk1_ = nullptr;   // {0, rows} and its GEMM blocks, for plan_rows_ rows
    int plan_rows_ = 0;
    void* xq_ = nullptr;                             // a product's input rows in fp16 (or its MXFP8 planes)
    void* dense_scr_ = nullptr;                      // a slice of its matrix in fp16
    void* blas_ = nullptr;
    std::unordered_map<const uint8_t*, int> shift_;  // dense16_shift of each matrix met
    uint16_t* xb_ = nullptr;                         // a BF16 product's input rows
    ExpertBufs eb_;
    void* xq_lat_ = nullptr;
    // the experts: [n_moe][n_expert] up and down matrix addresses; the staging of two layers' experts off the card
    const void** up_ptrs_ = nullptr;
    const void** dn_ptrs_ = nullptr;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;
    struct Staged {
        int k;
        const uint8_t* host;      // null: homed on a second card (gpu-mode peer), copied in through bounce_
        uint64_t bytes;
        const uint8_t* peer = nullptr;
        int card = -1, bk = -1;   // its second card (ExpertTier::peers) and slot in the bounce
        bool batch = false;       // `host` is page-locked memory: copied in with the layer's others in one batched call
        int fk = -1;              // a file home's place in its half of files_.host
        uint64_t off = 0;         // and its offset in the pack
    };
    // The file homes: read a layer at a time, one layer ahead, into page-locked memory, then copied in on a stream of
    // their own (on copy_ they would queue behind the next layer's RAM copies, which wait for this layer's products).
    // Held only while a prompt is read. Without it (no RAM to spare, no reader) issue() copies them from the mapped file.
    struct Files {
        std::unique_ptr<core::FileReads> reads;
        uint8_t* host = nullptr;    // [2][n] places of `stride` bytes; a blob lies at its file offset's remainder of 4096
        uint64_t stride = 0;
        int n = 0;
        int next = 0;               // the first layer whose read has not started
        int reading = -1;           // the layer being read
        int landed = -1;            // the last layer handed to the card
    } files_;
    cudaStream_t file_copy_ = nullptr;
    cudaEvent_t file_copied_[2] = {};
    cudaEvent_t pass_ev_[kPassAhead] = {};
    void open_files();
    void read_ahead();
    void land(int l);
    void copy_mapped(int l, cudaStream_t st);
    uint8_t* file_place(int b, const Staged& x) const {
        return files_.host + ((size_t) b * files_.n + x.fk) * files_.stride + x.off % 4096;
    }
    // A second card's homes have no RAM place: each crosses to page-locked memory on that card's own link, then to the
    // staging on the main card's, as the RAM tier's do (no peer access between the cards; cudaMemcpyPeer through the
    // host runs one leg after the other, slower). Pinned at init for two layers of the most homes a card holds.
    struct Bounce {
        std::vector<cudaStream_t> st;   // [card] on that card
        std::vector<cudaEvent_t> out;   // [card * 2 + layer parity] its copies out landed
        uint8_t* host = nullptr;        // [2][n] slots
        int n = 0;
    } bounce_;
    bool open_bounce(std::string& err);
    uint8_t* bounce_slot(int b, int j) const { return bounce_.host + ((size_t) b * bounce_.n + j) * m_.stage_slot(); }
    std::vector<std::vector<Staged>> ram_;           // [moe layer] the experts copied in, by staging slot
    // the pass: each chunk's streams [rows_][kStreams][E] and rows [2][rows_] (chunk 0's are the work's own)
    static constexpr int kMaxPass = 64;
    static constexpr int kPassChunks = 3;   // the chunks of a pass at most: a stop waits for the pass in hand
    std::vector<float*> pass_streams_;
    std::vector<int32_t*> pass_io_;
    bool hold_ = false;
    // the copies of one layer in one direction, queued by issue() as one batched call (flush_copies)
    std::vector<void*> batch_dst_;
    std::vector<const void*> batch_src_;
    std::vector<size_t> batch_len_;
    bool batch_ok_[3] = {true, true, true};          // [0 out to the bounce, 1 in to the staging, 2 card to card] the runtime took a batched copy
    std::vector<char> direct_;                       // [second card] its experts go card to card: each card reaches the other
    void flush_copies(cudaMemcpyKind kind, cudaStream_t st);
};

}  // namespace basalt::models::mistral5
