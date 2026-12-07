#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gguf.hpp"
#include "repack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace qwen4;

// ============================================================================
// Constants & Packed Cache Layout
// ============================================================================
static constexpr uint32_t Q4PACK_MAGIC   = 0x51344D34u; // "Q4M4"
static constexpr uint32_t Q4PACK_VERSION = 4u;          // v4: fixed hc_up Affine Q4_1 scale stride
static constexpr size_t   PAGE_ALIGN     = 16384u;      // Apple Silicon VM page size

static inline size_t align_up(size_t x, size_t a) {
    return (x + a - 1) & ~(a - 1);
}

enum QuantMode : uint32_t {
    QUANT_Q8A     = 0, // All linear weights Q8A (lossless Q8_0 reference)
    QUANT_Q4A_LM8 = 1, // Backbone Q4A, LM head Q8A
    QUANT_Q4A     = 2, // All linear weights including LM head Q4A
};

struct BufSlice {
    uint32_t buf_idx = 0;  // index into engine->weight_bufs
    uint64_t q_off   = 0;  // byte offset of quantized weights (or F32 weights)
    uint64_t s_off   = 0;  // byte offset of fp16 scales (0 if F32)
    uint32_t fmt     = 0;  // PackFormat (0 = Q8A, 1 = Q4A)
    uint32_t N       = 0;
    uint32_t K       = 0;
};

struct LayerWeights {
    bool is_recr = true; // true = DeltaNet, false = QSA
    bool is_ple  = false;
    int  recr_idx = -1;  // 0..29
    int  qsa_idx  = -1;  // 0..9

    // Hyper-Connections (attention + ffn)
    BufSlice hc_attn_norm;        // F32 [8192]
    BufSlice hc_attn_down_inject; // [8192 -> 260]
    BufSlice hc_attn_up;          // [256 -> 8192]
    BufSlice hc_ffn_norm;         // F32 [8192]
    BufSlice hc_ffn_down_inject;  // [8192 -> 260]
    BufSlice hc_ffn_up;           // [256 -> 8192]

    // Layer-1 PLE Engram
    BufSlice ple_kv;              // merged [2048 -> 10240] (key:8192 + val:2048)
    BufSlice ple_norm_key;        // F32 [8192]
    BufSlice ple_norm_query;      // F32 [8192]
    BufSlice ple_norm_conv;       // F32 [8192]
    BufSlice ple_conv1d;          // F32 [8192, 4]

    // DeltaNet (is_recr == true)
    BufSlice dn_qkvz_ba;          // merged [2048 -> 12352] (qkvz:12288 + ba:64)
    BufSlice dn_conv1d;           // F32 [8192, 4]
    BufSlice dn_ssm_a;            // F32 [32]
    BufSlice dn_ssm_dt;           // F32 [32]
    BufSlice dn_ssm_norm;         // F32 [128]
    BufSlice dn_ssm_out;          // [4096 -> 2048]

    // QSA (is_recr == false)
    BufSlice qsa_qkv_idx;         // merged [2048 -> 9856] (q:8192, k:512, v:512, iq:512, ik:128)
    BufSlice qsa_q_norm;          // F32 [256]
    BufSlice qsa_k_norm;          // F32 [256]
    BufSlice qsa_iq_norm;         // F32 [128]
    BufSlice qsa_ik_norm;         // F32 [128]
    BufSlice qsa_out;             // [4096 -> 2048]

    // MoE + Shared Expert
    BufSlice ffn_router;          // F32 [256, 2048]
    BufSlice ffn_shgate;          // F32 [2048]
    BufSlice ffn_gate_exps;       // [256 * 512, 2048]
    BufSlice ffn_up_exps;         // [256 * 512, 2048]
    BufSlice ffn_down_exps;       // [256 * 2048, 512]
    BufSlice ffn_gate_shexp;      // [512, 2048]
    BufSlice ffn_up_shexp;        // [512, 2048]
    BufSlice ffn_down_shexp;      // [2048, 512]
};

// Serialized cache header (exact binary layout)
struct PackRegionInfo {
    uint64_t file_offset;
    uint64_t byte_size;
};

struct PackHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t quant_mode;
    uint32_t n_layers;
    uint32_t n_regions;
    uint32_t _pad;
    PackRegionInfo regions[8];
    BufSlice out_hc_norm;
    BufSlice out_hc_down;
    BufSlice out_hc_up;
    BufSlice lm_head;
    LayerWeights layers[40];
};

// Mirror of Metal struct QSAPrepParams / QSAAttnParams
struct QSAPrepParams {
    uint32_t pos;
    int32_t  pos_t;
    int32_t  pos_h;
    int32_t  pos_w;
    int32_t  pool_pos_t;
    int32_t  pool_pos_h;
    int32_t  pool_pos_w;
    uint32_t max_seq;
};

struct QSAAttnParams {
    uint32_t seq_len;
    uint32_t max_seq;
    uint32_t use_sparse;
    uint32_t n_pool;
};

// ============================================================================
// Pack Builder (multi-threaded GGUF -> page-aligned cache file on disk)
// Regions:
//   0: dense + F32 norms/routers + PLE + shared experts (~2.1-3.8 GB)
//   1: lm_head (~280-540 MB)
//   2..5: MoE routed experts in 4 chunks of 10 layers each (~4.2-8.2 GB each)
// ============================================================================
struct RegionBuilder {
    uint32_t idx = 0;
    size_t   cursor = 0;

    size_t alloc(size_t bytes, size_t align = 256) {
        cursor = align_up(cursor, align);
        size_t off = cursor;
        cursor += bytes;
        return off;
    }
};

static size_t packed_q_bytes(uint64_t N, uint64_t K, PackFormat fmt) {
    return (fmt == PACK_Q8A) ? (size_t)(N * K) : (size_t)(N * (K / 2));
}

static size_t packed_s_bytes(uint64_t N, uint64_t K, PackFormat fmt) {
    size_t per_g = (fmt == PACK_Q8A) ? sizeof(uint16_t) : (2 * sizeof(uint16_t));
    return (size_t)(N * (K / 32) * per_g);
}

static BufSlice plan_f32(RegionBuilder& rb, uint32_t n_elems) {
    BufSlice s;
    s.buf_idx = rb.idx;
    s.q_off   = rb.alloc((size_t)n_elems * sizeof(float), 256);
    s.s_off   = 0;
    s.fmt     = 0;
    s.N       = n_elems;
    s.K       = 1;
    return s;
}

static BufSlice plan_f16(RegionBuilder& rb, uint32_t n_elems) {
    BufSlice s;
    s.buf_idx = rb.idx;
    s.q_off   = rb.alloc((size_t)n_elems * sizeof(uint16_t), 256);
    s.s_off   = 0;
    s.fmt     = 0;
    s.N       = n_elems;
    s.K       = 1;
    return s;
}

static BufSlice plan_mat(RegionBuilder& rb, uint32_t N, uint32_t K, PackFormat fmt) {
    BufSlice s;
    s.buf_idx = rb.idx;
    s.q_off   = rb.alloc(packed_q_bytes(N, K, fmt), 256);
    s.s_off   = rb.alloc(packed_s_bytes(N, K, fmt), 256);
    s.fmt     = (uint32_t)fmt;
    s.N       = N;
    s.K       = K;
    return s;
}

static std::string default_cache_path(const std::string& gguf_path, QuantMode qmode) {
    const char* qstr = (qmode == QUANT_Q8A) ? "q8a" : (qmode == QUANT_Q4A_LM8 ? "q4a_lm8" : "q4a");
    // Place in ./models/ relative to CWD (or /tmp if not writable)
    std::string dir = "models";
    mkdir(dir.c_str(), 0755);
    return dir + "/qwen4_35b_" + qstr + ".q4pack";
}

static void build_pack_cache(
        const GGUFModel& gguf,
        QuantMode qmode,
        const std::string& cache_path) {
    auto t0 = std::chrono::steady_clock::now();
    const PackFormat bb_fmt = (qmode == QUANT_Q8A) ? PACK_Q8A : PACK_Q4A;
    const PackFormat lm_fmt = (qmode == QUANT_Q4A) ? PACK_Q4A : PACK_Q8A;

    fprintf(stderr, "[pack] Building %s (backbone=%s, lm_head=%s)...\n",
            cache_path.c_str(),
            bb_fmt == PACK_Q8A ? "Q8A" : "Q4A",
            lm_fmt == PACK_Q8A ? "Q8A" : "Q4A");

    PackHeader hdr{};
    hdr.magic      = Q4PACK_MAGIC;
    hdr.version    = Q4PACK_VERSION;
    hdr.quant_mode = (uint32_t)qmode;
    hdr.n_layers   = 40;
    hdr.n_regions  = 6;

    RegionBuilder rb[6];
    for (uint32_t i = 0; i < 6; ++i) rb[i].idx = i;

    // Plan all 40 layers
    int recr_cnt = 0, qsa_cnt = 0;
    for (int il = 0; il < 40; ++il) {
        LayerWeights& L = hdr.layers[il];
        L.is_recr = (il % 4 != 3);
        L.is_ple  = (il == 1);
        if (L.is_recr) L.recr_idx = recr_cnt++;
        else           L.qsa_idx  = qsa_cnt++;

        // HC
        L.hc_attn_norm        = plan_f32(rb[0], 8192);
        L.hc_attn_down_inject = plan_mat(rb[0], 260, 8192, bb_fmt);
        L.hc_attn_up          = plan_mat(rb[0], 8192, 256, bb_fmt);
        L.hc_ffn_norm         = plan_f32(rb[0], 8192);
        L.hc_ffn_down_inject  = plan_mat(rb[0], 260, 8192, bb_fmt);
        L.hc_ffn_up           = plan_mat(rb[0], 8192, 256, bb_fmt);

        // PLE (layer 1)
        if (L.is_ple) {
            L.ple_kv         = plan_mat(rb[0], 10240, 2048, bb_fmt);
            L.ple_norm_key   = plan_f32(rb[0], 8192);
            L.ple_norm_query = plan_f32(rb[0], 8192);
            L.ple_norm_conv  = plan_f32(rb[0], 8192);
            L.ple_conv1d     = plan_f32(rb[0], 8192 * 4);
        }

        // Attention / DeltaNet
        if (L.is_recr) {
            L.dn_qkvz_ba  = plan_mat(rb[0], 12352, 2048, bb_fmt);
            L.dn_conv1d   = plan_f32(rb[0], 8192 * 4);
            L.dn_ssm_a    = plan_f32(rb[0], 32);
            L.dn_ssm_dt   = plan_f32(rb[0], 32);
            L.dn_ssm_norm = plan_f32(rb[0], 128);
            L.dn_ssm_out  = plan_mat(rb[0], 2048, 4096, bb_fmt);
        } else {
            L.qsa_qkv_idx = plan_mat(rb[0], 9856, 2048, bb_fmt);
            L.qsa_q_norm  = plan_f32(rb[0], 256);
            L.qsa_k_norm  = plan_f32(rb[0], 256);
            L.qsa_iq_norm = plan_f32(rb[0], 128);
            L.qsa_ik_norm = plan_f32(rb[0], 128);
            L.qsa_out     = plan_mat(rb[0], 2048, 4096, bb_fmt);
        }

        // MoE router (FP16!) + shared expert in region 0
        L.ffn_router     = plan_f16(rb[0], 256 * 2048);
        L.ffn_shgate     = plan_f16(rb[0], 2048);
        L.ffn_gate_shexp = plan_mat(rb[0], 512, 2048, bb_fmt);
        L.ffn_up_shexp   = plan_mat(rb[0], 512, 2048, bb_fmt);
        L.ffn_down_shexp = plan_mat(rb[0], 2048, 512, bb_fmt);

        // Routed experts split across regions 2..5 (10 layers per region)
        RegionBuilder& mrb = rb[2 + (il / 10)];
        L.ffn_gate_exps = plan_mat(mrb, 256 * 512, 2048, bb_fmt);
        L.ffn_up_exps   = plan_mat(mrb, 256 * 512, 2048, bb_fmt);
        L.ffn_down_exps = plan_mat(mrb, 256 * 2048, 512, bb_fmt);
    }

    // Final HC head mix & LM head
    hdr.out_hc_norm = plan_f32(rb[0], 8192);
    hdr.out_hc_down = plan_mat(rb[0], 256, 8192, bb_fmt);
    hdr.out_hc_up   = plan_mat(rb[0], 8192, 256, bb_fmt);
    hdr.lm_head     = plan_mat(rb[1], 248320, 2048, lm_fmt);

    // Compute page-aligned file offsets for all 6 regions
    size_t file_off = align_up(sizeof(PackHeader), PAGE_ALIGN);
    for (uint32_t i = 0; i < 6; ++i) {
        size_t sz = align_up(rb[i].cursor, PAGE_ALIGN);
        hdr.regions[i].file_offset = file_off;
        hdr.regions[i].byte_size   = sz;
        file_off += sz;
    }
    const size_t total_file_bytes = file_off;
    fprintf(stderr, "[pack] Total packed cache size: %.2f GB across 6 page-aligned regions\n",
            (double)total_file_bytes / 1e9);

    // Create temp file, ftruncate, mmap read-write, populate directly!
    std::string tmp_path = cache_path + ".tmp";
    int fd = open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("Cannot create pack cache: " + tmp_path);
    if (ftruncate(fd, (off_t)total_file_bytes) != 0) {
        close(fd);
        throw std::runtime_error("ftruncate failed for pack cache");
    }
    uint8_t* base = (uint8_t*)mmap(nullptr, total_file_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap RW failed for pack cache");
    }

    auto reg_ptr = [&](uint32_t ridx) -> uint8_t* {
        return base + hdr.regions[ridx].file_offset;
    };

    auto write_f32 = [&](const BufSlice& s, const std::string& tname) {
        const GGUFTensorInfo& t = gguf.get_tensor(tname);
        auto v = dequantize_tensor_f32(t, gguf.tensor_ptr(tname));
        if (v.size() != s.N) {
            throw std::runtime_error("Size mismatch for " + tname + ": got " +
                                     std::to_string(v.size()) + " expected " + std::to_string(s.N));
        }
        std::memcpy(reg_ptr(s.buf_idx) + s.q_off, v.data(), v.size() * sizeof(float));
    };

    auto write_f16 = [&](const BufSlice& s, const std::string& tname) {
        const GGUFTensorInfo& t = gguf.get_tensor(tname);
        auto v = dequantize_tensor_f16(t, gguf.tensor_ptr(tname));
        if (v.size() != s.N) {
            throw std::runtime_error("F16 size mismatch for " + tname);
        }
        std::memcpy(reg_ptr(s.buf_idx) + s.q_off, v.data(), v.size() * sizeof(uint16_t));
    };

    auto write_hc_up = [&](const BufSlice& s, const std::string& tname) {
        const GGUFTensorInfo& t = gguf.get_tensor(tname);
        uint8_t*  q_dst = reg_ptr(s.buf_idx) + s.q_off;
        uint16_t* s_dst = (uint16_t*)(reg_ptr(s.buf_idx) + s.s_off);
        repack_hc_up_interleaved_mt(t, gguf.tensor_ptr(tname), (PackFormat)s.fmt, q_dst, s_dst);
    };

    auto write_mat = [&](const BufSlice& s, const std::string& tname) {
        const GGUFTensorInfo& t = gguf.get_tensor(tname);
        uint8_t*  q_dst = reg_ptr(s.buf_idx) + s.q_off;
        uint16_t* s_dst = (uint16_t*)(reg_ptr(s.buf_idx) + s.s_off);
        repack_tensor_mt(t, gguf.tensor_ptr(tname), (PackFormat)s.fmt, q_dst, s_dst);
    };

    auto write_concat_mats = [&](const BufSlice& s, const std::vector<std::string>& names) {
        uint8_t*  q_cur = reg_ptr(s.buf_idx) + s.q_off;
        uint16_t* s_cur = (uint16_t*)(reg_ptr(s.buf_idx) + s.s_off);
        const PackFormat fmt = (PackFormat)s.fmt;
        for (const auto& tname : names) {
            const GGUFTensorInfo& t = gguf.get_tensor(tname);
            uint64_t K = t.ne[0];
            uint64_t N = 1;
            for (uint32_t d = 1; d < t.n_dims; ++d) N *= t.ne[d];
            repack_tensor_mt(t, gguf.tensor_ptr(tname), fmt, q_cur, s_cur);
            q_cur += packed_q_bytes(N, K, fmt);
            s_cur += (fmt == PACK_Q8A) ? (N * (K / 32)) : (2 * N * (K / 32));
        }
    };

    for (int il = 0; il < 40; ++il) {
        if (il % 10 == 0) {
            fprintf(stderr, "[pack] Repacking layers %d..%d...\n", il, il + 9);
        }
        const LayerWeights& L = hdr.layers[il];
        std::string p = "blk." + std::to_string(il) + ".";

        write_f32(L.hc_attn_norm,        p + "hc_attn_norm.weight");
        write_mat(L.hc_attn_down_inject, p + "hc_attn_down_inject.weight");
        write_hc_up(L.hc_attn_up,        p + "hc_attn_up.weight");
        write_f32(L.hc_ffn_norm,         p + "hc_ffn_norm.weight");
        write_mat(L.hc_ffn_down_inject,  p + "hc_ffn_down_inject.weight");
        write_hc_up(L.hc_ffn_up,         p + "hc_ffn_up.weight");

        if (L.is_ple) {
            write_concat_mats(L.ple_kv, {p + "ple_key.weight", p + "ple_value.weight"});
            write_f32(L.ple_norm_key,   p + "ple_norm_key.weight");
            write_f32(L.ple_norm_query, p + "ple_norm_query.weight");
            write_f32(L.ple_norm_conv,  p + "ple_norm_conv.weight");
            write_f32(L.ple_conv1d,     p + "ple_conv1d.weight");
        }

        if (L.is_recr) {
            write_concat_mats(L.dn_qkvz_ba, {p + "attn_qkv_gate.weight", p + "ssm_beta_alpha.weight"});
            write_f32(L.dn_conv1d,   p + "ssm_conv1d.weight");
            write_f32(L.dn_ssm_a,    p + "ssm_a");
            write_f32(L.dn_ssm_dt,   p + "ssm_dt.bias");
            write_f32(L.dn_ssm_norm, p + "ssm_norm.weight");
            write_mat(L.dn_ssm_out,  p + "ssm_out.weight");
        } else {
            write_concat_mats(L.qsa_qkv_idx, {
                p + "attn_q.weight",
                p + "attn_k.weight",
                p + "attn_v.weight",
                p + "indexer.q_proj.weight",
                p + "indexer.k_proj.weight"
            });
            write_f32(L.qsa_q_norm,  p + "attn_q_norm.weight");
            write_f32(L.qsa_k_norm,  p + "attn_k_norm.weight");
            write_f32(L.qsa_iq_norm, p + "indexer.q_norm.weight");
            write_f32(L.qsa_ik_norm, p + "indexer.k_norm.weight");
            write_mat(L.qsa_out,     p + "attn_output.weight");
        }

        write_f16(L.ffn_router,     p + "ffn_gate_inp.weight");
        write_f16(L.ffn_shgate,     p + "ffn_gate_inp_shexp.weight");
        write_mat(L.ffn_gate_shexp, p + "ffn_gate_shexp.weight");
        write_mat(L.ffn_up_shexp,   p + "ffn_up_shexp.weight");
        write_mat(L.ffn_down_shexp, p + "ffn_down_shexp.weight");

        write_mat(L.ffn_gate_exps,  p + "ffn_gate_exps.weight");
        write_mat(L.ffn_up_exps,    p + "ffn_up_exps.weight");
        write_mat(L.ffn_down_exps,  p + "ffn_down_exps.weight");
    }

    fprintf(stderr, "[pack] Repacking final HC head + LM head...\n");
    write_f32(hdr.out_hc_norm, "output_hc_norm.weight");
    write_mat(hdr.out_hc_down, "output_hc_down.weight");
    write_hc_up(hdr.out_hc_up, "output_hc_up.weight");
    write_mat(hdr.lm_head,     "output.weight");

    // Write header last (atomic commit via rename)
    std::memcpy(base, &hdr, sizeof(PackHeader));
    msync(base, total_file_bytes, MS_SYNC);
    munmap(base, total_file_bytes);
    close(fd);

    if (rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
        throw std::runtime_error("Failed to rename pack cache to " + cache_path);
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[pack] Done in %.2fs -> %s\n", sec, cache_path.c_str());
}

// ============================================================================
// Qwen4 Metal 4 Engine Class
// ============================================================================
struct Qwen4Engine {
    static constexpr uint32_t D         = 2048;
    static constexpr uint32_t HC        = 4;
    static constexpr uint32_t HC_DIM    = 8192;
    static constexpr uint32_t N_LAYERS  = 40;
    static constexpr uint32_t N_RECR    = 30;
    static constexpr uint32_t N_QSA     = 10;
    static constexpr uint32_t VOCAB     = 248320;
    static constexpr uint32_t PLE_HEADS = 16;
    static constexpr uint32_t PLE_HDIM  = 128;

    uint32_t max_seq = 8192;
    QuantMode quant_mode = QUANT_Q8A;

    // GGUF (kept mmap'd for zero-RAM CPU IQ4_NL embedding + Shard 2 PLE lookup!)
    GGUFModel gguf;
    const GGUFTensorInfo* tok_embd_tensor = nullptr;
    const void* tok_embd_ptr = nullptr;
    const GGUFTensorInfo* ple_embd_tensor = nullptr;
    const void* ple_embd_ptr = nullptr;

    // PLE metadata from GGUF
    uint32_t ple_eos_tok = 248044;
    uint32_t ple_img_tok = 248056;
    std::vector<uint64_t> ple_mults;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocabs;
    std::vector<int32_t>  tok_history; // token history for PLE n-gram hashing
    std::vector<int32_t>  pos_t_hist, pos_h_hist, pos_w_hist;

    // Packed weights mmap + Metal buffers
    int pack_fd = -1;
    void* pack_map = nullptr;
    size_t pack_size = 0;
    PackHeader hdr{};

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLBuffer> weight_bufs[6] = {};

    // Compute Pipelines
    id<MTLComputePipelineState> pso_init_res_hc = nil;
    id<MTLComputePipelineState> pso_hc_rms_norm = nil;
    id<MTLComputePipelineState> pso_hc_down[2] = {};
    id<MTLComputePipelineState> pso_hc_up_mix[2] = {};
    id<MTLComputePipelineState> pso_gemv[2] = {};
    id<MTLComputePipelineState> pso_gemv_hc_combine[2] = {};
    id<MTLComputePipelineState> pso_ple_gate_conv_add = nil;
    id<MTLComputePipelineState> pso_dn_conv_l2 = nil;
    id<MTLComputePipelineState> pso_dn_ssm_norm_gate = nil;
    id<MTLComputePipelineState> pso_qsa_prep = nil;
    id<MTLComputePipelineState> pso_qsa_idx_score = nil;
    id<MTLComputePipelineState> pso_qsa_idx_topk = nil;
    id<MTLComputePipelineState> pso_qsa_attn = nil;
    id<MTLComputePipelineState> pso_moe_router_logits = nil;
    id<MTLComputePipelineState> pso_moe_router_topk = nil;
    id<MTLComputePipelineState> pso_moe_gate_up[2] = {};
    id<MTLComputePipelineState> pso_moe_down_hc[2] = {};
    id<MTLComputePipelineState> pso_argmax1 = nil;
    id<MTLComputePipelineState> pso_argmax2 = nil;

    // Scratch Activation Buffers (StorageModeShared for zero-copy CPU/GPU handoff)
    id<MTLBuffer> buf_tok_emb = nil;     // [2048] F32
    id<MTLBuffer> buf_ple_emb = nil;     // [2048] F32
    id<MTLBuffer> buf_ple_kv  = nil;     // [10240] F32
    id<MTLBuffer> buf_res_hc  = nil;     // [8192] F32
    id<MTLBuffer> buf_xn      = nil;     // [8192] F32
    id<MTLBuffer> buf_lo_inj  = nil;     // [260] F32 (0..255 lo, 256..259 inject)
    id<MTLBuffer> buf_mixed   = nil;     // [2048] F32
    id<MTLBuffer> buf_qkvz_ba = nil;     // [12352] F32 (also reused for qsa_qkv_idx[9856])
    id<MTLBuffer> buf_qkv_conv= nil;     // [8192] F32
    id<MTLBuffer> buf_attn_out= nil;     // [4096] F32
    id<MTLBuffer> buf_qsa_q   = nil;     // [4096] F32
    id<MTLBuffer> buf_qsa_gate= nil;     // [4096] F32
    id<MTLBuffer> buf_qsa_iq  = nil;     // [512] F32
    id<MTLBuffer> buf_qsa_sc  = nil;     // [max_seq/4] F32
    id<MTLBuffer> buf_qsa_sel = nil;     // [512] U32
    id<MTLBuffer> buf_r_logits= nil;     // [257] F32
    id<MTLBuffer> buf_top_ids = nil;     // [8] U32
    id<MTLBuffer> buf_top_wts = nil;     // [9] F32
    id<MTLBuffer> buf_moe_mid = nil;     // [9 * 512] F32
    id<MTLBuffer> buf_logits  = nil;     // [248320] F32
    id<MTLBuffer> buf_am_val  = nil;     // [256] F32
    id<MTLBuffer> buf_am_idx  = nil;     // [256] U32
    id<MTLBuffer> buf_am_out  = nil;     // [1] U32

    // Persistent Recurrent & KV State Buffers (reset per sequence)
    id<MTLBuffer> buf_ple_conv_hist = nil;         // [9 * 8192] F32
    id<MTLBuffer> buf_dn_conv_hist[N_RECR] = {};   // [3 * 8192] F32 per DeltaNet layer
    id<MTLBuffer> buf_dn_ssm_state[N_RECR] = {};   // [32 * 128 * 128] F32 = 2 MB per layer (60 MB total!)
    id<MTLBuffer> buf_qsa_k_cache[N_QSA]  = {};    // [2 * max_seq * 256] F16
    id<MTLBuffer> buf_qsa_v_cache[N_QSA]  = {};    // [2 * max_seq * 256] F16
    id<MTLBuffer> buf_qsa_ik_raw[N_QSA]   = {};    // [max_seq * 128] F16
    id<MTLBuffer> buf_qsa_ik_pool[N_QSA]  = {};    // [(max_seq/4) * 128] F16

    id<MTLComputePipelineState> make_pso(const char* name) {
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            throw std::runtime_error(std::string("PSO failed for ") + name + ": " +
                                     [[err localizedDescription] UTF8String]);
        }
        return pso;
    }

    void init(const std::string& gguf_path, QuantMode qmode, uint32_t max_ctx, const std::string& metal_src_path) {
        quant_mode = qmode;
        max_seq = std::max<uint32_t>(2048, align_up(max_ctx, 4));

        // 1. Load multi-shard GGUF metadata + mmap shards
        gguf.open(gguf_path);
        tok_embd_tensor = &gguf.get_tensor("token_embd.weight");
        tok_embd_ptr    = gguf.tensor_ptr("token_embd.weight");
        ple_embd_tensor = &gguf.get_tensor("per_layer_token_embd.weight");
        ple_embd_ptr    = gguf.tensor_ptr("per_layer_token_embd.weight");

        ple_eos_tok = (uint32_t)gguf.get_i64("qwen4exp.ple.eos_token_id", 248044);
        ple_img_tok = (uint32_t)gguf.get_i64("qwen4exp.ple.image_token_id", 248056);
        ple_mults        = gguf.kv.at("qwen4exp.ple.layer_multipliers").arr_u;
        ple_head_offsets = gguf.kv.at("qwen4exp.ple.head_offsets").arr_u;
        ple_head_vocabs  = gguf.kv.at("qwen4exp.ple.head_vocab_sizes").arr_u;
        if (ple_mults.size() < 3 || ple_head_offsets.size() != PLE_HEADS || ple_head_vocabs.size() != PLE_HEADS) {
            throw std::runtime_error("Invalid PLE metadata arrays in GGUF");
        }

        // 2. Check / build packed cache
        std::string cache_path = default_cache_path(gguf_path, qmode);
        struct stat st{};
        bool need_build = true;
        if (stat(cache_path.c_str(), &st) == 0 && (size_t)st.st_size > sizeof(PackHeader)) {
            int tfd = open(cache_path.c_str(), O_RDONLY);
            if (tfd >= 0) {
                PackHeader check{};
                if (read(tfd, &check, sizeof(PackHeader)) == (ssize_t)sizeof(PackHeader) &&
                    check.magic == Q4PACK_MAGIC &&
                    check.version == Q4PACK_VERSION &&
                    check.quant_mode == (uint32_t)qmode) {
                    need_build = false;
                }
                close(tfd);
            }
        }
        if (need_build) {
            build_pack_cache(gguf, qmode, cache_path);
        }

        // 3. Mmap packed cache read-only & wrap each page-aligned region as zero-copy MTLBuffer
        pack_fd = open(cache_path.c_str(), O_RDONLY);
        if (pack_fd < 0) throw std::runtime_error("Cannot open pack cache: " + cache_path);
        fstat(pack_fd, &st);
        pack_size = (size_t)st.st_size;
        pack_map = mmap(nullptr, pack_size, PROT_READ, MAP_PRIVATE, pack_fd, 0);
        if (pack_map == MAP_FAILED) throw std::runtime_error("mmap RO failed for pack cache");
        madvise(pack_map, pack_size, MADV_WILLNEED);
        std::memcpy(&hdr, pack_map, sizeof(PackHeader));

        device = MTLCreateSystemDefaultDevice();
        if (!device) throw std::runtime_error("No Metal device found");
        queue = [device newCommandQueue];

        for (uint32_t i = 0; i < hdr.n_regions; ++i) {
            void* ptr = (uint8_t*)pack_map + hdr.regions[i].file_offset;
            size_t sz = (size_t)hdr.regions[i].byte_size;
            weight_bufs[i] = [device newBufferWithBytesNoCopy:ptr
                                                       length:sz
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
            if (!weight_bufs[i]) {
                throw std::runtime_error("newBufferWithBytesNoCopy failed for region " + std::to_string(i));
            }
        }

        // 4. Compile Metal shader source (fast runtime compile with Metal 3.2/4.0 optimizations)
        std::ifstream mf(metal_src_path);
        if (!mf) throw std::runtime_error("Cannot open Metal shader: " + metal_src_path);
        std::stringstream mss;
        mss << mf.rdbuf();
        NSString* src = [NSString stringWithUTF8String:mss.str().c_str()];

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            throw std::runtime_error(std::string("Metal compile error: ") +
                                     [[err localizedDescription] UTF8String]);
        }

        pso_init_res_hc       = make_pso("init_res_hc_kernel");
        pso_hc_rms_norm       = make_pso("hc_rms_norm_kernel");
        pso_hc_down[0]        = make_pso("gemv_q8a_hc_down_inject");
        pso_hc_down[1]        = make_pso("gemv_q4a_hc_down_inject");
        pso_hc_up_mix[0]      = make_pso("gemv_q8a_hc_up_mix");
        pso_hc_up_mix[1]      = make_pso("gemv_q4a_hc_up_mix");
        pso_gemv[0]           = make_pso("gemv_q8a_f32");
        pso_gemv[1]           = make_pso("gemv_q4a_f32");
        pso_gemv_hc_combine[0]= make_pso("gemv_q8a_hc_combine");
        pso_gemv_hc_combine[1]= make_pso("gemv_q4a_hc_combine");
        pso_ple_gate_conv_add = make_pso("ple_gate_conv_add_kernel");
        pso_dn_conv_l2        = make_pso("deltanet_conv_silu_l2_kernel");
        pso_dn_ssm_norm_gate  = make_pso("deltanet_ssm_norm_gate_kernel");
        pso_qsa_prep          = make_pso("qsa_prep_kv_kernel");
        pso_qsa_idx_score     = make_pso("qsa_indexer_score_kernel");
        pso_qsa_idx_topk      = make_pso("qsa_indexer_topk512_kernel");
        pso_qsa_attn          = make_pso("qsa_flash_attn_kernel");
        pso_moe_router_logits = make_pso("moe_router_logits_kernel");
        pso_moe_router_topk   = make_pso("moe_router_topk8_kernel");
        pso_moe_gate_up[0]    = make_pso("moe_gate_up_silu_q8a");
        pso_moe_gate_up[1]    = make_pso("moe_gate_up_silu_q4a");
        pso_moe_down_hc[0]    = make_pso("moe_down_reduce_hc_q8a");
        pso_moe_down_hc[1]    = make_pso("moe_down_reduce_hc_q4a");
        pso_argmax1           = make_pso("argmax_stage1_kernel");
        pso_argmax2           = make_pso("argmax_stage2_kernel");

        // 5. Allocate Scratch & Persistent State Buffers
        auto mkbuf = [&](size_t bytes, MTLResourceOptions ro = MTLResourceStorageModeShared) -> id<MTLBuffer> {
            return [device newBufferWithLength:std::max<size_t>(bytes, 256) options:ro];
        };
        buf_tok_emb  = mkbuf(D * sizeof(float));
        buf_ple_emb  = mkbuf(D * sizeof(float));
        buf_ple_kv   = mkbuf(10240 * sizeof(float), MTLResourceStorageModePrivate);
        buf_res_hc   = mkbuf(HC_DIM * sizeof(float), MTLResourceStorageModePrivate);
        buf_xn       = mkbuf(HC_DIM * sizeof(float), MTLResourceStorageModePrivate);
        buf_lo_inj   = mkbuf(260 * sizeof(float), MTLResourceStorageModePrivate);
        buf_mixed    = mkbuf(D * sizeof(float), MTLResourceStorageModePrivate);
        buf_qkvz_ba  = mkbuf(12352 * sizeof(float), MTLResourceStorageModePrivate);
        buf_qkv_conv = mkbuf(8192 * sizeof(float), MTLResourceStorageModePrivate);
        buf_attn_out = mkbuf(4096 * sizeof(float), MTLResourceStorageModePrivate);
        buf_qsa_q    = mkbuf(4096 * sizeof(float), MTLResourceStorageModePrivate);
        buf_qsa_gate = mkbuf(4096 * sizeof(float), MTLResourceStorageModePrivate);
        buf_qsa_iq   = mkbuf(512 * sizeof(float), MTLResourceStorageModePrivate);
        buf_qsa_sc   = mkbuf((max_seq / 4) * sizeof(float), MTLResourceStorageModePrivate);
        buf_qsa_sel  = mkbuf(512 * sizeof(uint32_t), MTLResourceStorageModePrivate);
        buf_r_logits = mkbuf(257 * sizeof(float), MTLResourceStorageModePrivate);
        buf_top_ids  = mkbuf(8 * sizeof(uint32_t), MTLResourceStorageModePrivate);
        buf_top_wts  = mkbuf(9 * sizeof(float), MTLResourceStorageModePrivate);
        buf_moe_mid  = mkbuf(9 * 512 * sizeof(float), MTLResourceStorageModePrivate);
        buf_logits   = mkbuf(VOCAB * sizeof(float));
        buf_am_val   = mkbuf(256 * sizeof(float), MTLResourceStorageModePrivate);
        buf_am_idx   = mkbuf(256 * sizeof(uint32_t), MTLResourceStorageModePrivate);
        buf_am_out   = mkbuf(sizeof(uint32_t));

        buf_ple_conv_hist = mkbuf(9 * HC_DIM * sizeof(float));
        for (uint32_t i = 0; i < N_RECR; ++i) {
            buf_dn_conv_hist[i] = mkbuf(3 * 8192 * sizeof(float));
            buf_dn_ssm_state[i] = mkbuf(32 * 128 * 128 * sizeof(float));
        }
        for (uint32_t i = 0; i < N_QSA; ++i) {
            buf_qsa_k_cache[i] = mkbuf((size_t)2 * max_seq * 256 * sizeof(uint16_t));
            buf_qsa_v_cache[i] = mkbuf((size_t)2 * max_seq * 256 * sizeof(uint16_t));
            buf_qsa_ik_raw[i]  = mkbuf((size_t)max_seq * 128 * sizeof(uint16_t));
            buf_qsa_ik_pool[i] = mkbuf((size_t)(max_seq / 4) * 128 * sizeof(uint16_t));
        }

        reset();
        fprintf(stderr, "[qwen4-metal4] Ready on %s (quant=%s, max_seq=%u, packed=%.2f GB)\n",
                [[device name] UTF8String],
                qmode == QUANT_Q8A ? "q8a" : (qmode == QUANT_Q4A_LM8 ? "q4a_lm8" : "q4a"),
                max_seq, (double)pack_size / 1e9);
    }

    void reset() {
        tok_history.clear();
        pos_t_hist.clear();
        pos_h_hist.clear();
        pos_w_hist.clear();
        std::memset([buf_ple_conv_hist contents], 0, [buf_ple_conv_hist length]);
        for (uint32_t i = 0; i < N_RECR; ++i) {
            std::memset([buf_dn_conv_hist[i] contents], 0, [buf_dn_conv_hist[i] length]);
            std::memset([buf_dn_ssm_state[i] contents], 0, [buf_dn_ssm_state[i] length]);
        }
    }

    // Fast CPU IQ4_NL lookup for token_embd + Layer-1 PLE n-gram hash (< 2 us!)
    void prepare_cpu_inputs(int32_t tok, int32_t pos_t, int32_t pos_h, int32_t pos_w) {
        // 1. Token embedding row (2048 elems, IQ4_NL -> 64 blocks * 18B = 1152 bytes)
        const size_t tok_row_bytes = (D / 32) * 18;
        const uint8_t* tok_src = (const uint8_t*)tok_embd_ptr + (size_t)tok * tok_row_bytes;
        dequantize_row(tok_src, tok_embd_tensor->type, (float*)[buf_tok_emb contents], D);

        // 2. PLE n-gram hash context (matches ref_qwen4exp.cpp L1348-L1374 bit-for-bit!)
        int64_t ctx[3];
        ctx[0] = tok;
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            int32_t prev_t = -1;
            if (!cut && (int)tok_history.size() >= s) {
                prev_t = tok_history[tok_history.size() - s];
            }
            cut = cut || prev_t < 0 || (uint32_t)prev_t == ple_eos_tok;
            ctx[s] = cut ? (int64_t)ple_eos_tok : (int64_t)prev_t;
        }
        tok_history.push_back(tok);
        pos_t_hist.push_back(pos_t);
        pos_h_hist.push_back(pos_h);
        pos_w_hist.push_back(pos_w);

        float* ple_dst = (float*)[buf_ple_emb contents];
        const size_t ple_row_bytes = (PLE_HDIM / 32) * 18; // 72 bytes per 128-dim row
        const uint8_t* ple_base = (const uint8_t*)ple_embd_ptr;

        for (int n = 2; n <= 3; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * ple_mults[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= (uint64_t)ctx[j] * ple_mults[j];
            }
            const int base_h = (n - 2) * 8;
            for (int g = 0; g < 8; ++g) {
                const int h = base_h + g;
                const uint64_t row = (mixed % ple_head_vocabs[h]) + ple_head_offsets[h];
                dequantize_row(ple_base + row * ple_row_bytes,
                               ple_embd_tensor->type,
                               ple_dst + h * PLE_HDIM,
                               PLE_HDIM);
            }
        }
    }

    // Helper: encode Hyper-Connections mix (res_hc -> mixed + inject)
    void encode_hc_mix(
            id<MTLComputeCommandEncoder> enc,
            const BufSlice& w_norm,
            const BufSlice& w_down,
            const BufSlice& w_up) {
        uint32_t d_val = D;
        [enc setComputePipelineState:pso_hc_rms_norm];
        [enc setBuffer:buf_res_hc offset:0 atIndex:0];
        [enc setBuffer:weight_bufs[w_norm.buf_idx] offset:w_norm.q_off atIndex:1];
        [enc setBuffer:buf_xn offset:0 atIndex:2];
        [enc setBytes:&d_val length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t n_down = w_down.N;
        uint32_t k_down = w_down.K;
        [enc setComputePipelineState:pso_hc_down[w_down.fmt]];
        [enc setBuffer:weight_bufs[w_down.buf_idx] offset:w_down.q_off atIndex:0];
        [enc setBuffer:weight_bufs[w_down.buf_idx] offset:w_down.s_off atIndex:1];
        [enc setBuffer:buf_xn offset:0 atIndex:2];
        [enc setBuffer:buf_lo_inj offset:0 atIndex:3];
        [enc setBytes:&n_down length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&k_down length:sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_down, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso_hc_up_mix[w_up.fmt]];
        [enc setBuffer:weight_bufs[w_up.buf_idx] offset:w_up.q_off atIndex:0];
        [enc setBuffer:weight_bufs[w_up.buf_idx] offset:w_up.s_off atIndex:1];
        [enc setBuffer:buf_lo_inj offset:0 atIndex:2];
        [enc setBuffer:buf_xn offset:0 atIndex:3];
        [enc setBuffer:buf_mixed offset:0 atIndex:4];
        [enc setBytes:&d_val length:sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(D / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_gemv(
            id<MTLComputeCommandEncoder> enc,
            const BufSlice& W,
            id<MTLBuffer> x_buf,
            id<MTLBuffer> y_buf) {
        uint32_t N = W.N, K = W.K;
        [enc setComputePipelineState:pso_gemv[W.fmt]];
        [enc setBuffer:weight_bufs[W.buf_idx] offset:W.q_off atIndex:0];
        [enc setBuffer:weight_bufs[W.buf_idx] offset:W.s_off atIndex:1];
        [enc setBuffer:x_buf offset:0 atIndex:2];
        [enc setBuffer:y_buf offset:0 atIndex:3];
        [enc setBytes:&N length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&K length:sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_gemv_hc_combine(
            id<MTLComputeCommandEncoder> enc,
            const BufSlice& W,
            id<MTLBuffer> x_buf) {
        uint32_t d_val = D, K = W.K;
        [enc setComputePipelineState:pso_gemv_hc_combine[W.fmt]];
        [enc setBuffer:weight_bufs[W.buf_idx] offset:W.q_off atIndex:0];
        [enc setBuffer:weight_bufs[W.buf_idx] offset:W.s_off atIndex:1];
        [enc setBuffer:x_buf offset:0 atIndex:2];
        [enc setBuffer:buf_lo_inj offset:256 * sizeof(float) atIndex:3];
        [enc setBuffer:buf_res_hc offset:0 atIndex:4];
        [enc setBytes:&d_val length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&K length:sizeof(uint32_t) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Run ONE token step through all 40 layers + optional LM head + argmax
    // Returns greedy argmax token ID if compute_logits == true, else 0.
    int32_t step(int32_t tok, bool compute_logits = true, int32_t pos_t = -1, int32_t pos_h = -1, int32_t pos_w = -1) {
        const uint32_t pos = (uint32_t)tok_history.size();
        if (pos >= max_seq) throw std::runtime_error("Context exceeded max_seq");
        if (pos_t < 0) { pos_t = (int32_t)pos; pos_h = (int32_t)pos; pos_w = (int32_t)pos; }

        prepare_cpu_inputs(tok, pos_t, pos_h, pos_w);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Init res_hc[4][2048] from tok_emb[2048]
            uint32_t d_val = D;
            [enc setComputePipelineState:pso_init_res_hc];
            [enc setBuffer:buf_tok_emb offset:0 atIndex:0];
            [enc setBuffer:buf_res_hc offset:0 atIndex:1];
            [enc setBytes:&d_val length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(D / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Precompute QSA params for this position
            uint32_t blk_start = (pos >> 2) << 2;
            QSAPrepParams qpp{};
            qpp.pos        = pos;
            qpp.pos_t      = pos_t;
            qpp.pos_h      = pos_h;
            qpp.pos_w      = pos_w;
            qpp.pool_pos_t = pos_t_hist[blk_start];
            qpp.pool_pos_h = pos_h_hist[blk_start];
            qpp.pool_pos_w = pos_w_hist[blk_start];
            qpp.max_seq    = max_seq;

            uint32_t seq_len = pos + 1;
            uint32_t n_pool  = seq_len / 4;
            bool use_sparse  = (seq_len > 2048 && n_pool > 512);
            QSAAttnParams qap{seq_len, max_seq, use_sparse ? 1u : 0u, n_pool};

            for (int il = 0; il < (int)N_LAYERS; ++il) {
                const LayerWeights& L = hdr.layers[il];

                // 0. Layer-1 PLE Engram (before hc_attn)
                if (L.is_ple) {
                    encode_gemv(enc, L.ple_kv, buf_ple_emb, buf_ple_kv);
                    [enc setComputePipelineState:pso_ple_gate_conv_add];
                    [enc setBuffer:buf_ple_kv offset:0 atIndex:0];
                    [enc setBuffer:buf_ple_kv offset:8192 * sizeof(float) atIndex:1];
                    [enc setBuffer:weight_bufs[L.ple_norm_key.buf_idx]   offset:L.ple_norm_key.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.ple_norm_query.buf_idx] offset:L.ple_norm_query.q_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.ple_norm_conv.buf_idx]  offset:L.ple_norm_conv.q_off atIndex:4];
                    [enc setBuffer:weight_bufs[L.ple_conv1d.buf_idx]     offset:L.ple_conv1d.q_off atIndex:5];
                    [enc setBuffer:buf_ple_conv_hist offset:0 atIndex:6];
                    [enc setBuffer:buf_res_hc offset:0 atIndex:7];
                    [enc setBytes:&d_val length:sizeof(uint32_t) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 1. HC Attention Mix
                encode_hc_mix(enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up);

                // 2. Attention (DeltaNet or QSA) + fused HC combine
                if (L.is_recr) {
                    int ri = L.recr_idx;
                    encode_gemv(enc, L.dn_qkvz_ba, buf_mixed, buf_qkvz_ba);

                    [enc setComputePipelineState:pso_dn_conv_l2];
                    [enc setBuffer:buf_qkvz_ba offset:0 atIndex:0];
                    [enc setBuffer:weight_bufs[L.dn_conv1d.buf_idx] offset:L.dn_conv1d.q_off atIndex:1];
                    [enc setBuffer:buf_dn_conv_hist[ri] offset:0 atIndex:2];
                    [enc setBuffer:buf_qkv_conv offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_dn_ssm_norm_gate];
                    [enc setBuffer:buf_qkv_conv offset:0 atIndex:0];
                    [enc setBuffer:buf_qkvz_ba offset:0 atIndex:1];
                    [enc setBuffer:weight_bufs[L.dn_ssm_a.buf_idx]    offset:L.dn_ssm_a.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.dn_ssm_dt.buf_idx]   offset:L.dn_ssm_dt.q_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.dn_ssm_norm.buf_idx] offset:L.dn_ssm_norm.q_off atIndex:4];
                    [enc setBuffer:buf_dn_ssm_state[ri] offset:0 atIndex:5];
                    [enc setBuffer:buf_attn_out offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                    encode_gemv_hc_combine(enc, L.dn_ssm_out, buf_attn_out);
                } else {
                    int qi = L.qsa_idx;
                    encode_gemv(enc, L.qsa_qkv_idx, buf_mixed, buf_qkvz_ba);

                    [enc setComputePipelineState:pso_qsa_prep];
                    [enc setBuffer:buf_qkvz_ba offset:0 atIndex:0];
                    [enc setBuffer:weight_bufs[L.qsa_q_norm.buf_idx]  offset:L.qsa_q_norm.q_off atIndex:1];
                    [enc setBuffer:weight_bufs[L.qsa_k_norm.buf_idx]  offset:L.qsa_k_norm.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.qsa_iq_norm.buf_idx] offset:L.qsa_iq_norm.q_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.qsa_ik_norm.buf_idx] offset:L.qsa_ik_norm.q_off atIndex:4];
                    [enc setBuffer:buf_qsa_q offset:0 atIndex:5];
                    [enc setBuffer:buf_qsa_gate offset:0 atIndex:6];
                    [enc setBuffer:buf_qsa_k_cache[qi] offset:0 atIndex:7];
                    [enc setBuffer:buf_qsa_v_cache[qi] offset:0 atIndex:8];
                    [enc setBuffer:buf_qsa_iq offset:0 atIndex:9];
                    [enc setBuffer:buf_qsa_ik_raw[qi] offset:0 atIndex:10];
                    [enc setBuffer:buf_qsa_ik_pool[qi] offset:0 atIndex:11];
                    [enc setBytes:&qpp length:sizeof(QSAPrepParams) atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(23, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (use_sparse) {
                        [enc setComputePipelineState:pso_qsa_idx_score];
                        [enc setBuffer:buf_qsa_iq offset:0 atIndex:0];
                        [enc setBuffer:buf_qsa_ik_pool[qi] offset:0 atIndex:1];
                        [enc setBuffer:buf_qsa_sc offset:0 atIndex:2];
                        [enc setBytes:&n_pool length:sizeof(uint32_t) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_pool + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_qsa_idx_topk];
                        [enc setBuffer:buf_qsa_sc offset:0 atIndex:0];
                        [enc setBuffer:buf_qsa_sel offset:0 atIndex:1];
                        [enc setBytes:&n_pool length:sizeof(uint32_t) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }

                    [enc setComputePipelineState:pso_qsa_attn];
                    [enc setBuffer:buf_qsa_q offset:0 atIndex:0];
                    [enc setBuffer:buf_qsa_gate offset:0 atIndex:1];
                    [enc setBuffer:buf_qsa_k_cache[qi] offset:0 atIndex:2];
                    [enc setBuffer:buf_qsa_v_cache[qi] offset:0 atIndex:3];
                    [enc setBuffer:buf_qsa_sel offset:0 atIndex:4];
                    [enc setBuffer:buf_attn_out offset:0 atIndex:5];
                    [enc setBytes:&qap length:sizeof(QSAAttnParams) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    encode_gemv_hc_combine(enc, L.qsa_out, buf_attn_out);
                }

                // 3. HC FFN Mix
                encode_hc_mix(enc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up);

                // 4. MoE Router + Shared Gate
                [enc setComputePipelineState:pso_moe_router_logits];
                [enc setBuffer:weight_bufs[L.ffn_router.buf_idx] offset:L.ffn_router.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_shgate.buf_idx] offset:L.ffn_shgate.q_off atIndex:1];
                [enc setBuffer:buf_mixed offset:0 atIndex:2];
                [enc setBuffer:buf_r_logits offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(129, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:pso_moe_router_topk];
                [enc setBuffer:buf_r_logits offset:0 atIndex:0];
                [enc setBuffer:buf_top_ids offset:0 atIndex:1];
                [enc setBuffer:buf_top_wts offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // 5. MoE Gate + Up + SiLU (8 routed + 1 shared)
                [enc setComputePipelineState:pso_moe_gate_up[L.ffn_gate_exps.fmt]];
                [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.s_off atIndex:1];
                [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.q_off atIndex:2];
                [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.s_off atIndex:3];
                [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.q_off atIndex:4];
                [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.s_off atIndex:5];
                [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.q_off atIndex:6];
                [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.s_off atIndex:7];
                [enc setBuffer:buf_mixed offset:0 atIndex:8];
                [enc setBuffer:buf_top_ids offset:0 atIndex:9];
                [enc setBuffer:buf_moe_mid offset:0 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(128, 9, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // 6. MoE Down + Weighted Reduce + Shared + HC Combine (2-row SIMD tail-packing!)
                [enc setComputePipelineState:pso_moe_down_hc[L.ffn_down_exps.fmt]];
                [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx]  offset:L.ffn_down_exps.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx]  offset:L.ffn_down_exps.s_off atIndex:1];
                [enc setBuffer:weight_bufs[L.ffn_down_shexp.buf_idx] offset:L.ffn_down_shexp.q_off atIndex:2];
                [enc setBuffer:weight_bufs[L.ffn_down_shexp.buf_idx] offset:L.ffn_down_shexp.s_off atIndex:3];
                [enc setBuffer:buf_moe_mid offset:0 atIndex:4];
                [enc setBuffer:buf_top_ids offset:0 atIndex:5];
                [enc setBuffer:buf_top_wts offset:0 atIndex:6];
                [enc setBuffer:buf_lo_inj offset:256 * sizeof(float) atIndex:7];
                [enc setBuffer:buf_res_hc offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(D / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            if (compute_logits) {
                encode_hc_mix(enc, hdr.out_hc_norm, hdr.out_hc_down, hdr.out_hc_up);
                encode_gemv(enc, hdr.lm_head, buf_mixed, buf_logits);

                uint32_t v_val = VOCAB;
                [enc setComputePipelineState:pso_argmax1];
                [enc setBuffer:buf_logits offset:0 atIndex:0];
                [enc setBuffer:buf_am_val offset:0 atIndex:1];
                [enc setBuffer:buf_am_idx offset:0 atIndex:2];
                [enc setBytes:&v_val length:sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_argmax2];
                [enc setBuffer:buf_am_val offset:0 atIndex:0];
                [enc setBuffer:buf_am_idx offset:0 atIndex:1];
                [enc setBuffer:buf_am_out offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        return compute_logits ? (int32_t)((const uint32_t*)[buf_am_out contents])[0] : 0;
    }

    // Exact zero-CB-overhead per-stage micro-benchmark (loops 40x inside 1 command buffer per stage!)
    void bench_stages() {
        auto run_stage = [&](const char* name, double active_mb, auto fn) {
            // Warmup 1 CB
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                fn(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            const int REPS = 5;
            double best_ms = 1e9;
            for (int r = 0; r < REPS; ++r) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    fn(enc);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    if (ms < best_ms) best_ms = ms;
                }
            }
            double gbps = (active_mb / 1000.0) / (best_ms / 1000.0);
            fprintf(stderr, "  %-20s: %6.3f ms | %6.1f MB | %6.1f GB/s (%4.1f%% peak)\n",
                    name, best_ms, active_mb, gbps, 100.0 * gbps / 534.6);
        };

        fprintf(stderr, "\n=== Zero-Overhead Single-CB Stage Bandwidth Audit ===\n");
        const double bpe_bb = (quant_mode == QUANT_Q8A) ? 1.0625 : 0.625;
        const double bpe_lm = (quant_mode == QUANT_Q4A) ? 0.625  : 1.0625;

        run_stage("HC mix (81x)", 81.0 * (8192.0 * 260.0 + 256.0 * 8192.0) * bpe_bb / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            for (int il = 0; il < 40; ++il) {
                encode_hc_mix(enc, hdr.layers[il].hc_attn_norm, hdr.layers[il].hc_attn_down_inject, hdr.layers[il].hc_attn_up);
                encode_hc_mix(enc, hdr.layers[il].hc_ffn_norm,  hdr.layers[il].hc_ffn_down_inject,  hdr.layers[il].hc_ffn_up);
            }
            encode_hc_mix(enc, hdr.out_hc_norm, hdr.out_hc_down, hdr.out_hc_up);
        });
        run_stage("DeltaNet qkvz+ba", 30.0 * (12352.0 * 2048.0) * bpe_bb / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            for (int il = 0; il < 40; ++il) if (hdr.layers[il].is_recr)
                encode_gemv(enc, hdr.layers[il].dn_qkvz_ba, buf_mixed, buf_qkvz_ba);
        });
        run_stage("DeltaNet conv+SSM", 30.0 * (32.0 * 128.0 * 128.0 * 4.0 * 2.0) / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            for (int il = 0; il < 40; ++il) if (hdr.layers[il].is_recr) {
                const auto& L = hdr.layers[il]; int ri = L.recr_idx;
                [enc setComputePipelineState:pso_dn_conv_l2];
                [enc setBuffer:buf_qkvz_ba offset:0 atIndex:0];
                [enc setBuffer:weight_bufs[L.dn_conv1d.buf_idx] offset:L.dn_conv1d.q_off atIndex:1];
                [enc setBuffer:buf_dn_conv_hist[ri] offset:0 atIndex:2];
                [enc setBuffer:buf_qkv_conv offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:pso_dn_ssm_norm_gate];
                [enc setBuffer:buf_qkv_conv offset:0 atIndex:0];
                [enc setBuffer:buf_qkvz_ba offset:0 atIndex:1];
                [enc setBuffer:weight_bufs[L.dn_ssm_a.buf_idx]    offset:L.dn_ssm_a.q_off atIndex:2];
                [enc setBuffer:weight_bufs[L.dn_ssm_dt.buf_idx]   offset:L.dn_ssm_dt.q_off atIndex:3];
                [enc setBuffer:weight_bufs[L.dn_ssm_norm.buf_idx] offset:L.dn_ssm_norm.q_off atIndex:4];
                [enc setBuffer:buf_dn_ssm_state[ri] offset:0 atIndex:5];
                [enc setBuffer:buf_attn_out offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            }
        });
        run_stage("DeltaNet out+hc", 30.0 * (2048.0 * 4096.0) * bpe_bb / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            for (int il = 0; il < 40; ++il) if (hdr.layers[il].is_recr)
                encode_gemv_hc_combine(enc, hdr.layers[il].dn_ssm_out, buf_attn_out);
        });
        run_stage("QSA proj+out (10x)", 10.0 * (9856.0 * 2048.0 + 2048.0 * 4096.0) * bpe_bb / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            for (int il = 0; il < 40; ++il) if (!hdr.layers[il].is_recr) {
                encode_gemv(enc, hdr.layers[il].qsa_qkv_idx, buf_mixed, buf_qkvz_ba);
                encode_gemv_hc_combine(enc, hdr.layers[il].qsa_out, buf_attn_out);
            }
        });
        run_stage("MoE router (40x)", 40.0 * (257.0 * 2048.0 * 2.0) / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            for (int il = 0; il < 40; ++il) {
                const auto& L = hdr.layers[il];
                [enc setComputePipelineState:pso_moe_router_logits];
                [enc setBuffer:weight_bufs[L.ffn_router.buf_idx] offset:L.ffn_router.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_shgate.buf_idx] offset:L.ffn_shgate.q_off atIndex:1];
                [enc setBuffer:buf_mixed offset:0 atIndex:2];
                [enc setBuffer:buf_r_logits offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(129, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc setComputePipelineState:pso_moe_router_topk];
                [enc setBuffer:buf_r_logits offset:0 atIndex:0];
                [enc setBuffer:buf_top_ids offset:0 atIndex:1];
                [enc setBuffer:buf_top_wts offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        });
        run_stage("MoE gate+up (40x)", 40.0 * (9.0 * 2.0 * 512.0 * 2048.0) * bpe_bb / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            for (int il = 0; il < 40; ++il) {
                const auto& L = hdr.layers[il];
                [enc setComputePipelineState:pso_moe_gate_up[L.ffn_gate_exps.fmt]];
                [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.s_off atIndex:1];
                [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.q_off atIndex:2];
                [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.s_off atIndex:3];
                [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.q_off atIndex:4];
                [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.s_off atIndex:5];
                [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.q_off atIndex:6];
                [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.s_off atIndex:7];
                [enc setBuffer:buf_mixed offset:0 atIndex:8];
                [enc setBuffer:buf_top_ids offset:0 atIndex:9];
                [enc setBuffer:buf_moe_mid offset:0 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(128, 9, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        run_stage("MoE down+hc (40x)", 40.0 * (9.0 * 2048.0 * 512.0) * bpe_bb / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            for (int il = 0; il < 40; ++il) {
                const auto& L = hdr.layers[il];
                [enc setComputePipelineState:pso_moe_down_hc[L.ffn_down_exps.fmt]];
                [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx]  offset:L.ffn_down_exps.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx]  offset:L.ffn_down_exps.s_off atIndex:1];
                [enc setBuffer:weight_bufs[L.ffn_down_shexp.buf_idx] offset:L.ffn_down_shexp.q_off atIndex:2];
                [enc setBuffer:weight_bufs[L.ffn_down_shexp.buf_idx] offset:L.ffn_down_shexp.s_off atIndex:3];
                [enc setBuffer:buf_moe_mid offset:0 atIndex:4];
                [enc setBuffer:buf_top_ids offset:0 atIndex:5];
                [enc setBuffer:buf_top_wts offset:0 atIndex:6];
                [enc setBuffer:buf_lo_inj offset:256 * sizeof(float) atIndex:7];
                [enc setBuffer:buf_res_hc offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(D / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        run_stage("LM head (248K)", 248320.0 * 2048.0 * bpe_lm / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_gemv(enc, hdr.lm_head, buf_mixed, buf_logits);
        });
    }

    // Per-stage GPU profiler (runs 1 token split into separate timed command buffers)
    void profile_one_step(int32_t tok) {
        const uint32_t pos = (uint32_t)tok_history.size();
        prepare_cpu_inputs(tok, (int32_t)pos, (int32_t)pos, (int32_t)pos);

        double ms_hc = 0, ms_ple = 0, ms_dn_proj = 0, ms_dn_ssm = 0, ms_dn_out = 0;
        double ms_qsa_proj = 0, ms_qsa_attn = 0, ms_qsa_out = 0;
        double ms_moe_r = 0, ms_moe_gu = 0, ms_moe_dn = 0, ms_lm = 0;

        auto run_timed = [&](auto fn) -> double {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                fn(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
        };

        uint32_t d_val = D;
        run_timed([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso_init_res_hc];
            [enc setBuffer:buf_tok_emb offset:0 atIndex:0];
            [enc setBuffer:buf_res_hc offset:0 atIndex:1];
            [enc setBytes:&d_val length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(D / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        uint32_t blk_start = (pos >> 2) << 2;
        QSAPrepParams qpp{pos, (int32_t)pos, (int32_t)pos, (int32_t)pos,
                          pos_t_hist[blk_start], pos_h_hist[blk_start], pos_w_hist[blk_start], max_seq};
        uint32_t seq_len = pos + 1;
        uint32_t n_pool  = seq_len / 4;
        QSAAttnParams qap{seq_len, max_seq, (seq_len > 2048 && n_pool > 512) ? 1u : 0u, n_pool};

        for (int il = 0; il < (int)N_LAYERS; ++il) {
            const LayerWeights& L = hdr.layers[il];
            if (L.is_ple) {
                ms_ple += run_timed([&](id<MTLComputeCommandEncoder> enc) {
                    encode_gemv(enc, L.ple_kv, buf_ple_emb, buf_ple_kv);
                    [enc setComputePipelineState:pso_ple_gate_conv_add];
                    [enc setBuffer:buf_ple_kv offset:0 atIndex:0];
                    [enc setBuffer:buf_ple_kv offset:8192 * sizeof(float) atIndex:1];
                    [enc setBuffer:weight_bufs[L.ple_norm_key.buf_idx]   offset:L.ple_norm_key.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.ple_norm_query.buf_idx] offset:L.ple_norm_query.q_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.ple_norm_conv.buf_idx]  offset:L.ple_norm_conv.q_off atIndex:4];
                    [enc setBuffer:weight_bufs[L.ple_conv1d.buf_idx]     offset:L.ple_conv1d.q_off atIndex:5];
                    [enc setBuffer:buf_ple_conv_hist offset:0 atIndex:6];
                    [enc setBuffer:buf_res_hc offset:0 atIndex:7];
                    [enc setBytes:&d_val length:sizeof(uint32_t) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
            }
            ms_hc += run_timed([&](id<MTLComputeCommandEncoder> enc) {
                encode_hc_mix(enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up);
            });
            if (L.is_recr) {
                int ri = L.recr_idx;
                ms_dn_proj += run_timed([&](id<MTLComputeCommandEncoder> enc) {
                    encode_gemv(enc, L.dn_qkvz_ba, buf_mixed, buf_qkvz_ba);
                });
                ms_dn_ssm += run_timed([&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pso_dn_conv_l2];
                    [enc setBuffer:buf_qkvz_ba offset:0 atIndex:0];
                    [enc setBuffer:weight_bufs[L.dn_conv1d.buf_idx] offset:L.dn_conv1d.q_off atIndex:1];
                    [enc setBuffer:buf_dn_conv_hist[ri] offset:0 atIndex:2];
                    [enc setBuffer:buf_qkv_conv offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_dn_ssm_norm_gate];
                    [enc setBuffer:buf_qkv_conv offset:0 atIndex:0];
                    [enc setBuffer:buf_qkvz_ba offset:0 atIndex:1];
                    [enc setBuffer:weight_bufs[L.dn_ssm_a.buf_idx]    offset:L.dn_ssm_a.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.dn_ssm_dt.buf_idx]   offset:L.dn_ssm_dt.q_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.dn_ssm_norm.buf_idx] offset:L.dn_ssm_norm.q_off atIndex:4];
                    [enc setBuffer:buf_dn_ssm_state[ri] offset:0 atIndex:5];
                    [enc setBuffer:buf_attn_out offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                });
                ms_dn_out += run_timed([&](id<MTLComputeCommandEncoder> enc) {
                    encode_gemv_hc_combine(enc, L.dn_ssm_out, buf_attn_out);
                });
            } else {
                int qi = L.qsa_idx;
                ms_qsa_proj += run_timed([&](id<MTLComputeCommandEncoder> enc) {
                    encode_gemv(enc, L.qsa_qkv_idx, buf_mixed, buf_qkvz_ba);
                });
                ms_qsa_attn += run_timed([&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pso_qsa_prep];
                    [enc setBuffer:buf_qkvz_ba offset:0 atIndex:0];
                    [enc setBuffer:weight_bufs[L.qsa_q_norm.buf_idx]  offset:L.qsa_q_norm.q_off atIndex:1];
                    [enc setBuffer:weight_bufs[L.qsa_k_norm.buf_idx]  offset:L.qsa_k_norm.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.qsa_iq_norm.buf_idx] offset:L.qsa_iq_norm.q_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.qsa_ik_norm.buf_idx] offset:L.qsa_ik_norm.q_off atIndex:4];
                    [enc setBuffer:buf_qsa_q offset:0 atIndex:5];
                    [enc setBuffer:buf_qsa_gate offset:0 atIndex:6];
                    [enc setBuffer:buf_qsa_k_cache[qi] offset:0 atIndex:7];
                    [enc setBuffer:buf_qsa_v_cache[qi] offset:0 atIndex:8];
                    [enc setBuffer:buf_qsa_iq offset:0 atIndex:9];
                    [enc setBuffer:buf_qsa_ik_raw[qi] offset:0 atIndex:10];
                    [enc setBuffer:buf_qsa_ik_pool[qi] offset:0 atIndex:11];
                    [enc setBytes:&qpp length:sizeof(QSAPrepParams) atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(23, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_qsa_attn];
                    [enc setBuffer:buf_qsa_q offset:0 atIndex:0];
                    [enc setBuffer:buf_qsa_gate offset:0 atIndex:1];
                    [enc setBuffer:buf_qsa_k_cache[qi] offset:0 atIndex:2];
                    [enc setBuffer:buf_qsa_v_cache[qi] offset:0 atIndex:3];
                    [enc setBuffer:buf_qsa_sel offset:0 atIndex:4];
                    [enc setBuffer:buf_attn_out offset:0 atIndex:5];
                    [enc setBytes:&qap length:sizeof(QSAAttnParams) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                ms_qsa_out += run_timed([&](id<MTLComputeCommandEncoder> enc) {
                    encode_gemv_hc_combine(enc, L.qsa_out, buf_attn_out);
                });
            }
            ms_hc += run_timed([&](id<MTLComputeCommandEncoder> enc) {
                encode_hc_mix(enc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up);
            });
            ms_moe_r += run_timed([&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso_moe_router_logits];
                [enc setBuffer:weight_bufs[L.ffn_router.buf_idx] offset:L.ffn_router.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_shgate.buf_idx] offset:L.ffn_shgate.q_off atIndex:1];
                [enc setBuffer:buf_mixed offset:0 atIndex:2];
                [enc setBuffer:buf_r_logits offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(129, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc setComputePipelineState:pso_moe_router_topk];
                [enc setBuffer:buf_r_logits offset:0 atIndex:0];
                [enc setBuffer:buf_top_ids offset:0 atIndex:1];
                [enc setBuffer:buf_top_wts offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            });
            ms_moe_gu += run_timed([&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso_moe_gate_up[L.ffn_gate_exps.fmt]];
                [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.s_off atIndex:1];
                [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.q_off atIndex:2];
                [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.s_off atIndex:3];
                [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.q_off atIndex:4];
                [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.s_off atIndex:5];
                [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.q_off atIndex:6];
                [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.s_off atIndex:7];
                [enc setBuffer:buf_mixed offset:0 atIndex:8];
                [enc setBuffer:buf_top_ids offset:0 atIndex:9];
                [enc setBuffer:buf_moe_mid offset:0 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(128, 9, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            ms_moe_dn += run_timed([&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso_moe_down_hc[L.ffn_down_exps.fmt]];
                [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx]  offset:L.ffn_down_exps.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx]  offset:L.ffn_down_exps.s_off atIndex:1];
                [enc setBuffer:weight_bufs[L.ffn_down_shexp.buf_idx] offset:L.ffn_down_shexp.q_off atIndex:2];
                [enc setBuffer:weight_bufs[L.ffn_down_shexp.buf_idx] offset:L.ffn_down_shexp.s_off atIndex:3];
                [enc setBuffer:buf_moe_mid offset:0 atIndex:4];
                [enc setBuffer:buf_top_ids offset:0 atIndex:5];
                [enc setBuffer:buf_top_wts offset:0 atIndex:6];
                [enc setBuffer:buf_lo_inj offset:256 * sizeof(float) atIndex:7];
                [enc setBuffer:buf_res_hc offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(D / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
        }
        ms_hc += run_timed([&](id<MTLComputeCommandEncoder> enc) {
            encode_hc_mix(enc, hdr.out_hc_norm, hdr.out_hc_down, hdr.out_hc_up);
        });
        ms_lm += run_timed([&](id<MTLComputeCommandEncoder> enc) {
            encode_gemv(enc, hdr.lm_head, buf_mixed, buf_logits);
        });

        double tot = ms_hc + ms_ple + ms_dn_proj + ms_dn_ssm + ms_dn_out
                   + ms_qsa_proj + ms_qsa_attn + ms_qsa_out
                   + ms_moe_r + ms_moe_gu + ms_moe_dn + ms_lm;
        fprintf(stderr, "\n=== Per-Stage GPU Profile (1 decode token, pos=%u) ===\n", pos);
        auto pr = [&](const char* name, double ms) {
            fprintf(stderr, "  %-18s: %6.3f ms (%5.1f%%)\n", name, ms, 100.0 * ms / tot);
        };
        pr("HC mix (81x)",      ms_hc);
        pr("PLE Engram (1x)",   ms_ple);
        pr("DeltaNet qkvz+ba",  ms_dn_proj);
        pr("DeltaNet conv+SSM", ms_dn_ssm);
        pr("DeltaNet out+hc",   ms_dn_out);
        pr("QSA qkv+idx",       ms_qsa_proj);
        pr("QSA prep+attn",     ms_qsa_attn);
        pr("QSA out+hc",        ms_qsa_out);
        pr("MoE router (40x)",  ms_moe_r);
        pr("MoE gate+up (40x)", ms_moe_gu);
        pr("MoE down+hc (40x)", ms_moe_dn);
        pr("LM head (248K)",    ms_lm);
        fprintf(stderr, "  %-18s: %6.3f ms (%.1f tok/s GPU-only)\n", "SUM GPU", tot, 1000.0 / tot);
    }

    ~Qwen4Engine() {
        if (pack_map && pack_map != MAP_FAILED) munmap(pack_map, pack_size);
        if (pack_fd >= 0) close(pack_fd);
    }
};

// ============================================================================
// C API for libqwen4_metal4.dylib (used by scripts/metal4_server.py)
// ============================================================================
extern "C" {

void* qwen4_create(const char* gguf_path, const char* quant_str, uint32_t max_seq, const char* metal_path) {
    try {
        QuantMode qm = QUANT_Q4A_LM8;
        if (quant_str) {
            std::string qs(quant_str);
            if (qs == "q8a") qm = QUANT_Q8A;
            else if (qs == "q4a") qm = QUANT_Q4A;
            else qm = QUANT_Q4A_LM8;
        }
        auto* eng = new Qwen4Engine();
        eng->init(gguf_path, qm, max_seq, metal_path ? metal_path : "engine/qwen4_kernels.metal");
        return eng;
    } catch (const std::exception& e) {
        fprintf(stderr, "[qwen4_create error] %s\n", e.what());
        return nullptr;
    }
}

void qwen4_destroy(void* handle) {
    delete static_cast<Qwen4Engine*>(handle);
}

void qwen4_reset(void* handle) {
    static_cast<Qwen4Engine*>(handle)->reset();
}

int32_t qwen4_step(void* handle, int32_t tok, int compute_logits) {
    return static_cast<Qwen4Engine*>(handle)->step(tok, compute_logits != 0);
}

const float* qwen4_get_logits(void* handle) {
    auto* eng = static_cast<Qwen4Engine*>(handle);
    return (const float*)[eng->buf_logits contents];
}

uint32_t qwen4_vocab_size() {
    return Qwen4Engine::VOCAB;
}

} // extern "C"

// ============================================================================
// Standalone CLI (only compiled for build/qwen4_metal4)
// ============================================================================
#ifndef QWEN4_SHARED_LIB
int main(int argc, char** argv) {
    std::string gguf_path = "/Users/taha/local-models/qwen4/gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    std::string metal_path = "engine/qwen4_kernels.metal";
    std::string quant_str = "q8a";
    std::string tokens_str = "248045,846,198,27,325,29,12,248044,198,248045,74455,198,248068,198,248069,198";
    int n_gen = 32;
    int repeat = 1;
    uint32_t max_seq = 8192;
    bool do_profile = false;
    bool show_top5 = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc)      gguf_path = argv[++i];
        else if (a == "--metal" && i + 1 < argc) metal_path = argv[++i];
        else if (a == "--quant" && i + 1 < argc) quant_str = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_str = argv[++i];
        else if (a == "--gen" && i + 1 < argc)   n_gen = std::atoi(argv[++i]);
        else if (a == "--repeat" && i + 1 < argc) repeat = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc)   max_seq = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--profile")               do_profile = true;
        else if (a == "--top5")                  show_top5 = true;
    }

    QuantMode qm = QUANT_Q8A;
    if (quant_str == "q4a_lm8") qm = QUANT_Q4A_LM8;
    else if (quant_str == "q4a") qm = QUANT_Q4A;

    std::vector<int32_t> prompt;
    {
        std::stringstream ss(tokens_str);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) prompt.push_back(std::atoi(item.c_str()));
        }
    }

    try {
        Qwen4Engine eng;
        eng.init(gguf_path, qm, max_seq, metal_path);

        for (int rep = 0; rep < repeat; ++rep) {
            if (rep > 0) eng.reset();
            auto tp0 = std::chrono::steady_clock::now();
            int32_t next_tok = 0;
            for (size_t i = 0; i < prompt.size(); ++i) {
                bool is_last = (i + 1 == prompt.size());
                next_tok = eng.step(prompt[i], is_last);
            }
            auto tp1 = std::chrono::steady_clock::now();
            double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

            if (show_top5 && rep == repeat - 1) {
                const float* lg = (const float*)[eng.buf_logits contents];
                std::vector<std::pair<float, int>> top;
                top.reserve(20);
                for (int v = 0; v < (int)Qwen4Engine::VOCAB; ++v) {
                    if ((int)top.size() < 5 || lg[v] > top.back().first) {
                        top.push_back({lg[v], v});
                        std::sort(top.begin(), top.end(), [](auto& a, auto& b){ return a.first > b.first; });
                        if (top.size() > 5) top.pop_back();
                    }
                }
                fprintf(stderr, "Top-5 logits after prompt:\n");
                for (auto& kv : top) fprintf(stderr, "  tok=%7d  logit=%.5f\n", kv.second, kv.first);
            }

            std::vector<int32_t> gen_toks;
            gen_toks.push_back(next_tok);
            auto td0 = std::chrono::steady_clock::now();
            for (int g = 1; g < n_gen; ++g) {
                next_tok = eng.step(next_tok, true);
                gen_toks.push_back(next_tok);
            }
            auto td1 = std::chrono::steady_clock::now();
            double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
            int timed_toks = std::max(1, n_gen - 1);
            double tok_s = (double)timed_toks / (decode_ms / 1000.0);

            if (rep == repeat - 1) {
                printf("TOKENS:");
                for (size_t i = 0; i < gen_toks.size(); ++i) {
                    printf("%s%d", i == 0 ? "" : ",", gen_toks[i]);
                }
                printf("\n");
            }
            fprintf(stderr, "[rep %d] Prefill: %zu toks in %.2f ms (%.1f tok/s) | Decode: %d toks in %.2f ms -> %.2f tok/s (%.2f ms/tok)\n",
                    rep, prompt.size(), prefill_ms, (double)prompt.size() / (prefill_ms / 1000.0),
                    timed_toks, decode_ms, tok_s, decode_ms / timed_toks);

            if (do_profile && rep == repeat - 1) {
                eng.bench_stages();
            }
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
    return 0;
}
#endif
