#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gguf.hpp"
#include "repack.hpp"
#include "qwen4_vision.hpp"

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
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>
#include <vector>

using namespace qwen4;

// ============================================================================
// Constants & Packed Cache Layout
// ============================================================================
static constexpr uint32_t Q4PACK_MAGIC   = 0x51344D34u; // "Q4M4"
static constexpr uint32_t Q4PACK_VERSION = 5u;          // v5: + 1-bit LM shortlist (64MB) + blk.40 MTP weights
static constexpr size_t   PAGE_ALIGN     = 16384u;      // Apple Silicon VM page size

static inline size_t align_up(size_t x, size_t a) {
    return (x + a - 1) & ~(a - 1);
}

enum QuantMode : uint32_t {
    QUANT_Q8A        = 0, // All linear weights Q8A (lossless Q8_0 reference)
    QUANT_Q4A_LM8    = 1, // Backbone Q4_1, LM head Q8A
    QUANT_Q4A        = 2, // All linear weights including LM head Q4_1
    QUANT_Q4A_MOELM2 = 3, // Dense+Shared+MTP Q4_1, Routed MoE WHT32-LM2 (0.3125 B/elem, -50%!)
    QUANT_Q4A_MOEMIX = 4, // Dense+Shared+MTP Q4_1, Routed gate+up WHT32-LM2, down WHT32-LM3 (0.4375 B/elem)
    QUANT_Q4A_MOELM3 = 5, // Dense+Shared+MTP Q4_1, Routed MoE WHT32-LM3 (0.4375 B/elem, -30%, 15.6dB!)
    QUANT_Q4A_UD     = 6, // Exact UD-Q4_K_XL fidelity: ALL non-MoE Q8_0/BF16 + LM head at lossless Q8A, routed MoE Q4_1!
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

struct MTPWeights {
    BufSlice enorm;        // F32 [2048]
    BufSlice hnorm;        // F32 [8192]
    BufSlice eh_proj;      // [4096 -> 2048]
    BufSlice hc_head_norm; // F32 [8192]
    BufSlice hc_head_down; // [8192 -> 256]
    BufSlice hc_head_up;   // [256 -> 8192]
    LayerWeights layer;    // blk.40 QSA + MoE + Shared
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
    BufSlice lm_1bit;      // 1-bit full-2048-dim shortlist (63.57MB bits + 0.50MB scales)
    MTPWeights mtp;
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

struct QSABatchPrepParams {
    uint32_t pos0;
    uint32_t max_seq;
    uint32_t B;
    int32_t  rope_delta;
};

struct PFGemmParams {
    uint32_t M;
    uint32_t K;
    uint32_t B;
};

struct PFQSAParams {
    uint32_t pos0;
    uint32_t max_seq;
    uint32_t B;
};

struct TokenKey {
    int32_t  tok = 0;
    int32_t  pt  = 0;
    int32_t  ph  = 0;
    int32_t  pw  = 0;
    uint64_t ext_hash = 0;
    bool operator==(const TokenKey& o) const {
        return tok == o.tok && pt == o.pt && ph == o.ph && pw == o.pw && ext_hash == o.ext_hash;
    }
    bool operator!=(const TokenKey& o) const { return !(*this == o); }
};

static inline uint64_t fnv1a_f32(const float* p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
    size_t len = n * sizeof(float);
    for (size_t i = 0; i < len; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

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
    if (fmt == PACK_Q8A)     return (size_t)(N * K);
    if (fmt == PACK_Q4A)     return (size_t)(N * (K / 2));
    if (fmt == PACK_WHT_LM2) return (size_t)(N * (K / 4));
    return (size_t)(N * (K / 32) * 12); // PACK_WHT_LM3
}

static size_t packed_s_bytes(uint64_t N, uint64_t K, PackFormat fmt) {
    size_t per_g = (fmt == PACK_Q4A) ? (2 * sizeof(uint16_t)) : sizeof(uint16_t);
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

static const char* quant_mode_name(QuantMode qm) {
    switch (qm) {
        case QUANT_Q8A:        return "q8a";
        case QUANT_Q4A_LM8:    return "q4a_lm8";
        case QUANT_Q4A:        return "q4a";
        case QUANT_Q4A_MOELM2: return "q4a_moelm2";
        case QUANT_Q4A_MOEMIX: return "q4a_moemix";
        case QUANT_Q4A_MOELM3: return "q4a_moelm3";
        case QUANT_Q4A_UD:     return "q4a_ud";
        default:               return "q4a_lm8";
    }
}

static QuantMode parse_quant_mode(const std::string& qs) {
    if (qs == "q8a")        return QUANT_Q8A;
    if (qs == "q4a")        return QUANT_Q4A;
    if (qs == "q4a_ud")     return QUANT_Q4A_UD;
    if (qs == "q4a_moelm2") return QUANT_Q4A_MOELM2;
    if (qs == "q4a_moemix") return QUANT_Q4A_MOEMIX;
    if (qs == "q4a_moelm3") return QUANT_Q4A_MOELM3;
    return QUANT_Q4A_LM8;
}

static std::string default_cache_path(const std::string& gguf_path, QuantMode qmode) {
    std::string dir = "models";
    mkdir(dir.c_str(), 0755);
    return dir + "/qwen4_35b_" + quant_mode_name(qmode) + ".q4pack";
}

static void build_pack_cache(
        const GGUFModel& gguf,
        QuantMode qmode,
        const std::string& cache_path) {
    auto t0 = std::chrono::steady_clock::now();
    const PackFormat bb_fmt = (qmode == QUANT_Q8A || qmode == QUANT_Q4A_UD) ? PACK_Q8A : PACK_Q4A;
    const PackFormat lm_fmt = (qmode == QUANT_Q4A) ? PACK_Q4A : PACK_Q8A;
    const PackFormat moe_base_fmt = (qmode == QUANT_Q8A) ? PACK_Q8A : PACK_Q4A;
    const PackFormat moe_gu_fmt =
        (qmode == QUANT_Q4A_MOELM2 || qmode == QUANT_Q4A_MOEMIX) ? PACK_WHT_LM2 :
        (qmode == QUANT_Q4A_MOELM3) ? PACK_WHT_LM3 : moe_base_fmt;
    const PackFormat moe_dn_fmt =
        (qmode == QUANT_Q4A_UD) ? PACK_Q8A :
        (qmode == QUANT_Q4A_MOELM2) ? PACK_WHT_LM2 :
        (qmode == QUANT_Q4A_MOEMIX || qmode == QUANT_Q4A_MOELM3) ? PACK_WHT_LM3 : moe_base_fmt;

    fprintf(stderr, "[pack] Building %s (mode=%s, moe_gu=%u, moe_dn=%u)...\n",
            cache_path.c_str(), quant_mode_name(qmode), (unsigned)moe_gu_fmt, (unsigned)moe_dn_fmt);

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
        L.ffn_gate_exps = plan_mat(mrb, 256 * 512, 2048, moe_gu_fmt);
        L.ffn_up_exps   = plan_mat(mrb, 256 * 512, 2048, moe_gu_fmt);
        L.ffn_down_exps = plan_mat(mrb, 256 * 2048, 512, moe_dn_fmt);
    }

    // Final HC head mix & LM head (+ 1-bit shortlist in region 1!)
    hdr.out_hc_norm = plan_f32(rb[0], 8192);
    hdr.out_hc_down = plan_mat(rb[0], 256, 8192, bb_fmt);
    hdr.out_hc_up   = plan_mat(rb[0], 8192, 256, bb_fmt);
    hdr.lm_head     = plan_mat(rb[1], 248320, 2048, lm_fmt);
    {
        BufSlice s;
        s.buf_idx = rb[1].idx;
        s.q_off   = rb[1].alloc((size_t)248320 * (2048 / 32) * sizeof(uint32_t), 256);
        s.s_off   = rb[1].alloc((size_t)248320 * sizeof(uint16_t), 256);
        s.fmt     = 0;
        s.N       = 248320;
        s.K       = 2048;
        hdr.lm_1bit = s;
    }

    // Plan blk.40 MTP 1-layer drafter (dense in region 0, experts in region 5)
    {
        MTPWeights& M = hdr.mtp;
        M.enorm        = plan_f32(rb[0], 2048);
        M.hnorm        = plan_f32(rb[0], 8192);
        M.eh_proj      = plan_mat(rb[0], 2048, 4096, bb_fmt);
        M.hc_head_norm = plan_f32(rb[0], 8192);
        M.hc_head_down = plan_mat(rb[0], 256, 8192, bb_fmt);
        M.hc_head_up   = plan_mat(rb[0], 8192, 256, bb_fmt);
        LayerWeights& L = M.layer;
        L.is_recr = false;
        L.is_ple  = false;
        L.qsa_idx = 10;
        L.hc_attn_norm        = plan_f32(rb[0], 8192);
        L.hc_attn_down_inject = plan_mat(rb[0], 260, 8192, bb_fmt);
        L.hc_attn_up          = plan_mat(rb[0], 8192, 256, bb_fmt);
        L.hc_ffn_norm         = plan_f32(rb[0], 8192);
        L.hc_ffn_down_inject  = plan_mat(rb[0], 260, 8192, bb_fmt);
        L.hc_ffn_up           = plan_mat(rb[0], 8192, 256, bb_fmt);
        L.qsa_qkv_idx         = plan_mat(rb[0], 9856, 2048, bb_fmt);
        L.qsa_q_norm          = plan_f32(rb[0], 256);
        L.qsa_k_norm          = plan_f32(rb[0], 256);
        L.qsa_iq_norm         = plan_f32(rb[0], 128);
        L.qsa_ik_norm         = plan_f32(rb[0], 128);
        L.qsa_out             = plan_mat(rb[0], 2048, 4096, bb_fmt);
        L.ffn_router          = plan_f16(rb[0], 256 * 2048);
        L.ffn_shgate          = plan_f16(rb[0], 2048);
        L.ffn_gate_shexp      = plan_mat(rb[0], 512, 2048, bb_fmt);
        L.ffn_up_shexp        = plan_mat(rb[0], 512, 2048, bb_fmt);
        L.ffn_down_shexp      = plan_mat(rb[0], 2048, 512, bb_fmt);
        L.ffn_gate_exps       = plan_mat(rb[5], 256 * 512, 2048, moe_base_fmt);
        L.ffn_up_exps         = plan_mat(rb[5], 256 * 512, 2048, moe_base_fmt);
        L.ffn_down_exps       = plan_mat(rb[5], 256 * 2048, 512, moe_base_fmt);
    }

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

    fprintf(stderr, "[pack] Repacking final HC head + LM head + 1-bit shortlist + blk.40 MTP...\n");
    write_f32(hdr.out_hc_norm, "output_hc_norm.weight");
    write_mat(hdr.out_hc_down, "output_hc_down.weight");
    write_hc_up(hdr.out_hc_up, "output_hc_up.weight");
    write_mat(hdr.lm_head,     "output.weight");
    {
        const GGUFTensorInfo& t = gguf.get_tensor("output.weight");
        uint32_t* b_dst = (uint32_t*)(reg_ptr(hdr.lm_1bit.buf_idx) + hdr.lm_1bit.q_off);
        uint16_t* s_dst = (uint16_t*)(reg_ptr(hdr.lm_1bit.buf_idx) + hdr.lm_1bit.s_off);
        repack_tensor_1bit_mt(t, gguf.tensor_ptr("output.weight"), b_dst, s_dst);
    }
    // Pack blk.40 MTP 1-layer drafter
    {
        const MTPWeights& M = hdr.mtp;
        const LayerWeights& L = M.layer;
        const std::string p = "blk.40.";
        write_f32(M.enorm,        p + "nextn.enorm.weight");
        write_f32(M.hnorm,        p + "nextn.hnorm.weight");
        write_mat(M.eh_proj,      p + "nextn.eh_proj.weight");
        write_f32(M.hc_head_norm, p + "nextn.hc_head_norm.weight");
        write_mat(M.hc_head_down, p + "nextn.hc_head_down.weight");
        write_hc_up(M.hc_head_up, p + "nextn.hc_head_up.weight");
        write_f32(L.hc_attn_norm,        p + "hc_attn_norm.weight");
        write_mat(L.hc_attn_down_inject, p + "hc_attn_down_inject.weight");
        write_hc_up(L.hc_attn_up,        p + "hc_attn_up.weight");
        write_f32(L.hc_ffn_norm,         p + "hc_ffn_norm.weight");
        write_mat(L.hc_ffn_down_inject,  p + "hc_ffn_down_inject.weight");
        write_hc_up(L.hc_ffn_up,         p + "hc_ffn_up.weight");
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
        write_f16(L.ffn_router,     p + "ffn_gate_inp.weight");
        write_f16(L.ffn_shgate,     p + "ffn_gate_inp_shexp.weight");
        write_mat(L.ffn_gate_shexp, p + "ffn_gate_shexp.weight");
        write_mat(L.ffn_up_shexp,   p + "ffn_up_shexp.weight");
        write_mat(L.ffn_down_shexp, p + "ffn_down_shexp.weight");
        write_mat(L.ffn_gate_exps,  p + "ffn_gate_exps.weight");
        write_mat(L.ffn_up_exps,    p + "ffn_up_exps.weight");
        write_mat(L.ffn_down_exps,  p + "ffn_down_exps.weight");
    }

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
    id<MTLLibrary> lib_nax = nil;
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
    id<MTLComputePipelineState> pso_moe_gate_up_q4a_shq8a = nil;
    id<MTLComputePipelineState> pso_moe_down_hc_q4a_shq8a = nil;
    id<MTLComputePipelineState> pso_argmax1 = nil;
    id<MTLComputePipelineState> pso_argmax2 = nil;
    id<MTLComputePipelineState> pso_lm_1bit_s1 = nil;
    id<MTLComputePipelineState> pso_lm_verify_q8a = nil;
    id<MTLComputePipelineState> pso_lm_am1024 = nil;
    id<MTLComputePipelineState> pso_lm_exact_top2048 = nil;
    id<MTLComputePipelineState> pso_lm_am2048 = nil;
    // Track C2: MTP + Batch-B Speculative Verification PSOs
    id<MTLComputePipelineState> pso_gpu_tok_emb_iq4nl = nil;
    id<MTLComputePipelineState> pso_mtp_eh_norm = nil;
    id<MTLComputePipelineState> pso_mtp_eh_proj[2] = {};
    id<MTLComputePipelineState> pso_init_res_hc_b = nil;
    id<MTLComputePipelineState> pso_hc_rms_norm_b = nil;
    id<MTLComputePipelineState> pso_hc_down_b[9] = {};
    id<MTLComputePipelineState> pso_hc_up_mix_b[9] = {};
    id<MTLComputePipelineState> pso_gemv_b[9] = {};
    id<MTLComputePipelineState> pso_gemv_hc_combine_b[9] = {};
    id<MTLComputePipelineState> pso_hc_down_q8a_b[9] = {};
    id<MTLComputePipelineState> pso_hc_up_mix_q8a_b[9] = {};
    id<MTLComputePipelineState> pso_gemv_q8a_b[9] = {};
    id<MTLComputePipelineState> pso_gemv_hc_combine_q8a_b[9] = {};
    id<MTLComputePipelineState> pso_ple_b = nil;
    id<MTLComputePipelineState> pso_dn_conv_l2_b = nil;
    id<MTLComputePipelineState> pso_dn_ssm_b = nil;
    id<MTLComputePipelineState> pso_dn_ssm_commit = nil;
    id<MTLComputePipelineState> pso_qsa_prep_b = nil;
    id<MTLComputePipelineState> pso_qsa_attn_b = nil;
    id<MTLComputePipelineState> pso_moe_router_logits_b[9] = {};
    id<MTLComputePipelineState> pso_moe_router_topk_dedup_b = nil;
    id<MTLComputePipelineState> pso_moe_gate_up_b[9] = {};
    id<MTLComputePipelineState> pso_moe_gate_up_q4a_shq8a_b[9] = {};
    id<MTLComputePipelineState> pso_moe_gate_up_lm2_b[9] = {};
    id<MTLComputePipelineState> pso_moe_gate_up_lm3_b[9] = {};
    id<MTLComputePipelineState> pso_moe_down_2d_b[9] = {};
    id<MTLComputePipelineState> pso_moe_down_2d_q4a_shq8a_b[9] = {};
    id<MTLComputePipelineState> pso_moe_down_2d_q8a_b[9] = {};
    id<MTLComputePipelineState> pso_moe_down_2d_lm2_b[9] = {};
    id<MTLComputePipelineState> pso_moe_down_2d_lm3_b[9] = {};
    id<MTLComputePipelineState> pso_moe_down_reduce_hc_b = nil;
    id<MTLComputePipelineState> pso_wht32_vec2048_b = nil;
    id<MTLComputePipelineState> pso_wht32_moe_mid_b[9] = {};
    id<MTLComputePipelineState> pso_lm_1bit_b_s1[9] = {};
    id<MTLComputePipelineState> pso_lm_verify_b = nil;
    id<MTLComputePipelineState> pso_lm_am1024_b = nil;
    id<MTLComputePipelineState> pso_lm_exact_top2048_b[9] = {};
    id<MTLComputePipelineState> pso_lm_am2048_b = nil;

    // Track D: Metal 4.0 NAX Prefill (PF_MAX_B = 2048) PSOs
    static constexpr uint32_t PF_MAX_B = 2048;
    id<MTLComputePipelineState> pso_pf_f32_to_f16       = nil;
    id<MTLComputePipelineState> pso_pf_init_res_hc      = nil;
    id<MTLComputePipelineState> pso_pf_gemm_q4a_nax     = nil;
    id<MTLComputePipelineState> pso_pf_gemm_q8a_nax     = nil;
    id<MTLComputePipelineState> pso_pf_moe_router_nax   = nil;
    id<MTLComputePipelineState> pso_pf_hc_rms_norm_f16  = nil;
    id<MTLComputePipelineState> pso_pf_hc_down_post     = nil;
    id<MTLComputePipelineState> pso_pf_hc_up_q4a_nax    = nil;
    id<MTLComputePipelineState> pso_pf_hc_up_q8a_nax    = nil;
    id<MTLComputePipelineState> pso_pf_hc_up_apply_f16  = nil;
    id<MTLComputePipelineState> pso_pf_hc_combine_add   = nil;
    id<MTLComputePipelineState> pso_pf_ple              = nil;
    id<MTLComputePipelineState> pso_pf_dn_conv_l2       = nil;
    id<MTLComputePipelineState> pso_pf_dn_conv_hist_upd = nil;
    id<MTLComputePipelineState> pso_pf_dn_ssm_fast      = nil;
    id<MTLComputePipelineState> pso_pf_dn_norm_gate_f16 = nil;
    id<MTLComputePipelineState> pso_pf_dn_ssm_f16       = nil;
    id<MTLComputePipelineState> pso_pf_qsa_prep_qkv     = nil;
    id<MTLComputePipelineState> pso_pf_qsa_pool_ik      = nil;
    id<MTLComputePipelineState> pso_pf_qsa_idx_score    = nil;
    id<MTLComputePipelineState> pso_pf_qsa_idx_topk512  = nil;
    id<MTLComputePipelineState> pso_pf_qsa_attn_f16     = nil;
    id<MTLComputePipelineState> pso_pf_qsa_attn_sp_f16  = nil;
    id<MTLComputePipelineState> pso_pf_moe_topk_bucket  = nil;
    id<MTLComputePipelineState> pso_pf_moe_gather_x_h   = nil;
    id<MTLComputePipelineState> pso_pf_moe_gu_q4a_nax   = nil;
    id<MTLComputePipelineState> pso_pf_moe_dn_q4a_nax   = nil;
    id<MTLComputePipelineState> pso_pf_moe_dn_q8a_nax   = nil;
    id<MTLComputePipelineState> pso_pf_silu_mul_f16     = nil;
    id<MTLComputePipelineState> pso_pf_moe_reduce_hc    = nil;
    id<MTLComputePipelineState> pso_pf_mtp_eh_norm_f16  = nil;
    id<MTLComputePipelineState> pso_pf_mtp_eh_concat    = nil;
    bool use_lm_shortlist = true;
    int  mtp_pos_offset   = 0; // RoPE pos offset for MTP blk.40 (verified empirically)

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
    id<MTLBuffer> buf_cand_ids= nil;     // [1024] U32
    id<MTLBuffer> buf_cand_lg = nil;     // [1024] F32

    // Track C2: Batch-B (MAX_B=8) & MTP (blk.40) Buffers
    static constexpr uint32_t MAX_B = 8;
    id<MTLBuffer> buf_tok_emb_b  = nil;  // [8, 2048] F32 Shared
    id<MTLBuffer> buf_ple_emb_b  = nil;  // [8, 2048] F32 Shared
    id<MTLBuffer> buf_ple_kv_b   = nil;  // [8, 10240] F32
    id<MTLBuffer> buf_res_hc_b   = nil;  // [8, 8192] F32 (also holds final layer-39 h!)
    id<MTLBuffer> buf_xn_b       = nil;  // [8, 8192] F32
    id<MTLBuffer> buf_lo_inj_b   = nil;  // [8, 260] F32
    id<MTLBuffer> buf_mixed_b    = nil;  // [8, 2048] F32
    id<MTLBuffer> buf_mixed_wht_b = nil; // [8, 2048] F32 (WHT32-rotated for LM2/LM3 MoE)
    id<MTLBuffer> buf_qkvz_ba_b  = nil;  // [8, 12352] F32
    id<MTLBuffer> buf_qkv_conv_b = nil;  // [8, 8192] F32
    id<MTLBuffer> buf_attn_out_b = nil;  // [8, 4096] F32
    id<MTLBuffer> buf_qsa_q_b    = nil;  // [8, 4096] F32
    id<MTLBuffer> buf_qsa_gate_b = nil;  // [8, 4096] F32
    id<MTLBuffer> buf_qsa_iq_b   = nil;  // [8, 512] F32
    id<MTLBuffer> buf_qsa_sel_b  = nil;  // [8, 512] U32
    id<MTLBuffer> buf_r_logits_b = nil;  // [8, 257] F32
    id<MTLBuffer> buf_top_slot_b = nil;  // [8, 8] U32 (slot idx u for each (b,k))
    id<MTLBuffer> buf_top_wts_b  = nil;  // [8, 9] F32
    id<MTLBuffer> buf_uniq_ids   = nil;  // [64] U32
    id<MTLBuffer> buf_uniq_masks = nil;  // [64] U32
    id<MTLBuffer> buf_n_uniq     = nil;  // [1] U32
    id<MTLBuffer> buf_moe_mid_b  = nil;  // [65, 8, 512] F32
    id<MTLBuffer> buf_moe_down_part = nil; // [65, 8, 2048] F32 (2D expert-parallel partial down)
    id<MTLBuffer> buf_cand_ids_b = nil;  // [8, 1024] U32
    id<MTLBuffer> buf_cand_lg_b  = nil;  // [8, 1024] F32
    id<MTLBuffer> buf_am_out_b   = nil;  // [8] U32 Shared

    // Rollback & MTP State Buffers
    id<MTLBuffer> buf_ple_conv_snaps = nil;        // [8, 9, 8192] F32
    id<MTLBuffer> buf_dn_conv_snaps[N_RECR] = {};  // [8, 3, 8192] F32
    id<MTLBuffer> buf_dn_ssm_work[N_RECR]   = {};  // [32, 128, 128] F32
    id<MTLBuffer> buf_dn_replay[N_RECR]     = {};  // [8, 6208] F32
    id<MTLBuffer> buf_tok_emb_iq4nl = nil;         // Zero-copy mmap of token_embd.weight
    uint32_t      tok_embd_base_off = 0;           // Page offset into buf_tok_emb_iq4nl
    id<MTLBuffer> buf_draft_toks    = nil;         // [16] U32 Shared (GPU-written MTP draft tokens + refresh tokens)
    bool          have_prefetched_draft = false;
    int32_t       prefetched_cur_tok    = -1;
    uint32_t      prefetched_n_draft    = 0;
    int32_t       prefetched_cand[MAX_B] = {};
    float         prefetched_margin[MAX_B] = {};
    float         mtp_tau0 = 0.0f;
    float         mtp_tau1 = 0.0f;
    float         moe_p_thresh = 1.0f;   // Dynamic top-p MoE routing (1.0 = exact top-8!)
    uint32_t      moe_k_min    = 4u;
    mutable std::vector<uint32_t> pld_ht;
    mutable size_t pld_indexed = 0;
    bool          ngram_enabled         = false;
    id<MTLBuffer> buf_last_h     = nil;            // [8192] F32 (last committed layer-39 res_hc)

    // Track D: Metal 4.0 NAX Prefill Scratch Buffers (PF_MAX_B = 256, ~125 MB total)
    id<MTLBuffer> buf_pf_tok_emb    = nil; // [256, 2048] F32 Shared
    id<MTLBuffer> buf_pf_ple_emb    = nil; // [256, 2048] F32 Shared
    id<MTLBuffer> buf_pf_ple_emb_h  = nil; // [256, 2048] F16
    id<MTLBuffer> buf_pf_pos_thw    = nil; // [256, 3] I32 Shared
    id<MTLBuffer> buf_pf_blk_thw    = nil; // [68, 3] I32 Shared
    id<MTLBuffer> buf_pf_res_hc     = nil; // [256, 8192] F32
    id<MTLBuffer> buf_pf_xn         = nil; // [256, 8192] F32
    id<MTLBuffer> buf_pf_xn_h       = nil; // [256, 8192] F16
    id<MTLBuffer> buf_pf_lo_inj     = nil; // [256, 260] F32
    id<MTLBuffer> buf_pf_lo_h       = nil; // [256, 256] F16
    id<MTLBuffer> buf_pf_hc_gates   = nil; // [256, 8192] F32
    id<MTLBuffer> buf_pf_mixed      = nil; // [256, 2048] F32
    id<MTLBuffer> buf_pf_mixed_h    = nil; // [256, 2048] F16
    id<MTLBuffer> buf_pf_qkvz_ba    = nil; // [256, 12352] F32
    id<MTLBuffer> buf_pf_qkv_conv   = nil; // [256, 8192] F32
    id<MTLBuffer> buf_pf_attn_h     = nil; // [256, 4096] F16
    id<MTLBuffer> buf_pf_qsa_q      = nil; // [256, 4096] F32
    id<MTLBuffer> buf_pf_qsa_gate   = nil; // [256, 4096] F32
    id<MTLBuffer> buf_pf_qsa_iq     = nil; // [256, 512] F32
    id<MTLBuffer> buf_pf_qsa_sc     = nil; // [256, max_seq/4] F32
    id<MTLBuffer> buf_pf_qsa_sel    = nil; // [256, 512] U32
    id<MTLBuffer> buf_pf_proj_y     = nil; // [256, 2048] F32
    id<MTLBuffer> buf_pf_r_logits   = nil; // [256, 257] F32
    id<MTLBuffer> buf_pf_top_ids    = nil; // [256, 8] U32
    id<MTLBuffer> buf_pf_top_wts    = nil; // [256, 9] F32
    id<MTLBuffer> buf_pf_moe_grp    = nil; // PFMoeGroup (~16 KB)
    id<MTLBuffer> buf_pf_moe_x_pack = nil; // [2048, 2048] F16
    id<MTLBuffer> buf_pf_moe_h_pack = nil; // [2048, 512] F16
    id<MTLBuffer> buf_pf_moe_y_pack = nil; // [2048, 2048] F16
    id<MTLBuffer> buf_pf_sh_g       = nil; // [256, 512] F32
    id<MTLBuffer> buf_pf_sh_u       = nil; // [256, 512] F32
    id<MTLBuffer> buf_pf_sh_h       = nil; // [256, 512] F16
    id<MTLBuffer> buf_pf_mtp_eh_cat = nil; // [1024, 4096] F16
    id<MTLBuffer> buf_pf_mtp_res    = nil; // [256, 8192] F32 (MTP blk.40 working res_hc)

    // 3-Tier Exact Prefix KV/SSM Checkpoint Cache (4 rolling 34.7 MB recurrent checkpoints!)
    struct RecurrentCheckpoint {
        std::vector<TokenKey> keys;
        int32_t  next_text_pos = 0;
        uint32_t mtp_kv_len    = 0;
        std::vector<uint8_t> ple_conv;
        std::vector<uint8_t> dn_conv;
        std::vector<uint8_t> dn_ssm;
        std::vector<uint8_t> last_h;
    };
    static constexpr size_t MAX_PREFIX_CKPTS = 4;
    std::vector<RecurrentCheckpoint> prefix_ckpts;
    std::vector<TokenKey> live_seq_keys; // Exact keys currently matching tok_history
    std::vector<TokenKey> live_kv_keys;  // Exact keys currently resident in live GPU QSA+MTP KV!
    int32_t  next_text_pos   = 0;        // Next 3D mRoPE pos for text tokens (tracks vision offsets!)
    uint32_t last_prefix_hit = 0;
    bool     use_nax_prefill = true;
    id<MTLBuffer> buf_mtp_h      = nil;            // [8192] F32 (MTP rolling h)
    id<MTLBuffer> buf_mtp_e_norm = nil;            // [2048] F32
    id<MTLBuffer> buf_mtp_h_norm = nil;            // [8192] F32
    id<MTLBuffer> buf_mtp_k_cache = nil;           // [2, max_seq, 256] F16
    id<MTLBuffer> buf_mtp_v_cache = nil;           // [2, max_seq, 256] F16
    id<MTLBuffer> buf_mtp_ik_raw  = nil;           // [max_seq, 128] F16
    id<MTLBuffer> buf_mtp_ik_pool = nil;           // [max_seq/4, 128] F16
    uint32_t mtp_kv_len = 0;                       // number of committed MTP KV entries
    // Stats for speculative decoding
    uint64_t spec_rounds = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    uint64_t spec_emitted = 0;
    uint64_t spec_depth_acc[8] = {};
    double   spec_ms_draft = 0, spec_ms_verify = 0, spec_ms_commit = 0, spec_ms_refresh = 0;

    // Track E: Native Zero-Dependency Metal 4.0 NAX Vision Engine (mmproj-F16.gguf)
    Qwen4VisionEngine vision;
    std::vector<float> last_vis_embeds;
    uint32_t last_vis_mh = 0, last_vis_mw = 0;
    double   last_vis_ms = 0.0;

    // Persistent Recurrent & KV State Buffers (active session slot; reset per sequence)
    id<MTLBuffer> buf_ple_conv_hist = nil;         // [9 * 8192] F32
    id<MTLBuffer> buf_dn_conv_hist[N_RECR] = {};   // [3 * 8192] F32 per DeltaNet layer
    id<MTLBuffer> buf_dn_ssm_state[N_RECR] = {};   // [32 * 128 * 128] F32 = 2 MB per layer (exact!)
    id<MTLBuffer> buf_qsa_k_cache[N_QSA]  = {};    // [2 * max_seq * 256] F16
    id<MTLBuffer> buf_qsa_v_cache[N_QSA]  = {};    // [2 * max_seq * 256] F16
    id<MTLBuffer> buf_qsa_ik_raw[N_QSA]   = {};    // [max_seq * 128] F16
    id<MTLBuffer> buf_qsa_ik_pool[N_QSA]  = {};    // [(max_seq/4) * 128] F16

    // Standby 2nd GPU KV Slot (lazily allocated on first interleaved cache-miss -> 0.00 ms slot swap!)
    // Protects an active long coding session from eviction by short side requests (e.g. auto_review / titles).
    struct StandbySlot {
        bool allocated = false;
        id<MTLBuffer> buf_ple_conv_hist = nil;
        id<MTLBuffer> buf_dn_conv_hist[N_RECR] = {};
        id<MTLBuffer> buf_dn_ssm_state[N_RECR] = {};
        id<MTLBuffer> buf_last_h = nil;
        id<MTLBuffer> buf_qsa_k_cache[N_QSA]  = {};
        id<MTLBuffer> buf_qsa_v_cache[N_QSA]  = {};
        id<MTLBuffer> buf_qsa_ik_raw[N_QSA]   = {};
        id<MTLBuffer> buf_qsa_ik_pool[N_QSA]  = {};
        id<MTLBuffer> buf_mtp_k_cache = nil;
        id<MTLBuffer> buf_mtp_v_cache = nil;
        id<MTLBuffer> buf_mtp_ik_raw  = nil;
        id<MTLBuffer> buf_mtp_ik_pool = nil;
        std::vector<int32_t> tok_history, pos_t_hist, pos_h_hist, pos_w_hist;
        std::vector<TokenKey> live_seq_keys, live_kv_keys;
        std::vector<RecurrentCheckpoint> prefix_ckpts;
        int32_t  next_text_pos = 0;
        uint32_t mtp_kv_len = 0;
        std::vector<uint32_t> pld_ht;
        size_t   pld_indexed = 0;
        uint64_t last_used_req = 0;
    };
    StandbySlot standby_slot;
    uint64_t req_counter = 0;
    uint64_t active_last_used_req = 0;

    // Fast Speculative Sampling + Anti-Loop Guard (exact Top-1024 Q8A shortlist)
    float    sample_temp = 0.0f;
    float    sample_top_p = 0.95f;
    uint32_t sample_top_k = 20u;
    float    sample_rep_pen = 1.0f;
    float    sample_pres_pen = 0.0f;
    uint32_t sample_rep_window = 512u;
    uint32_t req_gen_start = 0u;
    std::mt19937 rng{std::random_device{}()};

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

    id<MTLComputePipelineState> make_pso_b(const char* name, uint32_t B_val) {
        NSError* err = nil;
        MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
        [fcv setConstantValue:&B_val type:MTLDataTypeUInt atIndex:0];
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]
                                       constantValues:fcv
                                                error:&err];
        if (!fn) {
            throw std::runtime_error(std::string("Missing specialized Metal kernel: ") + name + ": " +
                                     (err ? [[err localizedDescription] UTF8String] : "unknown"));
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            throw std::runtime_error(std::string("Specialized PSO failed for ") + name + ": " +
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

        // 4. Compile Metal shader source (concatenate qwen4_kernels.metal + qwen4_batch_mtp.metal)
        std::ifstream mf(metal_src_path);
        if (!mf) throw std::runtime_error("Cannot open Metal shader: " + metal_src_path);
        std::stringstream mss;
        mss << mf.rdbuf();
        {
            std::string batch_path = metal_src_path;
            auto slash = batch_path.find_last_of('/');
            batch_path = (slash == std::string::npos ? "" : batch_path.substr(0, slash + 1)) + "qwen4_batch_mtp.metal";
            std::ifstream bf(batch_path);
            if (!bf) throw std::runtime_error("Cannot open Metal batch shader: " + batch_path);
            mss << "\n" << bf.rdbuf();
        }
        NSString* src = [NSString stringWithUTF8String:mss.str().c_str()];

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            throw std::runtime_error(std::string("Metal compile error: ") +
                                     [[err localizedDescription] UTF8String]);
        }

        // Compile Metal 4.0 NAX Prefill Shader (MTLLanguageVersion4_0 + mpp::tensor_ops::matmul2d!)
        {
            std::string nax_path = metal_src_path;
            auto slash = nax_path.find_last_of('/');
            nax_path = (slash == std::string::npos ? "" : nax_path.substr(0, slash + 1)) + "qwen4_prefill_nax.metal";
            std::ifstream nf(nax_path);
            if (!nf) throw std::runtime_error("Cannot open Metal 4 NAX prefill shader: " + nax_path);
            std::stringstream nss;
            nss << nf.rdbuf();
            NSString* nsrc = [NSString stringWithUTF8String:nss.str().c_str()];
            MTLCompileOptions* opts4 = [MTLCompileOptions new];
            opts4.mathMode = MTLMathModeFast;
            opts4.languageVersion = MTLLanguageVersion4_0;
            NSError* err4 = nil;
            lib_nax = [device newLibraryWithSource:nsrc options:opts4 error:&err4];
            if (!lib_nax) {
                throw std::runtime_error(std::string("Metal 4.0 NAX compile error: ") +
                                         [[err4 localizedDescription] UTF8String]);
            }
        }
        auto make_pso_nax = [&](const char* name) -> id<MTLComputePipelineState> {
            NSString* fn_name = [NSString stringWithUTF8String:name];
            id<MTLFunction> fn = [lib_nax newFunctionWithName:fn_name];
            if (!fn) throw std::runtime_error(std::string("Missing NAX Metal kernel: ") + name);
            NSError* e = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&e];
            if (!pso) throw std::runtime_error(std::string("NAX PSO failed for ") + name + ": " + [[e localizedDescription] UTF8String]);
            return pso;
        };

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
        pso_moe_gate_up_q4a_shq8a = make_pso("moe_gate_up_silu_q4a_shq8a");
        pso_moe_down_hc_q4a_shq8a = make_pso("moe_down_reduce_hc_q4a_shq8a");
        pso_argmax1           = make_pso("argmax_stage1_kernel");
        pso_argmax2           = make_pso("argmax_stage2_kernel");
        pso_lm_1bit_s1        = make_pso("lm_shortlist_1bit_stage1_kernel");
        pso_lm_verify_q8a     = make_pso("lm_shortlist_verify_q8a_kernel");
        pso_lm_am1024         = make_pso("lm_shortlist_argmax1024_kernel");
        pso_lm_exact_top2048  = make_pso("lm_exact_q8a_top2048_kernel");
        pso_lm_am2048         = make_pso("lm_argmax2048_kernel");
        pso_gpu_tok_emb_iq4nl = make_pso("gpu_tok_emb_iq4nl_kernel");
        pso_mtp_eh_norm       = make_pso("mtp_eh_norm_kernel");
        pso_mtp_eh_proj[0]    = make_pso("mtp_eh_proj_q8a_kernel");
        pso_mtp_eh_proj[1]    = make_pso("mtp_eh_proj_q4a_kernel");
        pso_init_res_hc_b     = make_pso("init_res_hc_batch_kernel");
        pso_hc_rms_norm_b     = make_pso("hc_rms_norm_batch_kernel");
        pso_ple_b             = make_pso("ple_gate_conv_add_batch_kernel");
        pso_dn_conv_l2_b      = make_pso("deltanet_conv_silu_l2_batch_kernel");
        pso_dn_ssm_b          = make_pso("deltanet_ssm_norm_gate_batch_kernel");
        pso_dn_ssm_commit     = make_pso("deltanet_ssm_commit_kernel");
        pso_qsa_prep_b        = make_pso("qsa_prep_kv_batch_kernel");
        pso_qsa_attn_b        = make_pso("qsa_flash_attn_batch_kernel");
        pso_moe_router_topk_dedup_b = make_pso("moe_router_topk_dedup_batch_kernel");
        pso_moe_down_reduce_hc_b    = make_pso("moe_down_reduce_hc_batch_kernel");
        pso_wht32_vec2048_b         = make_pso("wht32_vec2048_batch_kernel");
        pso_lm_verify_b       = make_pso("lm_shortlist_verify_batch_q8a_kernel");
        pso_lm_am1024_b       = make_pso("lm_shortlist_argmax1024_batch_kernel");
        pso_lm_am2048_b       = make_pso("lm_argmax2048_batch_kernel");
        for (uint32_t b = 1; b <= MAX_B; ++b) {
            pso_hc_down_b[b]           = make_pso_b("gemv_q4a_hc_down_inject_batch", b);
            pso_hc_up_mix_b[b]         = make_pso_b("gemv_q4a_hc_up_mix_batch", b);
            pso_gemv_b[b]              = make_pso_b("gemv_q4a_batch", b);
            pso_gemv_hc_combine_b[b]   = make_pso_b("gemv_q4a_hc_combine_batch", b);
            pso_hc_down_q8a_b[b]       = make_pso_b("gemv_q8a_hc_down_inject_batch", b);
            pso_hc_up_mix_q8a_b[b]     = make_pso_b("gemv_q8a_hc_up_mix_batch", b);
            pso_gemv_q8a_b[b]          = make_pso_b("gemv_q8a_batch", b);
            pso_gemv_hc_combine_q8a_b[b] = make_pso_b("gemv_q8a_hc_combine_batch", b);
            pso_moe_router_logits_b[b] = make_pso_b("moe_router_logits_batch_kernel", b);
            pso_moe_gate_up_b[b]       = make_pso_b("moe_gate_up_dedup_batch_q4a", b);
            pso_moe_gate_up_q4a_shq8a_b[b] = make_pso_b("moe_gate_up_dedup_batch_q4a_shq8a", b);
            pso_moe_gate_up_lm2_b[b]   = make_pso_b("moe_gate_up_dedup_batch_lm2", b);
            pso_moe_gate_up_lm3_b[b]   = make_pso_b("moe_gate_up_dedup_batch_lm3", b);
            pso_moe_down_2d_b[b]       = make_pso_b("moe_down_dedup_2d_batch_q4a", b);
            pso_moe_down_2d_q4a_shq8a_b[b] = make_pso_b("moe_down_dedup_2d_batch_q4a_shq8a", b);
            pso_moe_down_2d_q8a_b[b]       = make_pso_b("moe_down_dedup_2d_batch_q8a", b);
            pso_moe_down_2d_lm2_b[b]   = make_pso_b("moe_down_dedup_2d_batch_lm2", b);
            pso_moe_down_2d_lm3_b[b]   = make_pso_b("moe_down_dedup_2d_batch_lm3", b);
            pso_wht32_moe_mid_b[b]     = make_pso_b("wht32_moe_mid_batch_kernel", b);
            pso_lm_1bit_b_s1[b]        = make_pso_b("lm_shortlist_1bit_batch_s1_kernel", b);
            pso_lm_exact_top2048_b[b]  = make_pso_b("lm_exact_q8a_top2048_batch_kernel", b);
        }

        // Track D Metal 4.0 NAX Prefill PSOs
        pso_pf_f32_to_f16       = make_pso_nax("pf_f32_to_f16_kernel");
        pso_pf_init_res_hc      = make_pso_nax("pf_init_res_hc_kernel");
        pso_pf_gemm_q4a_nax     = make_pso_nax("pf_gemm_q4a_nax_kernel");
        pso_pf_gemm_q8a_nax     = make_pso_nax("pf_gemm_q8a_nax_kernel");
        pso_pf_moe_router_nax   = make_pso_nax("pf_moe_router_f16_nax_kernel");
        pso_pf_hc_rms_norm_f16  = make_pso_nax("pf_hc_rms_norm_f16_kernel");
        pso_pf_hc_down_post     = make_pso_nax("pf_hc_down_post_kernel");
        pso_pf_hc_up_q4a_nax    = make_pso_nax("pf_hc_up_q4a_nax_kernel");
        pso_pf_hc_up_q8a_nax    = make_pso_nax("pf_hc_up_q8a_nax_kernel");
        pso_pf_hc_up_apply_f16  = make_pso_nax("pf_hc_up_apply_f16_kernel");
        pso_pf_hc_combine_add   = make_pso_nax("pf_hc_combine_add_kernel");
        pso_pf_ple              = make_pso_nax("pf_ple_gate_conv_add_kernel");
        pso_pf_dn_conv_l2       = make_pso_nax("pf_dn_conv_l2_kernel");
        pso_pf_dn_conv_hist_upd = make_pso_nax("pf_dn_conv_hist_update_kernel");
        pso_pf_dn_ssm_fast      = make_pso_nax("pf_dn_ssm_fast_kernel");
        pso_pf_dn_norm_gate_f16 = make_pso_nax("pf_dn_norm_gate_f16_kernel");
        pso_pf_dn_ssm_f16       = make_pso_nax("pf_dn_ssm_norm_gate_f16_kernel");
        pso_pf_qsa_prep_qkv     = make_pso_nax("pf_qsa_prep_qkv_kernel");
        pso_pf_qsa_pool_ik      = make_pso_nax("pf_qsa_pool_ik_kernel");
        pso_pf_qsa_idx_score    = make_pso_nax("pf_qsa_idx_score_kernel");
        pso_pf_qsa_idx_topk512  = make_pso_nax("pf_qsa_idx_topk512_kernel");
        pso_pf_qsa_attn_f16     = make_pso_nax("pf_qsa_flash_attn_f16_kernel");
        pso_pf_qsa_attn_sp_f16  = make_pso_nax("pf_qsa_flash_attn_sp_f16_kernel");
        pso_pf_moe_topk_bucket  = make_pso_nax("pf_moe_topk_bucket_kernel");
        pso_pf_moe_gather_x_h   = make_pso_nax("pf_moe_gather_x_h_kernel");
        pso_pf_moe_gu_q4a_nax   = make_pso_nax("pf_moe_gu_q4a_nax_kernel");
        pso_pf_moe_dn_q4a_nax   = make_pso_nax("pf_moe_dn_q4a_nax_kernel");
        pso_pf_moe_dn_q8a_nax   = make_pso_nax("pf_moe_dn_q8a_nax_kernel");
        pso_pf_silu_mul_f16     = make_pso_nax("pf_silu_mul_f16_kernel");
        pso_pf_moe_reduce_hc    = make_pso_nax("pf_moe_reduce_hc_kernel");
        pso_pf_mtp_eh_norm_f16  = make_pso_nax("pf_mtp_eh_norm_f16_kernel");
        pso_pf_mtp_eh_concat    = make_pso_nax("pf_mtp_eh_concat_kernel");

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
        buf_am_out   = mkbuf(32 * sizeof(uint32_t));
        buf_cand_ids = mkbuf(2048 * sizeof(uint32_t));
        buf_cand_lg  = mkbuf(2048 * sizeof(float));

        // Batch-B (MAX_B=8) & MTP buffers
        buf_tok_emb_b  = mkbuf(MAX_B * D * sizeof(float));
        buf_ple_emb_b  = mkbuf(MAX_B * D * sizeof(float));
        buf_ple_kv_b   = mkbuf(MAX_B * 10240 * sizeof(float), MTLResourceStorageModePrivate);
        buf_res_hc_b   = mkbuf(MAX_B * HC_DIM * sizeof(float), MTLResourceStorageModePrivate);
        buf_xn_b       = mkbuf(MAX_B * HC_DIM * sizeof(float), MTLResourceStorageModePrivate);
        buf_lo_inj_b   = mkbuf(MAX_B * 260 * sizeof(float), MTLResourceStorageModePrivate);
        buf_mixed_b     = mkbuf(MAX_B * D * sizeof(float), MTLResourceStorageModePrivate);
        buf_mixed_wht_b = mkbuf(MAX_B * D * sizeof(float), MTLResourceStorageModePrivate);
        buf_qkvz_ba_b  = mkbuf(MAX_B * 12352 * sizeof(float), MTLResourceStorageModePrivate);
        buf_qkv_conv_b = mkbuf(MAX_B * 8192 * sizeof(float), MTLResourceStorageModePrivate);
        buf_attn_out_b = mkbuf(MAX_B * 4096 * sizeof(float), MTLResourceStorageModePrivate);
        buf_qsa_q_b    = mkbuf(MAX_B * 4096 * sizeof(float), MTLResourceStorageModePrivate);
        buf_qsa_gate_b = mkbuf(MAX_B * 4096 * sizeof(float), MTLResourceStorageModePrivate);
        buf_qsa_iq_b   = mkbuf(MAX_B * 512 * sizeof(float), MTLResourceStorageModePrivate);
        buf_qsa_sel_b  = mkbuf(MAX_B * 512 * sizeof(uint32_t), MTLResourceStorageModePrivate);
        buf_r_logits_b = mkbuf(MAX_B * 257 * sizeof(float), MTLResourceStorageModePrivate);
        buf_top_slot_b = mkbuf(MAX_B * 8 * sizeof(uint32_t));
        buf_top_wts_b  = mkbuf(MAX_B * 9 * sizeof(float));
        buf_uniq_ids   = mkbuf(64 * sizeof(uint32_t));
        buf_uniq_masks = mkbuf(64 * sizeof(uint32_t));
        buf_n_uniq     = mkbuf(sizeof(uint32_t));
        buf_moe_mid_b  = mkbuf(65 * MAX_B * 512 * sizeof(float), MTLResourceStorageModePrivate);
        buf_moe_down_part = mkbuf(65 * MAX_B * D * sizeof(float), MTLResourceStorageModePrivate);
        buf_cand_ids_b = mkbuf(MAX_B * 2048 * sizeof(uint32_t));
        buf_cand_lg_b  = mkbuf(MAX_B * 2048 * sizeof(float));
        buf_am_out_b   = mkbuf(MAX_B * sizeof(uint32_t));

        buf_ple_conv_snaps = mkbuf(MAX_B * 9 * HC_DIM * sizeof(float), MTLResourceStorageModePrivate);
        for (uint32_t i = 0; i < N_RECR; ++i) {
            buf_dn_conv_snaps[i] = mkbuf(MAX_B * 3 * 8192 * sizeof(float), MTLResourceStorageModePrivate);
            buf_dn_ssm_work[i]   = mkbuf(32 * 128 * 128 * sizeof(float));
            buf_dn_replay[i]     = mkbuf(MAX_B * 6208 * sizeof(float), MTLResourceStorageModePrivate);
        }
        buf_last_h      = mkbuf(HC_DIM * sizeof(float)); // Shared for 0.03 ms checkpoint snap!

        // Track D: Metal 4.0 NAX Prefill Scratch Buffers (PF_MAX_B = 256, +1 row for shifted MTP!)
        buf_pf_tok_emb    = mkbuf((PF_MAX_B + 1) * D * sizeof(float));
        buf_pf_ple_emb    = mkbuf(PF_MAX_B * D * sizeof(float));
        buf_pf_ple_emb_h  = mkbuf(PF_MAX_B * D * sizeof(uint16_t), MTLResourceStorageModePrivate);
        buf_pf_pos_thw    = mkbuf(PF_MAX_B * 3 * sizeof(int32_t));
        buf_pf_blk_thw    = mkbuf((PF_MAX_B / 4 + 8) * 3 * sizeof(int32_t));
        buf_pf_res_hc     = mkbuf(PF_MAX_B * HC_DIM * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_xn         = mkbuf(PF_MAX_B * HC_DIM * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_xn_h       = mkbuf(PF_MAX_B * HC_DIM * sizeof(uint16_t), MTLResourceStorageModePrivate);
        buf_pf_lo_inj     = mkbuf(PF_MAX_B * 260 * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_lo_h       = mkbuf(PF_MAX_B * 256 * sizeof(uint16_t), MTLResourceStorageModePrivate);
        buf_pf_hc_gates   = mkbuf(PF_MAX_B * HC_DIM * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_mixed      = mkbuf(PF_MAX_B * D * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_mixed_h    = mkbuf(PF_MAX_B * D * sizeof(uint16_t), MTLResourceStorageModePrivate);
        buf_pf_qkvz_ba    = mkbuf(PF_MAX_B * 12352 * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_qkv_conv   = mkbuf(PF_MAX_B * 8192 * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_attn_h     = mkbuf(PF_MAX_B * 4096 * sizeof(uint16_t), MTLResourceStorageModePrivate);
        buf_pf_qsa_q      = mkbuf(PF_MAX_B * 4096 * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_qsa_gate   = mkbuf(PF_MAX_B * 4096 * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_qsa_iq     = mkbuf(PF_MAX_B * 512 * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_qsa_sc     = mkbuf((size_t)1024 * (max_seq / 4) * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_qsa_sel    = mkbuf(PF_MAX_B * 512 * sizeof(uint32_t), MTLResourceStorageModePrivate);
        buf_pf_proj_y     = mkbuf(PF_MAX_B * D * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_r_logits   = mkbuf(PF_MAX_B * 257 * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_top_ids    = mkbuf(PF_MAX_B * 8 * sizeof(uint32_t), MTLResourceStorageModePrivate);
        buf_pf_top_wts    = mkbuf(PF_MAX_B * 9 * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_moe_grp    = mkbuf(131072, MTLResourceStorageModePrivate);
        buf_pf_moe_x_pack = mkbuf((size_t)PF_MAX_B * 8 * D * sizeof(uint16_t), MTLResourceStorageModePrivate);
        buf_pf_moe_h_pack = mkbuf((size_t)PF_MAX_B * 8 * 512 * sizeof(uint16_t), MTLResourceStorageModePrivate);
        buf_pf_moe_y_pack = mkbuf((size_t)PF_MAX_B * 8 * D * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_sh_g       = mkbuf(PF_MAX_B * 512 * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_sh_u       = mkbuf(PF_MAX_B * 512 * sizeof(float), MTLResourceStorageModePrivate);
        buf_pf_sh_h       = mkbuf(PF_MAX_B * 512 * sizeof(uint16_t), MTLResourceStorageModePrivate);
        buf_pf_mtp_eh_cat = mkbuf((size_t)PF_MAX_B * 4 * 4096 * sizeof(uint16_t), MTLResourceStorageModePrivate);
        buf_pf_mtp_res    = mkbuf(PF_MAX_B * HC_DIM * sizeof(float), MTLResourceStorageModePrivate);
        buf_draft_toks  = mkbuf(32 * sizeof(uint32_t));
        {
            uintptr_t ptr_u = (uintptr_t)tok_embd_ptr;
            size_t ps = (size_t)getpagesize();
            uintptr_t base_u = ptr_u & ~(ps - 1);
            tok_embd_base_off = (uint32_t)(ptr_u - base_u);
            size_t table_bytes = (size_t)VOCAB * (D / 32) * 18;
            size_t map_len = align_up(tok_embd_base_off + table_bytes, ps);
            buf_tok_emb_iq4nl = [device newBufferWithBytesNoCopy:(void*)base_u
                                                          length:map_len
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
            if (!buf_tok_emb_iq4nl) throw std::runtime_error("Failed to wrap token_embd.weight as zero-copy MTLBuffer");
        }
        buf_mtp_h       = mkbuf(HC_DIM * sizeof(float), MTLResourceStorageModePrivate);
        buf_mtp_e_norm  = mkbuf(D * sizeof(float), MTLResourceStorageModePrivate);
        buf_mtp_h_norm  = mkbuf(HC_DIM * sizeof(float), MTLResourceStorageModePrivate);
        buf_mtp_k_cache = mkbuf((size_t)2 * max_seq * 256 * sizeof(uint16_t));
        buf_mtp_v_cache = mkbuf((size_t)2 * max_seq * 256 * sizeof(uint16_t));
        buf_mtp_ik_raw  = mkbuf((size_t)max_seq * 128 * sizeof(uint16_t));
        buf_mtp_ik_pool = mkbuf((size_t)(max_seq / 4) * 128 * sizeof(uint16_t));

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
                quant_mode_name(qmode),
                max_seq, (double)pack_size / 1e9);
    }

    void reset() {
        tok_history.clear();
        pos_t_hist.clear();
        pos_h_hist.clear();
        pos_w_hist.clear();
        live_seq_keys.clear();
        next_text_pos = 0;
        mtp_kv_len = 0;
        have_prefetched_draft = false;
        prefetched_cur_tok = -1;
        prefetched_n_draft = 0;
        pld_indexed = 0;
        if (!pld_ht.empty()) std::fill(pld_ht.begin(), pld_ht.end(), 0u);
        spec_rounds = spec_drafted = spec_accepted = spec_emitted = 0;
        std::memset(spec_depth_acc, 0, sizeof(spec_depth_acc));
        spec_ms_draft = spec_ms_verify = spec_ms_commit = spec_ms_refresh = 0;
        std::memset([buf_ple_conv_hist contents], 0, [buf_ple_conv_hist length]);
        for (uint32_t i = 0; i < N_RECR; ++i) {
            std::memset([buf_dn_conv_hist[i] contents], 0, [buf_dn_conv_hist[i] length]);
            std::memset([buf_dn_ssm_state[i] contents], 0, [buf_dn_ssm_state[i] length]);
        }
    }

    void alloc_standby_slot() {
        if (standby_slot.allocated) return;
        auto mkbuf = [&](size_t sz, MTLResourceOptions opts = MTLResourceStorageModeShared) -> id<MTLBuffer> {
            id<MTLBuffer> b = [device newBufferWithLength:std::max<size_t>(sz, 16) options:opts];
            if (!b) throw std::runtime_error("Standby slot MTLBuffer alloc failed (" + std::to_string(sz) + " B)");
            return b;
        };
        standby_slot.buf_last_h      = mkbuf(HC_DIM * sizeof(float));
        standby_slot.buf_mtp_k_cache = mkbuf((size_t)2 * max_seq * 256 * sizeof(uint16_t));
        standby_slot.buf_mtp_v_cache = mkbuf((size_t)2 * max_seq * 256 * sizeof(uint16_t));
        standby_slot.buf_mtp_ik_raw  = mkbuf((size_t)max_seq * 128 * sizeof(uint16_t));
        standby_slot.buf_mtp_ik_pool = mkbuf((size_t)(max_seq / 4) * 128 * sizeof(uint16_t));
        standby_slot.buf_ple_conv_hist = mkbuf(9 * HC_DIM * sizeof(float));
        for (uint32_t i = 0; i < N_RECR; ++i) {
            standby_slot.buf_dn_conv_hist[i] = mkbuf(3 * 8192 * sizeof(float));
            standby_slot.buf_dn_ssm_state[i] = mkbuf(32 * 128 * 128 * sizeof(float));
        }
        for (uint32_t i = 0; i < N_QSA; ++i) {
            standby_slot.buf_qsa_k_cache[i] = mkbuf((size_t)2 * max_seq * 256 * sizeof(uint16_t));
            standby_slot.buf_qsa_v_cache[i] = mkbuf((size_t)2 * max_seq * 256 * sizeof(uint16_t));
            standby_slot.buf_qsa_ik_raw[i]  = mkbuf((size_t)max_seq * 128 * sizeof(uint16_t));
            standby_slot.buf_qsa_ik_pool[i] = mkbuf((size_t)(max_seq / 4) * 128 * sizeof(uint16_t));
        }
        standby_slot.allocated = true;
        fprintf(stderr, "[qwen4-metal4] Allocated standby 2nd KV slot (max_seq=%u) for interleaved sessions\n", max_seq);
    }

    void swap_active_with_standby() {
        have_prefetched_draft = false;
        prefetched_cur_tok = -1;
        prefetched_n_draft = 0;
        std::swap(buf_ple_conv_hist, standby_slot.buf_ple_conv_hist);
        std::swap(buf_last_h, standby_slot.buf_last_h);
        for (uint32_t i = 0; i < N_RECR; ++i) {
            std::swap(buf_dn_conv_hist[i], standby_slot.buf_dn_conv_hist[i]);
            std::swap(buf_dn_ssm_state[i], standby_slot.buf_dn_ssm_state[i]);
        }
        for (uint32_t i = 0; i < N_QSA; ++i) {
            std::swap(buf_qsa_k_cache[i], standby_slot.buf_qsa_k_cache[i]);
            std::swap(buf_qsa_v_cache[i], standby_slot.buf_qsa_v_cache[i]);
            std::swap(buf_qsa_ik_raw[i],  standby_slot.buf_qsa_ik_raw[i]);
            std::swap(buf_qsa_ik_pool[i], standby_slot.buf_qsa_ik_pool[i]);
        }
        std::swap(buf_mtp_k_cache, standby_slot.buf_mtp_k_cache);
        std::swap(buf_mtp_v_cache, standby_slot.buf_mtp_v_cache);
        std::swap(buf_mtp_ik_raw,  standby_slot.buf_mtp_ik_raw);
        std::swap(buf_mtp_ik_pool, standby_slot.buf_mtp_ik_pool);
        std::swap(tok_history, standby_slot.tok_history);
        std::swap(pos_t_hist,  standby_slot.pos_t_hist);
        std::swap(pos_h_hist,  standby_slot.pos_h_hist);
        std::swap(pos_w_hist,  standby_slot.pos_w_hist);
        std::swap(live_seq_keys, standby_slot.live_seq_keys);
        std::swap(live_kv_keys,  standby_slot.live_kv_keys);
        std::swap(prefix_ckpts,  standby_slot.prefix_ckpts);
        std::swap(next_text_pos, standby_slot.next_text_pos);
        std::swap(mtp_kv_len,    standby_slot.mtp_kv_len);
        std::swap(pld_ht,        standby_slot.pld_ht);
        std::swap(pld_indexed,   standby_slot.pld_indexed);
        std::swap(active_last_used_req, standby_slot.last_used_req);
    }

    // Detect runaway periodic repetition in current response's generated tokens (never fires on normal code/evals!).
    // Returns the token ID that would extend a >=6x exact cycle (>=30 tokens), or -1 if no loop.
    int32_t detect_rep_loop_tok(uint32_t hist_end) const {
        if (hist_end <= req_gen_start) return -1;
        uint32_t gen_len = hist_end - req_gen_start;
        if (gen_len < 32) return -1;
        const int32_t* g = tok_history.data() + req_gen_start;
        // Period 1: >= 32 identical tokens in a row
        {
            int32_t last = g[gen_len - 1];
            bool all_same = true;
            for (uint32_t k = 2; k <= 32; ++k) {
                if (g[gen_len - k] != last) { all_same = false; break; }
            }
            if (all_same) return last;
        }
        // Period P in [2..160]: >= 6 copies for short cycles (<16 toks, span >=30) or >= 4 copies for multi-line cycles (16..160 toks)
        uint32_t max_p = std::min<uint32_t>(160u, gen_len / 4u);
        for (uint32_t p = 2; p <= max_p; ++p) {
            uint32_t reps = (p < 5) ? ((30u + p - 1u) / p) : ((p < 16) ? 6u : 4u);
            uint32_t span = reps * p;
            if (span > gen_len) continue;
            bool match = true;
            for (uint32_t off = 0; off < span - p; ++off) {
                if (g[gen_len - 1 - off] != g[gen_len - 1 - off - p]) { match = false; break; }
            }
            if (match) return g[gen_len - p];
        }
        return -1;
    }

    // Build exact Top-K / Top-P / presence+repeat-penalty probability distribution from Exact Top-2048 or Shortlist (< 0.02 ms!).
    void build_shortlist_dist(
            const uint32_t* c_ids,
            const float*    c_lgs,
            uint32_t        n_cand,
            uint32_t        hist_end,
            std::vector<std::pair<int32_t, float>>& dist,
            int32_t         banned_tok = -1) const {
        dist.clear();
        struct Cand { int32_t id; float lg; };
        Cand buf[2048];
        uint32_t n = 0;
        const bool apply_rp = (sample_rep_pen > 1.0001f && hist_end > req_gen_start);
        const bool apply_pp = (sample_pres_pen > 1e-5f && hist_end > req_gen_start);
        std::unordered_set<int32_t> seen;
        if (apply_rp || apply_pp) {
            uint32_t gen_len = hist_end - req_gen_start;
            uint32_t w0 = req_gen_start + (gen_len > sample_rep_window ? (gen_len - sample_rep_window) : 0);
            seen.reserve((hist_end - w0) * 2 + 16);
            for (uint32_t j = w0; j < hist_end; ++j) seen.insert(tok_history[j]);
        }
        if (n_cand > 2048u) n_cand = 2048u;
        for (uint32_t i = 0; i < n_cand; ++i) {
            int32_t id = (int32_t)c_ids[i];
            if (id == banned_tok) continue;
            float lg = c_lgs[i];
            if ((apply_rp || apply_pp) && seen.find(id) != seen.end()) {
                if (apply_rp) lg = (lg > 0.0f) ? (lg / sample_rep_pen) : (lg * sample_rep_pen);
                if (apply_pp) lg -= sample_pres_pen;
            }
            buf[n++] = {id, lg};
        }
        if (n == 0) {
            dist.push_back({(int32_t)c_ids[0], 1.0f});
            return;
        }
        uint32_t k = (sample_top_k > 0 && sample_top_k < n) ? sample_top_k : std::min<uint32_t>(n, 64u);
        std::partial_sort(buf, buf + k, buf + n, [](const Cand& a, const Cand& b) { return a.lg > b.lg; });
        float inv_t = 1.0f / std::max(sample_temp, 1e-5f);
        float mx = buf[0].lg;
        float sum = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {
            float p = std::exp((buf[i].lg - mx) * inv_t);
            dist.push_back({buf[i].id, p});
            sum += p;
        }
        float inv_s = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
        for (auto& kv : dist) kv.second *= inv_s;
        if (sample_top_p > 0.0f && sample_top_p < 0.9999f && dist.size() > 1) {
            float cum = 0.0f;
            size_t cut = 1;
            for (size_t i = 0; i < dist.size(); ++i) {
                cum += dist[i].second;
                cut = i + 1;
                if (cum >= sample_top_p) break;
            }
            dist.resize(cut);
            float ns = 0.0f;
            for (const auto& kv : dist) ns += kv.second;
            if (ns > 0.0f) {
                for (auto& kv : dist) kv.second /= ns;
            }
        }
    }

    int32_t sample_from_dist(const std::vector<std::pair<int32_t, float>>& dist, int32_t exclude_tok) {
        float sum = 0.0f;
        for (const auto& kv : dist) {
            if (kv.first != exclude_tok) sum += kv.second;
        }
        if (sum <= 0.0f) return dist[0].first;
        std::uniform_real_distribution<float> u(0.0f, sum);
        float r = u(rng);
        float acc = 0.0f;
        int32_t last = dist[0].first;
        for (const auto& kv : dist) {
            if (kv.first == exclude_tok) continue;
            last = kv.first;
            acc += kv.second;
            if (r <= acc) return kv.first;
        }
        return last;
    }

    int32_t best_non_banned_shortlist(const uint32_t* c_ids, const float* c_lgs, uint32_t n_cand, int32_t banned_tok) const {
        float bv = -1e30f;
        int32_t bi = (int32_t)c_ids[0];
        for (uint32_t i = 0; i < n_cand; ++i) {
            int32_t id = (int32_t)c_ids[i];
            if (id == banned_tok) continue;
            if (c_lgs[i] > bv) { bv = c_lgs[i]; bi = id; }
        }
        return bi;
    }

    void record_live_key(uint32_t pos, const TokenKey& k) {
        if (pos < live_kv_keys.size()) {
            if (live_kv_keys[pos] != k) {
                live_kv_keys.resize(pos);
                live_kv_keys.push_back(k);
            }
        } else if (pos == live_kv_keys.size()) {
            live_kv_keys.push_back(k);
        } else {
            live_kv_keys.resize(pos + 1);
            live_kv_keys[pos] = k;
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
        uint32_t pos = (uint32_t)tok_history.size();
        tok_history.push_back(tok);
        pos_t_hist.push_back(pos_t);
        pos_h_hist.push_back(pos_h);
        pos_w_hist.push_back(pos_w);
        TokenKey tk{tok, pos_t, pos_h, pos_w, 0};
        live_seq_keys.push_back(tk);
        record_live_key(pos, tk);
        next_text_pos = std::max(next_text_pos, std::max({pos_t, pos_h, pos_w}) + 1);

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

    void encode_lm_shortlist(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_buf,
                             id<MTLBuffer> out_buf = nil, size_t out_off = 0) {
        if (!out_buf) { out_buf = buf_am_out; out_off = 0; }
        uint32_t v_val = VOCAB;
        [enc setComputePipelineState:pso_lm_1bit_s1];
        [enc setBuffer:weight_bufs[hdr.lm_1bit.buf_idx] offset:hdr.lm_1bit.q_off atIndex:0];
        [enc setBuffer:weight_bufs[hdr.lm_1bit.buf_idx] offset:hdr.lm_1bit.s_off atIndex:1];
        [enc setBuffer:x_buf offset:0 atIndex:2];
        [enc setBuffer:buf_cand_ids offset:0 atIndex:3];
        [enc setBytes:&v_val length:sizeof(uint32_t) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso_lm_verify_q8a];
        [enc setBuffer:weight_bufs[hdr.lm_head.buf_idx] offset:hdr.lm_head.q_off atIndex:0];
        [enc setBuffer:weight_bufs[hdr.lm_head.buf_idx] offset:hdr.lm_head.s_off atIndex:1];
        [enc setBuffer:x_buf offset:0 atIndex:2];
        [enc setBuffer:buf_cand_ids offset:0 atIndex:3];
        [enc setBuffer:buf_cand_lg offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso_lm_am1024];
        [enc setBuffer:buf_cand_ids offset:0 atIndex:0];
        [enc setBuffer:buf_cand_lg offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:out_off atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Run ONE token step through all 40 layers + optional LM head + argmax
    // compute_logits_mode: 0 = skip LM, 1 = fast 1-bit shortlist + exact Q8A verify (greedy), 2 = full exact 248K logits
    int32_t step(int32_t tok, int compute_logits_mode = 1, int32_t pos_t = -1, int32_t pos_h = -1, int32_t pos_w = -1) {
        const uint32_t pos = (uint32_t)tok_history.size();
        if (pos >= max_seq) throw std::runtime_error("Context exceeded max_seq");
        if (pos_t < 0) { pos_t = next_text_pos; pos_h = next_text_pos; pos_w = next_text_pos; }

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
                bool mix_shq8a = (L.ffn_gate_exps.fmt == PACK_Q4A && L.ffn_gate_shexp.fmt == PACK_Q8A);
                [enc setComputePipelineState:(mix_shq8a ? pso_moe_gate_up_q4a_shq8a : pso_moe_gate_up[L.ffn_gate_exps.fmt])];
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
                bool mix_dn_shq8a = (L.ffn_down_exps.fmt == PACK_Q4A && L.ffn_down_shexp.fmt == PACK_Q8A);
                [enc setComputePipelineState:(mix_dn_shq8a ? pso_moe_down_hc_q4a_shq8a : pso_moe_down_hc[L.ffn_down_exps.fmt])];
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

            if (compute_logits_mode > 0) {
                // Save layer-39 res_hc into buf_last_h so MTP can immediately draft after step()!
                // (Copy via blit after compute encoder or keep res_hc intact until next step)
                encode_hc_mix(enc, hdr.out_hc_norm, hdr.out_hc_down, hdr.out_hc_up);
                if (compute_logits_mode == 1 && hdr.lm_head.fmt == PACK_Q8A) {
                    uint32_t v_val = VOCAB;
                    [enc setComputePipelineState:pso_lm_exact_top2048];
                    [enc setBuffer:weight_bufs[hdr.lm_head.buf_idx] offset:hdr.lm_head.q_off atIndex:0];
                    [enc setBuffer:weight_bufs[hdr.lm_head.buf_idx] offset:hdr.lm_head.s_off atIndex:1];
                    [enc setBuffer:buf_mixed offset:0 atIndex:2];
                    [enc setBuffer:buf_cand_ids offset:0 atIndex:3];
                    [enc setBuffer:buf_cand_lg offset:0 atIndex:4];
                    [enc setBytes:&v_val length:sizeof(uint32_t) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_lm_am2048];
                    [enc setBuffer:buf_cand_ids offset:0 atIndex:0];
                    [enc setBuffer:buf_cand_lg offset:0 atIndex:1];
                    [enc setBuffer:buf_am_out offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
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
            }

            [enc endEncoding];
            {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:buf_res_hc sourceOffset:0 toBuffer:buf_last_h destinationOffset:0 size:HC_DIM * sizeof(float)];
                [blit endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
        }

        return (compute_logits_mode > 0) ? (int32_t)((const uint32_t*)[buf_am_out contents])[0] : 0;
    }

    // ========================================================================
    // Track C2: GPU-Resident 1-Layer MTP (blk.40) + Batch-B Speculative Engine
    // ========================================================================
    void prepare_cpu_tok_emb(int32_t tok, float* dst) {
        const size_t tok_row_bytes = (D / 32) * 18;
        const uint8_t* tok_src = (const uint8_t*)tok_embd_ptr + (size_t)tok * tok_row_bytes;
        dequantize_row(tok_src, tok_embd_tensor->type, dst, D);
    }

    void prepare_cpu_batch_inputs(const int32_t* toks, uint32_t B) {
        float* emb_dst = (float*)[buf_tok_emb_b contents];
        float* ple_dst = (float*)[buf_ple_emb_b contents];
        const size_t ple_row_bytes = (PLE_HDIM / 32) * 18;
        const uint8_t* ple_base = (const uint8_t*)ple_embd_ptr;

        for (uint32_t b = 0; b < B; ++b) {
            int32_t tok = toks[b];
            prepare_cpu_tok_emb(tok, emb_dst + b * D);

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
            uint32_t pos = (uint32_t)tok_history.size();
            int32_t rp = next_text_pos++;
            tok_history.push_back(tok);
            pos_t_hist.push_back(rp);
            pos_h_hist.push_back(rp);
            pos_w_hist.push_back(rp);
            TokenKey tk{tok, rp, rp, rp, 0};
            live_seq_keys.push_back(tk);
            record_live_key(pos, tk);

            float* pd = ple_dst + b * D;
            for (int n = 2; n <= 3; ++n) {
                uint64_t mixed = (uint64_t)ctx[0] * ple_mults[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * ple_mults[j];
                const int base_h = (n - 2) * 8;
                for (int g = 0; g < 8; ++g) {
                    const int h = base_h + g;
                    const uint64_t row = (mixed % ple_head_vocabs[h]) + ple_head_offsets[h];
                    dequantize_row(ple_base + row * ple_row_bytes,
                                   ple_embd_tensor->type,
                                   pd + h * PLE_HDIM,
                                   PLE_HDIM);
                }
            }
        }
    }

    // Encode 1 GPU-resident blk.40 MTP step directly inside an existing compute encoder!
    // Zero CPU syncs, zero blits! Reads tok_ids[in_tok_slot] via GPU IQ4_NL lookup,
    // updates MTP KV at mtp_pos, writes updated hidden state into buf_res_hc,
    // and optionally writes draft token argmax directly to buf_draft_toks[out_tok_slot]!
    void encode_mtp_step_gpu(
            id<MTLComputeCommandEncoder> enc,
            uint32_t in_tok_slot,
            uint32_t mtp_pos,
            id<MTLBuffer> h_in_buf,
            size_t h_in_off,
            bool compute_draft_tok,
            uint32_t k_draft,
            uint32_t out_tok_slot) {
        if (mtp_pos >= max_seq) throw std::runtime_error("MTP pos exceeded max_seq");
        const MTPWeights& M = hdr.mtp;
        const LayerWeights& L = M.layer;
        int32_t rope_delta = next_text_pos - (int32_t)tok_history.size();
        int32_t rpos_t = ((mtp_pos < pos_t_hist.size()) ? pos_t_hist[mtp_pos] : ((int32_t)mtp_pos + rope_delta)) + mtp_pos_offset;
        int32_t rpos_h = ((mtp_pos < pos_h_hist.size()) ? pos_h_hist[mtp_pos] : ((int32_t)mtp_pos + rope_delta)) + mtp_pos_offset;
        int32_t rpos_w = ((mtp_pos < pos_w_hist.size()) ? pos_w_hist[mtp_pos] : ((int32_t)mtp_pos + rope_delta)) + mtp_pos_offset;
        uint32_t blk_start = (mtp_pos >> 2) << 2;
        int32_t pool_t = ((blk_start < pos_t_hist.size()) ? pos_t_hist[blk_start] : ((int32_t)blk_start + rope_delta)) + mtp_pos_offset;
        int32_t pool_h = ((blk_start < pos_h_hist.size()) ? pos_h_hist[blk_start] : ((int32_t)blk_start + rope_delta)) + mtp_pos_offset;
        int32_t pool_w = ((blk_start < pos_w_hist.size()) ? pos_w_hist[blk_start] : ((int32_t)blk_start + rope_delta)) + mtp_pos_offset;

        // 0. 1-microsecond GPU IQ4_NL token embedding gather
        [enc setComputePipelineState:pso_gpu_tok_emb_iq4nl];
        [enc setBuffer:buf_tok_emb_iq4nl offset:0 atIndex:0];
        [enc setBuffer:buf_draft_toks offset:0 atIndex:1];
        [enc setBuffer:buf_tok_emb offset:0 atIndex:2];
        [enc setBytes:&in_tok_slot length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&tok_embd_base_off length:sizeof(uint32_t) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        // 1. enorm(tok_emb) & hnorm(h_in) -> eh_proj -> buf_res_hc
        [enc setComputePipelineState:pso_mtp_eh_norm];
        [enc setBuffer:buf_tok_emb offset:0 atIndex:0];
        [enc setBuffer:h_in_buf offset:h_in_off atIndex:1];
        [enc setBuffer:weight_bufs[M.enorm.buf_idx] offset:M.enorm.q_off atIndex:2];
        [enc setBuffer:weight_bufs[M.hnorm.buf_idx] offset:M.hnorm.q_off atIndex:3];
        [enc setBuffer:buf_mtp_e_norm offset:0 atIndex:4];
        [enc setBuffer:buf_mtp_h_norm offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_mtp_eh_proj[M.eh_proj.fmt]];
        [enc setBuffer:weight_bufs[M.eh_proj.buf_idx] offset:M.eh_proj.q_off atIndex:0];
        [enc setBuffer:weight_bufs[M.eh_proj.buf_idx] offset:M.eh_proj.s_off atIndex:1];
        [enc setBuffer:buf_mtp_e_norm offset:0 atIndex:2];
        [enc setBuffer:buf_mtp_h_norm offset:0 atIndex:3];
        [enc setBuffer:buf_res_hc offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 2. blk.40 HC Attn Mix + QSA + HC Combine
        encode_hc_mix(enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up);
        encode_gemv(enc, L.qsa_qkv_idx, buf_mixed, buf_qkvz_ba);

        QSAPrepParams qpp{mtp_pos, rpos_t, rpos_h, rpos_w, pool_t, pool_h, pool_w, max_seq};
        [enc setComputePipelineState:pso_qsa_prep];
        [enc setBuffer:buf_qkvz_ba offset:0 atIndex:0];
        [enc setBuffer:weight_bufs[L.qsa_q_norm.buf_idx]  offset:L.qsa_q_norm.q_off atIndex:1];
        [enc setBuffer:weight_bufs[L.qsa_k_norm.buf_idx]  offset:L.qsa_k_norm.q_off atIndex:2];
        [enc setBuffer:weight_bufs[L.qsa_iq_norm.buf_idx] offset:L.qsa_iq_norm.q_off atIndex:3];
        [enc setBuffer:weight_bufs[L.qsa_ik_norm.buf_idx] offset:L.qsa_ik_norm.q_off atIndex:4];
        [enc setBuffer:buf_qsa_q offset:0 atIndex:5];
        [enc setBuffer:buf_qsa_gate offset:0 atIndex:6];
        [enc setBuffer:buf_mtp_k_cache offset:0 atIndex:7];
        [enc setBuffer:buf_mtp_v_cache offset:0 atIndex:8];
        [enc setBuffer:buf_qsa_iq offset:0 atIndex:9];
        [enc setBuffer:buf_mtp_ik_raw offset:0 atIndex:10];
        [enc setBuffer:buf_mtp_ik_pool offset:0 atIndex:11];
        [enc setBytes:&qpp length:sizeof(QSAPrepParams) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(23, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // FAST-PATH: When only populating blk.40 MTP KV (refresh/prefill), QSA attn + MoE output
        // is never read again! Skipping it is 100% bit-exact and 5-10x faster!
        if (!compute_draft_tok) return;

        uint32_t seq_len = mtp_pos + 1;
        uint32_t n_pool  = seq_len / 4;
        bool use_sparse  = (seq_len > 2048 && n_pool > 512);
        if (use_sparse) {
            [enc setComputePipelineState:pso_qsa_idx_score];
            [enc setBuffer:buf_qsa_iq offset:0 atIndex:0];
            [enc setBuffer:buf_mtp_ik_pool offset:0 atIndex:1];
            [enc setBuffer:buf_qsa_sc offset:0 atIndex:2];
            [enc setBytes:&n_pool length:sizeof(uint32_t) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n_pool + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_qsa_idx_topk];
            [enc setBuffer:buf_qsa_sc offset:0 atIndex:0];
            [enc setBuffer:buf_qsa_sel offset:0 atIndex:1];
            [enc setBytes:&n_pool length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        QSAAttnParams qap{seq_len, max_seq, use_sparse ? 1u : 0u, n_pool};
        [enc setComputePipelineState:pso_qsa_attn];
        [enc setBuffer:buf_qsa_q offset:0 atIndex:0];
        [enc setBuffer:buf_qsa_gate offset:0 atIndex:1];
        [enc setBuffer:buf_mtp_k_cache offset:0 atIndex:2];
        [enc setBuffer:buf_mtp_v_cache offset:0 atIndex:3];
        [enc setBuffer:buf_qsa_sel offset:0 atIndex:4];
        [enc setBuffer:buf_attn_out offset:0 atIndex:5];
        [enc setBytes:&qap length:sizeof(QSAAttnParams) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_gemv_hc_combine(enc, L.qsa_out, buf_attn_out);

        // 3. blk.40 HC FFN Mix + MoE
        encode_hc_mix(enc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up);

        [enc setComputePipelineState:pso_moe_router_logits];
        [enc setBuffer:weight_bufs[L.ffn_router.buf_idx] offset:L.ffn_router.q_off atIndex:0];
        [enc setBuffer:weight_bufs[L.ffn_shgate.buf_idx] offset:L.ffn_shgate.q_off atIndex:1];
        [enc setBuffer:buf_mixed offset:0 atIndex:2];
        [enc setBuffer:buf_r_logits offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(129, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        if (k_draft >= 8 || L.ffn_gate_exps.fmt != PACK_Q4A) {
            [enc setComputePipelineState:pso_moe_router_topk];
            [enc setBuffer:buf_r_logits offset:0 atIndex:0];
            [enc setBuffer:buf_top_ids offset:0 atIndex:1];
            [enc setBuffer:buf_top_wts offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            bool mix_gu = (L.ffn_gate_exps.fmt == PACK_Q4A && L.ffn_gate_shexp.fmt == PACK_Q8A);
            [enc setComputePipelineState:(mix_gu ? pso_moe_gate_up_q4a_shq8a : pso_moe_gate_up[L.ffn_gate_exps.fmt])];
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

            bool mix_dn = (L.ffn_down_exps.fmt == PACK_Q4A && L.ffn_down_shexp.fmt == PACK_Q8A);
            [enc setComputePipelineState:(mix_dn ? pso_moe_down_hc_q4a_shq8a : pso_moe_down_hc[L.ffn_down_exps.fmt])];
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
        } else {
            uint32_t B1 = 1u, ms = k_draft;
            [enc setComputePipelineState:pso_moe_router_topk_dedup_b];
            [enc setBuffer:buf_r_logits offset:0 atIndex:0];
            [enc setBuffer:buf_top_slot_b offset:0 atIndex:1];
            [enc setBuffer:buf_top_wts_b offset:0 atIndex:2];
            [enc setBuffer:buf_uniq_ids offset:0 atIndex:3];
            [enc setBuffer:buf_uniq_masks offset:0 atIndex:4];
            [enc setBuffer:buf_n_uniq offset:0 atIndex:5];
            [enc setBytes:&B1 length:sizeof(uint32_t) atIndex:6];
            [enc setBytes:&k_draft length:sizeof(uint32_t) atIndex:7];
            [enc setBytes:&moe_p_thresh length:sizeof(float) atIndex:8];
            [enc setBytes:&moe_k_min length:sizeof(uint32_t) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            bool mtp_shq8 = (L.ffn_gate_shexp.fmt == PACK_Q8A);
            [enc setComputePipelineState:(mtp_shq8 ? pso_moe_gate_up_q4a_shq8a_b[1] : pso_moe_gate_up_b[1])];
            [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.q_off atIndex:0];
            [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.s_off atIndex:1];
            [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.q_off atIndex:2];
            [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.s_off atIndex:3];
            [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.q_off atIndex:4];
            [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.s_off atIndex:5];
            [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.q_off atIndex:6];
            [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.s_off atIndex:7];
            [enc setBuffer:buf_mixed offset:0 atIndex:8];
            [enc setBuffer:buf_uniq_ids offset:0 atIndex:9];
            [enc setBuffer:buf_uniq_masks offset:0 atIndex:10];
            [enc setBuffer:buf_n_uniq offset:0 atIndex:11];
            [enc setBuffer:buf_moe_mid_b offset:0 atIndex:12];
            [enc setBytes:&ms length:sizeof(uint32_t) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(128, ms + 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(L.ffn_down_shexp.fmt == PACK_Q8A ? pso_moe_down_2d_q4a_shq8a_b[1] : pso_moe_down_2d_b[1])];
            [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx]  offset:L.ffn_down_exps.q_off atIndex:0];
            [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx]  offset:L.ffn_down_exps.s_off atIndex:1];
            [enc setBuffer:weight_bufs[L.ffn_down_shexp.buf_idx] offset:L.ffn_down_shexp.q_off atIndex:2];
            [enc setBuffer:weight_bufs[L.ffn_down_shexp.buf_idx] offset:L.ffn_down_shexp.s_off atIndex:3];
            [enc setBuffer:buf_moe_mid_b offset:0 atIndex:4];
            [enc setBuffer:buf_uniq_ids offset:0 atIndex:5];
            [enc setBuffer:buf_uniq_masks offset:0 atIndex:6];
            [enc setBuffer:buf_n_uniq offset:0 atIndex:7];
            [enc setBuffer:buf_moe_down_part offset:0 atIndex:8];
            [enc setBytes:&ms length:sizeof(uint32_t) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(D / 8, ms + 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_moe_down_reduce_hc_b];
            [enc setBuffer:buf_moe_down_part offset:0 atIndex:0];
            [enc setBuffer:buf_top_slot_b offset:0 atIndex:1];
            [enc setBuffer:buf_top_wts_b offset:0 atIndex:2];
            [enc setBuffer:buf_lo_inj offset:0 atIndex:3];
            [enc setBuffer:buf_res_hc offset:0 atIndex:4];
            [enc setBytes:&k_draft length:sizeof(uint32_t) atIndex:5];
            [enc setBytes:&ms length:sizeof(uint32_t) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(D / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        // 4. Optional MTP Head Mix + 1-bit Shortlist LM Head -> writes directly to buf_draft_toks[out_tok_slot]!
        if (compute_draft_tok) {
            encode_hc_mix(enc, M.hc_head_norm, M.hc_head_down, M.hc_head_up);
            encode_lm_shortlist(enc, buf_mixed, buf_draft_toks, (size_t)out_tok_slot * sizeof(uint32_t));
        }
    }

    // Legacy single-step wrapper (now uses GPU IQ4_NL lookup!)
    int32_t mtp_step(int32_t tok, uint32_t mtp_pos, id<MTLBuffer> h_in_buf, size_t h_in_off,
                     bool compute_draft_tok, uint32_t k_draft = 8) {
        uint32_t* dt = (uint32_t*)[buf_draft_toks contents];
        dt[0] = (uint32_t)tok;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_mtp_step_gpu(enc, 0, mtp_pos, h_in_buf, h_in_off, compute_draft_tok, k_draft, 1);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        return compute_draft_tok ? (int32_t)dt[1] : 0;
    }

    // Batch-B HC mix helper
    void encode_hc_mix_batch(
            id<MTLComputeCommandEncoder> enc,
            const BufSlice& w_norm,
            const BufSlice& w_down,
            const BufSlice& w_up,
            uint32_t B) {
        [enc setComputePipelineState:pso_hc_rms_norm_b];
        [enc setBuffer:buf_res_hc_b offset:0 atIndex:0];
        [enc setBuffer:weight_bufs[w_norm.buf_idx] offset:w_norm.q_off atIndex:1];
        [enc setBuffer:buf_xn_b offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t n_down = w_down.N, k_down = w_down.K;
        [enc setComputePipelineState:(w_down.fmt == PACK_Q8A ? pso_hc_down_q8a_b[B] : pso_hc_down_b[B])];
        [enc setBuffer:weight_bufs[w_down.buf_idx] offset:w_down.q_off atIndex:0];
        [enc setBuffer:weight_bufs[w_down.buf_idx] offset:w_down.s_off atIndex:1];
        [enc setBuffer:buf_xn_b offset:0 atIndex:2];
        [enc setBuffer:buf_lo_inj_b offset:0 atIndex:3];
        [enc setBytes:&n_down length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&k_down length:sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_down, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:(w_up.fmt == PACK_Q8A ? pso_hc_up_mix_q8a_b[B] : pso_hc_up_mix_b[B])];
        [enc setBuffer:weight_bufs[w_up.buf_idx] offset:w_up.q_off atIndex:0];
        [enc setBuffer:weight_bufs[w_up.buf_idx] offset:w_up.s_off atIndex:1];
        [enc setBuffer:buf_lo_inj_b offset:0 atIndex:2];
        [enc setBuffer:buf_xn_b offset:0 atIndex:3];
        [enc setBuffer:buf_mixed_b offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_gemv_batch(
            id<MTLComputeCommandEncoder> enc,
            const BufSlice& W,
            id<MTLBuffer> x_buf,
            id<MTLBuffer> y_buf,
            uint32_t y_stride,
            uint32_t B) {
        uint32_t N = W.N, K = W.K;
        [enc setComputePipelineState:(W.fmt == PACK_Q8A ? pso_gemv_q8a_b[B] : pso_gemv_b[B])];
        [enc setBuffer:weight_bufs[W.buf_idx] offset:W.q_off atIndex:0];
        [enc setBuffer:weight_bufs[W.buf_idx] offset:W.s_off atIndex:1];
        [enc setBuffer:x_buf offset:0 atIndex:2];
        [enc setBuffer:y_buf offset:0 atIndex:3];
        [enc setBytes:&N length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&K length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&y_stride length:sizeof(uint32_t) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_gemv_hc_combine_batch(
            id<MTLComputeCommandEncoder> enc,
            const BufSlice& W,
            id<MTLBuffer> x_buf,
            uint32_t B) {
        uint32_t K = W.K;
        [enc setComputePipelineState:(W.fmt == PACK_Q8A ? pso_gemv_hc_combine_q8a_b[B] : pso_gemv_hc_combine_b[B])];
        [enc setBuffer:weight_bufs[W.buf_idx] offset:W.q_off atIndex:0];
        [enc setBuffer:weight_bufs[W.buf_idx] offset:W.s_off atIndex:1];
        [enc setBuffer:x_buf offset:0 atIndex:2];
        [enc setBuffer:buf_lo_inj_b offset:0 atIndex:3];
        [enc setBuffer:buf_res_hc_b offset:0 atIndex:4];
        [enc setBytes:&K length:sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(D / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Parallel Batch-B (1..8) Forward Pass (requires Q4_1 backbone)!
    // NOTE: Does NOT commit recurrent states until commit_batch(n_accept, B) is called!
    void run_batch_forward(const int32_t* toks, uint32_t B, bool compute_preds, uint32_t k_eff, int32_t* preds_out) {
        if (B == 0 || B > MAX_B) throw std::runtime_error("Invalid batch size B");
        const uint32_t pos0 = (uint32_t)tok_history.size();
        if (pos0 + B > max_seq) throw std::runtime_error("Context exceeded max_seq in batch");

        prepare_cpu_batch_inputs(toks, B);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:pso_init_res_hc_b];
            [enc setBuffer:buf_tok_emb_b offset:0 atIndex:0];
            [enc setBuffer:buf_res_hc_b offset:0 atIndex:1];
            [enc setBytes:&B length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(D / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            int32_t rope_delta = pos_t_hist[pos0] - (int32_t)pos0;
            QSABatchPrepParams qbp{pos0, max_seq, B, rope_delta};
            uint32_t max_slots = B * k_eff;

            for (int il = 0; il < (int)N_LAYERS; ++il) {
                const LayerWeights& L = hdr.layers[il];

                if (L.is_ple) {
                    encode_gemv_batch(enc, L.ple_kv, buf_ple_emb_b, buf_ple_kv_b, 10240, B);
                    [enc setComputePipelineState:pso_ple_b];
                    [enc setBuffer:buf_ple_kv_b offset:0 atIndex:0];
                    [enc setBuffer:weight_bufs[L.ple_norm_key.buf_idx]   offset:L.ple_norm_key.q_off atIndex:1];
                    [enc setBuffer:weight_bufs[L.ple_norm_query.buf_idx] offset:L.ple_norm_query.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.ple_norm_conv.buf_idx]  offset:L.ple_norm_conv.q_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.ple_conv1d.buf_idx]     offset:L.ple_conv1d.q_off atIndex:4];
                    [enc setBuffer:buf_ple_conv_hist offset:0 atIndex:5];
                    [enc setBuffer:buf_ple_conv_snaps offset:0 atIndex:6];
                    [enc setBuffer:buf_res_hc_b offset:0 atIndex:7];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                encode_hc_mix_batch(enc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, B);

                if (L.is_recr) {
                    int ri = L.recr_idx;
                    encode_gemv_batch(enc, L.dn_qkvz_ba, buf_mixed_b, buf_qkvz_ba_b, 12352, B);

                    [enc setComputePipelineState:pso_dn_conv_l2_b];
                    [enc setBuffer:buf_qkvz_ba_b offset:0 atIndex:0];
                    [enc setBuffer:weight_bufs[L.dn_conv1d.buf_idx] offset:L.dn_conv1d.q_off atIndex:1];
                    [enc setBuffer:buf_dn_conv_hist[ri] offset:0 atIndex:2];
                    [enc setBuffer:buf_dn_conv_snaps[ri] offset:0 atIndex:3];
                    [enc setBuffer:buf_qkv_conv_b offset:0 atIndex:4];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_dn_ssm_b];
                    [enc setBuffer:buf_qkv_conv_b offset:0 atIndex:0];
                    [enc setBuffer:buf_qkvz_ba_b offset:0 atIndex:1];
                    [enc setBuffer:weight_bufs[L.dn_ssm_a.buf_idx]    offset:L.dn_ssm_a.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.dn_ssm_dt.buf_idx]   offset:L.dn_ssm_dt.q_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.dn_ssm_norm.buf_idx] offset:L.dn_ssm_norm.q_off atIndex:4];
                    [enc setBuffer:buf_dn_ssm_state[ri] offset:0 atIndex:5];
                    [enc setBuffer:buf_dn_ssm_work[ri] offset:0 atIndex:6];
                    [enc setBuffer:buf_attn_out_b offset:0 atIndex:7];
                    [enc setBuffer:buf_dn_replay[ri] offset:0 atIndex:8];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                    encode_gemv_hc_combine_batch(enc, L.dn_ssm_out, buf_attn_out_b, B);
                } else {
                    int qi = L.qsa_idx;
                    encode_gemv_batch(enc, L.qsa_qkv_idx, buf_mixed_b, buf_qkvz_ba_b, 9856, B);

                    [enc setComputePipelineState:pso_qsa_prep_b];
                    [enc setBuffer:buf_qkvz_ba_b offset:0 atIndex:0];
                    [enc setBuffer:weight_bufs[L.qsa_q_norm.buf_idx]  offset:L.qsa_q_norm.q_off atIndex:1];
                    [enc setBuffer:weight_bufs[L.qsa_k_norm.buf_idx]  offset:L.qsa_k_norm.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.qsa_iq_norm.buf_idx] offset:L.qsa_iq_norm.q_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.qsa_ik_norm.buf_idx] offset:L.qsa_ik_norm.q_off atIndex:4];
                    [enc setBuffer:buf_qsa_q_b offset:0 atIndex:5];
                    [enc setBuffer:buf_qsa_gate_b offset:0 atIndex:6];
                    [enc setBuffer:buf_qsa_k_cache[qi] offset:0 atIndex:7];
                    [enc setBuffer:buf_qsa_v_cache[qi] offset:0 atIndex:8];
                    [enc setBuffer:buf_qsa_iq_b offset:0 atIndex:9];
                    [enc setBuffer:buf_qsa_ik_raw[qi] offset:0 atIndex:10];
                    [enc setBuffer:buf_qsa_ik_pool[qi] offset:0 atIndex:11];
                    [enc setBytes:&qbp length:sizeof(QSABatchPrepParams) atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(23, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // Run sparse indexer for any batch token whose seq_len > 2048
                    for (uint32_t b = 0; b < B; ++b) {
                        uint32_t sl = pos0 + b + 1;
                        uint32_t np = sl / 4;
                        if (sl > 2048 && np > 512) {
                            [enc setComputePipelineState:pso_qsa_idx_score];
                            [enc setBuffer:buf_qsa_iq_b offset:b * 512 * sizeof(float) atIndex:0];
                            [enc setBuffer:buf_qsa_ik_pool[qi] offset:0 atIndex:1];
                            [enc setBuffer:buf_qsa_sc offset:0 atIndex:2];
                            [enc setBytes:&np length:sizeof(uint32_t) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((np + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc setComputePipelineState:pso_qsa_idx_topk];
                            [enc setBuffer:buf_qsa_sc offset:0 atIndex:0];
                            [enc setBuffer:buf_qsa_sel_b offset:b * 512 * sizeof(uint32_t) atIndex:1];
                            [enc setBytes:&np length:sizeof(uint32_t) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }

                    [enc setComputePipelineState:pso_qsa_attn_b];
                    [enc setBuffer:buf_qsa_q_b offset:0 atIndex:0];
                    [enc setBuffer:buf_qsa_gate_b offset:0 atIndex:1];
                    [enc setBuffer:buf_qsa_k_cache[qi] offset:0 atIndex:2];
                    [enc setBuffer:buf_qsa_v_cache[qi] offset:0 atIndex:3];
                    [enc setBuffer:buf_qsa_sel_b offset:0 atIndex:4];
                    [enc setBuffer:buf_attn_out_b offset:0 atIndex:5];
                    [enc setBytes:&qbp length:sizeof(QSABatchPrepParams) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    encode_gemv_hc_combine_batch(enc, L.qsa_out, buf_attn_out_b, B);
                }

                encode_hc_mix_batch(enc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, B);

                [enc setComputePipelineState:pso_moe_router_logits_b[B]];
                [enc setBuffer:weight_bufs[L.ffn_router.buf_idx] offset:L.ffn_router.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_shgate.buf_idx] offset:L.ffn_shgate.q_off atIndex:1];
                [enc setBuffer:buf_mixed_b offset:0 atIndex:2];
                [enc setBuffer:buf_r_logits_b offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(129, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:pso_moe_router_topk_dedup_b];
                [enc setBuffer:buf_r_logits_b offset:0 atIndex:0];
                [enc setBuffer:buf_top_slot_b offset:0 atIndex:1];
                [enc setBuffer:buf_top_wts_b offset:0 atIndex:2];
                [enc setBuffer:buf_uniq_ids offset:0 atIndex:3];
                [enc setBuffer:buf_uniq_masks offset:0 atIndex:4];
                [enc setBuffer:buf_n_uniq offset:0 atIndex:5];
                [enc setBytes:&B length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&k_eff length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&moe_p_thresh length:sizeof(float) atIndex:8];
                [enc setBytes:&moe_k_min length:sizeof(uint32_t) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (L.ffn_gate_exps.fmt == PACK_WHT_LM2 || L.ffn_gate_exps.fmt == PACK_WHT_LM3) {
                    [enc setComputePipelineState:pso_wht32_vec2048_b];
                    [enc setBuffer:buf_mixed_b offset:0 atIndex:0];
                    [enc setBuffer:buf_mixed_wht_b offset:0 atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:(L.ffn_gate_exps.fmt == PACK_WHT_LM2 ? pso_moe_gate_up_lm2_b[B] : pso_moe_gate_up_lm3_b[B])];
                    [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.q_off atIndex:0];
                    [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.s_off atIndex:1];
                    [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.s_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.q_off atIndex:4];
                    [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.s_off atIndex:5];
                    [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.q_off atIndex:6];
                    [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.s_off atIndex:7];
                    [enc setBuffer:buf_mixed_b offset:0 atIndex:8];
                    [enc setBuffer:buf_mixed_wht_b offset:0 atIndex:9];
                    [enc setBuffer:buf_uniq_ids offset:0 atIndex:10];
                    [enc setBuffer:buf_uniq_masks offset:0 atIndex:11];
                    [enc setBuffer:buf_n_uniq offset:0 atIndex:12];
                    [enc setBuffer:buf_moe_mid_b offset:0 atIndex:13];
                    [enc setBytes:&max_slots length:sizeof(uint32_t) atIndex:14];
                    [enc dispatchThreadgroups:MTLSizeMake(128, max_slots + 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    bool mix_gu = (L.ffn_gate_shexp.fmt == PACK_Q8A);
                    [enc setComputePipelineState:(mix_gu ? pso_moe_gate_up_q4a_shq8a_b[B] : pso_moe_gate_up_b[B])];
                    [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.q_off atIndex:0];
                    [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.s_off atIndex:1];
                    [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.s_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.q_off atIndex:4];
                    [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.s_off atIndex:5];
                    [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.q_off atIndex:6];
                    [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.s_off atIndex:7];
                    [enc setBuffer:buf_mixed_b offset:0 atIndex:8];
                    [enc setBuffer:buf_uniq_ids offset:0 atIndex:9];
                    [enc setBuffer:buf_uniq_masks offset:0 atIndex:10];
                    [enc setBuffer:buf_n_uniq offset:0 atIndex:11];
                    [enc setBuffer:buf_moe_mid_b offset:0 atIndex:12];
                    [enc setBytes:&max_slots length:sizeof(uint32_t) atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(128, max_slots + 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                if (L.ffn_down_exps.fmt == PACK_WHT_LM2 || L.ffn_down_exps.fmt == PACK_WHT_LM3) {
                    [enc setComputePipelineState:pso_wht32_moe_mid_b[B]];
                    [enc setBuffer:buf_moe_mid_b offset:0 atIndex:0];
                    [enc setBuffer:buf_uniq_masks offset:0 atIndex:1];
                    [enc setBuffer:buf_n_uniq offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(4, max_slots, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:(L.ffn_down_exps.fmt == PACK_WHT_LM2 ? pso_moe_down_2d_lm2_b[B] : pso_moe_down_2d_lm3_b[B])];
                } else if (L.ffn_down_exps.fmt == PACK_Q8A) {
                    [enc setComputePipelineState:pso_moe_down_2d_q8a_b[B]];
                } else {
                    bool mix_dn = (L.ffn_down_shexp.fmt == PACK_Q8A);
                    [enc setComputePipelineState:(mix_dn ? pso_moe_down_2d_q4a_shq8a_b[B] : pso_moe_down_2d_b[B])];
                }
                [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx]  offset:L.ffn_down_exps.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx]  offset:L.ffn_down_exps.s_off atIndex:1];
                [enc setBuffer:weight_bufs[L.ffn_down_shexp.buf_idx] offset:L.ffn_down_shexp.q_off atIndex:2];
                [enc setBuffer:weight_bufs[L.ffn_down_shexp.buf_idx] offset:L.ffn_down_shexp.s_off atIndex:3];
                [enc setBuffer:buf_moe_mid_b offset:0 atIndex:4];
                [enc setBuffer:buf_uniq_ids offset:0 atIndex:5];
                [enc setBuffer:buf_uniq_masks offset:0 atIndex:6];
                [enc setBuffer:buf_n_uniq offset:0 atIndex:7];
                [enc setBuffer:buf_moe_down_part offset:0 atIndex:8];
                [enc setBytes:&max_slots length:sizeof(uint32_t) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(D / 8, max_slots + 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_down_reduce_hc_b];
                [enc setBuffer:buf_moe_down_part offset:0 atIndex:0];
                [enc setBuffer:buf_top_slot_b offset:0 atIndex:1];
                [enc setBuffer:buf_top_wts_b offset:0 atIndex:2];
                [enc setBuffer:buf_lo_inj_b offset:0 atIndex:3];
                [enc setBuffer:buf_res_hc_b offset:0 atIndex:4];
                [enc setBytes:&k_eff length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&max_slots length:sizeof(uint32_t) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(D / 64, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            if (compute_preds) {
                encode_hc_mix_batch(enc, hdr.out_hc_norm, hdr.out_hc_down, hdr.out_hc_up, B);
                uint32_t v_val = VOCAB;
                if (hdr.lm_head.fmt == PACK_Q8A) {
                    // 100% exact full-vocab Q8A Top-2048 (stride-1024, Top-2/SG -> ZERO argmax drops & ZERO bucket collisions!)
                    [enc setComputePipelineState:pso_lm_exact_top2048_b[B]];
                    [enc setBuffer:weight_bufs[hdr.lm_head.buf_idx] offset:hdr.lm_head.q_off atIndex:0];
                    [enc setBuffer:weight_bufs[hdr.lm_head.buf_idx] offset:hdr.lm_head.s_off atIndex:1];
                    [enc setBuffer:buf_mixed_b offset:0 atIndex:2];
                    [enc setBuffer:buf_cand_ids_b offset:0 atIndex:3];
                    [enc setBuffer:buf_cand_lg_b offset:0 atIndex:4];
                    [enc setBytes:&v_val length:sizeof(uint32_t) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_lm_am2048_b];
                    [enc setBuffer:buf_cand_ids_b offset:0 atIndex:0];
                    [enc setBuffer:buf_cand_lg_b offset:0 atIndex:1];
                    [enc setBuffer:buf_am_out_b offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_lm_1bit_b_s1[B]];
                    [enc setBuffer:weight_bufs[hdr.lm_1bit.buf_idx] offset:hdr.lm_1bit.q_off atIndex:0];
                    [enc setBuffer:weight_bufs[hdr.lm_1bit.buf_idx] offset:hdr.lm_1bit.s_off atIndex:1];
                    [enc setBuffer:buf_mixed_b offset:0 atIndex:2];
                    [enc setBuffer:buf_cand_ids_b offset:0 atIndex:3];
                    [enc setBytes:&v_val length:sizeof(uint32_t) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_lm_verify_b];
                    [enc setBuffer:weight_bufs[hdr.lm_head.buf_idx] offset:hdr.lm_head.q_off atIndex:0];
                    [enc setBuffer:weight_bufs[hdr.lm_head.buf_idx] offset:hdr.lm_head.s_off atIndex:1];
                    [enc setBuffer:buf_mixed_b offset:0 atIndex:2];
                    [enc setBuffer:buf_cand_ids_b offset:0 atIndex:3];
                    [enc setBuffer:buf_cand_lg_b offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(256, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_lm_am1024_b];
                    [enc setBuffer:buf_cand_ids_b offset:0 atIndex:0];
                    [enc setBuffer:buf_cand_lg_b offset:0 atIndex:1];
                    [enc setBuffer:buf_am_out_b offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        if (compute_preds && preds_out) {
            const uint32_t* p = (const uint32_t*)[buf_am_out_b contents];
            for (uint32_t b = 0; b < B; ++b) preds_out[b] = (int32_t)p[b];
        }
    }

    // Commit exact n_accept (1..B) tokens from the last run_batch_forward()!
    void commit_batch(uint32_t n_accept, uint32_t B) {
        if (n_accept < B) {
            size_t new_len = tok_history.size() - (B - n_accept);
            tok_history.resize(new_len);
            pos_t_hist.resize(new_len);
            pos_h_hist.resize(new_len);
            pos_w_hist.resize(new_len);
            live_seq_keys.resize(new_len);
            if (new_len < live_kv_keys.size()) live_kv_keys.resize(new_len);
            next_text_pos = new_len ? (std::max({pos_t_hist.back(), pos_h_hist.back(), pos_w_hist.back()}) + 1) : 0;
        }

        const uint32_t snap_idx = n_accept - 1;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            // 1. Copy PLE + DeltaNet conv snapshots + last_h in one fast blit
            {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                size_t ple_sz = 9 * HC_DIM * sizeof(float);
                [blit copyFromBuffer:buf_ple_conv_snaps sourceOffset:(size_t)snap_idx * ple_sz
                            toBuffer:buf_ple_conv_hist  destinationOffset:0 size:ple_sz];
                size_t dn_c_sz = 3 * 8192 * sizeof(float);
                for (uint32_t ri = 0; ri < N_RECR; ++ri) {
                    [blit copyFromBuffer:buf_dn_conv_snaps[ri] sourceOffset:(size_t)snap_idx * dn_c_sz
                                toBuffer:buf_dn_conv_hist[ri]  destinationOffset:0 size:dn_c_sz];
                }
                [blit copyFromBuffer:buf_res_hc_b sourceOffset:(size_t)snap_idx * HC_DIM * sizeof(float)
                            toBuffer:buf_last_h   destinationOffset:0 size:HC_DIM * sizeof(float)];
                [blit endEncoding];
            }
            // 2. DeltaNet SSM commit: 0.000 ms pointer swap if n_accept == B, else 0.30 ms exact replay!
            if (n_accept == B) {
                for (uint32_t ri = 0; ri < N_RECR; ++ri) {
                    std::swap(buf_dn_ssm_state[ri], buf_dn_ssm_work[ri]);
                }
            } else {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_dn_ssm_commit];
                for (uint32_t ri = 0; ri < N_RECR; ++ri) {
                    [enc setBuffer:buf_dn_replay[ri] offset:0 atIndex:0];
                    [enc setBuffer:buf_dn_ssm_state[ri] offset:0 atIndex:1];
                    [enc setBytes:&n_accept length:sizeof(uint32_t) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                }
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    // ========================================================================
    // Track D: Metal 4.0 NAX Cold Prefill (PF_MAX_B=256) + 3-Tier Prefix Cache
    // ========================================================================
    void save_recurrent_checkpoint() {
        if (live_seq_keys.size() < 64) return;
        // Avoid duplicating an existing checkpoint of the exact same keys
        for (const auto& c : prefix_ckpts) {
            if (c.keys == live_seq_keys) return;
        }
        RecurrentCheckpoint ck;
        ck.keys          = live_seq_keys;
        ck.next_text_pos = next_text_pos;
        ck.mtp_kv_len    = mtp_kv_len;

        size_t ple_sz = 9 * HC_DIM * sizeof(float);
        ck.ple_conv.resize(ple_sz);
        std::memcpy(ck.ple_conv.data(), [buf_ple_conv_hist contents], ple_sz);

        size_t dn_c_sz = 3 * 8192 * sizeof(float);
        ck.dn_conv.resize(N_RECR * dn_c_sz);
        size_t dn_s_sz = 32 * 128 * 128 * sizeof(float);
        ck.dn_ssm.resize(N_RECR * dn_s_sz);
        for (uint32_t ri = 0; ri < N_RECR; ++ri) {
            std::memcpy(ck.dn_conv.data() + ri * dn_c_sz, [buf_dn_conv_hist[ri] contents], dn_c_sz);
            std::memcpy(ck.dn_ssm.data()  + ri * dn_s_sz, [buf_dn_ssm_state[ri] contents], dn_s_sz);
        }

        size_t lh_sz = HC_DIM * sizeof(float);
        ck.last_h.resize(lh_sz);
        std::memcpy(ck.last_h.data(), [buf_last_h contents], lh_sz);

        if (prefix_ckpts.size() >= MAX_PREFIX_CKPTS) {
            prefix_ckpts.erase(prefix_ckpts.begin());
        }
        prefix_ckpts.push_back(std::move(ck));
    }

    void restore_recurrent_checkpoint(const RecurrentCheckpoint& ck) {
        tok_history.clear();
        pos_t_hist.clear();
        pos_h_hist.clear();
        pos_w_hist.clear();
        tok_history.reserve(ck.keys.size());
        pos_t_hist.reserve(ck.keys.size());
        pos_h_hist.reserve(ck.keys.size());
        pos_w_hist.reserve(ck.keys.size());
        for (const auto& k : ck.keys) {
            tok_history.push_back(k.ext_hash ? (int32_t)ple_eos_tok : k.tok);
            pos_t_hist.push_back(k.pt);
            pos_h_hist.push_back(k.ph);
            pos_w_hist.push_back(k.pw);
        }
        live_seq_keys = ck.keys;
        next_text_pos = ck.next_text_pos;
        mtp_kv_len    = ck.mtp_kv_len;
        have_prefetched_draft = false;
        prefetched_cur_tok = -1;
        prefetched_n_draft = 0;
        pld_indexed = 0;
        if (!pld_ht.empty()) std::fill(pld_ht.begin(), pld_ht.end(), 0u);

        size_t ple_sz = 9 * HC_DIM * sizeof(float);
        std::memcpy([buf_ple_conv_hist contents], ck.ple_conv.data(), ple_sz);

        size_t dn_c_sz = 3 * 8192 * sizeof(float);
        size_t dn_s_sz = 32 * 128 * 128 * sizeof(float);
        for (uint32_t ri = 0; ri < N_RECR; ++ri) {
            std::memcpy([buf_dn_conv_hist[ri] contents], ck.dn_conv.data() + ri * dn_c_sz, dn_c_sz);
            std::memcpy([buf_dn_ssm_state[ri] contents], ck.dn_ssm.data()  + ri * dn_s_sz, dn_s_sz);
        }
        std::memcpy([buf_last_h contents], ck.last_h.data(), HC_DIM * sizeof(float));
    }

    void encode_pf_gemm_q4a(
            id<MTLComputeCommandEncoder> enc,
            const BufSlice& W,
            id<MTLBuffer> X_h,
            id<MTLBuffer> Y,
            uint32_t B_eff) {
        PFGemmParams gp{W.N, W.K, B_eff};
        [enc setComputePipelineState:(W.fmt == PACK_Q8A ? pso_pf_gemm_q8a_nax : pso_pf_gemm_q4a_nax)];
        [enc setBuffer:weight_bufs[W.buf_idx] offset:W.q_off atIndex:0];
        [enc setBuffer:weight_bufs[W.buf_idx] offset:W.s_off atIndex:1];
        [enc setBuffer:X_h offset:0 atIndex:2];
        [enc setBuffer:Y   offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(PFGemmParams) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((W.N + 63) / 64, (B_eff + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_pf_hc_mix(
            id<MTLComputeCommandEncoder> enc,
            id<MTLBuffer> res_buf,
            const BufSlice& w_norm,
            const BufSlice& w_down,
            const BufSlice& w_up,
            uint32_t B) {
        [enc setComputePipelineState:pso_pf_hc_rms_norm_f16];
        [enc setBuffer:res_buf offset:0 atIndex:0];
        [enc setBuffer:weight_bufs[w_norm.buf_idx] offset:w_norm.q_off atIndex:1];
        [enc setBuffer:buf_pf_xn   offset:0 atIndex:2];
        [enc setBuffer:buf_pf_xn_h offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_pf_gemm_q4a(enc, w_down, buf_pf_xn_h, buf_pf_lo_inj, B);

        uint32_t n_down = w_down.N;
        [enc setComputePipelineState:pso_pf_hc_down_post];
        [enc setBuffer:buf_pf_lo_inj offset:0 atIndex:0];
        [enc setBuffer:buf_pf_lo_h   offset:0 atIndex:1];
        [enc setBytes:&n_down length:sizeof(uint32_t) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n_down + 255) / 256, B, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // FUSED NAX HC Up + Sigmoid Gate + 4-Stream Mean (lossless FP32 xn!)
        [enc setComputePipelineState:(w_up.fmt == PACK_Q8A ? pso_pf_hc_up_q8a_nax : pso_pf_hc_up_q4a_nax)];
        [enc setBuffer:weight_bufs[w_up.buf_idx] offset:w_up.q_off atIndex:0];
        [enc setBuffer:weight_bufs[w_up.buf_idx] offset:w_up.s_off atIndex:1];
        [enc setBuffer:buf_pf_lo_h    offset:0 atIndex:2];
        [enc setBuffer:buf_pf_xn      offset:0 atIndex:3];
        [enc setBuffer:buf_pf_mixed   offset:0 atIndex:4];
        [enc setBuffer:buf_pf_mixed_h offset:0 atIndex:5];
        [enc setBytes:&B length:sizeof(uint32_t) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(D / 16, (B + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Prepare CPU inputs for a NAX prefill chunk (supports both text tokens and external multimodal embeddings + 3D mRoPE!)
    void prepare_cpu_prefill_inputs(
            const int32_t* tokens,
            uint32_t B,
            const float* ext_emb,        // optional [B, 2048] (if non-null & ext_mask[b], overrides token_embd!)
            const uint8_t* ext_mask,     // optional [B] (1 = use ext_emb[b*2048])
            const int32_t* ext_pos_thw,  // optional [B, 3] (pt, ph, pw)
            bool has_next_tok,
            int32_t next_tok,
            const float* next_ext_emb) {
        float* emb_dst     = (float*)[buf_pf_tok_emb contents];
        float* ple_dst     = (float*)[buf_pf_ple_emb contents];
        int32_t* pos_dst   = (int32_t*)[buf_pf_pos_thw contents];
        const size_t ple_row_bytes = (PLE_HDIM / 32) * 18;
        const uint8_t* ple_base    = (const uint8_t*)ple_embd_ptr;
        const uint32_t pos0        = (uint32_t)tok_history.size();

        for (uint32_t b = 0; b < B; ++b) {
            int32_t tok = tokens[b];
            uint64_t ehash = 0;
            bool is_ext = (ext_emb && (!ext_mask || ext_mask[b]));
            if (is_ext) {
                std::memcpy(emb_dst + (size_t)b * D, ext_emb + (size_t)b * D, D * sizeof(float));
                ehash = fnv1a_f32(ext_emb + (size_t)b * D, D);
            } else {
                prepare_cpu_tok_emb(tok, emb_dst + (size_t)b * D);
            }

            // Vision/media embeddings have no discrete token ID in Layer-2 Engram PLE:
            // treat them as ple_eos_tok boundaries (cut=true) matching llama.cpp so
            // repeated <|image_pad|> tokens never inject bogus n-gram hashes onto patches.
            const int32_t hist_tok = is_ext ? (int32_t)ple_eos_tok : tok;
            int64_t ctx[3];
            ctx[0] = hist_tok;
            bool cut = is_ext;
            for (int s = 1; s < 3; ++s) {
                int32_t prev_t = -1;
                if (!cut && (int)tok_history.size() >= s) {
                    prev_t = tok_history[tok_history.size() - s];
                }
                cut = cut || prev_t < 0 || (uint32_t)prev_t == ple_eos_tok;
                ctx[s] = cut ? (int64_t)ple_eos_tok : (int64_t)prev_t;
            }

            int32_t pt, ph, pw;
            if (ext_pos_thw) {
                pt = ext_pos_thw[b * 3 + 0];
                ph = ext_pos_thw[b * 3 + 1];
                pw = ext_pos_thw[b * 3 + 2];
                next_text_pos = std::max(next_text_pos, std::max({pt, ph, pw}) + 1);
            } else {
                pt = ph = pw = next_text_pos++;
            }
            pos_dst[b * 3 + 0] = pt;
            pos_dst[b * 3 + 1] = ph;
            pos_dst[b * 3 + 2] = pw;

            uint32_t pos = (uint32_t)tok_history.size();
            tok_history.push_back(hist_tok);
            pos_t_hist.push_back(pt);
            pos_h_hist.push_back(ph);
            pos_w_hist.push_back(pw);
            TokenKey tk{tok, pt, ph, pw, ehash};
            live_seq_keys.push_back(tk);
            record_live_key(pos, tk);

            float* pd = ple_dst + (size_t)b * D;
            for (int n = 2; n <= 3; ++n) {
                uint64_t mixed = (uint64_t)ctx[0] * ple_mults[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * ple_mults[j];
                const int base_h = (n - 2) * 8;
                for (int g = 0; g < 8; ++g) {
                    const int h = base_h + g;
                    const uint64_t row = (mixed % ple_head_vocabs[h]) + ple_head_offsets[h];
                    dequantize_row(ple_base + row * ple_row_bytes,
                                   ple_embd_tensor->type,
                                   pd + h * PLE_HDIM,
                                   PLE_HDIM);
                }
            }
        }

        // Write shifted next token's embedding into row B for seamless NAX blk.40 MTP KV fill!
        if (has_next_tok) {
            if (next_ext_emb) {
                std::memcpy(emb_dst + (size_t)B * D, next_ext_emb, D * sizeof(float));
            } else {
                prepare_cpu_tok_emb(next_tok, emb_dst + (size_t)B * D);
            }
        }

        // Populate 4-token block pooling mRoPE positions for newly completed QSA blocks
        uint32_t blk0 = pos0 / 4;
        uint32_t blk1 = (pos0 + B) / 4;
        int32_t* blk_dst = (int32_t*)[buf_pf_blk_thw contents];
        for (uint32_t blk = blk0; blk < blk1; ++blk) {
            uint32_t bidx = blk - blk0;
            uint32_t p0   = blk * 4;
            blk_dst[bidx * 3 + 0] = pos_t_hist[p0];
            blk_dst[bidx * 3 + 1] = pos_h_hist[p0];
            blk_dst[bidx * 3 + 2] = pos_w_hist[p0];
        }
    }

    // Run 1 chunk (1..PF_MAX_B=256 tokens) on Metal 4.0 NAX!
    int32_t prefill_nax_chunk(
            const int32_t* tokens,
            uint32_t B,
            bool compute_last_pred,
            bool populate_mtp,
            const float* ext_emb = nullptr,
            const uint8_t* ext_mask = nullptr,
            const int32_t* ext_pos_thw = nullptr,
            bool has_next_tok = false,
            int32_t next_tok = 0,
            const float* next_ext_emb = nullptr) {
        const uint32_t pos0 = (uint32_t)tok_history.size();
        if (pos0 + B > max_seq) throw std::runtime_error("NAX prefill exceeded max_seq");

        prepare_cpu_prefill_inputs(tokens, B, ext_emb, ext_mask, ext_pos_thw,
                                   has_next_tok, next_tok, next_ext_emb);

        const uint32_t blk0       = pos0 / 4;
        const uint32_t blk1       = (pos0 + B) / 4;
        const uint32_t n_new_blks = (blk1 > blk0) ? (blk1 - blk0) : 0;
        const uint32_t end_seq    = pos0 + B;
        const uint32_t max_n_pool = end_seq >> 2;
        const bool any_sparse     = (end_seq > 2048 && max_n_pool > 512);
        const uint32_t stride_p   = std::max<uint32_t>(1u, max_n_pool); // Compact L2-resident stride!
        const uint32_t max_tiles  = std::min<uint32_t>(B * 8, 256u + (B * 8) / 64u);
        const PFQSAParams qsa_p{pos0, max_seq, B};

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 0. Init res_hc[B, 8192] & cast ple_emb -> f16
            [enc setComputePipelineState:pso_pf_init_res_hc];
            [enc setBuffer:buf_pf_tok_emb offset:0 atIndex:0];
            [enc setBuffer:buf_pf_res_hc  offset:0 atIndex:1];
            [enc setBytes:&B length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(D / 64, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            uint32_t ple_n4 = (B * D) / 4;
            [enc setComputePipelineState:pso_pf_f32_to_f16];
            [enc setBuffer:buf_pf_ple_emb   offset:0 atIndex:0];
            [enc setBuffer:buf_pf_ple_emb_h offset:0 atIndex:1];
            [enc setBytes:&ple_n4 length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((ple_n4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 1. All 40 Backbone Layers on Metal 4.0 NAX!
            for (int il = 0; il < (int)N_LAYERS; ++il) {
                const LayerWeights& L = hdr.layers[il];

                // 0. Layer-1 PLE Engram
                if (L.is_ple) {
                    encode_pf_gemm_q4a(enc, L.ple_kv, buf_pf_ple_emb_h, buf_pf_qkvz_ba, B);
                    [enc setComputePipelineState:pso_pf_ple];
                    [enc setBuffer:buf_pf_qkvz_ba offset:0 atIndex:0];
                    [enc setBuffer:weight_bufs[L.ple_norm_key.buf_idx]   offset:L.ple_norm_key.q_off atIndex:1];
                    [enc setBuffer:weight_bufs[L.ple_norm_query.buf_idx] offset:L.ple_norm_query.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.ple_norm_conv.buf_idx]  offset:L.ple_norm_conv.q_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.ple_conv1d.buf_idx]     offset:L.ple_conv1d.q_off atIndex:4];
                    [enc setBuffer:buf_ple_conv_hist offset:0 atIndex:5];
                    [enc setBuffer:buf_pf_res_hc     offset:0 atIndex:6];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 1. HC Attention Mix
                encode_pf_hc_mix(enc, buf_pf_res_hc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, B);

                // 2. Attention (DeltaNet or QSA)
                if (L.is_recr) {
                    int ri = L.recr_idx;
                    encode_pf_gemm_q4a(enc, L.dn_qkvz_ba, buf_pf_mixed_h, buf_pf_qkvz_ba, B);

                    [enc setComputePipelineState:pso_pf_dn_conv_l2];
                    [enc setBuffer:buf_pf_qkvz_ba offset:0 atIndex:0];
                    [enc setBuffer:weight_bufs[L.dn_conv1d.buf_idx] offset:L.dn_conv1d.q_off atIndex:1];
                    [enc setBuffer:buf_dn_conv_hist[ri] offset:0 atIndex:2];
                    [enc setBuffer:buf_pf_qkv_conv      offset:0 atIndex:3];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(64, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_pf_dn_conv_hist_upd];
                    [enc setBuffer:buf_pf_qkvz_ba       offset:0 atIndex:0];
                    [enc setBuffer:buf_dn_conv_hist[ri] offset:0 atIndex:1];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_pf_dn_ssm_fast];
                    [enc setBuffer:buf_pf_qkv_conv offset:0 atIndex:0];
                    [enc setBuffer:buf_pf_qkvz_ba  offset:0 atIndex:1];
                    [enc setBuffer:weight_bufs[L.dn_ssm_a.buf_idx]  offset:L.dn_ssm_a.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.dn_ssm_dt.buf_idx] offset:L.dn_ssm_dt.q_off atIndex:3];
                    [enc setBuffer:buf_dn_ssm_state[ri] offset:0 atIndex:4];
                    [enc setBuffer:buf_pf_qsa_q         offset:0 atIndex:5]; // reused [B, 4096] float
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_pf_dn_norm_gate_f16];
                    [enc setBuffer:buf_pf_qsa_q    offset:0 atIndex:0];
                    [enc setBuffer:buf_pf_qkvz_ba  offset:0 atIndex:1];
                    [enc setBuffer:weight_bufs[L.dn_ssm_norm.buf_idx] offset:L.dn_ssm_norm.q_off atIndex:2];
                    [enc setBuffer:buf_pf_attn_h   offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    encode_pf_gemm_q4a(enc, L.dn_ssm_out, buf_pf_attn_h, buf_pf_proj_y, B);
                } else {
                    int qi = L.qsa_idx;
                    encode_pf_gemm_q4a(enc, L.qsa_qkv_idx, buf_pf_mixed_h, buf_pf_qkvz_ba, B);

                    [enc setComputePipelineState:pso_pf_qsa_prep_qkv];
                    [enc setBuffer:buf_pf_qkvz_ba offset:0 atIndex:0];
                    [enc setBuffer:weight_bufs[L.qsa_q_norm.buf_idx]  offset:L.qsa_q_norm.q_off atIndex:1];
                    [enc setBuffer:weight_bufs[L.qsa_k_norm.buf_idx]  offset:L.qsa_k_norm.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.qsa_iq_norm.buf_idx] offset:L.qsa_iq_norm.q_off atIndex:3];
                    [enc setBuffer:buf_pf_pos_thw    offset:0 atIndex:4];
                    [enc setBuffer:buf_pf_qsa_q      offset:0 atIndex:5];
                    [enc setBuffer:buf_pf_qsa_gate   offset:0 atIndex:6];
                    [enc setBuffer:buf_qsa_k_cache[qi] offset:0 atIndex:7];
                    [enc setBuffer:buf_qsa_v_cache[qi] offset:0 atIndex:8];
                    [enc setBuffer:buf_pf_qsa_iq     offset:0 atIndex:9];
                    [enc setBuffer:buf_qsa_ik_raw[qi] offset:0 atIndex:10];
                    [enc setBytes:&qsa_p length:sizeof(PFQSAParams) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(22, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (n_new_blks > 0) {
                        [enc setComputePipelineState:pso_pf_qsa_pool_ik];
                        [enc setBuffer:buf_qsa_ik_raw[qi] offset:0 atIndex:0];
                        [enc setBuffer:weight_bufs[L.qsa_ik_norm.buf_idx] offset:L.qsa_ik_norm.q_off atIndex:1];
                        [enc setBuffer:buf_pf_blk_thw     offset:0 atIndex:2];
                        [enc setBuffer:buf_qsa_ik_pool[qi] offset:0 atIndex:3];
                        [enc setBytes:&blk0 length:sizeof(uint32_t) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(n_new_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    if (any_sparse) {
                        [enc setComputePipelineState:pso_pf_qsa_idx_score];
                        [enc setBuffer:buf_pf_qsa_iq      offset:0 atIndex:0];
                        [enc setBuffer:buf_qsa_ik_pool[qi] offset:0 atIndex:1];
                        [enc setBuffer:buf_pf_qsa_sc      offset:0 atIndex:2];
                        [enc setBytes:&qsa_p    length:sizeof(PFQSAParams) atIndex:3];
                        [enc setBytes:&stride_p length:sizeof(uint32_t) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((max_n_pool + 3) / 4, B, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_pf_qsa_idx_topk512];
                        [enc setBuffer:buf_pf_qsa_sc  offset:0 atIndex:0];
                        [enc setBuffer:buf_pf_qsa_sel offset:0 atIndex:1];
                        [enc setBytes:&qsa_p    length:sizeof(PFQSAParams) atIndex:2];
                        [enc setBytes:&stride_p length:sizeof(uint32_t) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }

                    [enc setComputePipelineState:(any_sparse ? pso_pf_qsa_attn_sp_f16 : pso_pf_qsa_attn_f16)];
                    [enc setBuffer:buf_pf_qsa_q       offset:0 atIndex:0];
                    [enc setBuffer:buf_pf_qsa_gate    offset:0 atIndex:1];
                    [enc setBuffer:buf_qsa_k_cache[qi] offset:0 atIndex:2];
                    [enc setBuffer:buf_qsa_v_cache[qi] offset:0 atIndex:3];
                    [enc setBuffer:buf_pf_qsa_sel     offset:0 atIndex:4];
                    [enc setBuffer:buf_pf_attn_h      offset:0 atIndex:5];
                    [enc setBytes:&qsa_p length:sizeof(PFQSAParams) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(any_sparse ? 2 : 16, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    encode_pf_gemm_q4a(enc, L.qsa_out, buf_pf_attn_h, buf_pf_proj_y, B);
                }

                // 2b. HC Attention Combine Add
                [enc setComputePipelineState:pso_pf_hc_combine_add];
                [enc setBuffer:buf_pf_proj_y offset:0 atIndex:0];
                [enc setBuffer:buf_pf_lo_inj offset:0 atIndex:1];
                [enc setBuffer:buf_pf_res_hc offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(D / 64, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                // 3. HC FFN Mix
                encode_pf_hc_mix(enc, buf_pf_res_hc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, B);

                // 4. Bucketed 256-Expert MoE + Shared Expert on Metal 4.0 NAX!
                [enc setComputePipelineState:pso_pf_moe_router_nax];
                [enc setBuffer:weight_bufs[L.ffn_router.buf_idx] offset:L.ffn_router.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_shgate.buf_idx] offset:L.ffn_shgate.q_off atIndex:1];
                [enc setBuffer:buf_pf_mixed_h  offset:0 atIndex:2];
                [enc setBuffer:buf_pf_r_logits offset:0 atIndex:3];
                [enc setBytes:&B length:sizeof(uint32_t) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(5, (B + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_pf_moe_topk_bucket];
                [enc setBuffer:buf_pf_r_logits offset:0 atIndex:0];
                [enc setBuffer:buf_pf_top_ids  offset:0 atIndex:1];
                [enc setBuffer:buf_pf_top_wts  offset:0 atIndex:2];
                [enc setBuffer:buf_pf_moe_grp  offset:0 atIndex:3];
                [enc setBytes:&B length:sizeof(uint32_t) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_pf_moe_gather_x_h];
                [enc setBuffer:buf_pf_mixed_h    offset:0 atIndex:0];
                [enc setBuffer:buf_pf_moe_grp    offset:0 atIndex:1];
                [enc setBuffer:buf_pf_moe_x_pack offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(8, B * 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:pso_pf_moe_gu_q4a_nax];
                [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx] offset:L.ffn_gate_exps.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx] offset:L.ffn_gate_exps.s_off atIndex:1];
                [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]   offset:L.ffn_up_exps.q_off atIndex:2];
                [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]   offset:L.ffn_up_exps.s_off atIndex:3];
                [enc setBuffer:buf_pf_moe_x_pack offset:0 atIndex:4];
                [enc setBuffer:buf_pf_moe_h_pack offset:0 atIndex:5];
                [enc setBuffer:buf_pf_moe_grp    offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(16, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(L.ffn_down_exps.fmt == PACK_Q8A ? pso_pf_moe_dn_q8a_nax : pso_pf_moe_dn_q4a_nax)];
                [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx] offset:L.ffn_down_exps.q_off atIndex:0];
                [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx] offset:L.ffn_down_exps.s_off atIndex:1];
                [enc setBuffer:buf_pf_moe_h_pack offset:0 atIndex:2];
                [enc setBuffer:buf_pf_moe_y_pack offset:0 atIndex:3];
                [enc setBuffer:buf_pf_moe_grp    offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(32, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // Shared expert on NAX
                encode_pf_gemm_q4a(enc, L.ffn_gate_shexp, buf_pf_mixed_h, buf_pf_sh_g, B);
                encode_pf_gemm_q4a(enc, L.ffn_up_shexp,   buf_pf_mixed_h, buf_pf_sh_u, B);
                [enc setComputePipelineState:pso_pf_silu_mul_f16];
                [enc setBuffer:buf_pf_sh_g offset:0 atIndex:0];
                [enc setBuffer:buf_pf_sh_u offset:0 atIndex:1];
                [enc setBuffer:buf_pf_sh_h offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                encode_pf_gemm_q4a(enc, L.ffn_down_shexp, buf_pf_sh_h, buf_pf_proj_y, B);

                // Weighted reduce + HC combine
                [enc setComputePipelineState:pso_pf_moe_reduce_hc];
                [enc setBuffer:buf_pf_moe_y_pack offset:0 atIndex:0];
                [enc setBuffer:buf_pf_proj_y     offset:0 atIndex:1];
                [enc setBuffer:buf_pf_moe_grp    offset:0 atIndex:2];
                [enc setBuffer:buf_pf_top_wts    offset:0 atIndex:3];
                [enc setBuffer:buf_pf_lo_inj     offset:0 atIndex:4];
                [enc setBuffer:buf_pf_res_hc     offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(D / 64, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            // 2. Blazing-fast NAX blk.40 MTP KV Prefill (< 0.4 ms for 256 tokens — skips attn+MoE!)
            const uint32_t mtp_cnt = has_next_tok ? B : (B > 0 ? B - 1 : 0);
            if (populate_mtp && mtp_cnt > 0) {
                const MTPWeights& M = hdr.mtp;
                const LayerWeights& ML = M.layer;
                [enc setComputePipelineState:pso_pf_mtp_eh_norm_f16];
                [enc setBuffer:buf_pf_tok_emb offset:(size_t)D * sizeof(float) atIndex:0]; // shifted by +1!
                [enc setBuffer:buf_pf_res_hc  offset:0 atIndex:1];
                [enc setBuffer:weight_bufs[M.enorm.buf_idx] offset:M.enorm.q_off atIndex:2];
                [enc setBuffer:weight_bufs[M.hnorm.buf_idx] offset:M.hnorm.q_off atIndex:3];
                [enc setBuffer:buf_pf_mixed_h offset:0 atIndex:4]; // e_h [mtp_cnt, 2048]
                [enc setBuffer:buf_pf_xn_h    offset:0 atIndex:5]; // h_h [mtp_cnt, 4, 2048]
                [enc dispatchThreadgroups:MTLSizeMake(2, mtp_cnt, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_pf_mtp_eh_concat];
                [enc setBuffer:buf_pf_mixed_h    offset:0 atIndex:0];
                [enc setBuffer:buf_pf_xn_h       offset:0 atIndex:1];
                [enc setBuffer:buf_pf_mtp_eh_cat offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(16, mtp_cnt * 4, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                encode_pf_gemm_q4a(enc, M.eh_proj, buf_pf_mtp_eh_cat, buf_pf_mtp_res, mtp_cnt * 4);
                encode_pf_hc_mix(enc, buf_pf_mtp_res, ML.hc_attn_norm, ML.hc_attn_down_inject, ML.hc_attn_up, mtp_cnt);
                encode_pf_gemm_q4a(enc, ML.qsa_qkv_idx, buf_pf_mixed_h, buf_pf_qkvz_ba, mtp_cnt);

                PFQSAParams mtp_qp{pos0, max_seq, mtp_cnt};
                [enc setComputePipelineState:pso_pf_qsa_prep_qkv];
                [enc setBuffer:buf_pf_qkvz_ba offset:0 atIndex:0];
                [enc setBuffer:weight_bufs[ML.qsa_q_norm.buf_idx]  offset:ML.qsa_q_norm.q_off atIndex:1];
                [enc setBuffer:weight_bufs[ML.qsa_k_norm.buf_idx]  offset:ML.qsa_k_norm.q_off atIndex:2];
                [enc setBuffer:weight_bufs[ML.qsa_iq_norm.buf_idx] offset:ML.qsa_iq_norm.q_off atIndex:3];
                [enc setBuffer:buf_pf_pos_thw  offset:0 atIndex:4];
                [enc setBuffer:buf_pf_qsa_q    offset:0 atIndex:5];
                [enc setBuffer:buf_pf_qsa_gate offset:0 atIndex:6];
                [enc setBuffer:buf_mtp_k_cache offset:0 atIndex:7];
                [enc setBuffer:buf_mtp_v_cache offset:0 atIndex:8];
                [enc setBuffer:buf_pf_qsa_iq   offset:0 atIndex:9];
                [enc setBuffer:buf_mtp_ik_raw  offset:0 atIndex:10];
                [enc setBytes:&mtp_qp length:sizeof(PFQSAParams) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(22, mtp_cnt, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                uint32_t mtp_blk1 = (pos0 + mtp_cnt) / 4;
                uint32_t mtp_new_blks = (mtp_blk1 > blk0) ? (mtp_blk1 - blk0) : 0;
                if (mtp_new_blks > 0) {
                    [enc setComputePipelineState:pso_pf_qsa_pool_ik];
                    [enc setBuffer:buf_mtp_ik_raw offset:0 atIndex:0];
                    [enc setBuffer:weight_bufs[ML.qsa_ik_norm.buf_idx] offset:ML.qsa_ik_norm.q_off atIndex:1];
                    [enc setBuffer:buf_pf_blk_thw offset:0 atIndex:2];
                    [enc setBuffer:buf_mtp_ik_pool offset:0 atIndex:3];
                    [enc setBytes:&blk0 length:sizeof(uint32_t) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(mtp_new_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                mtp_kv_len = pos0 + mtp_cnt;
            }
            [enc endEncoding];

            // 3. Blit last token's hidden state -> buf_last_h (and buf_res_hc if computing pred!)
            {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                size_t last_off = (size_t)(B - 1) * HC_DIM * sizeof(float);
                [blit copyFromBuffer:buf_pf_res_hc sourceOffset:last_off
                            toBuffer:buf_last_h    destinationOffset:0 size:HC_DIM * sizeof(float)];
                if (compute_last_pred) {
                    [blit copyFromBuffer:buf_pf_res_hc sourceOffset:last_off
                                toBuffer:buf_res_hc    destinationOffset:0 size:HC_DIM * sizeof(float)];
                }
                [blit endEncoding];
            }

            // 4. Final token out_hc + LM Head (100% exact full-vocab Q8A Top-2048 for all temperatures!)
            if (compute_last_pred) {
                id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
                encode_hc_mix(enc2, hdr.out_hc_norm, hdr.out_hc_down, hdr.out_hc_up);
                if (hdr.lm_head.fmt == PACK_Q8A) {
                    uint32_t v_val = VOCAB;
                    [enc2 setComputePipelineState:pso_lm_exact_top2048];
                    [enc2 setBuffer:weight_bufs[hdr.lm_head.buf_idx] offset:hdr.lm_head.q_off atIndex:0];
                    [enc2 setBuffer:weight_bufs[hdr.lm_head.buf_idx] offset:hdr.lm_head.s_off atIndex:1];
                    [enc2 setBuffer:buf_mixed offset:0 atIndex:2];
                    [enc2 setBuffer:buf_cand_ids offset:0 atIndex:3];
                    [enc2 setBuffer:buf_cand_lg offset:0 atIndex:4];
                    [enc2 setBytes:&v_val length:sizeof(uint32_t) atIndex:5];
                    [enc2 dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc2 setComputePipelineState:pso_lm_am2048];
                    [enc2 setBuffer:buf_cand_ids offset:0 atIndex:0];
                    [enc2 setBuffer:buf_cand_lg offset:0 atIndex:1];
                    [enc2 setBuffer:buf_am_out offset:0 atIndex:2];
                    [enc2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    encode_lm_shortlist(enc2, buf_mixed, buf_am_out, 0);
                }
                [enc2 endEncoding];
            }

            [cb commit];
            [cb waitUntilCompleted];
        }

        return compute_last_pred ? (int32_t)((uint32_t*)[buf_am_out contents])[0] : 0;
    }

    // 3-Tier Cached Prefill (supports pure text AND multimodal embeddings + 3D mRoPE!)
    //   Tier 1: Live GPU state is exact strict prefix -> 0.00 ms restore!
    //   Tier 2: Rolling recurrent checkpoint matches + GPU KV intact -> 0.35 ms restore!
    //   Tier 3: Cold reset + Metal 4.0 NAX PF_MAX_B=256 prefill!
    int32_t prefill_cached(
            const int32_t* tokens,
            uint32_t n_tokens,
            bool populate_mtp = true,
            uint32_t k_draft = 8,
            const float* ext_emb = nullptr,
            const uint8_t* ext_mask = nullptr,
            const int32_t* ext_pos_thw = nullptr) {
        if (n_tokens == 0) return 0;
        have_prefetched_draft = false;

        // Fallback to step() for Q8A reference mode
        if (quant_mode == QUANT_Q8A || !use_nax_prefill) {
            reset();
            last_prefix_hit = 0;
            if (quant_mode != QUANT_Q8A) {
                return prefill_batch(tokens, n_tokens, populate_mtp, k_draft);
            }
            int32_t pred = 0;
            for (uint32_t i = 0; i < n_tokens; ++i) {
                pred = step(tokens[i], (i + 1 == n_tokens) ? 1 : 0);
            }
            return pred;
        }

        // Build target TokenKey sequence (0.05 ms for 50K tokens!)
        std::vector<TokenKey> target(n_tokens);
        int32_t sim_text_pos = 0;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            int32_t pt, ph, pw;
            if (ext_pos_thw) {
                pt = ext_pos_thw[i * 3 + 0];
                ph = ext_pos_thw[i * 3 + 1];
                pw = ext_pos_thw[i * 3 + 2];
                sim_text_pos = std::max(sim_text_pos, std::max({pt, ph, pw}) + 1);
            } else {
                pt = ph = pw = sim_text_pos++;
            }
            uint64_t eh = (ext_emb && (!ext_mask || ext_mask[i])) ? fnv1a_f32(ext_emb + (size_t)i * D, D) : 0ULL;
            target[i] = TokenKey{tokens[i], pt, ph, pw, eh};
        }

        // 2-Slot Prefix Match: check BOTH active and standby KV slots so interleaved side-requests
        // (e.g. Codex auto_review / titles) never evict an active long coding session!
        auto eval_slot = [&](const std::vector<TokenKey>& seq_k,
                             const std::vector<TokenKey>& kv_k,
                             const std::vector<RecurrentCheckpoint>& ckpts) -> std::pair<uint32_t, int> {
            if (!seq_k.empty() && seq_k.size() < n_tokens) {
                bool match = true;
                for (size_t i = 0; i < seq_k.size(); ++i) {
                    if (seq_k[i] != target[i]) { match = false; break; }
                }
                if (match) return {(uint32_t)seq_k.size(), -2}; // Tier 1 exact live prefix
            }
            int best_ck = -1;
            size_t best_len = 0;
            for (int ci = 0; ci < (int)ckpts.size(); ++ci) {
                const auto& ck = ckpts[ci];
                if (ck.keys.empty() || ck.keys.size() >= n_tokens) continue;
                if (ck.keys.size() > kv_k.size()) continue;
                if (ck.keys.size() <= best_len) continue;
                bool ok = true;
                for (size_t i = 0; i < ck.keys.size(); ++i) {
                    if (ck.keys[i] != target[i] || kv_k[i] != ck.keys[i]) { ok = false; break; }
                }
                if (ok) { best_ck = ci; best_len = ck.keys.size(); }
            }
            return {(uint32_t)best_len, best_ck};
        };

        auto [hit_a, ck_a] = eval_slot(live_seq_keys, live_kv_keys, prefix_ckpts);
        uint32_t hit_b = 0;
        int ck_b = -1;
        if (standby_slot.allocated) {
            auto pb = eval_slot(standby_slot.live_seq_keys, standby_slot.live_kv_keys, standby_slot.prefix_ckpts);
            hit_b = pb.first;
            ck_b  = pb.second;
        }
        if (hit_b > hit_a) {
            swap_active_with_standby();
            hit_a = hit_b;
            ck_a  = ck_b;
        } else if (hit_a == 0 && hit_b == 0 && live_kv_keys.size() >= 1024) {
            // Active slot holds a valuable long session: preserve it in standby and run the new prompt on the other slot!
            if (!standby_slot.allocated) {
                alloc_standby_slot();
                swap_active_with_standby();
            } else if (live_kv_keys.size() > standby_slot.live_kv_keys.size() &&
                       (req_counter - active_last_used_req) <= 8) {
                swap_active_with_standby();
            }
        }
        active_last_used_req = ++req_counter;

        uint32_t start_pos = 0;
        if (ck_a == -2) {
            start_pos = hit_a;
        } else if (ck_a >= 0) {
            restore_recurrent_checkpoint(prefix_ckpts[ck_a]);
            start_pos = hit_a;
        } else {
            reset();
            start_pos = 0;
        }
        last_prefix_hit = start_pos;

        // If resuming from a cached prefix (start_pos > 0) and MTP is enabled,
        // fill the single bridge MTP KV entry at position (start_pos - 1) using (buf_last_h, tokens[start_pos])!
        if (populate_mtp && start_pos > 0 && mtp_kv_len < start_pos) {
            uint32_t* dt = (uint32_t*)[buf_draft_toks contents];
            dt[0] = (uint32_t)tokens[start_pos];
            // If tokens[start_pos] is a vision embedding, upload it directly; otherwise GPU IQ4_NL lookup
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_mtp_step_gpu(enc, 0, start_pos - 1, buf_last_h, 0, false, k_draft, 0);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            mtp_kv_len = start_pos;
        }

        // Hybrid Precision Policy:
        //   - Short/medium cold text prompts (<= 256 toks): 100% FP32-exact Batch-8 prefill (zero FP16 router tie-flips -> 28/28!)
        //   - Long cold prompts (> 256 toks, 1.2K-50.2K), multimodal vision prompts, and warm cache tails (> 8 toks):
        //     Metal 4.0 NAX prefill (2,847 tok/s cold, 51-66ms warm Turn-2, 48.5ms vision)!
        if (start_pos == 0 && n_tokens <= 256 && !ext_emb && !ext_pos_thw) {
            int32_t pred = prefill_batch(tokens, n_tokens, populate_mtp, k_draft);
            if (n_tokens >= 64) save_recurrent_checkpoint();
            req_gen_start = (uint32_t)tok_history.size();
            if (sample_temp > 0.0f) {
                uint32_t n_cand = (hdr.lm_head.fmt == PACK_Q8A) ? 2048u : 1024u;
                uint32_t last_b = (n_tokens - 1) % MAX_B;
                const uint32_t* c_ids = (const uint32_t*)[buf_cand_ids_b contents] + last_b * n_cand;
                const float*    c_lgs = (const float*)[buf_cand_lg_b contents] + last_b * n_cand;
                std::vector<std::pair<int32_t, float>> dist;
                build_shortlist_dist(c_ids, c_lgs, n_cand, req_gen_start, dist, -1);
                pred = sample_from_dist(dist, -1);
            }
            return pred;
        }

        // Determine a mid-prompt checkpoint target for [doc + Q1] -> [doc + Q2] reuse
        uint32_t mid_ckpt_pos = 0;
        if (n_tokens - start_pos >= 512) {
            uint32_t back = (n_tokens > 128) ? (n_tokens - 96) : 0;
            mid_ckpt_pos = start_pos + ((back > start_pos) ? (((back - start_pos) / PF_MAX_B) * PF_MAX_B) : 0);
        }

        int32_t last_pred = 0;
        bool last_from_batch = false;
        uint32_t last_batch_idx = 0;
        uint32_t i = start_pos;
        while (i < n_tokens) {
            uint32_t rem = n_tokens - i;
            // For tiny pure-text suffix tails (rem <= MAX_B) when no external embeddings/3D mRoPE are used,
            // our hand-tuned register-resident Batch-B GEMV is faster than NAX tile launch!
            if (rem <= MAX_B && !ext_emb && !ext_pos_thw) {
                int32_t preds[MAX_B];
                run_batch_forward(tokens + i, rem, true, 8, preds);
                commit_batch(rem, rem);
                if (populate_mtp && rem > 1) {
                    uint32_t* dt = (uint32_t*)[buf_draft_toks contents];
                    for (uint32_t b = 0; b + 1 < rem; ++b) dt[b] = (uint32_t)tokens[i + b + 1];
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (uint32_t b = 0; b + 1 < rem; ++b) {
                            encode_mtp_step_gpu(enc, b, i + b, buf_res_hc_b, (size_t)b * HC_DIM * sizeof(float), false, k_draft, 0);
                            mtp_kv_len = i + b + 1;
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                }
                last_pred = preds[rem - 1];
                last_from_batch = true;
                last_batch_idx = rem - 1;
                i += rem;
                break;
            }

            // Adaptive chunk size: B up to 2048 in dense attention (<=2048) for single-chunk 1.2K prefill & max MoE reuse,
            // B=1024 in sparse attention (>2048) for 2x fewer MoE weight reads across 4.5K-50.2K!
            uint32_t chunk_cap = (i < 2048) ? std::min<uint32_t>(PF_MAX_B, 2048u - i) : 1024u;
            uint32_t B = std::min<uint32_t>(chunk_cap, rem);
            bool is_final = (i + B == n_tokens);
            bool has_next = !is_final;
            int32_t next_t = has_next ? tokens[i + B] : 0;
            const float* next_e = (has_next && ext_emb && (!ext_mask || ext_mask[i + B]))
                                ? (ext_emb + (size_t)(i + B) * D) : nullptr;

            last_pred = prefill_nax_chunk(
                tokens + i, B, is_final, populate_mtp,
                ext_emb     ? (ext_emb     + (size_t)i * D) : nullptr,
                ext_mask    ? (ext_mask    + i)             : nullptr,
                ext_pos_thw ? (ext_pos_thw + (size_t)i * 3) : nullptr,
                has_next, next_t, next_e);
            last_from_batch = false;

            i += B;
            if (mid_ckpt_pos > 0 && i == mid_ckpt_pos) {
                save_recurrent_checkpoint();
            }
        }

        // Save end-of-prompt checkpoint when enough new tokens were processed (skip 34 MB memcpy on short warm turns!)
        if (n_tokens - start_pos >= 64) {
            save_recurrent_checkpoint();
        }
        req_gen_start = (uint32_t)tok_history.size();
        if (sample_temp > 0.0f) {
            uint32_t n_cand = (hdr.lm_head.fmt == PACK_Q8A) ? 2048u : 1024u;
            const uint32_t* c_ids = last_from_batch
                ? ((const uint32_t*)[buf_cand_ids_b contents] + last_batch_idx * n_cand)
                : (const uint32_t*)[buf_cand_ids contents];
            const float* c_lgs = last_from_batch
                ? ((const float*)[buf_cand_lg_b contents] + last_batch_idx * n_cand)
                : (const float*)[buf_cand_lg contents];
            std::vector<std::pair<int32_t, float>> dist;
            build_shortlist_dist(c_ids, c_lgs, n_cand, req_gen_start, dist, -1);
            last_pred = sample_from_dist(dist, -1);
        }
        return last_pred;
    }

    // Fast Batch-8 Prefill (also populates blk.40 MTP KV in 1 fused CB per chunk!)
    int32_t prefill_batch(const int32_t* tokens, uint32_t n_tokens, bool populate_mtp = true, uint32_t k_draft = 8) {
        if (n_tokens == 0) return 0;
        have_prefetched_draft = false;
        int32_t last_pred = 0;
        uint32_t i = 0;
        while (i < n_tokens) {
            uint32_t B = std::min<uint32_t>(MAX_B, n_tokens - i);
            bool is_final = (i + B == n_tokens);
            int32_t preds[MAX_B];
            run_batch_forward(tokens + i, B, is_final, 8, preds);
            commit_batch(B, B);
            if (populate_mtp) {
                uint32_t* dt = (uint32_t*)[buf_draft_toks contents];
                uint32_t cnt = 0;
                for (uint32_t b = 0; b < B; ++b) {
                    if (i + b + 1 < n_tokens) dt[cnt++] = (uint32_t)tokens[i + b + 1];
                }
                if (cnt > 0) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (uint32_t b = 0; b < cnt; ++b) {
                            encode_mtp_step_gpu(enc, b, i + b, buf_res_hc_b, (size_t)b * HC_DIM * sizeof(float), false, k_draft, 0);
                            mtp_kv_len = i + b + 1;
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                }
            }
            if (is_final) last_pred = preds[B - 1];
            i += B;
            // Snapshot right before the final <= MAX_B tail so repeated identical prompts get instant warm hits!
            if (!is_final && n_tokens >= 32 && i + MAX_B >= n_tokens) {
                save_recurrent_checkpoint();
            }
        }
        return last_pred;
    }

    static inline uint32_t hash4_toks(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B185EBCA87ULL;
        h ^= (uint64_t)(uint32_t)b * 0xC2B2AE3D27D4EB4FULL;
        h ^= (uint64_t)(uint32_t)c * 0x165667B19E3779F9ULL;
        h ^= (uint64_t)(uint32_t)d * 0x85EBCA77C2B2AE63ULL;
        return (uint32_t)((h ^ (h >> 33)) & 0xFFFFu);
    }

    // Zero-cost O(1) Full-Context 4-gram Hash PLD + 3-gram Suffix Extension:
    // Checks O(1) 4-gram hash across the ENTIRE 64K context first (up to B=8!), then 3-gram in last 4K (up to B=6!).
    uint32_t extend_draft_ngram(int32_t* cand, uint32_t cur_n_draft, uint32_t max_total_draft) const {
        if (!ngram_enabled || cur_n_draft >= max_total_draft) return cur_n_draft;
        const size_t H = tok_history.size();
        if (H < 6) return cur_n_draft;
        if (pld_ht.empty()) pld_ht.assign(65536, 0u);
        if (pld_indexed > H) {
            std::fill(pld_ht.begin(), pld_ht.end(), 0u);
            pld_indexed = 0;
        }
        for (size_t p = std::max<size_t>(3, pld_indexed); p < H; ++p) {
            uint32_t slot = hash4_toks(tok_history[p - 3], tok_history[p - 2], tok_history[p - 1], tok_history[p]);
            pld_ht[slot] = (uint32_t)p;
        }
        pld_indexed = H;

        const uint32_t clen = cur_n_draft + 1;
        auto get_tail = [&](int idx_from_end) -> int32_t {
            if (idx_from_end < (int)clen) return cand[clen - 1 - idx_from_end];
            size_t h_off = (size_t)(idx_from_end - (int)clen);
            return (h_off < H) ? tok_history[H - 1 - h_off] : -1;
        };
        // 1. O(1) Full-context 4-gram hash lookup (covers entire 64K prompt + output -> up to B=8!)
        {
            int32_t k0 = get_tail(3), k1 = get_tail(2), k2 = get_tail(1), k3 = get_tail(0);
            uint32_t p = pld_ht[hash4_toks(k0, k1, k2, k3)];
            if (p >= 3 && p + 1 < H &&
                tok_history[p - 3] == k0 && tok_history[p - 2] == k1 &&
                tok_history[p - 1] == k2 && tok_history[p] == k3) {
                uint32_t added = 0;
                size_t src = (size_t)p + 1;
                while (cur_n_draft + added < MAX_B - 1 && src < H) {
                    cand[cur_n_draft + 1 + added] = tok_history[src++];
                    added++;
                }
                if (added > 0) return cur_n_draft + added;
            }
        }
        // 2. Fallback: recent 4K 3-gram scan -> extend up to max_total_draft (B=6)
        {
            size_t limit = (H > 4096) ? (H - 4096) : 0;
            int32_t k0 = get_tail(2), k1 = get_tail(1), k2 = get_tail(0);
            for (size_t p = H - 1; p >= limit + 3; --p) {
                if (tok_history[p - 2] == k0 && tok_history[p - 1] == k1 && tok_history[p] == k2) {
                    uint32_t added = 0;
                    size_t src = p + 1;
                    while (cur_n_draft + added < max_total_draft && src < H) {
                        cand[cur_n_draft + 1 + added] = tok_history[src++];
                        added++;
                    }
                    return cur_n_draft + added;
                }
            }
        }
        return cur_n_draft;
    }

    // FUSED 2-SYNC Speculative Decode Round!
    // CB 1: Verify B tokens in parallel main-model forward pass
    // CB 2: Commit (blit + SSM swap/replay) + ALL MTP refresh + ALL next-round MTP draft in ONE SINGLE CB!
    uint32_t spec_decode_round(
            int32_t cur_tok,
            uint32_t n_draft,
            uint32_t k_verify,
            uint32_t k_draft,
            int32_t* out_toks) {
        n_draft = std::min<uint32_t>(n_draft, MAX_B - 1);
        const uint32_t pos0 = (uint32_t)tok_history.size();
        int32_t cand[MAX_B];
        cand[0] = cur_tok;

        // 1. Use prefetched GPU draft from previous round's fused CB (0.000 ms!), or draft on Round 0!
        auto ts0 = std::chrono::steady_clock::now();
        float cur_margin[MAX_B] = {};
        if (have_prefetched_draft && prefetched_cur_tok == cur_tok && prefetched_n_draft == n_draft) {
            for (uint32_t d = 1; d <= n_draft; ++d) {
                cand[d] = prefetched_cand[d];
                cur_margin[d] = prefetched_margin[d];
            }
        } else {
            uint32_t* dt = (uint32_t*)[buf_draft_toks contents];
            const float* dtf = (const float*)dt;
            dt[0] = (uint32_t)cur_tok;
            uint32_t mtp_p = (pos0 > 0) ? (pos0 - 1) : 0;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (uint32_t d = 0; d < n_draft; ++d) {
                    id<MTLBuffer> h_src = (d == 0) ? buf_last_h : buf_res_hc;
                    encode_mtp_step_gpu(enc, d, mtp_p + d, h_src, 0, true, k_draft, d + 1);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            for (uint32_t d = 1; d <= n_draft; ++d) {
                cand[d] = (int32_t)dt[d];
                cur_margin[d] = dtf[16 + d];
            }
        }
        have_prefetched_draft = false;

        // Confidence-gated adaptive MTP: trim low-confidence d1 to save B=3->B=2 verify latency (100% lossless!)
        uint32_t base_n_draft = n_draft;
        if (base_n_draft >= 2 &&
            ((mtp_tau0 > 0.0f && cur_margin[1] < mtp_tau0) ||
             (mtp_tau1 > 0.0f && cur_margin[2] < mtp_tau1))) {
            base_n_draft = 1;
        }

        // Optional zero-cost Suffix N-gram extension (extends B up to 8 on 4-gram / 6 on 3-gram!)
        uint32_t eff_n_draft = extend_draft_ngram(cand, base_n_draft, std::min<uint32_t>(MAX_B - 1, base_n_draft + 3));
        const uint32_t B = eff_n_draft + 1;
        auto ts1 = std::chrono::steady_clock::now();

        // 2. CB 1: Verify all B tokens in ONE parallel main-model forward pass!
        int32_t preds[MAX_B];
        run_batch_forward(cand, B, true, k_verify, preds);
        auto ts2 = std::chrono::steady_clock::now();

        // 3. Verification: exact greedy (temp == 0) OR exact Leviathan speculative rejection sampling (temp > 0),
        //    both protected by the runaway repetition-loop breaker (only triggers on >=6x exact cycles >=30 toks)!
        uint32_t n_accept = 1;
        const uint32_t* c_ids_b = (const uint32_t*)[buf_cand_ids_b contents];
        const float*    c_lgs_b = (const float*)[buf_cand_lg_b contents];

        if (sample_temp > 0.0f) {
            uint32_t n_cand = (hdr.lm_head.fmt == PACK_Q8A) ? 2048u : 1024u;
            std::vector<std::pair<int32_t, float>> dist;
            dist.reserve(64);
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            for (uint32_t d = 0; d <= eff_n_draft; ++d) {
                uint32_t hist_end = pos0 + d + 1;
                int32_t loop_ban = detect_rep_loop_tok(hist_end);
                build_shortlist_dist(c_ids_b + d * n_cand, c_lgs_b + d * n_cand, n_cand, hist_end, dist, loop_ban);
                if (d < eff_n_draft) {
                    int32_t draft_tok = cand[d + 1];
                    float p_d = 0.0f;
                    for (const auto& kv : dist) {
                        if (kv.first == draft_tok) { p_d = kv.second; break; }
                    }
                    if (p_d > 0.0f && u01(rng) < p_d) {
                        out_toks[d] = draft_tok;
                        if (d < 8) spec_depth_acc[d]++;
                        if (draft_tok == (int32_t)ple_eos_tok || draft_tok == 248046) {
                            n_accept = d + 1;
                            break;
                        }
                        n_accept = d + 2;
                    } else {
                        out_toks[d] = sample_from_dist(dist, draft_tok);
                        n_accept = d + 1;
                        break;
                    }
                } else {
                    out_toks[d] = sample_from_dist(dist, -1);
                    n_accept = eff_n_draft + 1;
                }
            }
        } else {
            uint32_t n_cand = (hdr.lm_head.fmt == PACK_Q8A) ? 2048u : 1024u;
            int32_t ban0 = detect_rep_loop_tok(pos0 + 1);
            int32_t p0 = (ban0 >= 0 && preds[0] == ban0)
                ? best_non_banned_shortlist(c_ids_b, c_lgs_b, n_cand, ban0) : preds[0];
            out_toks[0] = p0;
            if (p0 != (int32_t)ple_eos_tok && p0 != 248046) {
                for (uint32_t d = 0; d < eff_n_draft; ++d) {
                    int32_t pd = (d == 0) ? p0 : out_toks[d];
                    if (pd == cand[d + 1]) {
                        int32_t band = detect_rep_loop_tok(pos0 + d + 2);
                        int32_t pnext = (band >= 0 && preds[d + 1] == band)
                            ? best_non_banned_shortlist(c_ids_b + (d + 1) * n_cand, c_lgs_b + (d + 1) * n_cand, n_cand, band)
                            : preds[d + 1];
                        out_toks[d + 1] = pnext;
                        n_accept = d + 2;
                        if (d < 8) spec_depth_acc[d]++;
                        if (pnext == (int32_t)ple_eos_tok || pnext == 248046) break;
                    } else {
                        break;
                    }
                }
            }
        }

        // Trim CPU history for rejected suffix
        if (n_accept < B) {
            size_t new_len = tok_history.size() - (B - n_accept);
            tok_history.resize(new_len);
            pos_t_hist.resize(new_len);
            pos_h_hist.resize(new_len);
            pos_w_hist.resize(new_len);
            live_seq_keys.resize(new_len);
            if (new_len < live_kv_keys.size()) live_kv_keys.resize(new_len);
            next_text_pos = new_len ? (std::max({pos_t_hist.back(), pos_h_hist.back(), pos_w_hist.back()}) + 1) : 0;
        }

        // 4. CB 2 (SINGLE FUSED CB!): Commit + ALL MTP Refresh + ALL Next-Round MTP Draft!
        //    Layout of buf_draft_toks[0..15]:
        //      [0 .. n_accept-2]: refresh tokens out_toks[0 .. n_accept-2]
        //      [8]:               next_cur_tok = out_toks[n_accept - 1]
        //      [9 .. 8+n_draft]:  GPU-written prefetched draft tokens for next round!
        uint32_t* dt = (uint32_t*)[buf_draft_toks contents];
        for (uint32_t j = 0; j + 1 < n_accept; ++j) dt[j] = (uint32_t)out_toks[j];
        int32_t next_cur = out_toks[n_accept - 1];
        dt[8] = (uint32_t)next_cur;

        const uint32_t snap_idx = n_accept - 1;
        const uint32_t next_pos0 = (uint32_t)tok_history.size(); // == pos0 + n_accept
        const uint32_t next_mtp_p = (next_pos0 > 0) ? (next_pos0 - 1) : 0;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            // 4a. Blit PLE + DN conv snaps + buf_last_h
            {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                size_t ple_sz = 9 * HC_DIM * sizeof(float);
                [blit copyFromBuffer:buf_ple_conv_snaps sourceOffset:(size_t)snap_idx * ple_sz
                            toBuffer:buf_ple_conv_hist  destinationOffset:0 size:ple_sz];
                size_t dn_c_sz = 3 * 8192 * sizeof(float);
                for (uint32_t ri = 0; ri < N_RECR; ++ri) {
                    [blit copyFromBuffer:buf_dn_conv_snaps[ri] sourceOffset:(size_t)snap_idx * dn_c_sz
                                toBuffer:buf_dn_conv_hist[ri]  destinationOffset:0 size:dn_c_sz];
                }
                [blit copyFromBuffer:buf_res_hc_b sourceOffset:(size_t)snap_idx * HC_DIM * sizeof(float)
                            toBuffer:buf_last_h   destinationOffset:0 size:HC_DIM * sizeof(float)];
                [blit endEncoding];
            }
            // 4b. Single Compute Encoder: DN SSM commit + ALL refresh + ALL next-round draft!
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (n_accept == B) {
                    for (uint32_t ri = 0; ri < N_RECR; ++ri) {
                        std::swap(buf_dn_ssm_state[ri], buf_dn_ssm_work[ri]);
                    }
                } else {
                    [enc setComputePipelineState:pso_dn_ssm_commit];
                    for (uint32_t ri = 0; ri < N_RECR; ++ri) {
                        [enc setBuffer:buf_dn_replay[ri] offset:0 atIndex:0];
                        [enc setBuffer:buf_dn_ssm_state[ri] offset:0 atIndex:1];
                        [enc setBytes:&n_accept length:sizeof(uint32_t) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    }
                }
                // Refresh MTP KV for accepted intermediate states
                for (uint32_t j = 0; j + 1 < n_accept; ++j) {
                    encode_mtp_step_gpu(enc, j, pos0 + j, buf_res_hc_b, (size_t)j * HC_DIM * sizeof(float), false, k_draft, 0);
                    mtp_kv_len = pos0 + j + 1;
                }
                // Prefetch next round's n_draft tokens in the EXACT SAME compute encoder!
                if (next_pos0 + n_draft < max_seq) {
                    for (uint32_t d = 0; d < n_draft; ++d) {
                        id<MTLBuffer> h_src = (d == 0) ? buf_last_h : buf_res_hc;
                        encode_mtp_step_gpu(enc, 8 + d, next_mtp_p + d, h_src, 0, true, k_draft, 8 + d + 1);
                    }
                }
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
        }
        auto ts3 = std::chrono::steady_clock::now();

        if (next_pos0 + n_draft < max_seq) {
            const float* dtf = (const float*)dt;
            have_prefetched_draft = true;
            prefetched_cur_tok = next_cur;
            prefetched_n_draft = n_draft;
            prefetched_cand[0] = next_cur;
            for (uint32_t d = 1; d <= n_draft; ++d) {
                prefetched_cand[d] = (int32_t)dt[8 + d];
                prefetched_margin[d] = dtf[16 + 8 + d];
            }
        }

        spec_ms_draft   += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        spec_ms_verify  += std::chrono::duration<double, std::milli>(ts2 - ts1).count();
        spec_ms_commit  += std::chrono::duration<double, std::milli>(ts3 - ts2).count(); // fused commit+refresh+next_draft!

        spec_rounds++;
        spec_drafted  += eff_n_draft;
        spec_accepted += (n_accept - 1);
        spec_emitted  += n_accept;
        return n_accept;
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
        run_stage("LM head (248K Q8A)", 248320.0 * 2048.0 * bpe_lm / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_gemv(enc, hdr.lm_head, buf_mixed, buf_logits);
        });
        run_stage("LM shortlist 1-bit", 64.07 + 2.22, [&](id<MTLComputeCommandEncoder> enc) {
            encode_lm_shortlist(enc, buf_mixed);
        });

        // Batch-B stage audit (B=3 and B=5)!
        for (uint32_t B : {3u, 5u}) {
            fprintf(stderr, "\n=== Batch B=%u Stage Audit ===\n", B);
            uint32_t k_eff = 8, max_slots = B * k_eff;
            run_stage("B HC mix (81x)", 81.0 * (8192.0 * 260.0 + 256.0 * 8192.0) * bpe_bb / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) {
                    encode_hc_mix_batch(enc, hdr.layers[il].hc_attn_norm, hdr.layers[il].hc_attn_down_inject, hdr.layers[il].hc_attn_up, B);
                    encode_hc_mix_batch(enc, hdr.layers[il].hc_ffn_norm,  hdr.layers[il].hc_ffn_down_inject,  hdr.layers[il].hc_ffn_up, B);
                }
                encode_hc_mix_batch(enc, hdr.out_hc_norm, hdr.out_hc_down, hdr.out_hc_up, B);
            });
            run_stage("B DN qkvz+ba", 30.0 * (12352.0 * 2048.0) * bpe_bb / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) if (hdr.layers[il].is_recr)
                    encode_gemv_batch(enc, hdr.layers[il].dn_qkvz_ba, buf_mixed_b, buf_qkvz_ba_b, 12352, B);
            });
            run_stage("B DN conv+SSM", 30.0 * (32.0 * 128.0 * 128.0 * 4.0 * 2.0) / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) if (hdr.layers[il].is_recr) {
                    const auto& L = hdr.layers[il]; int ri = L.recr_idx;
                    [enc setComputePipelineState:pso_dn_conv_l2_b];
                    [enc setBuffer:buf_qkvz_ba_b offset:0 atIndex:0];
                    [enc setBuffer:weight_bufs[L.dn_conv1d.buf_idx] offset:L.dn_conv1d.q_off atIndex:1];
                    [enc setBuffer:buf_dn_conv_hist[ri] offset:0 atIndex:2];
                    [enc setBuffer:buf_dn_conv_snaps[ri] offset:0 atIndex:3];
                    [enc setBuffer:buf_qkv_conv_b offset:0 atIndex:4];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_dn_ssm_b];
                    [enc setBuffer:buf_qkv_conv_b offset:0 atIndex:0];
                    [enc setBuffer:buf_qkvz_ba_b offset:0 atIndex:1];
                    [enc setBuffer:weight_bufs[L.dn_ssm_a.buf_idx]    offset:L.dn_ssm_a.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.dn_ssm_dt.buf_idx]   offset:L.dn_ssm_dt.q_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.dn_ssm_norm.buf_idx] offset:L.dn_ssm_norm.q_off atIndex:4];
                    [enc setBuffer:buf_dn_ssm_state[ri] offset:0 atIndex:5];
                    [enc setBuffer:buf_dn_ssm_work[ri] offset:0 atIndex:6];
                    [enc setBuffer:buf_attn_out_b offset:0 atIndex:7];
                    [enc setBuffer:buf_dn_replay[ri] offset:0 atIndex:8];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                }
            });
            run_stage("B DN out+hc", 30.0 * (2048.0 * 4096.0) * bpe_bb / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) if (hdr.layers[il].is_recr)
                    encode_gemv_hc_combine_batch(enc, hdr.layers[il].dn_ssm_out, buf_attn_out_b, B);
            });
            run_stage("B QSA proj+out", 10.0 * (9856.0 * 2048.0 + 2048.0 * 4096.0) * bpe_bb / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) if (!hdr.layers[il].is_recr) {
                    encode_gemv_batch(enc, hdr.layers[il].qsa_qkv_idx, buf_mixed_b, buf_qkvz_ba_b, 9856, B);
                    encode_gemv_hc_combine_batch(enc, hdr.layers[il].qsa_out, buf_attn_out_b, B);
                }
            });
            run_stage("B MoE router+dedup", 40.0 * (257.0 * 2048.0 * 2.0) / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) {
                    const auto& L = hdr.layers[il];
                    [enc setComputePipelineState:pso_moe_router_logits_b[B]];
                    [enc setBuffer:weight_bufs[L.ffn_router.buf_idx] offset:L.ffn_router.q_off atIndex:0];
                    [enc setBuffer:weight_bufs[L.ffn_shgate.buf_idx] offset:L.ffn_shgate.q_off atIndex:1];
                    [enc setBuffer:buf_mixed_b offset:0 atIndex:2];
                    [enc setBuffer:buf_r_logits_b offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(129, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:pso_moe_router_topk_dedup_b];
                    [enc setBuffer:buf_r_logits_b offset:0 atIndex:0];
                    [enc setBuffer:buf_top_slot_b offset:0 atIndex:1];
                    [enc setBuffer:buf_top_wts_b offset:0 atIndex:2];
                    [enc setBuffer:buf_uniq_ids offset:0 atIndex:3];
                    [enc setBuffer:buf_uniq_masks offset:0 atIndex:4];
                    [enc setBuffer:buf_n_uniq offset:0 atIndex:5];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:6];
                    [enc setBytes:&k_eff length:sizeof(uint32_t) atIndex:7];
                    [enc setBytes:&moe_p_thresh length:sizeof(float) atIndex:8];
                    [enc setBytes:&moe_k_min length:sizeof(uint32_t) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            });
            // Populate realistic uniq_ids (20 unique for B=3, 30 unique for B=5)
            uint32_t n_u = (B == 3) ? 20u : 30u;
            ((uint32_t*)[buf_n_uniq contents])[0] = n_u;
            uint32_t* uids = (uint32_t*)[buf_uniq_ids contents];
            uint32_t* umasks = (uint32_t*)[buf_uniq_masks contents];
            for (uint32_t u = 0; u < n_u; ++u) {
                uids[u] = (u * 11) % 256;
                umasks[u] = (u < 4) ? ((1u << B) - 1u) : (1u << (u % B));
            }
            uint32_t* tslots = (uint32_t*)[buf_top_slot_b contents];
            for (uint32_t b = 0; b < B; ++b)
                for (uint32_t k = 0; k < 8; ++k) tslots[b * 8 + k] = (b * 5 + k) % n_u;
            run_stage("B MoE gate+up", 40.0 * ((double)(n_u + 1) * 2.0 * 512.0 * 2048.0) * bpe_bb / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) {
                    const auto& L = hdr.layers[il];
                    [enc setComputePipelineState:pso_moe_gate_up_b[B]];
                    [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.q_off atIndex:0];
                    [enc setBuffer:weight_bufs[L.ffn_gate_exps.buf_idx]  offset:L.ffn_gate_exps.s_off atIndex:1];
                    [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.ffn_up_exps.buf_idx]    offset:L.ffn_up_exps.s_off atIndex:3];
                    [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.q_off atIndex:4];
                    [enc setBuffer:weight_bufs[L.ffn_gate_shexp.buf_idx] offset:L.ffn_gate_shexp.s_off atIndex:5];
                    [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.q_off atIndex:6];
                    [enc setBuffer:weight_bufs[L.ffn_up_shexp.buf_idx]   offset:L.ffn_up_shexp.s_off atIndex:7];
                    [enc setBuffer:buf_mixed_b offset:0 atIndex:8];
                    [enc setBuffer:buf_uniq_ids offset:0 atIndex:9];
                    [enc setBuffer:buf_uniq_masks offset:0 atIndex:10];
                    [enc setBuffer:buf_n_uniq offset:0 atIndex:11];
                    [enc setBuffer:buf_moe_mid_b offset:0 atIndex:12];
                    [enc setBytes:&max_slots length:sizeof(uint32_t) atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(128, max_slots + 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            });
            run_stage("B MoE down+hc", 40.0 * ((double)(n_u + 1) * 2048.0 * 512.0) * bpe_bb / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) {
                    const auto& L = hdr.layers[il];
                    [enc setComputePipelineState:pso_moe_down_2d_b[B]];
                    [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx]  offset:L.ffn_down_exps.q_off atIndex:0];
                    [enc setBuffer:weight_bufs[L.ffn_down_exps.buf_idx]  offset:L.ffn_down_exps.s_off atIndex:1];
                    [enc setBuffer:weight_bufs[L.ffn_down_shexp.buf_idx] offset:L.ffn_down_shexp.q_off atIndex:2];
                    [enc setBuffer:weight_bufs[L.ffn_down_shexp.buf_idx] offset:L.ffn_down_shexp.s_off atIndex:3];
                    [enc setBuffer:buf_moe_mid_b offset:0 atIndex:4];
                    [enc setBuffer:buf_uniq_ids offset:0 atIndex:5];
                    [enc setBuffer:buf_uniq_masks offset:0 atIndex:6];
                    [enc setBuffer:buf_n_uniq offset:0 atIndex:7];
                    [enc setBuffer:buf_moe_down_part offset:0 atIndex:8];
                    [enc setBytes:&max_slots length:sizeof(uint32_t) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 8, max_slots + 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_down_reduce_hc_b];
                    [enc setBuffer:buf_moe_down_part offset:0 atIndex:0];
                    [enc setBuffer:buf_top_slot_b offset:0 atIndex:1];
                    [enc setBuffer:buf_top_wts_b offset:0 atIndex:2];
                    [enc setBuffer:buf_lo_inj_b offset:0 atIndex:3];
                    [enc setBuffer:buf_res_hc_b offset:0 atIndex:4];
                    [enc setBytes:&k_eff length:sizeof(uint32_t) atIndex:5];
                    [enc setBytes:&max_slots length:sizeof(uint32_t) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 64, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            });
            run_stage("B LM 1-bit", 64.07 + B * 2.22, [&](id<MTLComputeCommandEncoder> enc) {
                uint32_t V = VOCAB;
                [enc setComputePipelineState:pso_lm_1bit_b_s1[B]];
                [enc setBuffer:weight_bufs[hdr.lm_1bit.buf_idx] offset:hdr.lm_1bit.q_off atIndex:0];
                [enc setBuffer:weight_bufs[hdr.lm_1bit.buf_idx] offset:hdr.lm_1bit.s_off atIndex:1];
                [enc setBuffer:buf_mixed_b offset:0 atIndex:2];
                [enc setBuffer:buf_cand_ids_b offset:0 atIndex:3];
                [enc setBytes:&V length:sizeof(uint32_t) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:pso_lm_verify_b];
                [enc setBuffer:weight_bufs[hdr.lm_head.buf_idx] offset:hdr.lm_head.q_off atIndex:0];
                [enc setBuffer:weight_bufs[hdr.lm_head.buf_idx] offset:hdr.lm_head.s_off atIndex:1];
                [enc setBuffer:buf_mixed_b offset:0 atIndex:2];
                [enc setBuffer:buf_cand_ids_b offset:0 atIndex:3];
                [enc setBuffer:buf_cand_lg_b offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(256, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:pso_lm_am1024_b];
                [enc setBuffer:buf_cand_ids_b offset:0 atIndex:0];
                [enc setBuffer:buf_cand_lg_b offset:0 atIndex:1];
                [enc setBuffer:buf_am_out_b offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
        }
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
        QuantMode qm = quant_str ? parse_quant_mode(quant_str) : QUANT_Q4A_LM8;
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
    return static_cast<Qwen4Engine*>(handle)->step(tok, compute_logits);
}

const float* qwen4_get_logits(void* handle) {
    auto* eng = static_cast<Qwen4Engine*>(handle);
    return (const float*)[eng->buf_logits contents];
}

uint32_t qwen4_vocab_size() {
    return Qwen4Engine::VOCAB;
}

int32_t qwen4_prefill_batch(void* handle, const int32_t* tokens, uint32_t n_tokens, int populate_mtp, uint32_t k_draft) {
    return static_cast<Qwen4Engine*>(handle)->prefill_batch(tokens, n_tokens, populate_mtp != 0, k_draft);
}

int32_t qwen4_prefill_cached(void* handle, const int32_t* tokens, uint32_t n_tokens, int populate_mtp, uint32_t k_draft) {
    return static_cast<Qwen4Engine*>(handle)->prefill_cached(tokens, n_tokens, populate_mtp != 0, k_draft);
}

int32_t qwen4_prefill_embeds(void* handle, const int32_t* tokens, uint32_t n_tokens,
                             const float* ext_emb, const uint8_t* ext_mask, const int32_t* ext_pos_thw,
                             int populate_mtp, uint32_t k_draft) {
    return static_cast<Qwen4Engine*>(handle)->prefill_cached(
        tokens, n_tokens, populate_mtp != 0, k_draft, ext_emb, ext_mask, ext_pos_thw);
}

uint32_t qwen4_last_prefix_hit(void* handle) {
    return static_cast<Qwen4Engine*>(handle)->last_prefix_hit;
}

int qwen4_load_vision(void* handle, const char* mmproj_path, const char* vision_metal_path) {
    try {
        auto* eng = static_cast<Qwen4Engine*>(handle);
        eng->vision.init(eng->device, eng->queue, mmproj_path,
                         vision_metal_path ? vision_metal_path : "engine/qwen4_vision_nax.metal");
        return 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "[qwen4_load_vision error] %s\n", e.what());
        return 0;
    }
}

const float* qwen4_encode_image(
        void* handle,
        const uint8_t* img_bytes,
        uint32_t n_bytes,
        uint32_t* out_mh,
        uint32_t* out_mw,
        double* out_ms) {
    try {
        auto* eng = static_cast<Qwen4Engine*>(handle);
        eng->vision.encode_image_bytes(
            img_bytes, (size_t)n_bytes,
            eng->last_vis_embeds, eng->last_vis_mh, eng->last_vis_mw, eng->last_vis_ms);
        if (out_mh) *out_mh = eng->last_vis_mh;
        if (out_mw) *out_mw = eng->last_vis_mw;
        if (out_ms) *out_ms = eng->last_vis_ms;
        return eng->last_vis_embeds.data();
    } catch (const std::exception& e) {
        fprintf(stderr, "[qwen4_encode_image error] %s\n", e.what());
        return nullptr;
    }
}

uint32_t qwen4_spec_round(void* handle, int32_t cur_tok, uint32_t n_draft, uint32_t k_verify, uint32_t k_draft, int32_t* out_toks) {
    return static_cast<Qwen4Engine*>(handle)->spec_decode_round(cur_tok, n_draft, k_verify, k_draft, out_toks);
}

void qwen4_set_ngram(void* handle, int enabled) {
    static_cast<Qwen4Engine*>(handle)->ngram_enabled = (enabled != 0);
}

void qwen4_set_moe_topp(void* handle, float p_thresh, uint32_t k_min) {
    if (handle) {
        auto* e = static_cast<Qwen4Engine*>(handle);
        e->moe_p_thresh = p_thresh;
        e->moe_k_min    = std::max<uint32_t>(1u, std::min<uint32_t>(8u, k_min));
    }
}

void qwen4_set_sampling(void* handle, float temp, float top_p, uint32_t top_k, float rep_penalty, float pres_penalty) {
    if (handle) {
        auto* e = static_cast<Qwen4Engine*>(handle);
        e->sample_temp     = std::max(0.0f, temp);
        e->sample_top_p    = (top_p > 0.0f && top_p <= 1.0f) ? top_p : 1.0f;
        e->sample_top_k    = top_k;
        e->sample_rep_pen  = std::max(1.0f, rep_penalty);
        e->sample_pres_pen = std::max(0.0f, pres_penalty);
    }
}

void qwen4_get_spec_stats(void* handle, uint64_t* rounds, uint64_t* drafted, uint64_t* accepted, uint64_t* emitted) {
    auto* eng = static_cast<Qwen4Engine*>(handle);
    if (rounds)   *rounds   = eng->spec_rounds;
    if (drafted)  *drafted  = eng->spec_drafted;
    if (accepted) *accepted = eng->spec_accepted;
    if (emitted)  *emitted  = eng->spec_emitted;
}

} // extern "C"

// ============================================================================
// Standalone CLI (only compiled for build/qwen4_metal4)
// ============================================================================
#ifndef QWEN4_SHARED_LIB
int main(int argc, char** argv) {
    std::string gguf_path = "";
    std::string metal_path = "engine/qwen4_kernels.metal";
    std::string quant_str = "q4a_lm8";
    std::string tokens_str = "248045,846,198,27,325,29,12,248044,198,248045,74455,198,248068,198,248069,198";
    int n_gen = 32;
    int repeat = 1;
    int n_mtp = 0;
    int k_verify = 8;
    int k_draft = 4;
    int mtp_pos_off = 0;
    uint32_t max_seq = 8192;
    bool do_profile = false;
    bool show_top5 = false;
    bool use_ngram = false;
    bool use_nax   = true;
    int  prefill_len = 0;
    float tau0 = 0.0f, tau1 = 0.0f;
    float moe_p = 1.0f;
    uint32_t moe_kmin = 4u;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc)      gguf_path = argv[++i];
        else if (a == "--metal" && i + 1 < argc) metal_path = argv[++i];
        else if (a == "--quant" && i + 1 < argc) quant_str = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_str = argv[++i];
        else if (a == "--gen" && i + 1 < argc)   n_gen = std::atoi(argv[++i]);
        else if (a == "--repeat" && i + 1 < argc) repeat = std::atoi(argv[++i]);
        else if (a == "--mtp" && i + 1 < argc)   n_mtp = std::atoi(argv[++i]);
        else if (a == "--k-verify" && i + 1 < argc) k_verify = std::atoi(argv[++i]);
        else if (a == "--k-draft" && i + 1 < argc)  k_draft = std::atoi(argv[++i]);
        else if (a == "--mtp-pos-off" && i + 1 < argc) mtp_pos_off = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc)   max_seq = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--prefill-len" && i + 1 < argc) prefill_len = std::atoi(argv[++i]);
        else if (a == "--no-nax")                use_nax = false;
        else if (a == "--profile")               do_profile = true;
        else if (a == "--top5")                  show_top5 = true;
        else if (a == "--ngram")                 use_ngram = true;
        else if (a == "--tau0" && i + 1 < argc)  tau0 = std::atof(argv[++i]);
        else if (a == "--tau1" && i + 1 < argc)  tau1 = std::atof(argv[++i]);
        else if (a == "--moe-p" && i + 1 < argc) moe_p = std::atof(argv[++i]);
        else if (a == "--moe-kmin" && i + 1 < argc) moe_kmin = (uint32_t)std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") {
            fprintf(stderr,
                "Usage: %s --model <Qwen4-35B-A3B-00001-of-00002.gguf> [options]\n"
                "  --quant <q4a_lm8|q8a>  Weight quantization mode (default: q4a_lm8)\n"
                "  --mtp <0|1|2>          MTP speculative depth (default: 0)\n"
                "  --ngram                Enable 4/3-gram suffix draft extension\n"
                "  --ctx <N>              Max sequence length (default: 8192)\n"
                "  --gen <N>              Tokens to generate (default: 32)\n"
                "  --prefill-len <N>      Benchmark cold NAX prefill at N tokens\n"
                "  --profile              Print per-stage GPU timing breakdown\n",
                argv[0]);
            return 0;
        }
    }
    if (gguf_path.empty()) {
        if (const char* env_m = std::getenv("QWEN4_MODEL")) gguf_path = env_m;
    }
    if (gguf_path.empty()) {
        fprintf(stderr, "Error: --model <path-to-shard-00001.gguf> (or QWEN4_MODEL env) is required.\n");
        return 1;
    }

    QuantMode qm = parse_quant_mode(quant_str);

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
        eng.mtp_pos_offset  = mtp_pos_off;
        eng.ngram_enabled   = use_ngram;
        eng.use_nax_prefill = use_nax;
        eng.mtp_tau0        = tau0;
        eng.mtp_tau1        = tau1;
        eng.moe_p_thresh    = moe_p;
        eng.moe_k_min       = moe_kmin;

        if (prefill_len == -2) {
            // Stage-by-stage GPU timing of 1 NAX prefill chunk (B=512)!
            const uint32_t B = 512;
            std::vector<int32_t> chunk(B);
            for (uint32_t i = 0; i < B; ++i) chunk[i] = prompt[i % prompt.size()];
            eng.reset();
            eng.prefill_nax_chunk(chunk.data(), B, false, true); // warmup + populate grp!
            auto time_cb = [&](const char* name, auto fn) {
                double best = 1e9;
                for (int r = 0; r < 3; ++r) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        fn(enc);
                        [enc endEncoding];
                        [cb commit]; [cb waitUntilCompleted];
                        double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                        if (ms < best) best = ms;
                    }
                }
                fprintf(stderr, "  %-22s: %6.2f ms (%6.1f tok/s eq)\n", name, best, (double)B * 1000.0 / best);
                return best;
            };
            fprintf(stderr, "\n=== NAX Prefill Stage Audit (B=%u) ===\n", B);
            double tot = 0;
            const uint32_t max_tiles = std::min<uint32_t>(B * 8, 256u + (B * 8) / 64u);
            tot += time_cb("HC mix (80x)", [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) {
                    eng.encode_pf_hc_mix(enc, eng.buf_pf_res_hc, eng.hdr.layers[il].hc_attn_norm, eng.hdr.layers[il].hc_attn_down_inject, eng.hdr.layers[il].hc_attn_up, B);
                    eng.encode_pf_hc_mix(enc, eng.buf_pf_res_hc, eng.hdr.layers[il].hc_ffn_norm,  eng.hdr.layers[il].hc_ffn_down_inject,  eng.hdr.layers[il].hc_ffn_up, B);
                }
            });
            tot += time_cb("DN qkvz+out (30x)", [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) if (eng.hdr.layers[il].is_recr) {
                    eng.encode_pf_gemm_q4a(enc, eng.hdr.layers[il].dn_qkvz_ba, eng.buf_pf_mixed_h, eng.buf_pf_qkvz_ba, B);
                    eng.encode_pf_gemm_q4a(enc, eng.hdr.layers[il].dn_ssm_out, eng.buf_pf_attn_h, eng.buf_pf_proj_y, B);
                }
            });
            tot += time_cb("DN conv+SSM (30x)", [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) if (eng.hdr.layers[il].is_recr) {
                    const auto& L = eng.hdr.layers[il]; int ri = L.recr_idx;
                    [enc setComputePipelineState:eng.pso_pf_dn_conv_l2];
                    [enc setBuffer:eng.buf_pf_qkvz_ba offset:0 atIndex:0];
                    [enc setBuffer:eng.weight_bufs[L.dn_conv1d.buf_idx] offset:L.dn_conv1d.q_off atIndex:1];
                    [enc setBuffer:eng.buf_dn_conv_hist[ri] offset:0 atIndex:2];
                    [enc setBuffer:eng.buf_pf_qkv_conv offset:0 atIndex:3];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(64, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:eng.pso_pf_dn_conv_hist_upd];
                    [enc setBuffer:eng.buf_pf_qkvz_ba offset:0 atIndex:0];
                    [enc setBuffer:eng.buf_dn_conv_hist[ri] offset:0 atIndex:1];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:eng.pso_pf_dn_ssm_fast];
                    [enc setBuffer:eng.buf_pf_qkv_conv offset:0 atIndex:0];
                    [enc setBuffer:eng.buf_pf_qkvz_ba offset:0 atIndex:1];
                    [enc setBuffer:eng.weight_bufs[L.dn_ssm_a.buf_idx] offset:L.dn_ssm_a.q_off atIndex:2];
                    [enc setBuffer:eng.weight_bufs[L.dn_ssm_dt.buf_idx] offset:L.dn_ssm_dt.q_off atIndex:3];
                    [enc setBuffer:eng.buf_dn_ssm_state[ri] offset:0 atIndex:4];
                    [enc setBuffer:eng.buf_pf_qsa_q offset:0 atIndex:5];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:eng.pso_pf_dn_norm_gate_f16];
                    [enc setBuffer:eng.buf_pf_qsa_q offset:0 atIndex:0];
                    [enc setBuffer:eng.buf_pf_qkvz_ba offset:0 atIndex:1];
                    [enc setBuffer:eng.weight_bufs[L.dn_ssm_norm.buf_idx] offset:L.dn_ssm_norm.q_off atIndex:2];
                    [enc setBuffer:eng.buf_pf_attn_h offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            });
            tot += time_cb("QSA proj+attn (10x)", [&](id<MTLComputeCommandEncoder> enc) {
                PFQSAParams qp{0, eng.max_seq, B};
                for (int il = 0; il < 40; ++il) if (!eng.hdr.layers[il].is_recr) {
                    const auto& L = eng.hdr.layers[il]; int qi = L.qsa_idx;
                    eng.encode_pf_gemm_q4a(enc, L.qsa_qkv_idx, eng.buf_pf_mixed_h, eng.buf_pf_qkvz_ba, B);
                    [enc setComputePipelineState:eng.pso_pf_qsa_attn_f16];
                    [enc setBuffer:eng.buf_pf_qsa_q offset:0 atIndex:0];
                    [enc setBuffer:eng.buf_pf_qsa_gate offset:0 atIndex:1];
                    [enc setBuffer:eng.buf_qsa_k_cache[qi] offset:0 atIndex:2];
                    [enc setBuffer:eng.buf_qsa_v_cache[qi] offset:0 atIndex:3];
                    [enc setBuffer:eng.buf_pf_qsa_sel offset:0 atIndex:4];
                    [enc setBuffer:eng.buf_pf_attn_h offset:0 atIndex:5];
                    [enc setBytes:&qp length:sizeof(PFQSAParams) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    eng.encode_pf_gemm_q4a(enc, L.qsa_out, eng.buf_pf_attn_h, eng.buf_pf_proj_y, B);
                }
            });
            tot += time_cb("MoE router+bkt (40x)", [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) {
                    const auto& L = eng.hdr.layers[il];
                    [enc setComputePipelineState:eng.pso_pf_moe_router_nax];
                    [enc setBuffer:eng.weight_bufs[L.ffn_router.buf_idx] offset:L.ffn_router.q_off atIndex:0];
                    [enc setBuffer:eng.weight_bufs[L.ffn_shgate.buf_idx] offset:L.ffn_shgate.q_off atIndex:1];
                    [enc setBuffer:eng.buf_pf_mixed_h offset:0 atIndex:2];
                    [enc setBuffer:eng.buf_pf_r_logits offset:0 atIndex:3];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(5, (B + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:eng.pso_pf_moe_topk_bucket];
                    [enc setBuffer:eng.buf_pf_r_logits offset:0 atIndex:0];
                    [enc setBuffer:eng.buf_pf_top_ids offset:0 atIndex:1];
                    [enc setBuffer:eng.buf_pf_top_wts offset:0 atIndex:2];
                    [enc setBuffer:eng.buf_pf_moe_grp offset:0 atIndex:3];
                    [enc setBytes:&B length:sizeof(uint32_t) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            });
            tot += time_cb("MoE NAX GU (40x)", [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) {
                    const auto& L = eng.hdr.layers[il];
                    [enc setComputePipelineState:eng.pso_pf_moe_gu_q4a_nax];
                    [enc setBuffer:eng.weight_bufs[L.ffn_gate_exps.buf_idx] offset:L.ffn_gate_exps.q_off atIndex:0];
                    [enc setBuffer:eng.weight_bufs[L.ffn_gate_exps.buf_idx] offset:L.ffn_gate_exps.s_off atIndex:1];
                    [enc setBuffer:eng.weight_bufs[L.ffn_up_exps.buf_idx] offset:L.ffn_up_exps.q_off atIndex:2];
                    [enc setBuffer:eng.weight_bufs[L.ffn_up_exps.buf_idx] offset:L.ffn_up_exps.s_off atIndex:3];
                    [enc setBuffer:eng.buf_pf_moe_x_pack offset:0 atIndex:4];
                    [enc setBuffer:eng.buf_pf_moe_h_pack offset:0 atIndex:5];
                    [enc setBuffer:eng.buf_pf_moe_grp offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(16, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            });
            tot += time_cb("MoE NAX DN (40x)", [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) {
                    const auto& L = eng.hdr.layers[il];
                    [enc setComputePipelineState:eng.pso_pf_moe_dn_q4a_nax];
                    [enc setBuffer:eng.weight_bufs[L.ffn_down_exps.buf_idx] offset:L.ffn_down_exps.q_off atIndex:0];
                    [enc setBuffer:eng.weight_bufs[L.ffn_down_exps.buf_idx] offset:L.ffn_down_exps.s_off atIndex:1];
                    [enc setBuffer:eng.buf_pf_moe_h_pack offset:0 atIndex:2];
                    [enc setBuffer:eng.buf_pf_moe_y_pack offset:0 atIndex:3];
                    [enc setBuffer:eng.buf_pf_moe_grp offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(32, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            });
            tot += time_cb("MoE shared+red (40x)", [&](id<MTLComputeCommandEncoder> enc) {
                for (int il = 0; il < 40; ++il) {
                    const auto& L = eng.hdr.layers[il];
                    eng.encode_pf_gemm_q4a(enc, L.ffn_gate_shexp, eng.buf_pf_mixed_h, eng.buf_pf_sh_g, B);
                    eng.encode_pf_gemm_q4a(enc, L.ffn_up_shexp, eng.buf_pf_mixed_h, eng.buf_pf_sh_u, B);
                    [enc setComputePipelineState:eng.pso_pf_silu_mul_f16];
                    [enc setBuffer:eng.buf_pf_sh_g offset:0 atIndex:0];
                    [enc setBuffer:eng.buf_pf_sh_u offset:0 atIndex:1];
                    [enc setBuffer:eng.buf_pf_sh_h offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    eng.encode_pf_gemm_q4a(enc, L.ffn_down_shexp, eng.buf_pf_sh_h, eng.buf_pf_proj_y, B);
                    [enc setComputePipelineState:eng.pso_pf_moe_reduce_hc];
                    [enc setBuffer:eng.buf_pf_moe_y_pack offset:0 atIndex:0];
                    [enc setBuffer:eng.buf_pf_proj_y offset:0 atIndex:1];
                    [enc setBuffer:eng.buf_pf_moe_grp offset:0 atIndex:2];
                    [enc setBuffer:eng.buf_pf_top_wts offset:0 atIndex:3];
                    [enc setBuffer:eng.buf_pf_lo_inj offset:0 atIndex:4];
                    [enc setBuffer:eng.buf_pf_res_hc offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Qwen4Engine::D / 64, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            });
            fprintf(stderr, "  %-22s: %6.2f ms (%.1f tok/s)\n", "SUM", tot, (double)B * 1000.0 / tot);
            return 0;
        }
        if (prefill_len > 0) {
            std::vector<int32_t> big;
            big.reserve(prefill_len);
            for (int i = 0; i < prefill_len; ++i) big.push_back(prompt[i % prompt.size()]);
            // Warmup small chunk
            eng.prefill_cached(prompt.data(), (uint32_t)prompt.size(), n_mtp > 0, (uint32_t)k_draft);
            eng.prefix_ckpts.clear();
            eng.live_kv_keys.clear();
            eng.reset();
            for (int rep = 0; rep < repeat; ++rep) {
                if (rep > 0) { eng.prefix_ckpts.clear(); eng.live_kv_keys.clear(); eng.reset(); }
                auto tp0 = std::chrono::steady_clock::now();
                int32_t pred = eng.prefill_cached(big.data(), (uint32_t)big.size(), n_mtp > 0, (uint32_t)k_draft);
                auto tp1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                fprintf(stderr, "[NAX prefill rep %d] %d toks in %.2f ms -> %.1f tok/s (pred=%d)\n",
                        rep, prefill_len, ms, (double)prefill_len / (ms / 1000.0), pred);
            }
            return 0;
        }

        for (int rep = 0; rep < repeat; ++rep) {
            if (rep > 0) { eng.prefix_ckpts.clear(); eng.live_kv_keys.clear(); eng.reset(); }
            auto tp0 = std::chrono::steady_clock::now();
            int32_t next_tok = 0;
            if (n_mtp > 0 || (use_nax && qm != QUANT_Q8A && !show_top5)) {
                next_tok = eng.prefill_cached(prompt.data(), (uint32_t)prompt.size(), n_mtp > 0, (uint32_t)k_draft);
            } else {
                for (size_t i = 0; i < prompt.size(); ++i) {
                    bool is_last = (i + 1 == prompt.size());
                    next_tok = eng.step(prompt[i], is_last ? (show_top5 ? 2 : 1) : 0);
                }
            }
            auto tp1 = std::chrono::steady_clock::now();
            double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

            if (show_top5 && rep == repeat - 1 && n_mtp == 0) {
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
            if (n_mtp > 0) {
                int32_t out_buf[8];
                while ((int)gen_toks.size() < n_gen) {
                    uint32_t n_em = eng.spec_decode_round(next_tok, (uint32_t)n_mtp, (uint32_t)k_verify, (uint32_t)k_draft, out_buf);
                    for (uint32_t j = 0; j < n_em && (int)gen_toks.size() < n_gen; ++j) {
                        gen_toks.push_back(out_buf[j]);
                    }
                    next_tok = out_buf[n_em - 1];
                }
            } else {
                for (int g = 1; g < n_gen; ++g) {
                    next_tok = eng.step(next_tok, 1);
                    gen_toks.push_back(next_tok);
                }
            }
            auto td1 = std::chrono::steady_clock::now();
            double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
            int timed_toks = std::max(1, (int)gen_toks.size() - 1);
            double tok_s = (double)timed_toks / (decode_ms / 1000.0);

            if (rep == repeat - 1) {
                printf("TOKENS:");
                for (size_t i = 0; i < gen_toks.size(); ++i) {
                    printf("%s%d", i == 0 ? "" : ",", gen_toks[i]);
                }
                printf("\n");
            }
            if (n_mtp > 0) {
                double acc_pct = 100.0 * (double)eng.spec_accepted / std::max<uint64_t>(1, eng.spec_drafted);
                double tok_per_rnd = (double)eng.spec_emitted / std::max<uint64_t>(1, eng.spec_rounds);
                double rn = std::max<double>(1.0, (double)eng.spec_rounds);
                fprintf(stderr, "[rep %d] Prefill: %zu toks in %.2f ms (%.1f tok/s) | MTP(%d, kv=%d, kd=%d): %d toks in %.2f ms -> %.2f tok/s | acc=%.1f%% (%.2f tok/rnd, %llu rnds) | ms/rnd: draft=%.2f verify=%.2f commit=%.2f refresh=%.2f | depth:",
                        rep, prompt.size(), prefill_ms, (double)prompt.size() / (prefill_ms / 1000.0),
                        n_mtp, k_verify, k_draft, timed_toks, decode_ms, tok_s,
                        acc_pct, tok_per_rnd, (unsigned long long)eng.spec_rounds,
                        eng.spec_ms_draft/rn, eng.spec_ms_verify/rn, eng.spec_ms_commit/rn, eng.spec_ms_refresh/rn);
                for (int d = 0; d < n_mtp; ++d) fprintf(stderr, " d%d=%.0f%%", d, 100.0 * eng.spec_depth_acc[d] / rn);
                fprintf(stderr, "\n");
            } else {
                fprintf(stderr, "[rep %d] Prefill: %zu toks in %.2f ms (%.1f tok/s) | Decode: %d toks in %.2f ms -> %.2f tok/s (%.2f ms/tok)\n",
                        rep, prompt.size(), prefill_ms, (double)prompt.size() / (prefill_ms / 1000.0),
                        timed_toks, decode_ms, tok_s, decode_ms / timed_toks);
            }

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
