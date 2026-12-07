#pragma once

#include "gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace qwen4 {

// ---------------------------------------------------------------------------
// FP16 / BF16 conversion helpers (ARM64 native __fp16 where available)
// ---------------------------------------------------------------------------
static inline float fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__) || defined(__ARM_NEON)
    __fp16 v;
    std::memcpy(&v, &h, 2);
    return (float)v;
#else
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            out = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
#endif
}

static inline uint16_t fp32_to_fp16(float f) {
#if defined(__aarch64__) || defined(__ARM_NEON)
    __fp16 v = (__fp16)f;
    uint16_t h;
    std::memcpy(&h, &v, 2);
    return h;
#else
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7C00u;
    return sign | (uint16_t)(exp << 10) | (uint16_t)(mant >> 13);
#endif
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---------------------------------------------------------------------------
// GGML Block Definitions (packed, matching ggml-common.h byte-for-byte)
// ---------------------------------------------------------------------------
static constexpr int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

#pragma pack(push, 1)
struct block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(block_q8_0) == 34);

struct block_iq4_nl {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(block_iq4_nl) == 18);

struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q4_K) == 144);

struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q5_K) == 176);

struct block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210);
#pragma pack(pop)

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

// ---------------------------------------------------------------------------
// Exact GGML row dequantizer (handles all 8 types used in Qwen4-35B-A3B)
// ---------------------------------------------------------------------------
static inline void dequantize_row(const void* src, uint32_t type, float* dst, int64_t k) {
    switch (type) {
        case GGML_TYPE_F32: {
            std::memcpy(dst, src, (size_t)k * sizeof(float));
            return;
        }
        case GGML_TYPE_F16: {
            const uint16_t* s = (const uint16_t*)src;
            for (int64_t i = 0; i < k; ++i) dst[i] = fp16_to_fp32(s[i]);
            return;
        }
        case GGML_TYPE_BF16: {
            const uint16_t* s = (const uint16_t*)src;
            for (int64_t i = 0; i < k; ++i) dst[i] = bf16_to_fp32(s[i]);
            return;
        }
        case GGML_TYPE_Q8_0: {
            const block_q8_0* b = (const block_q8_0*)src;
            const int64_t nb = k / 32;
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < 32; ++j) dst[i * 32 + j] = d * (float)b[i].qs[j];
            }
            return;
        }
        case GGML_TYPE_IQ4_NL: {
            const block_iq4_nl* b = (const block_iq4_nl*)src;
            const int64_t nb = k / 32;
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                const uint8_t* qs = b[i].qs;
                float* out = dst + i * 32;
                for (int j = 0; j < 16; ++j) {
                    out[j]      = d * (float)kvalues_iq4nl[qs[j] & 0xF];
                    out[j + 16] = d * (float)kvalues_iq4nl[qs[j] >> 4];
                }
            }
            return;
        }
        case GGML_TYPE_Q4_K: {
            const block_q4_K* x = (const block_q4_K*)src;
            const int64_t nb = k / 256;
            float* y = dst;
            for (int64_t i = 0; i < nb; ++i) {
                const uint8_t* q = x[i].qs;
                const float d   = fp16_to_fp32(x[i].d);
                const float min = fp16_to_fp32(x[i].dmin);
                int is = 0;
                uint8_t sc, m;
                for (int j = 0; j < 256; j += 64) {
                    get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4)  - m2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case GGML_TYPE_Q5_K: {
            const block_q5_K* x = (const block_q5_K*)src;
            const int64_t nb = k / 256;
            float* y = dst;
            for (int64_t i = 0; i < nb; ++i) {
                const uint8_t* ql = x[i].qs;
                const uint8_t* qh = x[i].qh;
                const float d   = fp16_to_fp32(x[i].d);
                const float min = fp16_to_fp32(x[i].dmin);
                int is = 0;
                uint8_t sc, m;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; ++l)
                        *y++ = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l)
                        *y++ = d2 * (float)((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }
        case GGML_TYPE_Q6_K: {
            const block_q6_K* x = (const block_q6_K*)src;
            const int64_t nb = k / 256;
            float* y = dst;
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(x[i].d);
                const uint8_t* ql = x[i].ql;
                const uint8_t* qh = x[i].qh;
                const int8_t*  sc = x[i].scales;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                        y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                        y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                        y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        default:
            throw std::runtime_error("Unsupported GGMLType in dequantize_row: " + std::to_string(type));
    }
}

// ---------------------------------------------------------------------------
// Packed Weight Formats for Apple M5 Max Metal 4
// ---------------------------------------------------------------------------
// Q8A (gs=32):
//   q_bytes: [N_rows, K_cols] int8_t   (32B per group)
//   s_bytes: [N_rows, K_cols/32] fp16  (2B per group)
//   Total:   1.0625 B/elem. Bit-exact for Q8_0 source tensors!
//
// Q4A (gs=32, symmetric signed [-8..7] stored as unsigned nibble q + 8):
//   q_bytes: [N_rows, K_cols/2] uint8_t (16B = 1 uint4 per 32-elem group!)
//            Within each 32-elem group (16 bytes):
//              byte b (0..15) holds low nibble = elem[2*b], high nibble = elem[2*b+1]
//   s_bytes: [N_rows, K_cols/32] fp16   (2B per group)
//   Total:   0.5625 B/elem (128B coalesced across 8 threads!).
// ---------------------------------------------------------------------------
enum PackFormat : uint32_t {
    PACK_Q8A     = 0,
    PACK_Q4A     = 1,
    PACK_WHT_LM2 = 2, // WHT32 + 2-bit Gaussian Lloyd-Max (8B q + 2B half scale = 0.3125 B/elem, -50% vs Q4_1!)
    PACK_WHT_LM3 = 3, // WHT32 + 3-bit Gaussian Lloyd-Max (12B q + 2B half scale = 0.4375 B/elem, -30% vs Q4_1!)
};

static constexpr float LM2_CB[4]  = { -1.5104f, -0.4528f, 0.4528f, 1.5104f };
static constexpr float LM3_MAG[4] = {  0.2451f,  0.7560f, 1.3439f, 2.1519f };

static inline void wht32_cpu(float* x) {
    for (int step = 1; step < 32; step <<= 1) {
        for (int i = 0; i < 32; i += step * 2) {
            for (int j = 0; j < step; ++j) {
                float a = x[i + j], b = x[i + j + step];
                x[i + j]        = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
    const float inv = 0.17677669529663688f; // 1 / sqrt(32)
    for (int i = 0; i < 32; ++i) x[i] *= inv;
}

static inline void quantize_row_wht_lm2(const float* src, uint8_t* q_dst, uint16_t* s_dst, int64_t k) {
    const int64_t ng = k / 32;
    float x[32];
    uint8_t idx[32];
    for (int64_t g = 0; g < ng; ++g) {
        std::memcpy(x, src + g * 32, 32 * sizeof(float));
        wht32_cpu(x);
        float sum2 = 0.0f;
        for (int i = 0; i < 32; ++i) sum2 += x[i] * x[i];
        float sig = std::sqrt(sum2 * (1.0f / 32.0f));
        if (sig < 1e-12f) {
            s_dst[g] = 0;
            std::memset(q_dst + g * 8, 0, 8);
            continue;
        }
        for (int it = 0; it < 3; ++it) {
            float th = 0.9816f * sig;
            float num = 0.0f, den = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = x[i];
                uint8_t c = (v >= 0.0f) ? ((v >= th) ? 3u : 2u) : ((-v >= th) ? 0u : 1u);
                idx[i] = c;
                float cv = LM2_CB[c];
                num += v * cv;
                den += cv * cv;
            }
            if (den > 1e-12f) sig = num / den;
        }
        s_dst[g] = fp32_to_fp16(sig);
        uint8_t* q = q_dst + g * 8;
        for (int h = 0; h < 2; ++h) {
            const uint8_t* id = idx + h * 16;
            uint8_t* qw = q + h * 4;
            for (int b = 0; b < 4; ++b) {
                qw[b] = (uint8_t)((id[b] & 3u) | ((id[4 + b] & 3u) << 2) |
                                  ((id[8 + b] & 3u) << 4) | ((id[12 + b] & 3u) << 6));
            }
        }
    }
}

static inline void quantize_row_wht_lm3(const float* src, uint8_t* q_dst, uint16_t* s_dst, int64_t k) {
    const int64_t ng = k / 32;
    float x[32];
    uint8_t mag[32];
    uint32_t sgn_bits = 0;
    for (int64_t g = 0; g < ng; ++g) {
        std::memcpy(x, src + g * 32, 32 * sizeof(float));
        wht32_cpu(x);
        float sum2 = 0.0f;
        for (int i = 0; i < 32; ++i) sum2 += x[i] * x[i];
        float sig = std::sqrt(sum2 * (1.0f / 32.0f));
        if (sig < 1e-12f) {
            s_dst[g] = 0;
            std::memset(q_dst + g * 12, 0, 12);
            continue;
        }
        for (int it = 0; it < 3; ++it) {
            float t01 = 0.50055f * sig, t12 = 1.04995f * sig, t23 = 1.74790f * sig;
            float num = 0.0f, den = 0.0f;
            sgn_bits = 0u;
            for (int i = 0; i < 32; ++i) {
                float v = x[i];
                float av = std::fabs(v);
                uint8_t m = (av < t12) ? ((av < t01) ? 0u : 1u) : ((av < t23) ? 2u : 3u);
                mag[i] = m;
                if (v < 0.0f) sgn_bits |= (1u << i);
                float cv = (v < 0.0f) ? -LM3_MAG[m] : LM3_MAG[m];
                num += v * cv;
                den += cv * cv;
            }
            if (den > 1e-12f) sig = num / den;
        }
        s_dst[g] = fp32_to_fp16(sig);
        uint8_t* q = q_dst + g * 12;
        for (int h = 0; h < 2; ++h) {
            const uint8_t* id = mag + h * 16;
            uint8_t* qw = q + h * 4;
            for (int b = 0; b < 4; ++b) {
                qw[b] = (uint8_t)((id[b] & 3u) | ((id[4 + b] & 3u) << 2) |
                                  ((id[8 + b] & 3u) << 4) | ((id[12 + b] & 3u) << 6));
            }
        }
        std::memcpy(q + 8, &sgn_bits, 4);
    }
}

static inline void quantize_row_q8a(const float* src, int8_t* q_dst, uint16_t* s_dst, int64_t k) {
    const int64_t ng = k / 32;
    for (int64_t g = 0; g < ng; ++g) {
        const float* x = src + g * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(x[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        s_dst[g] = fp32_to_fp16(d);
        int8_t* q = q_dst + g * 32;
        for (int j = 0; j < 32; ++j) {
            int v = (int)std::lrintf(x[j] * id);
            if (v < -127) v = -127;
            if (v >  127) v =  127;
            q[j] = (int8_t)v;
        }
    }
}

// Fast lossless repack for Q8_0 -> Q8A (zero re-quantization!)
static inline void repack_row_q8_0_to_q8a(const block_q8_0* b, int8_t* q_dst, uint16_t* s_dst, int64_t k) {
    const int64_t ng = k / 32;
    for (int64_t g = 0; g < ng; ++g) {
        s_dst[g] = b[g].d;
        std::memcpy(q_dst + g * 32, b[g].qs, 32);
    }
}

// Affine Q4_1 (gs=32): w = q * scale + min, q in [0..15], sm = {fp16(scale), fp16(min)}.
// 2x lower quantization MSE than symmetric 15-level Q4A!
// Packing: 4 words of 8 weights -> low nibbles [0..3], high nibbles [4..7] (zero-shift uchar4 unpack).
static inline void quantize_row_q4a(const float* src, uint8_t* q_dst, uint16_t* sm_dst, int64_t k) {
    const int64_t ng = k / 32;
    for (int64_t g = 0; g < ng; ++g) {
        const float* x = src + g * 32;
        float vmin = x[0], vmax = x[0];
        for (int j = 1; j < 32; ++j) {
            if (x[j] < vmin) vmin = x[j];
            if (x[j] > vmax) vmax = x[j];
        }
        float d = (vmax - vmin) / 15.0f;
        float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        sm_dst[g * 2 + 0] = fp32_to_fp16(d);
        sm_dst[g * 2 + 1] = fp32_to_fp16(vmin);
        uint8_t* q = q_dst + g * 16;
        for (int w = 0; w < 4; ++w) {
            const float* xw = x + w * 8;
            uint8_t* qw = q + w * 4;
            for (int b = 0; b < 4; ++b) {
                int v0 = (int)std::lrintf((xw[b + 0] - vmin) * id);
                int v1 = (int)std::lrintf((xw[b + 4] - vmin) * id);
                v0 = std::max(0, std::min(15, v0));
                v1 = std::max(0, std::min(15, v1));
                qw[b] = (uint8_t)((v0 & 0xF) | ((v1 & 0xF) << 4));
            }
        }
    }
}

// Helper: dequantize an entire small tensor to FP16 (e.g. MoE routers -> 2x less DRAM!)
static inline std::vector<uint16_t> dequantize_tensor_f16(const GGUFTensorInfo& t, const void* src_data) {
    const int64_t K = (int64_t)t.ne[0];
    int64_t N_rows = 1;
    for (uint32_t d = 1; d < t.n_dims; ++d) N_rows *= (int64_t)t.ne[d];
    std::vector<uint16_t> out((size_t)(N_rows * K));
    std::vector<float> tmp((size_t)K);
    const size_t bs = ggml_type_block_size(t.type);
    const size_t tb = ggml_type_byte_size(t.type);
    const size_t src_row_bytes = ((size_t)K / bs) * tb;
    const uint8_t* src = (const uint8_t*)src_data;
    for (int64_t r = 0; r < N_rows; ++r) {
        dequantize_row(src + (size_t)r * src_row_bytes, t.type, tmp.data(), K);
        uint16_t* dst = out.data() + (size_t)r * K;
        for (int64_t i = 0; i < K; ++i) dst[i] = fp32_to_fp16(tmp[i]);
    }
    return out;
}

// Repack hc_*_up.weight [256, 8192] (stored as [4, 2048, 256]) into stream-interleaved
// [2048, 4, 256] so all 4 streams for output dim j sit contiguous in one cache line!
static inline void repack_hc_up_interleaved_mt(
        const GGUFTensorInfo& t,
        const void* src_data,
        PackFormat fmt,
        uint8_t* q_out,
        uint16_t* s_out) {
    const int64_t K = 256;
    const int64_t D = 2048;
    const size_t bs = ggml_type_block_size(t.type);
    const size_t tb = ggml_type_byte_size(t.type);
    const size_t src_row_bytes = ((size_t)K / bs) * tb;
    const size_t q_row_bytes = (fmt == PACK_Q8A) ? (size_t)K : (size_t)(K / 2);
    const size_t s_row_elems = (fmt == PACK_Q8A) ? (size_t)(K / 32) : (size_t)(2 * (K / 32));
    const uint8_t* src_base = (const uint8_t*)src_data;

    std::vector<float> tmp((size_t)K);
    for (int64_t j = 0; j < D; ++j) {
        for (int64_t c = 0; c < 4; ++c) {
            int64_t src_r = c * D + j;
            int64_t dst_r = j * 4 + c;
            const void* src_row = src_base + (size_t)src_r * src_row_bytes;
            uint8_t* q_row = q_out + (size_t)dst_r * q_row_bytes;
            uint16_t* s_row = s_out + (size_t)dst_r * s_row_elems;
            if (fmt == PACK_Q8A && t.type == GGML_TYPE_Q8_0) {
                repack_row_q8_0_to_q8a((const block_q8_0*)src_row, (int8_t*)q_row, s_row, K);
            } else {
                dequantize_row(src_row, t.type, tmp.data(), K);
                if (fmt == PACK_Q8A) quantize_row_q8a(tmp.data(), (int8_t*)q_row, s_row, K);
                else                 quantize_row_q4a(tmp.data(), q_row, s_row, K);
            }
        }
    }
}

// Multi-threaded repack of an entire GGUF tensor [K, N_rows...] into Q8A or Q4A.
// q_out and s_out must be pre-allocated with:
//   Q8A: q_out size = N_rows * K,     s_out size = N_rows * (K/32) uint16_t
//   Q4A: q_out size = N_rows * (K/2), s_out size = N_rows * (K/32) uint16_t
static inline void repack_tensor_mt(
        const GGUFTensorInfo& t,
        const void* src_data,
        PackFormat fmt,
        uint8_t* q_out,
        uint16_t* s_out,
        int n_threads = 0) {
    const int64_t K = (int64_t)t.ne[0];
    int64_t N_rows = 1;
    for (uint32_t d = 1; d < t.n_dims; ++d) N_rows *= (int64_t)t.ne[d];

    const size_t bs = ggml_type_block_size(t.type);
    const size_t tb = ggml_type_byte_size(t.type);
    const size_t src_row_bytes = ((size_t)K / bs) * tb;
    const size_t q_row_bytes =
        (fmt == PACK_Q8A)     ? (size_t)K :
        (fmt == PACK_Q4A)     ? (size_t)(K / 2) :
        (fmt == PACK_WHT_LM2) ? (size_t)(K / 4) :
                                (size_t)((K / 32) * 12);
    const size_t s_row_elems =
        (fmt == PACK_Q4A) ? (size_t)(2 * (K / 32)) : (size_t)(K / 32);
    const uint8_t* src_base = (const uint8_t*)src_data;

    if (n_threads <= 0) {
        n_threads = std::max(1, (int)std::thread::hardware_concurrency());
    }
    if (N_rows < 256) n_threads = 1;
    n_threads = std::min(n_threads, (int)N_rows);

    auto worker = [&](int tid) {
        int64_t r0 = (N_rows * tid) / n_threads;
        int64_t r1 = (N_rows * (tid + 1)) / n_threads;
        std::vector<float> tmp((size_t)K);
        for (int64_t r = r0; r < r1; ++r) {
            const void* src_row = src_base + (size_t)r * src_row_bytes;
            uint8_t* q_row = q_out + (size_t)r * q_row_bytes;
            uint16_t* s_row = s_out + (size_t)r * s_row_elems;
            if (fmt == PACK_Q8A && t.type == GGML_TYPE_Q8_0) {
                repack_row_q8_0_to_q8a((const block_q8_0*)src_row, (int8_t*)q_row, s_row, K);
            } else {
                dequantize_row(src_row, t.type, tmp.data(), K);
                if (fmt == PACK_Q8A) {
                    quantize_row_q8a(tmp.data(), (int8_t*)q_row, s_row, K);
                } else if (fmt == PACK_Q4A) {
                    quantize_row_q4a(tmp.data(), q_row, s_row, K);
                } else if (fmt == PACK_WHT_LM2) {
                    quantize_row_wht_lm2(tmp.data(), q_row, s_row, K);
                } else {
                    quantize_row_wht_lm3(tmp.data(), q_row, s_row, K);
                }
            }
        }
    };

    if (n_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        for (int i = 0; i < n_threads; ++i) threads.emplace_back(worker, i);
        for (auto& th : threads) th.join();
    }
}

// Pack 1-bit sign matrix [N_rows, K] (K multiple of 32) + fp16 mean(|w|) per row.
// Bit (j & 31) of word (j >> 5) is 1 if w[j] >= 0 else 0.
// Total size for 248,320 x 2048: 63.57 MB bits + 0.50 MB scales = 64.07 MB!
static inline void repack_tensor_1bit_mt(
        const GGUFTensorInfo& t,
        const void* src_data,
        uint32_t* bits_out,
        uint16_t* row_scale_out,
        int n_threads = 0) {
    const int64_t K = (int64_t)t.ne[0];
    int64_t N_rows = 1;
    for (uint32_t d = 1; d < t.n_dims; ++d) N_rows *= (int64_t)t.ne[d];
    const int64_t n_words = K / 32;

    const size_t bs = ggml_type_block_size(t.type);
    const size_t tb = ggml_type_byte_size(t.type);
    const size_t src_row_bytes = ((size_t)K / bs) * tb;
    const uint8_t* src_base = (const uint8_t*)src_data;

    if (n_threads <= 0) n_threads = std::max(1, (int)std::thread::hardware_concurrency());
    n_threads = std::min(n_threads, (int)N_rows);

    auto worker = [&](int tid) {
        int64_t r0 = (N_rows * tid) / n_threads;
        int64_t r1 = (N_rows * (tid + 1)) / n_threads;
        std::vector<float> tmp((size_t)K);
        for (int64_t r = r0; r < r1; ++r) {
            dequantize_row(src_base + (size_t)r * src_row_bytes, t.type, tmp.data(), K);
            float sum_abs = 0.0f;
            uint32_t* dst = bits_out + (size_t)r * n_words;
            for (int64_t w = 0; w < n_words; ++w) {
                uint32_t bits = 0u;
                const float* x = tmp.data() + w * 32;
                for (int b = 0; b < 32; ++b) {
                    sum_abs += std::fabs(x[b]);
                    if (x[b] >= 0.0f) bits |= (1u << b);
                }
                dst[w] = bits;
            }
            row_scale_out[r] = fp32_to_fp16(sum_abs / (float)K);
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (int i = 0; i < n_threads; ++i) threads.emplace_back(worker, i);
    for (auto& th : threads) th.join();
}

// Helper: dequantize an entire small tensor (1D/2D norms, routers, conv weights) to F32
static inline std::vector<float> dequantize_tensor_f32(const GGUFTensorInfo& t, const void* src_data) {
    const int64_t K = (int64_t)t.ne[0];
    int64_t N_rows = 1;
    for (uint32_t d = 1; d < t.n_dims; ++d) N_rows *= (int64_t)t.ne[d];
    std::vector<float> out((size_t)(N_rows * K));
    const size_t bs = ggml_type_block_size(t.type);
    const size_t tb = ggml_type_byte_size(t.type);
    const size_t src_row_bytes = ((size_t)K / bs) * tb;
    const uint8_t* src = (const uint8_t*)src_data;
    for (int64_t r = 0; r < N_rows; ++r) {
        dequantize_row(src + (size_t)r * src_row_bytes, t.type, out.data() + (size_t)r * K, K);
    }
    return out;
}

} // namespace qwen4
