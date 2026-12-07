// ============================================================================
// Qwen4-35B-A3B Track E — Native Metal 4.0 NAX Vision Encoder (mmproj-F16.gguf)
//   Zero-dependency Apple Metal 4.0 implementation of Qwen4-VL's 27-layer ViT:
//   447M params, D=1152, H=16, HD=72, FF=4304, patch=16, 48x48 pos embed,
//   2D NeoX half-split Vision RoPE, 2x2 qwen3vl_merger -> D_llm=2048.
//   Uses Apple M5 Max Neural Accelerators (mpp::tensor_ops::matmul2d) directly
//   on FP16 weights + zero-SMEM bidirectional NAX FlashAttention!
// ============================================================================
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float VIS_LN_EPS = 1e-6f;
constant uint  VIS_D      = 1152;
constant uint  VIS_H      = 16;
constant uint  VIS_HD     = 72;

struct VisPatchParams {
    uint W_new;
    uint H_new;
    uint gw;
    uint gh;
};

struct VisGemmParams {
    uint N;
    uint M;
    uint K;
    uint mode; // 0: +bias -> f32 | 1: +bias+gelu_tanh -> f16 | 2: +bias+res -> f32 | 3: +bias -> f16 (QKV!)
};

struct VisRopeParams {
    uint  N;
    uint  gw;
    uint  gh;
    float inv_sqrt_hd; // 1 / sqrt(72) = 0.11785113f
};

struct VisAttnParams {
    uint N;
};

struct VisMergeParams {
    uint gw;
    uint gh;
    uint mw;
    uint mh;
};

static inline float gelu_tanh(float x) {
    // PyTorch nn.GELU(approximate='tanh') used by Qwen3-VL / Qwen4-VL
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    // Clamp to avoid tanh(inf) -> NaN under fast-math
    inner = clamp(inner, -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

// ============================================================================
// 1. Extract 16x16x3 RGB patches in GGML [c][dy][dx] order & normalize to [-1, 1]
//    Grid: (gh * gw, 1, 1), TG: (256, 1, 1) -> 1 TG per patch (768 elems)
// ============================================================================
kernel void vis_extract_patches_kernel(
        const device uint8_t*   rgb_u8    [[buffer(0)]], // [H_new, W_new, 3] RGB
        device half*            patches_h [[buffer(1)]], // [N, 768] half
        constant VisPatchParams& p        [[buffer(2)]],
        uint pid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint py = pid / p.gw;
    const uint px = pid % p.gw;
    if (py >= p.gh) return;
    device half* dst = patches_h + (ulong)pid * 768;
    for (uint i = tid; i < 768; i += 256) {
        uint c  = i >> 8;          // 0..2
        uint r  = i & 255u;
        uint dy = r >> 4;          // 0..15
        uint dx = r & 15u;         // 0..15
        uint y  = py * 16 + dy;
        uint x  = px * 16 + dx;
        float raw = float(rgb_u8[((ulong)y * p.W_new + x) * 3 + c]);
        dst[i] = half(raw * (2.0f / 255.0f) - 1.0f);
    }
}

// ============================================================================
// 2. Add Bilinear-Interpolated 48x48 Position Embedding (Qwen3-VL align_corners=True)
//    Grid: (N, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void vis_add_pos_embed_kernel(
        device float*           x_f32   [[buffer(0)]], // [N, 1152] in/out
        const device float*     pos_emb [[buffer(1)]], // [48*48, 1152] F32
        constant VisPatchParams& p      [[buffer(2)]],
        uint pid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint py = pid / p.gw;
    const uint px = pid % p.gw;
    if (py >= p.gh) return;

    const float sy = (p.gh > 1) ? (float(py) * 47.0f / float(p.gh - 1)) : 0.0f;
    const float sx = (p.gw > 1) ? (float(px) * 47.0f / float(p.gw - 1)) : 0.0f;
    const uint y0  = min(uint(floor(sy)), 47u);
    const uint y1  = min(y0 + 1u, 47u);
    const uint x0  = min(uint(floor(sx)), 47u);
    const uint x1  = min(x0 + 1u, 47u);
    const float wy1 = sy - float(y0), wy0 = 1.0f - wy1;
    const float wx1 = sx - float(x0), wx0 = 1.0f - wx1;

    const float w00 = wy0 * wx0;
    const float w01 = wy0 * wx1;
    const float w10 = wy1 * wx0;
    const float w11 = wy1 * wx1;

    const device float* p00 = pos_emb + (ulong)(y0 * 48 + x0) * VIS_D;
    const device float* p01 = pos_emb + (ulong)(y0 * 48 + x1) * VIS_D;
    const device float* p10 = pos_emb + (ulong)(y1 * 48 + x0) * VIS_D;
    const device float* p11 = pos_emb + (ulong)(y1 * 48 + x1) * VIS_D;
    device float* dst       = x_f32   + (ulong)pid * VIS_D;

    for (uint i = tid; i < VIS_D; i += 256) {
        dst[i] += w00 * p00[i] + w01 * p01[i] + w10 * p10[i] + w11 * p11[i];
    }
}

// ============================================================================
// 3. LayerNorm (D = 1152, eps = 1e-6) -> FP16 output ready for NAX GEMMs!
//    Grid: (N, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void vis_layernorm_f16_kernel(
        const device float* x_in  [[buffer(0)]], // [N, 1152]
        const device float* ln_w  [[buffer(1)]], // [1152]
        const device float* ln_b  [[buffer(2)]], // [1152]
        device half*        out_h [[buffer(3)]], // [N, 1152]
        constant uint&      N     [[buffer(4)]],
        uint pid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sid [[simdgroup_index_in_threadgroup]],
        uint lid [[thread_index_in_simdgroup]]) {
    if (pid >= N) return;
    threadgroup float s_buf[8];
    threadgroup float s_mean, s_inv;

    const device float* src = x_in  + (ulong)pid * VIS_D;
    device half*        dst = out_h + (ulong)pid * VIS_D;

    float v[5];
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 5; ++k) {
        uint idx = tid + k * 256;
        if (idx < VIS_D) {
            float x = src[idx];
            v[k] = x;
            sum += x;
        } else {
            v[k] = 0.0f;
        }
    }
    sum = simd_sum(sum);
    if (lid == 0) s_buf[sid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = s_buf[0]+s_buf[1]+s_buf[2]+s_buf[3]+s_buf[4]+s_buf[5]+s_buf[6]+s_buf[7];
        s_mean = tot * (1.0f / float(VIS_D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean;

    float vs = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 5; ++k) {
        uint idx = tid + k * 256;
        if (idx < VIS_D) {
            float d = v[k] - mean;
            v[k] = d;
            vs += d * d;
        }
    }
    vs = simd_sum(vs);
    if (lid == 0) s_buf[sid] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = s_buf[0]+s_buf[1]+s_buf[2]+s_buf[3]+s_buf[4]+s_buf[5]+s_buf[6]+s_buf[7];
        s_inv = rsqrt(tot * (1.0f / float(VIS_D)) + VIS_LN_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv;

    #pragma unroll
    for (uint k = 0; k < 5; ++k) {
        uint idx = tid + k * 256;
        if (idx < VIS_D) {
            dst[idx] = half(v[k] * inv * ln_w[idx] + ln_b[idx]);
        }
    }
}

// ============================================================================
// 4. Metal 4.0 NAX Direct-FP16 GEMM with Coalesced SMEM Epilogue!
//    Y[N, M] = X_h[N, K] @ W_h[M, K]^T (+ bias, gelu_tanh, residual, or f16)
//    Streams X_h and W_h straight into M5 Max NAX, stores cT -> sh_Y[BM_N, 64]
//    and writes 100% coalesced global memory!
//    Grid: ((M + 63)/64, (N + 63)/64, 1), TG: (128, 1, 1) (4 simdgroups)
// ============================================================================
template<int BM_N>
static inline void run_vis_gemm_nax(
        device half*        X_h,
        device half*        W_h,
        const device float* bias,
        const device float* res_in,
        device float*       Y_f32,
        device half*        Y_h,
        threadgroup float*  sh_Y,
        threadgroup float*  sh_B,
        constant VisGemmParams& p,
        uint m0, uint n0, uint n_rem, uint tid) {
    if (tid < 64) {
        sh_B[tid] = (m0 + tid < p.M) ? bias[m0 + tid] : 0.0f;
    }
    auto gX = tensor<device half, dextents<int, 2>, tensor_inline>(X_h, dextents<int, 2>(int(p.K), int(p.N)));
    auto gW = tensor<device half, dextents<int, 2>, tensor_inline>(W_h, dextents<int, 2>(int(p.K), int(p.M)));
    constexpr auto desc = matmul2d_descriptor(BM_N, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mX = gX.slice(0, int(n0));
    auto mW = gW.slice(0, int(m0));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, cT);

    auto tY = tensor<threadgroup float, extents<int, 64, BM_N>, tensor_inline>(sh_Y, extents<int, 64, BM_N>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads = 2 rows x 64 cols per wave -> 100% coalesced memory access!
    const uint c = tid & 63u;
    const uint col = m0 + c;
    if (col >= p.M) return;
    const float bval = sh_B[c];

    if (p.mode == 0) {
        for (uint r = (tid >> 6); r < n_rem; r += 2) {
            Y_f32[(ulong)(n0 + r) * p.M + col] = sh_Y[r * 64 + c] + bval;
        }
    } else if (p.mode == 1) {
        for (uint r = (tid >> 6); r < n_rem; r += 2) {
            Y_h[(ulong)(n0 + r) * p.M + col] = half(gelu_tanh(sh_Y[r * 64 + c] + bval));
        }
    } else if (p.mode == 2) {
        for (uint r = (tid >> 6); r < n_rem; r += 2) {
            ulong off = (ulong)(n0 + r) * p.M + col;
            Y_f32[off] = res_in[off] + sh_Y[r * 64 + c] + bval;
        }
    } else {
        for (uint r = (tid >> 6); r < n_rem; r += 2) {
            Y_h[(ulong)(n0 + r) * p.M + col] = half(sh_Y[r * 64 + c] + bval);
        }
    }
}

kernel void vis_gemm_f16_nax_kernel(
        device half*            X_h    [[buffer(0)]], // [N, K] half
        device half*            W_h    [[buffer(1)]], // [M, K] half
        const device float*     bias   [[buffer(2)]], // [M] float
        const device float*     res_in [[buffer(3)]], // [N, M] float (mode==2)
        device float*           Y_f32  [[buffer(4)]], // [N, M] float (mode 0 or 2)
        device half*            Y_h    [[buffer(5)]], // [N, M] half  (mode 1 or 3)
        constant VisGemmParams& p      [[buffer(6)]],
        uint2 tgp [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    const uint m0 = tgp.x * 64;
    const uint n0 = tgp.y * 64;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint n_rem = min(64u, p.N - n0);
    threadgroup float sh_Y[64 * 64]; // 16 KB
    threadgroup float sh_B[64];
    if (n_rem <= 16)      run_vis_gemm_nax<16>(X_h, W_h, bias, res_in, Y_f32, Y_h, sh_Y, sh_B, p, m0, n0, n_rem, tid);
    else if (n_rem <= 32) run_vis_gemm_nax<32>(X_h, W_h, bias, res_in, Y_f32, Y_h, sh_Y, sh_B, p, m0, n0, n_rem, tid);
    else                  run_vis_gemm_nax<64>(X_h, W_h, bias, res_in, Y_f32, Y_h, sh_Y, sh_B, p, m0, n0, n_rem, tid);
}

// ============================================================================
// 5. Qwen3-VL / Qwen4-VL 2D NeoX Half-Split Vision RoPE + Head-Major Pack!
//    Input:  QKV [N, 3456] FP32 = [Q(1152), K(1152), V(1152)] (lossless pre-RoPE!)
//    Output: Q_h, K_h, V_h [16, N, 72] half (Q pre-scaled by 1/sqrt(72)!)
//    Pair (d, d+36) for d=0..35: d<18 uses pos_h=py, d>=18 uses pos_w=px!
//    Grid: (16, N, 1), TG: (64, 1, 1) (lanes 0..35 active = 36 pairs!)
// ============================================================================
kernel void vis_qkv_rope_pack_kernel(
        const device float*    qkv_in [[buffer(0)]], // [N, 3456] FP32
        device half*           Q_h    [[buffer(1)]], // [16, N, 72] half
        device half*           K_h    [[buffer(2)]], // [16, N, 72] half
        device half*           V_h    [[buffer(3)]], // [16, N, 72] half
        constant VisRopeParams& p     [[buffer(4)]],
        uint2 tgp [[threadgroup_position_in_grid]], // x=h(0..15), y=pid(0..N-1)
        uint  tid [[thread_index_in_threadgroup]]) {
    const uint h   = tgp.x;
    const uint pid = tgp.y;
    if (h >= VIS_H || pid >= p.N || tid >= 36) return;

    const float pos_h = float(pid / p.gw);
    const float pos_w = float(pid % p.gw);
    const uint  k     = (tid < 18) ? tid : (tid - 18);
    const float inv_f = pow(10000.0f, -float(k * 2) * (1.0f / 36.0f));
    const float angle = ((tid < 18) ? pos_h : pos_w) * inv_f;
    const float cs = cos(angle);
    const float sn = sin(angle);

    const device float* row = qkv_in + (ulong)pid * 3456;
    const uint q_off = 0    + h * VIS_HD;
    const uint k_off = 1152 + h * VIS_HD;
    const uint v_off = 2304 + h * VIS_HD;

    const ulong dst_base = ((ulong)h * p.N + pid) * VIS_HD;

    float q0 = row[q_off + tid], q1 = row[q_off + tid + 36];
    Q_h[dst_base + tid]      = half((q0 * cs - q1 * sn) * p.inv_sqrt_hd);
    Q_h[dst_base + tid + 36] = half((q0 * sn + q1 * cs) * p.inv_sqrt_hd);

    float k0 = row[k_off + tid], k1 = row[k_off + tid + 36];
    K_h[dst_base + tid]      = half(k0 * cs - k1 * sn);
    K_h[dst_base + tid + 36] = half(k0 * sn + k1 * cs);

    V_h[dst_base + tid]      = half(row[v_off + tid]);
    V_h[dst_base + tid + 36] = half(row[v_off + tid + 36]);
}

// ============================================================================
// 6. Metal 4.0 NAX Bidirectional FlashAttention (BQ=64, BKV=64, HD=72)
//    Zero sh_Q / sh_K / sh_V SMEM! Uses 64x64x72 for Q@K^T and split 64+16
//    tiles for P@V (covering d=0..63 and d=64..71 with zero padding!).
//    Outputs O_h [N, 1152] half directly ready for attn_out NAX GEMM!
//    Grid: (16, (N + 63)/64, 1), TG: (128, 1, 1) (4 simdgroups)
// ============================================================================
kernel void vis_flash_attn_nax_kernel(
        device half*            Q_h [[buffer(0)]], // [16, N, 72] pre-scaled
        device half*            K_h [[buffer(1)]], // [16, N, 72]
        device half*            V_h [[buffer(2)]], // [16, N, 72]
        device half*            O_h [[buffer(3)]], // [N, 1152]
        constant VisAttnParams& p   [[buffer(4)]],
        uint2  tgp  [[threadgroup_position_in_grid]],
        uint   tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    const uint h  = tgp.x;
    const uint q0 = tgp.y * 64;
    if (h >= VIS_H || q0 >= p.N) return;
    const uint q_rem = min(64u, p.N - q0);

    threadgroup half  sh_SP[64 * 64]; // 8 KB!
    threadgroup float sh_m[64];
    threadgroup float sh_l[64];
    threadgroup float sh_alpha[64];

    if (tid < 64) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong h_off = (ulong)h * p.N * VIS_HD;
    auto gQ  = tensor<device half,      dextents<int, 2>,   tensor_inline>(Q_h + h_off, dextents<int, 2>(72, int(p.N)));
    auto gK  = tensor<device half,      dextents<int, 2>,   tensor_inline>(K_h + h_off, dextents<int, 2>(72, int(p.N)));
    auto gV  = tensor<device half,      dextents<int, 2>,   tensor_inline>(V_h + h_off, dextents<int, 2>(72, int(p.N)));
    auto tSP = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_SP, extents<int, 64, 64>());

    auto mQ = gQ.slice(0, int(q0));

    constexpr auto desc_qk  = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv0 = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv1 = matmul2d_descriptor(64, 16, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk,  execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv0, execution_simdgroups<4>> op_pv0;
    matmul2d<desc_pv1, execution_simdgroups<4>> op_pv1;

    auto mV0_init = gV.slice(0, 0);
    auto mV1_init = gV.slice(64, 0);
    auto oT0 = op_pv0.get_destination_cooperative_tensor<decltype(tSP), decltype(mV0_init), float>();
    auto oT1 = op_pv1.get_destination_cooperative_tensor<decltype(tSP), decltype(mV1_init), float>();
    #pragma unroll
    for (uint16_t i = 0; i < oT0.get_capacity(); ++i) if (oT0.is_valid_element(i)) oT0[i] = 0.0f;
    #pragma unroll
    for (uint16_t i = 0; i < oT1.get_capacity(); ++i) if (oT1.is_valid_element(i)) oT1[i] = 0.0f;

    for (uint k0 = 0; k0 < p.N; k0 += 64) {
        const uint k_rem = min(64u, p.N - k0);
        auto mK = gK.slice(0, int(k0));
        op_qk.run(mQ, mK, tSP);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint q = sg; q < 64; q += 4) {
            bool v0 = (q < q_rem) && (lane < k_rem);
            bool v1 = (q < q_rem) && ((lane + 32) < k_rem);
            float s0 = v0 ? float(sh_SP[q * 64 + lane])      : -1e30f;
            float s1 = v1 ? float(sh_SP[q * 64 + lane + 32]) : -1e30f;
            float rmax = simd_max(max(s0, s1));
            float m_old = sh_m[q];
            float m_new = max(m_old, rmax);
            float alpha = (m_old > -1e20f) ? exp(m_old - m_new) : 0.0f;
            float p0 = v0 ? exp(s0 - m_new) : 0.0f;
            float p1 = v1 ? exp(s1 - m_new) : 0.0f;
            float l_new = sh_l[q] * alpha + simd_sum(p0 + p1);
            if (lane == 0) {
                sh_m[q] = m_new;
                sh_l[q] = l_new;
                sh_alpha[q] = alpha;
            }
            sh_SP[q * 64 + lane]      = half(p0);
            sh_SP[q * 64 + lane + 32] = half(p1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < oT0.get_capacity(); ++i) {
            if (oT0.is_valid_element(i)) {
                auto idx = oT0.get_multidimensional_index(i);
                oT0[i] *= sh_alpha[uint(idx[1])];
            }
        }
        #pragma unroll
        for (uint16_t i = 0; i < oT1.get_capacity(); ++i) {
            if (oT1.is_valid_element(i)) {
                auto idx = oT1.get_multidimensional_index(i);
                oT1[i] *= sh_alpha[uint(idx[1])];
            }
        }

        auto mV0 = gV.slice(0,  int(k0));
        auto mV1 = gV.slice(64, int(k0));
        op_pv0.run(tSP, mV0, oT0);
        op_pv1.run(tSP, mV1, oT1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < oT0.get_capacity(); ++i) {
        if (oT0.is_valid_element(i)) {
            auto idx = oT0.get_multidimensional_index(i);
            uint d = uint(idx[0]);
            uint q = uint(idx[1]);
            if (q < q_rem && d < 64) {
                float inv_l = (sh_l[q] > 0.0f) ? (1.0f / sh_l[q]) : 0.0f;
                O_h[((ulong)(q0 + q) * VIS_H + h) * VIS_HD + d] = half(oT0[i] * inv_l);
            }
        }
    }
    #pragma unroll
    for (uint16_t i = 0; i < oT1.get_capacity(); ++i) {
        if (oT1.is_valid_element(i)) {
            auto idx = oT1.get_multidimensional_index(i);
            uint d = uint(idx[0]);
            uint q = uint(idx[1]);
            if (q < q_rem && d < 8) {
                float inv_l = (sh_l[q] > 0.0f) ? (1.0f / sh_l[q]) : 0.0f;
                O_h[((ulong)(q0 + q) * VIS_H + h) * VIS_HD + 64 + d] = half(oT1[i] * inv_l);
            }
        }
    }
}

// ============================================================================
// 7. 2x2 Spatial Merge (after v.post_ln -> x_h [N, 1152] half!)
//    Concatenates [(2*my+0,2*mx+0), (2*my+0,2*mx+1), (2*my+1,2*mx+0), (2*my+1,2*mx+1)]
//    into [mh*mw, 4608] half directly ready for mm.0 NAX GEMM!
//    Grid: (mh*mw, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void vis_spatial_merge_f16_kernel(
        const device half*     x_h   [[buffer(0)]], // [gh*gw, 1152] half (post_ln'd!)
        device half*           out_h [[buffer(1)]], // [mh*mw, 4608] half
        constant VisMergeParams& p   [[buffer(2)]],
        uint mid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint n_out = p.mh * p.mw;
    if (mid >= n_out) return;
    const uint my = mid / p.mw;
    const uint mx = mid % p.mw;

    const uint p00 = (2 * my + 0) * p.gw + (2 * mx + 0);
    const uint p01 = (2 * my + 0) * p.gw + (2 * mx + 1);
    const uint p10 = (2 * my + 1) * p.gw + (2 * mx + 0);
    const uint p11 = (2 * my + 1) * p.gw + (2 * mx + 1);

    const device half* s00 = x_h + (ulong)p00 * VIS_D;
    const device half* s01 = x_h + (ulong)p01 * VIS_D;
    const device half* s10 = x_h + (ulong)p10 * VIS_D;
    const device half* s11 = x_h + (ulong)p11 * VIS_D;
    device half* dst       = out_h + (ulong)mid * 4608;

    for (uint i = tid; i < VIS_D; i += 256) {
        dst[0 * VIS_D + i] = s00[i];
        dst[1 * VIS_D + i] = s01[i];
        dst[2 * VIS_D + i] = s10[i];
        dst[3 * VIS_D + i] = s11[i];
    }
}
