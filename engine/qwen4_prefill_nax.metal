// ============================================================================
// Qwen4-35B-A3B Track D — Metal 4.0 Neural Accelerator (NAX) Cold Prefill!
//   Compiled with MTLLanguageVersion4_0 using mpp::tensor_ops::matmul2d (NAX)!
//   Handles chunks up to PF_MAX_B = 256 tokens with full 3D mRoPE support
//   (shared with Track E Multimodal Vision!).
// ============================================================================
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float PF_RMS_EPS = 1e-6f;
constant uint  PF_MAX_B   = 2048;

static inline float pf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float pf_silu(float x)    { return x / (1.0f + exp(-x)); }
static inline float pf_softplus(float x){ return (x > 20.0f) ? x : log(1.0f + exp(x)); }

struct PFGemmParams {
    uint M;
    uint K;
    uint B;
};

struct PFMoeGroup {
    uint     n_tiles;
    uint     exp_off[257];
    uint     exp_cnt[256];
    uint16_t tile_eid[1024];
    uint16_t tile_off[1024];
    uint16_t tile_cnt[1024];
    uint16_t pair_tok[16384];
    uint16_t tok_slot_pos[16384];
};

struct PFQSAParams {
    uint pos0;
    uint max_seq;
    uint B;
};

// ============================================================================
// 1. Vectorized FP32 -> FP16 cast & Init Res HC
// ============================================================================
kernel void pf_f32_to_f16_kernel(
        const device float4* src [[buffer(0)]],
        device half4*        dst [[buffer(1)]],
        constant uint&       n4  [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid < n4) dst[gid] = half4(src[gid]);
}

kernel void pf_init_res_hc_kernel(
        const device float* tok_emb [[buffer(0)]],
        device float*       res_hc  [[buffer(1)]],
        constant uint&      B       [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, b = gid.y;
    if (i < 2048 && b < B) {
        float v = tok_emb[(ulong)b * 2048 + i];
        device float* dst = res_hc + (ulong)b * 8192;
        dst[0 * 2048 + i] = v;
        dst[1 * 2048 + i] = v;
        dst[2 * 2048 + i] = v;
        dst[3 * 2048 + i] = v;
    }
}

// ============================================================================
// 2. Metal 4.0 NAX Affine Q4_1 Dense GEMM (Adaptive 16 / 32 / 64 x 64 x 64)
//    Grid: ((M + 63)/64, (B + 63)/64, 1), TG: 128 threads (4 simdgroups)
// ============================================================================
static inline void unpack_q4_1_32_h(uint4 q, half2 sm, threadgroup half* dst) {
    half sc = sm.x, mn = sm.y;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint v = q[w];
        *(threadgroup half4*)(dst + w * 8 + 0) = fma(half4(as_type<uchar4>(v & 0x0F0F0F0Fu)), sc, mn);
        *(threadgroup half4*)(dst + w * 8 + 4) = fma(half4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)), sc, mn);
    }
}

template<int BM_N>
static inline void run_pf_gemm_q4a_nax(
        const device uint4* W_q,
        const device half2* W_s,
        device half*        X_h,
        device float*       Y,
        threadgroup half*   sh_W,
        uint M, uint B, uint K, uint m0, uint b0, uint tid) {
    const uint ng  = K >> 5;
    const uint w_r = tid >> 1; // 0..63
    const uint w_c = tid & 1u; // 0..1 (2 groups of 32 = 64 K)
    const uint rr  = min(m0 + w_r, M - 1);

    auto gX = tensor<device half, dextents<int, 2>, tensor_inline>(X_h, dextents<int, 2>(int(K), int(B)));
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_W, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_N, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mX0 = gX.slice(0, int(b0));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint ig0 = 0; ig0 < ng; ig0 += 2) {
        ulong idx = (ulong)rr * ng + ig0 + w_c;
        unpack_q4_1_32_h(W_q[idx], W_s[idx], sh_W + w_r * 64 + w_c * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mX = gX.slice(int(ig0 * 32), int(b0));
        op.run(mX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto gY = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(int(M), int(B)));
    auto mY = gY.slice(int(m0), int(b0));
    cT.store(mY);
}

kernel void pf_gemm_q4a_nax_kernel(
        const device uint4* W_q [[buffer(0)]],
        const device half2* W_s [[buffer(1)]],
        device half*        X_h [[buffer(2)]],
        device float*       Y   [[buffer(3)]],
        constant PFGemmParams& P [[buffer(4)]],
        uint3 tgp [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    const uint m0 = tgp.x * 64;
    const uint b0 = tgp.y * 64;
    if (m0 >= P.M || b0 >= P.B) return;
    const uint b_rem = min(64u, P.B - b0);
    threadgroup half sh_W[64 * 64]; // 8 KB

    if (b_rem <= 16) {
        run_pf_gemm_q4a_nax<16>(W_q, W_s, X_h, Y, sh_W, P.M, P.B, P.K, m0, b0, tid);
    } else if (b_rem <= 32) {
        run_pf_gemm_q4a_nax<32>(W_q, W_s, X_h, Y, sh_W, P.M, P.B, P.K, m0, b0, tid);
    } else {
        run_pf_gemm_q4a_nax<64>(W_q, W_s, X_h, Y, sh_W, P.M, P.B, P.K, m0, b0, tid);
    }
}

// Metal 4.0 NAX Lossless Q8A Dense GEMM (for UD-Q4_K_XL non-MoE Q8_0/BF16 layers!)
static inline void unpack_q8a_32_h(const device char4* q, half sc, threadgroup half* dst) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        *(threadgroup half4*)(dst + i * 4) = half4(q[i]) * sc;
    }
}

template<int BM_N>
static inline void run_pf_gemm_q8a_nax(
        const device char4* W_q,
        const device half*  W_s,
        device half*        X_h,
        device float*       Y,
        threadgroup half*   sh_W,
        uint M, uint B, uint K, uint m0, uint b0, uint tid) {
    const uint ng  = K >> 5;
    const uint w_r = tid >> 1; // 0..63
    const uint w_c = tid & 1u; // 0..1 (2 groups of 32 = 64 K)
    const uint rr  = min(m0 + w_r, M - 1);

    auto gX = tensor<device half, dextents<int, 2>, tensor_inline>(X_h, dextents<int, 2>(int(K), int(B)));
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_W, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_N, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mX0 = gX.slice(0, int(b0));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint ig0 = 0; ig0 < ng; ig0 += 2) {
        ulong idx = (ulong)rr * ng + ig0 + w_c;
        unpack_q8a_32_h(W_q + idx * 8, W_s[idx], sh_W + w_r * 64 + w_c * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mX = gX.slice(int(ig0 * 32), int(b0));
        op.run(mX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto gY = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(int(M), int(B)));
    auto mY = gY.slice(int(m0), int(b0));
    cT.store(mY);
}

kernel void pf_gemm_q8a_nax_kernel(
        const device char4* W_q [[buffer(0)]],
        const device half*  W_s [[buffer(1)]],
        device half*        X_h [[buffer(2)]],
        device float*       Y   [[buffer(3)]],
        constant PFGemmParams& P [[buffer(4)]],
        uint3 tgp [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    const uint m0 = tgp.x * 64;
    const uint b0 = tgp.y * 64;
    if (m0 >= P.M || b0 >= P.B) return;
    const uint b_rem = min(64u, P.B - b0);
    threadgroup half sh_W[64 * 64];

    if (b_rem <= 16) {
        run_pf_gemm_q8a_nax<16>(W_q, W_s, X_h, Y, sh_W, P.M, P.B, P.K, m0, b0, tid);
    } else if (b_rem <= 32) {
        run_pf_gemm_q8a_nax<32>(W_q, W_s, X_h, Y, sh_W, P.M, P.B, P.K, m0, b0, tid);
    } else {
        run_pf_gemm_q8a_nax<64>(W_q, W_s, X_h, Y, sh_W, P.M, P.B, P.K, m0, b0, tid);
    }
}

// FP16 NAX GEMM for MoE Router [256, 2048] + Shared Gate [1, 2048] -> logits[B, 257]
template<int BM_N>
static inline void run_pf_router_f16_nax(
        device half*       W_router,
        device half*       X_h,
        device float*      logits,
        uint B, uint m0, uint b0) {
    auto gX = tensor<device half, dextents<int, 2>, tensor_inline>(X_h, dextents<int, 2>(2048, int(B)));
    auto gW = tensor<device half, dextents<int, 2>, tensor_inline>(W_router, dextents<int, 2>(2048, 256));
    constexpr auto desc = matmul2d_descriptor(BM_N, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mX0 = gX.slice(0, int(b0));
    auto mW0 = gW.slice(0, int(m0));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    for (uint k0 = 0; k0 < 2048; k0 += 64) {
        auto mX = gX.slice(int(k0), int(b0));
        auto mW = gW.slice(int(k0), int(m0));
        op.run(mX, mW, cT);
    }
    auto gY = tensor<device float, dextents<int, 2>, tensor_inline>(logits, dextents<int, 2>(257, int(B)));
    auto mY = gY.slice(int(m0), int(b0));
    cT.store(mY);
}

kernel void pf_moe_router_f16_nax_kernel(
        device half*        W_router [[buffer(0)]],
        const device half4* W_shgate [[buffer(1)]],
        device half*        X_h      [[buffer(2)]],
        device float*       logits   [[buffer(3)]],
        constant uint&      B        [[buffer(4)]],
        uint3 tgp [[threadgroup_position_in_grid]],
        uint  sid [[simdgroup_index_in_threadgroup]],
        uint  lid [[thread_index_in_simdgroup]]) {
    // tgp.x in 0..3 -> 4 tiles of 64 router cols = 256; tgp.x == 4 -> shared gate col 256!
    const uint b0 = tgp.y * 64;
    if (b0 >= B) return;
    if (tgp.x == 4) {
        for (uint b = b0 + sid; b < min(B, b0 + 64u); b += 4) {
            const device half4* xb = (const device half4*)(X_h + (ulong)b * 2048);
            float acc = 0.0f;
            for (uint i = lid; i < 512; i += 32) acc += dot(float4(W_shgate[i]), float4(xb[i]));
            acc = simd_sum(acc);
            if (lid == 0) logits[(ulong)b * 257 + 256] = acc;
        }
        return;
    }
    const uint m0 = tgp.x * 64;
    const uint b_rem = min(64u, B - b0);
    if (b_rem <= 16)      run_pf_router_f16_nax<16>(W_router, X_h, logits, B, m0, b0);
    else if (b_rem <= 32) run_pf_router_f16_nax<32>(W_router, X_h, logits, B, m0, b0);
    else                  run_pf_router_f16_nax<64>(W_router, X_h, logits, B, m0, b0);
}

// ============================================================================
// 3. Hyper-Connections Prefill Helpers (RMSNorm+F16, Down-Post, Up-Apply, Combine)
// ============================================================================
kernel void pf_hc_rms_norm_f16_kernel(
        const device float* res_hc [[buffer(0)]],
        const device float* w_norm [[buffer(1)]],
        device float*       xn_out [[buffer(2)]],
        device half*        xn_h   [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sid  [[simdgroup_index_in_threadgroup]],
        uint  lid  [[thread_index_in_simdgroup]]) {
    threadgroup float s_sum[8];
    threadgroup float s_inv;
    uint c = tgid.x, b = tgid.y;
    const device float* x = res_hc + (ulong)b * 8192 + c * 2048;
    const device float* w = w_norm + c * 2048;
    device float*       y = xn_out + (ulong)b * 8192 + c * 2048;
    device half*       yh = xn_h   + (ulong)b * 8192 + c * 2048;

    float ps = 0.0f;
    for (uint i = tid; i < 2048; i += 256) { float v = x[i]; ps += v * v; }
    ps = simd_sum(ps);
    if (lid == 0) s_sum[sid] = ps;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7];
        s_inv = rsqrt(tot * (1.0f / 2048.0f) + PF_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv;
    for (uint i = tid; i < 2048; i += 256) {
        float val = x[i] * inv * w[i];
        y[i]  = val;
        yh[i] = half(val);
    }
}

// Grid: (2, B, 1), TG: 256 threads -> scales lo_inj by 0.25, applies silu on 0..255, writes lo_h[B, 256]
kernel void pf_hc_down_post_kernel(
        device float* lo_inj [[buffer(0)]], // [B, n_down] (260 or 256)
        device half*  lo_h   [[buffer(1)]], // [B, 256]
        constant uint& n_down [[buffer(2)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]) {
    uint row = tgid.x * 256 + tid;
    uint b   = tgid.y;
    if (row >= n_down) return;
    ulong idx = (ulong)b * n_down + row;
    float v = lo_inj[idx] * 0.25f;
    if (row < 256) {
        v = pf_silu(v);
        lo_h[(ulong)b * 256 + row] = half(v);
    }
    lo_inj[idx] = v;
}

// FUSED Metal 4.0 NAX HC Up + Sigmoid Gate + 4-Stream Mean -> mixed + mixed_h!
// Eliminates buf_pf_hc_gates (1.28 GB/chunk DRAM roundtrip!) and 80 kernel launches!
// Grid: (2048/16 = 128, (B + 63)/64, 1), TG: 128 threads (4 simdgroups)
template<int BM_N>
static inline void run_pf_hc_up_nax(
        const device uint4* W_q,
        const device half2* W_s,
        device half*        lo_h,   // [B, 256] half
        const device float* xn,     // [B, 4, 2048] float (lossless FP32!)
        device float*       mixed,  // [B, 2048] float
        device half*        mixed_h,// [B, 2048] half
        threadgroup float*  sh_G,   // 64 * 64 floats = 16 KB (aliased with 8 KB sh_W)
        uint B, uint j0, uint b0, uint b_rem, uint tid) {
    threadgroup half* sh_W = (threadgroup half*)sh_G;
    const uint w_r = tid >> 1; // 0..63 (16 dims j * 4 streams c)
    const uint w_c = tid & 1u; // 0..1 (2 groups of 32 = 64 K)
    const uint rr  = j0 * 4 + w_r; // 0..8191

    auto gX = tensor<device half, dextents<int, 2>, tensor_inline>(lo_h, dextents<int, 2>(256, int(B)));
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_W, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_N, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mX0 = gX.slice(0, int(b0));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    // K = 256 = 8 groups of 32 -> 4 iterations of 64 K!
    for (uint ig0 = 0; ig0 < 8; ig0 += 2) {
        ulong idx = (ulong)rr * 8 + ig0 + w_c;
        unpack_q4_1_32_h(W_q[idx], W_s[idx], sh_W + w_r * 64 + w_c * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mX = gX.slice(int(ig0 * 32), int(b0));
        op.run(mX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tG = tensor<threadgroup float, extents<int, 64, BM_N>, tensor_inline>(sh_G, extents<int, 64, BM_N>());
    cT.store(tG);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads = 8 tokens x 16 dims per wave!
    const uint r = tid & 15u;
    const uint j = j0 + r;
    for (uint t = (tid >> 4); t < b_rem; t += 8) {
        uint b = b0 + t;
        const threadgroup float* g = sh_G + t * 64 + r * 4;
        const device float* x = xn + (ulong)b * 8192 + j;
        float s = x[0 * 2048] * pf_sigmoid(g[0])
                + x[1 * 2048] * pf_sigmoid(g[1])
                + x[2 * 2048] * pf_sigmoid(g[2])
                + x[3 * 2048] * pf_sigmoid(g[3]);
        float m = s * 0.25f;
        mixed[(ulong)b * 2048 + j]   = m;
        mixed_h[(ulong)b * 2048 + j] = half(m);
    }
}

kernel void pf_hc_up_q4a_nax_kernel(
        const device uint4* W_q     [[buffer(0)]],
        const device half2* W_s     [[buffer(1)]],
        device half*        lo_h    [[buffer(2)]],
        const device float* xn      [[buffer(3)]],
        device float*       mixed   [[buffer(4)]],
        device half*        mixed_h [[buffer(5)]],
        constant uint&      B       [[buffer(6)]],
        uint3 tgp [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    const uint j0 = tgp.x * 16;
    const uint b0 = tgp.y * 64;
    if (j0 >= 2048 || b0 >= B) return;
    const uint b_rem = min(64u, B - b0);
    threadgroup float sh_G[64 * 64]; // 16 KB
    if (b_rem <= 16)      run_pf_hc_up_nax<16>(W_q, W_s, lo_h, xn, mixed, mixed_h, sh_G, B, j0, b0, b_rem, tid);
    else if (b_rem <= 32) run_pf_hc_up_nax<32>(W_q, W_s, lo_h, xn, mixed, mixed_h, sh_G, B, j0, b0, b_rem, tid);
    else                  run_pf_hc_up_nax<64>(W_q, W_s, lo_h, xn, mixed, mixed_h, sh_G, B, j0, b0, b_rem, tid);
}

template<int BM_N>
static inline void run_pf_hc_up_q8a_nax(
        const device char4* W_q,
        const device half*  W_s,
        device half*        lo_h,
        const device float* xn,
        device float*       mixed,
        device half*        mixed_h,
        threadgroup float*  sh_G,
        uint B, uint j0, uint b0, uint b_rem, uint tid) {
    threadgroup half* sh_W = (threadgroup half*)sh_G;
    const uint w_r = tid >> 1;
    const uint w_c = tid & 1u;
    const uint rr  = j0 * 4 + w_r;

    auto gX = tensor<device half, dextents<int, 2>, tensor_inline>(lo_h, dextents<int, 2>(256, int(B)));
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_W, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_N, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mX0 = gX.slice(0, int(b0));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint ig0 = 0; ig0 < 8; ig0 += 2) {
        ulong idx = (ulong)rr * 8 + ig0 + w_c;
        unpack_q8a_32_h(W_q + idx * 8, W_s[idx], sh_W + w_r * 64 + w_c * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mX = gX.slice(int(ig0 * 32), int(b0));
        op.run(mX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tG = tensor<threadgroup float, extents<int, 64, BM_N>, tensor_inline>(sh_G, extents<int, 64, BM_N>());
    cT.store(tG);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = tid & 15u;
    const uint j = j0 + r;
    for (uint t = (tid >> 4); t < b_rem; t += 8) {
        uint b = b0 + t;
        const threadgroup float* g = sh_G + t * 64 + r * 4;
        const device float* x = xn + (ulong)b * 8192 + j;
        float s = x[0 * 2048] * pf_sigmoid(g[0])
                + x[1 * 2048] * pf_sigmoid(g[1])
                + x[2 * 2048] * pf_sigmoid(g[2])
                + x[3 * 2048] * pf_sigmoid(g[3]);
        float m = s * 0.25f;
        mixed[(ulong)b * 2048 + j]   = m;
        mixed_h[(ulong)b * 2048 + j] = half(m);
    }
}

kernel void pf_hc_up_q8a_nax_kernel(
        const device char4* W_q     [[buffer(0)]],
        const device half*  W_s     [[buffer(1)]],
        device half*        lo_h    [[buffer(2)]],
        const device float* xn      [[buffer(3)]],
        device float*       mixed   [[buffer(4)]],
        device half*        mixed_h [[buffer(5)]],
        constant uint&      B       [[buffer(6)]],
        uint3 tgp [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    const uint j0 = tgp.x * 16;
    const uint b0 = tgp.y * 64;
    if (j0 >= 2048 || b0 >= B) return;
    const uint b_rem = min(64u, B - b0);
    threadgroup float sh_G[64 * 64];
    if (b_rem <= 16)      run_pf_hc_up_q8a_nax<16>(W_q, W_s, lo_h, xn, mixed, mixed_h, sh_G, B, j0, b0, b_rem, tid);
    else if (b_rem <= 32) run_pf_hc_up_q8a_nax<32>(W_q, W_s, lo_h, xn, mixed, mixed_h, sh_G, B, j0, b0, b_rem, tid);
    else                  run_pf_hc_up_q8a_nax<64>(W_q, W_s, lo_h, xn, mixed, mixed_h, sh_G, B, j0, b0, b_rem, tid);
}

// Grid: (2048/64 = 32, B, 1), TG: 64 threads -> applies sigmoid(gates[b, j*4+c]) * xn[b, c, j]
kernel void pf_hc_up_apply_f16_kernel(
        const device float* gates   [[buffer(0)]], // [B, 8192] (interleaved [j*4+c])
        const device float* xn      [[buffer(1)]], // [B, 4, 2048]
        device float*       mixed   [[buffer(2)]], // [B, 2048]
        device half*        mixed_h [[buffer(3)]], // [B, 2048]
        uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, b = gid.y;
    if (j >= 2048) return;
    const device float* g = gates + (ulong)b * 8192 + j * 4;
    const device float* x = xn    + (ulong)b * 8192 + j;
    float s = x[0 * 2048] * pf_sigmoid(g[0])
            + x[1 * 2048] * pf_sigmoid(g[1])
            + x[2 * 2048] * pf_sigmoid(g[2])
            + x[3 * 2048] * pf_sigmoid(g[3]);
    float m = s * 0.25f;
    mixed[(ulong)b * 2048 + j]   = m;
    mixed_h[(ulong)b * 2048 + j] = half(m);
}

// Grid: (2048/64 = 32, B, 1), TG: 64 threads -> res_hc[b, c, j] += 2*sigmoid(inj[b,c]) * y[b, j]
kernel void pf_hc_combine_add_kernel(
        const device float* y      [[buffer(0)]], // [B, 2048]
        const device float* lo_inj [[buffer(1)]], // [B, 260]
        device float*       res_hc [[buffer(2)]], // [B, 8192]
        uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, b = gid.y;
    if (j >= 2048) return;
    float v = y[(ulong)b * 2048 + j];
    const device float* inj = lo_inj + (ulong)b * 260 + 256;
    device float* dst = res_hc + (ulong)b * 8192;
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        dst[c * 2048 + j] += (2.0f * pf_sigmoid(inj[c])) * v;
    }
}

// ============================================================================
// 4. Layer-1 PLE Engram Prefill (In-Place History, Arbitrary B)
// ============================================================================
kernel void pf_ple_gate_conv_add_kernel(
        const device float* ple_kv       [[buffer(0)]], // [B, 10240]
        const device float* w_norm_key   [[buffer(1)]],
        const device float* w_norm_query [[buffer(2)]],
        const device float* w_norm_conv  [[buffer(3)]],
        const device float* w_conv       [[buffer(4)]],
        device float*       conv_hist    [[buffer(5)]], // [9, 8192] in/out
        device float*       res_hc       [[buffer(6)]], // [B, 8192] in/out
        constant uint&      B            [[buffer(7)]],
        uint c   [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        uint sid [[simdgroup_index_in_threadgroup]],
        uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float s_buf[16];
    threadgroup float s_inv_k, s_inv_q, s_gate, s_inv_g;
    const uint base = c * 2048;
    const uint hc_dim = 8192;

    for (uint b = 0; b < B; ++b) {
        const device float* ple_key = ple_kv + (ulong)b * 10240;
        const device float* ple_val = ple_key + 8192;
        device float* rh = res_hc + (ulong)b * 8192;

        float sk = 0.0f, sq = 0.0f;
        for (uint i = tid; i < 2048; i += 256) {
            float kv = ple_key[base + i], qv = rh[base + i];
            sk += kv * kv; sq += qv * qv;
        }
        sk = simd_sum(sk); sq = simd_sum(sq);
        if (lid == 0) { s_buf[sid] = sk; s_buf[8 + sid] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tk = s_buf[0]+s_buf[1]+s_buf[2]+s_buf[3]+s_buf[4]+s_buf[5]+s_buf[6]+s_buf[7];
            float tq = s_buf[8]+s_buf[9]+s_buf[10]+s_buf[11]+s_buf[12]+s_buf[13]+s_buf[14]+s_buf[15];
            s_inv_k = rsqrt(tk * (1.0f / 2048.0f) + PF_RMS_EPS);
            s_inv_q = rsqrt(tq * (1.0f / 2048.0f) + PF_RMS_EPS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot_p = 0.0f;
        for (uint i = tid; i < 2048; i += 256) {
            float nk = ple_key[base + i] * s_inv_k * w_norm_key[base + i];
            float nq = rh[base + i]      * s_inv_q * w_norm_query[base + i];
            dot_p += nk * nq;
        }
        dot_p = simd_sum(dot_p);
        if (lid == 0) s_buf[sid] = dot_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float d = (s_buf[0]+s_buf[1]+s_buf[2]+s_buf[3]+s_buf[4]+s_buf[5]+s_buf[6]+s_buf[7]) * rsqrt(2048.0f);
            float ad = abs(d);
            float ss = (d >= 0.0f ? 1.0f : -1.0f) * sqrt(ad + PF_RMS_EPS);
            s_gate = pf_sigmoid(ss);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gate = s_gate;
        float sg = 0.0f;
        for (uint i = tid; i < 2048; i += 256) { float gv = gate * ple_val[i]; sg += gv * gv; }
        sg = simd_sum(sg);
        if (lid == 0) s_buf[sid] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tg = s_buf[0]+s_buf[1]+s_buf[2]+s_buf[3]+s_buf[4]+s_buf[5]+s_buf[6]+s_buf[7];
            s_inv_g = rsqrt(tg * (1.0f / 2048.0f) + PF_RMS_EPS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_g = s_inv_g;
        for (uint i = tid; i < 2048; i += 256) {
            uint ch = base + i;
            float gv = gate * ple_val[i];
            float ng = gv * inv_g * w_norm_conv[ch];
            float h0 = conv_hist[0*hc_dim+ch], h1 = conv_hist[1*hc_dim+ch], h2 = conv_hist[2*hc_dim+ch];
            float h3 = conv_hist[3*hc_dim+ch], h4 = conv_hist[4*hc_dim+ch], h5 = conv_hist[5*hc_dim+ch];
            float h6 = conv_hist[6*hc_dim+ch], h7 = conv_hist[7*hc_dim+ch], h8 = conv_hist[8*hc_dim+ch];
            conv_hist[0*hc_dim+ch]=h1; conv_hist[1*hc_dim+ch]=h2; conv_hist[2*hc_dim+ch]=h3;
            conv_hist[3*hc_dim+ch]=h4; conv_hist[4*hc_dim+ch]=h5; conv_hist[5*hc_dim+ch]=h6;
            conv_hist[6*hc_dim+ch]=h7; conv_hist[7*hc_dim+ch]=h8; conv_hist[8*hc_dim+ch]=ng;
            const device float* wc = w_conv + ch * 4;
            float cv = wc[0]*h0 + wc[1]*h3 + wc[2]*h6 + wc[3]*ng;
            rh[ch] += gv + pf_silu(cv);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// ============================================================================
// 5. Gated DeltaNet Prefill (In-Place Conv + Register-Resident FP16 SSM -> F16 out!)
// ============================================================================
// 100% 2D-Parallel Causal Conv1d (k=4) + SiLU + L2 Norm! Grid: (64, B, 1), TG: 128 threads!
kernel void pf_dn_conv_l2_kernel(
        const device float* qkvz_ba   [[buffer(0)]], // [B, 12352]
        const device float* conv_w    [[buffer(1)]],
        const device float* conv_hist [[buffer(2)]], // [3, 8192] read-only during parallel conv
        device float*       qkv_out   [[buffer(3)]], // [B, 8192]
        constant uint&      B         [[buffer(4)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sid  [[simdgroup_index_in_threadgroup]],
        uint  lid  [[thread_index_in_simdgroup]]) {
    threadgroup float s_sum[4];
    const uint head = tgid.x;
    const uint b    = tgid.y;
    if (b >= B) return;
    const uint conv_dim = 8192;
    const uint ch = head * 128 + tid;
    const device float* wc = conv_w + ch * 4;

    float x3 = qkvz_ba[(ulong)b * 12352 + ch];
    float x2 = (b >= 1) ? qkvz_ba[(ulong)(b - 1) * 12352 + ch] : conv_hist[2 * conv_dim + ch];
    float x1 = (b >= 2) ? qkvz_ba[(ulong)(b - 2) * 12352 + ch] : conv_hist[(1 + b) * conv_dim + ch];
    float x0 = (b >= 3) ? qkvz_ba[(ulong)(b - 3) * 12352 + ch] : conv_hist[b * conv_dim + ch];

    float y = pf_silu(wc[0] * x0 + wc[1] * x1 + wc[2] * x2 + wc[3] * x3);
    if (head < 32) {
        float ps = simd_sum(y * y);
        if (lid == 0) s_sum[sid] = ps;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        y *= rsqrt(tot + PF_RMS_EPS);
    }
    qkv_out[(ulong)b * conv_dim + ch] = y;
}

// Race-free 0.002 ms Conv1d history tail update: Grid (64, 1, 1), TG: 128 threads
kernel void pf_dn_conv_hist_update_kernel(
        const device float* qkvz_ba   [[buffer(0)]],
        device float*       conv_hist [[buffer(1)]],
        constant uint&      B         [[buffer(2)]],
        uint head [[threadgroup_position_in_grid]],
        uint tid  [[thread_position_in_threadgroup]]) {
    const uint conv_dim = 8192;
    const uint ch = head * 128 + tid;
    float n0 = (B >= 3) ? qkvz_ba[(ulong)(B - 3) * 12352 + ch] : conv_hist[B * conv_dim + ch];
    float n1 = (B >= 2) ? qkvz_ba[(ulong)(B - 2) * 12352 + ch] : conv_hist[(1 + B) * conv_dim + ch];
    float n2 = qkvz_ba[(ulong)(B - 1) * 12352 + ch];
    conv_hist[0 * conv_dim + ch] = n0;
    conv_hist[1 * conv_dim + ch] = n1;
    conv_hist[2 * conv_dim + ch] = n2;
}

// FAST 64-TG 2-Barrier 8-Token Preloaded (Q, K, V, beta, g_exp) Register-Resident FP16 SSM!
// Grid: (64, 1, 1) (2 TGs per hv -> 100% 40-core saturation, only 2x Q/K reads, coalesced M!), TG: 256 threads
kernel void pf_dn_ssm_fast_kernel(
        const device float* qkv_conv [[buffer(0)]], // [B, 8192]
        const device float* qkvz_ba  [[buffer(1)]], // [B, 12352]
        const device float* ssm_a    [[buffer(2)]],
        const device float* ssm_dt   [[buffer(3)]],
        device float*       ssm_M    [[buffer(4)]], // [32, 128, 128] FP32 in/out (exact!)
        device float*       out_f32  [[buffer(5)]], // [B, 4096] FP32
        constant uint&      B        [[buffer(6)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_q[8][128];       // 4 KB
    threadgroup float s_k[8][128];       // 4 KB
    threadgroup float s_v[8][64];        // 2 KB (preloaded coalesced V!)
    threadgroup float s_beta[8];         // 32 B
    threadgroup float s_gexp[8];         // 32 B
    threadgroup float s_pred[2][4][64];  // 2 KB (double-buffered -> zero trailing barrier!)
    threadgroup float s_out[2][4][64];   // 2 KB

    const uint hv    = tg >> 1;          // 0..31
    const uint jhalf = tg & 1u;          // 0 or 1
    const uint hk    = hv & 15u;
    const uint chunk = tid >> 6;         // 0..3 (32 rows of i each)
    const uint jl    = tid & 63u;        // 0..63
    const uint j     = jhalf * 64 + jl;  // 0..127
    const uint i0    = chunk * 32;

    device float* M = ssm_M + hv * 16384;
    float m_reg[32];
    #pragma unroll
    for (uint k = 0; k < 32; ++k) m_reg[k] = M[(i0 + k) * 128 + j];

    const float a_h  = ssm_a[hv];
    const float dt_h = ssm_dt[hv];
    const float inv_sqrt128 = rsqrt(128.0f);

    for (uint b0 = 0; b0 < B; b0 += 8) {
        const uint nb = min(8u, B - b0);
        for (uint idx = tid; idx < nb * 128; idx += 256) {
            uint t = idx >> 7;
            uint d = idx & 127u;
            const device float* qkv_b = qkv_conv + (ulong)(b0 + t) * 8192;
            s_q[t][d] = qkv_b[0    + hk * 128 + d];
            s_k[t][d] = qkv_b[2048 + hk * 128 + d];
        }
        for (uint idx = tid; idx < nb * 64; idx += 256) {
            uint t = idx >> 6;
            uint d = idx & 63u;
            s_v[t][d] = qkv_conv[(ulong)(b0 + t) * 8192 + 4096 + hv * 128 + jhalf * 64 + d];
        }
        if (tid < nb) {
            const device float* raw_b = qkvz_ba + (ulong)(b0 + tid) * 12352;
            s_beta[tid] = pf_sigmoid(raw_b[12288 + hv]);
            s_gexp[tid] = exp(pf_softplus(raw_b[12320 + hv] + dt_h) * a_h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0; t < nb; ++t) {
            const uint b  = b0 + t;
            const uint db = t & 1u;
            const float beta_h = s_beta[t];
            const float g_exp  = s_gexp[t];

            float pred_p = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 32; ++k) {
                float m = m_reg[k] * g_exp;
                m_reg[k] = m;
                pred_p += m * s_k[t][i0 + k];
            }
            s_pred[db][chunk][jl] = pred_p;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float pred = s_pred[db][0][jl] + s_pred[db][1][jl] + s_pred[db][2][jl] + s_pred[db][3][jl];
            float delta_j = (s_v[t][jl] - pred) * beta_h;

            float out_p = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 32; ++k) {
                float m = m_reg[k] + delta_j * s_k[t][i0 + k];
                m_reg[k] = m;
                out_p += m * s_q[t][i0 + k];
            }
            s_out[db][chunk][jl] = out_p;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (chunk == 0) {
                float out_j = (s_out[db][0][jl] + s_out[db][1][jl] + s_out[db][2][jl] + s_out[db][3][jl]) * inv_sqrt128;
                out_f32[(ulong)b * 4096 + hv * 128 + j] = out_j;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint k = 0; k < 32; ++k) M[(i0 + k) * 128 + j] = m_reg[k];
}

// 100% 2D-Parallel Per-Head RMSNorm + Sigmoid(Z) -> FP16 out_h! Grid: (32, B, 1), TG: 128
kernel void pf_dn_norm_gate_f16_kernel(
        const device float* out_f32  [[buffer(0)]], // [B, 4096]
        const device float* qkvz_ba  [[buffer(1)]], // [B, 12352]
        const device float* ssm_norm [[buffer(2)]], // [128]
        device half*        out_h    [[buffer(3)]], // [B, 4096]
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sid  [[simdgroup_index_in_threadgroup]],
        uint  lid  [[thread_index_in_simdgroup]]) {
    threadgroup float s_rms[4];
    uint hv = tgid.x, b = tgid.y;
    ulong off = (ulong)b * 4096 + hv * 128 + tid;
    float v = out_f32[off];
    float ps = simd_sum(v * v);
    if (lid == 0) s_rms[sid] = ps;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3]) * (1.0f / 128.0f) + PF_RMS_EPS);
    float z = qkvz_ba[(ulong)b * 12352 + 8192 + hv * 128 + tid];
    out_h[off] = half(v * inv_rms * ssm_norm[tid] * pf_sigmoid(z));
}

kernel void pf_dn_ssm_norm_gate_f16_kernel(
        const device float* qkv_conv [[buffer(0)]], // [B, 8192]
        const device float* qkvz_ba  [[buffer(1)]], // [B, 12352]
        const device float* ssm_a    [[buffer(2)]],
        const device float* ssm_dt   [[buffer(3)]],
        const device float* ssm_norm [[buffer(4)]],
        device float*       ssm_M    [[buffer(5)]], // [32, 128, 128] FP32 in/out (exact!)
        device half*        out_h    [[buffer(6)]], // [B, 4096] FP16 ready for NAX!
        constant uint&      B        [[buffer(7)]],
        uint hv  [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        uint sid [[simdgroup_index_in_threadgroup]],
        uint lid [[thread_index_in_simdgroup]]) {
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_pred[4][128];
    threadgroup float s_out[4][128];
    threadgroup float s_rms[4];

    const uint hk    = hv & 15u;
    const uint chunk = tid >> 7;
    const uint j     = tid & 127;
    const uint i0    = chunk * 32;

    device float* M = ssm_M + hv * 16384;
    float m_reg[32];
    #pragma unroll
    for (uint k = 0; k < 32; ++k) m_reg[k] = M[(i0 + k) * 128 + j];

    float a_h  = ssm_a[hv];
    float dt_h = ssm_dt[hv];

    for (uint b = 0; b < B; ++b) {
        const device float* qkv_b = qkv_conv + (ulong)b * 8192;
        const device float* raw_b = qkvz_ba  + (ulong)b * 12352;
        if (tid < 128) {
            s_q[tid] = qkv_b[0    + hk * 128 + tid];
            s_k[tid] = qkv_b[2048 + hk * 128 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float beta_h = pf_sigmoid(raw_b[12288 + hv]);
        float alpha  = raw_b[12320 + hv];
        float g_exp  = exp(pf_softplus(alpha + dt_h) * a_h);

        float pred_p = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 32; ++k) {
            float m = m_reg[k] * g_exp;
            m_reg[k] = m;
            pred_p += m * s_k[i0 + k];
        }
        s_pred[chunk][j] = pred_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float pred = s_pred[0][j] + s_pred[1][j] + s_pred[2][j] + s_pred[3][j];
        float delta_j = (qkv_b[4096 + hv * 128 + j] - pred) * beta_h;

        float out_p = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 32; ++k) {
            float m = m_reg[k] + delta_j * s_k[i0 + k];
            m_reg[k] = m;
            out_p += m * s_q[i0 + k];
        }
        s_out[chunk][j] = out_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_j = 0.0f;
        if (tid < 128) {
            out_j = (s_out[0][tid] + s_out[1][tid] + s_out[2][tid] + s_out[3][tid]) * rsqrt(128.0f);
            float ps = simd_sum(out_j * out_j);
            if (lid == 0) s_rms[sid] = ps;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128) {
            float inv_rms = rsqrt((s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3]) * (1.0f / 128.0f) + PF_RMS_EPS);
            float z_j = raw_b[8192 + hv * 128 + tid];
            out_h[(ulong)b * 4096 + hv * 128 + tid] = half(out_j * inv_rms * ssm_norm[tid] * pf_sigmoid(z_j));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint k = 0; k < 32; ++k) M[(i0 + k) * 128 + j] = m_reg[k];
}

// ============================================================================
// 6. QSA Prefill (3D mRoPE Prep + Pooled Indexer + Causal FlashAttn -> F16 out!)
// ============================================================================
static inline void pf_apply_imrope_pair(threadgroup float* vec, uint p, uint half_rot, int pt, int ph, int pw) {
    float freq = pow(10000000.0f, -float(p) / float(half_rot));
    int pos_use = pt;
    if ((p % 3u) == 1u && p < 33u)      pos_use = ph;
    else if ((p % 3u) == 2u && p < 30u) pos_use = pw;
    float ang = float(pos_use) * freq;
    float cs = cos(ang), sn = sin(ang);
    float x0 = vec[p], x1 = vec[p + half_rot];
    vec[p]            = x0 * cs - x1 * sn;
    vec[p + half_rot] = x0 * sn + x1 * cs;
}

// 2D Parallel Q/K/V/IQ prep: Grid (22, B, 1), TG: 256 threads! Supports full 3D mRoPE!
kernel void pf_qsa_prep_qkv_kernel(
        const device float* qkv_idx   [[buffer(0)]], // [B, 9856]
        const device float* w_q_norm  [[buffer(1)]],
        const device float* w_k_norm  [[buffer(2)]],
        const device float* w_iq_norm [[buffer(3)]],
        const device int*   pos_thw   [[buffer(4)]], // [B, 3] (pt, ph, pw)
        device float*       q_out     [[buffer(5)]], // [B, 4096]
        device float*       gate_out  [[buffer(6)]], // [B, 4096]
        device half*        k_cache   [[buffer(7)]],
        device half*        v_cache   [[buffer(8)]],
        device float*       iq_out    [[buffer(9)]], // [B, 512]
        device half*        ik_raw    [[buffer(10)]],
        constant PFQSAParams& P       [[buffer(11)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sid  [[simdgroup_index_in_threadgroup]],
        uint  lid  [[thread_index_in_simdgroup]]) {
    threadgroup float s_vec[256];
    threadgroup float s_sum[8];
    threadgroup float s_inv;

    uint tg = tgid.x, b = tgid.y;
    uint pos = P.pos0 + b;
    int pt = pos_thw[b * 3 + 0];
    int ph = pos_thw[b * 3 + 1];
    int pw = pos_thw[b * 3 + 2];
    const device float* in_b = qkv_idx + (ulong)b * 9856;

    if (tg < 16) {
        uint h = tg;
        float qv = in_b[h * 512 + tid];
        gate_out[(ulong)b * 4096 + h * 256 + tid] = in_b[h * 512 + 256 + tid];
        float ps = simd_sum(qv * qv);
        if (lid == 0) s_sum[sid] = ps;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7];
            s_inv = rsqrt(tot * (1.0f / 256.0f) + PF_RMS_EPS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_vec[tid] = qv * s_inv * w_q_norm[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32) pf_apply_imrope_pair(s_vec, tid, 32, pt, ph, pw);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q_out[(ulong)b * 4096 + h * 256 + tid] = s_vec[tid];
    } else if (tg < 18) {
        uint h = tg - 16;
        float kv = in_b[8192 + h * 256 + tid];
        float vv = in_b[8704 + h * 256 + tid];
        float ps = simd_sum(kv * kv);
        if (lid == 0) s_sum[sid] = ps;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7];
            s_inv = rsqrt(tot * (1.0f / 256.0f) + PF_RMS_EPS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_vec[tid] = kv * s_inv * w_k_norm[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32) pf_apply_imrope_pair(s_vec, tid, 32, pt, ph, pw);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong off = ((ulong)h * P.max_seq + pos) * 256 + tid;
        k_cache[off] = half(s_vec[tid]);
        v_cache[off] = half(vv);
    } else if (tg < 22) {
        uint h = tg - 18;
        float iv = (tid < 128) ? in_b[9216 + h * 128 + tid] : 0.0f;
        float ps = simd_sum(iv * iv);
        if (lid == 0) s_sum[sid] = ps;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3];
            s_inv = rsqrt(tot * (1.0f / 128.0f) + PF_RMS_EPS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128) s_vec[tid] = iv * s_inv * w_iq_norm[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32) pf_apply_imrope_pair(s_vec, tid, 32, pt, ph, pw);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128) iq_out[(ulong)b * 512 + h * 128 + tid] = s_vec[tid];
        if (h == 0 && tid < 128) ik_raw[(ulong)pos * 128 + tid] = half(in_b[9728 + tid]);
    }
}

// Pool every completed 4-token block into ik_pool! Grid: (n_new_blks, 1, 1), TG: 128 threads
kernel void pf_qsa_pool_ik_kernel(
        const device half*  ik_raw    [[buffer(0)]],
        const device float* w_ik_norm [[buffer(1)]],
        const device int*   blk_thw   [[buffer(2)]], // [n_blks, 3]
        device half*        ik_pool   [[buffer(3)]],
        constant uint&      blk0      [[buffer(4)]],
        uint bidx [[threadgroup_position_in_grid]],
        uint tid  [[thread_position_in_threadgroup]],
        uint sid  [[simdgroup_index_in_threadgroup]],
        uint lid  [[thread_index_in_simdgroup]]) {
    threadgroup float s_vec[128];
    threadgroup float s_sum[4];
    threadgroup float s_inv;
    uint blk = blk0 + bidx;
    uint p0  = blk << 2;
    float avg = 0.25f * (
        float(ik_raw[(ulong)(p0 + 0) * 128 + tid]) +
        float(ik_raw[(ulong)(p0 + 1) * 128 + tid]) +
        float(ik_raw[(ulong)(p0 + 2) * 128 + tid]) +
        float(ik_raw[(ulong)(p0 + 3) * 128 + tid])
    );
    float ps = simd_sum(avg * avg);
    if (lid == 0) s_sum[sid] = ps;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) s_inv = rsqrt((s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]) * (1.0f / 128.0f) + PF_RMS_EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_vec[tid] = avg * s_inv * w_ik_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        pf_apply_imrope_pair(s_vec, tid, 32, blk_thw[bidx*3+0], blk_thw[bidx*3+1], blk_thw[bidx*3+2]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ik_pool[(ulong)blk * 128 + tid] = half(s_vec[tid]);
}

// Sparse Indexer Score + Top-512 per token b (ONLY when pos0 + B > 2048!)
// Grid: (B, 1, 1), TG: 256 threads (each thread scans n_pool/256 blocks, keeps top-512 via iterative selection?
// Faster: 2-pass score [n_pool_max/4, B] -> topk [B]!)
kernel void pf_qsa_idx_score_kernel(
        const device float* iq_in   [[buffer(0)]], // [B, 512]
        const device half*  ik_pool [[buffer(1)]], // [max_seq/4, 128]
        device float*       scores  [[buffer(2)]], // [B, stride_pool]
        constant PFQSAParams& P     [[buffer(3)]],
        constant uint&      stride_p [[buffer(4)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  sid  [[simdgroup_index_in_threadgroup]],
        uint  lid  [[thread_index_in_simdgroup]]) {
    uint blk = tgid.x * 4 + sid;
    uint b   = tgid.y;
    uint seq_len = P.pos0 + b + 1;
    uint n_pool  = seq_len >> 2;
    if (blk >= n_pool || seq_len <= 2048 || n_pool <= 512) return;

    const device float* iq = iq_in + (ulong)b * 512;
    const device half*  ik = ik_pool + (ulong)blk * 128;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 4; ++k) {
        uint idx = lid + k * 32;
        float kv = float(ik[idx]);
        d0 += iq[0 * 128 + idx] * kv;
        d1 += iq[1 * 128 + idx] * kv;
        d2 += iq[2 * 128 + idx] * kv;
        d3 += iq[3 * 128 + idx] * kv;
    }
    d0 = max(simd_sum(d0), 0.0f);
    d1 = max(simd_sum(d1), 0.0f);
    d2 = max(simd_sum(d2), 0.0f);
    d3 = max(simd_sum(d3), 0.0f);
    if (lid == 0) scores[(ulong)b * stride_p + blk] = d0 + d1 + d2 + d3;
}

// Fast 28-Iteration Binary-Search Top-512 per token b: Grid (B, 1, 1), TG: 256 threads
kernel void pf_qsa_idx_topk512_kernel(
        const device float* scores [[buffer(0)]],
        device uint*   sel_blks    [[buffer(1)]], // [B, 512]
        constant PFQSAParams& P    [[buffer(2)]],
        constant uint& stride_p    [[buffer(3)]],
        uint b   [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        uint sid [[simdgroup_index_in_threadgroup]],
        uint lid [[thread_index_in_simdgroup]]) {
    uint seq_len = P.pos0 + b + 1;
    uint n_pool  = seq_len >> 2;
    if (seq_len <= 2048 || n_pool <= 512) return;

    threadgroup float s_lo, s_hi;
    threadgroup float s_mn[8], s_mx[8];
    threadgroup uint  s_cnt[8];
    threadgroup atomic_uint s_out_idx;

    const device float* sc = scores + (ulong)b * stride_p;
    device uint* sb        = sel_blks + (ulong)b * 512;

    float local_min = 1e30f;
    float local_max = -1e30f;
    for (uint i = tid; i < n_pool; i += 256) {
        float v = sc[i];
        local_min = min(local_min, v);
        local_max = max(local_max, v);
    }
    float mn = simd_min(local_min);
    float mx = simd_max(local_max);
    if (lid == 0) { s_mn[sid] = mn; s_mx[sid] = mx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float glo = s_mn[0], ghi = s_mx[0];
        for (int r = 1; r < 8; ++r) { glo = min(glo, s_mn[r]); ghi = max(ghi, s_mx[r]); }
        s_lo = glo;
        s_hi = ghi;
        atomic_store_explicit(&s_out_idx, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int iter = 0; iter < 28; ++iter) {
        float mid = 0.5f * (s_lo + s_hi);
        uint c = 0;
        for (uint i = tid; i < n_pool; i += 256) {
            if (sc[i] > mid) c++;
        }
        c = simd_sum(c);
        if (lid == 0) s_cnt[sid] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint tot = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3]
                     + s_cnt[4] + s_cnt[5] + s_cnt[6] + s_cnt[7];
            if (tot >= 512) s_lo = mid;
            else            s_hi = mid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float thresh = s_lo;
    for (uint i = tid; i < n_pool; i += 256) {
        if (sc[i] > thresh) {
            uint pos = atomic_fetch_add_explicit(&s_out_idx, 1u, memory_order_relaxed);
            if (pos < 512) sb[pos] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_pool; i += 256) {
        if (sc[i] == thresh) {
            uint pos = atomic_fetch_add_explicit(&s_out_idx, 1u, memory_order_relaxed);
            if (pos < 512) sb[pos] = i;
        }
    }
}

// Dense Causal FlashAttention (16-TG, 8x higher parallelism when KV fits in L2!) -> F16 out_h ready for NAX!
// Grid: (16, B, 1), TG: 256 threads
kernel void pf_qsa_flash_attn_f16_kernel(
        const device float* q_in     [[buffer(0)]], // [B, 4096]
        const device float* gate_in  [[buffer(1)]], // [B, 4096]
        const device half*  k_cache  [[buffer(2)]],
        const device half*  v_cache  [[buffer(3)]],
        const device uint*  sel_blks [[buffer(4)]], // [B, 512]
        device half*        out_h    [[buffer(5)]], // [B, 4096] FP16!
        constant PFQSAParams& P      [[buffer(6)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sid  [[simdgroup_index_in_threadgroup]],
        uint  lid  [[thread_index_in_simdgroup]]) {
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_o[8][256];

    const uint h = tgid.x, b = tgid.y;
    const uint seq_len = P.pos0 + b + 1;
    const uint n_pool  = seq_len >> 2;
    const bool use_sp  = (seq_len > 2048 && n_pool > 512);

    const uint kv_h = h >> 3;
    const device half* K_base = k_cache + (ulong)kv_h * P.max_seq * 256;
    const device half* V_base = v_cache + (ulong)kv_h * P.max_seq * 256;
    const device uint* sb     = sel_blks + (ulong)b * 512;

    float q_reg[8], o_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        q_reg[k] = q_in[(ulong)b * 4096 + h * 256 + lid + k * 32] * 0.0625f;
        o_reg[k] = 0.0f;
    }

    float m_i = -1e30f, l_i = 0.0f;
    uint total_items = use_sp ? (2048 + (seq_len - n_pool * 4)) : seq_len;

    for (uint idx = sid; idx < total_items; idx += 8) {
        uint t = use_sp ? ((idx < 2048) ? (sb[idx >> 2] * 4 + (idx & 3u)) : (n_pool * 4 + (idx - 2048))) : idx;
        const device half* kt = K_base + (ulong)t * 256;
        const device half* vt = V_base + (ulong)t * 256;

        float score = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) score += q_reg[k] * float(kt[lid + k * 32]);
        score = simd_sum(score);

        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float p     = exp(score - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int k = 0; k < 8; ++k) o_reg[k] = o_reg[k] * alpha + p * float(vt[lid + k * 32]);
        m_i = m_new;
    }

    if (lid == 0) { s_m[sid] = m_i; s_l[sid] = l_i; }
    #pragma unroll
    for (int k = 0; k < 8; ++k) s_o[sid][lid + k * 32] = o_reg[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) g_max = max(g_max, s_m[s]);
    float g_l = 0.0f, g_o = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s_l[s] > 0.0f) {
            float w = exp(s_m[s] - g_max);
            g_l += s_l[s] * w;
            g_o += s_o[s][tid] * w;
        }
    }
    float attn_val = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    out_h[(ulong)b * 4096 + h * 256 + tid] = half(attn_val * pf_sigmoid(gate_in[(ulong)b * 4096 + h * 256 + tid]));
}

// 8x-GQA-Shared Sparse Causal FlashAttention -> F16 out_h ready for NAX!
// Grid: (2, B, 1) (1 TG per kv_h = 8 Q heads share K/V in 8 KB SMEM -> 8x LESS KV DRAM BW!), TG: 256 (8 SGs)
kernel void pf_qsa_flash_attn_sp_f16_kernel(
        const device float* q_in     [[buffer(0)]], // [B, 4096]
        const device float* gate_in  [[buffer(1)]], // [B, 4096]
        const device half*  k_cache  [[buffer(2)]],
        const device half*  v_cache  [[buffer(3)]],
        const device uint*  sel_blks [[buffer(4)]], // [B, 512]
        device half*        out_h    [[buffer(5)]], // [B, 4096] FP16!
        constant PFQSAParams& P      [[buffer(6)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sid  [[simdgroup_index_in_threadgroup]],
        uint  lid  [[thread_index_in_simdgroup]]) {
    threadgroup half sh_K[8][256]; // 4 KB
    threadgroup half sh_V[8][256]; // 4 KB

    const uint kv_h = tgid.x;          // 0 or 1
    const uint b    = tgid.y;
    const uint h    = kv_h * 8 + sid;  // each SG owns 1 of the 8 Q heads sharing kv_h!
    const uint seq_len = P.pos0 + b + 1;
    const uint n_pool  = seq_len >> 2;
    const bool use_sp  = (seq_len > 2048 && n_pool > 512);

    const device half* K_base = k_cache + (ulong)kv_h * P.max_seq * 256;
    const device half* V_base = v_cache + (ulong)kv_h * P.max_seq * 256;
    const device uint* sb     = sel_blks + (ulong)b * 512;

    float q_reg[8], o_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        q_reg[k] = q_in[(ulong)b * 4096 + h * 256 + lid + k * 32] * 0.0625f;
        o_reg[k] = 0.0f;
    }

    float m_i = -1e30f, l_i = 0.0f;
    const uint total_items = use_sp ? (2048 + (seq_len - n_pool * 4)) : seq_len;

    for (uint base_idx = 0; base_idx < total_items; base_idx += 8) {
        const uint nb = min(8u, total_items - base_idx);
        // All 256 threads cooperatively load nb x 256 halfs of K & V (100% coalesced!)
        for (uint u = 0; u < nb; ++u) {
            uint idx = base_idx + u;
            uint t = use_sp ? ((idx < 2048) ? (sb[idx >> 2] * 4 + (idx & 3u)) : (n_pool * 4 + (idx - 2048))) : idx;
            sh_K[u][tid] = K_base[(ulong)t * 256 + tid];
            sh_V[u][tid] = V_base[(ulong)t * 256 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0; u < nb; ++u) {
            float score = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) score += q_reg[k] * float(sh_K[u][lid + k * 32]);
            score = simd_sum(score);

            float m_new = max(m_i, score);
            float alpha = exp(m_i - m_new);
            float p     = exp(score - m_new);
            l_i = l_i * alpha + p;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o_reg[k] = o_reg[k] * alpha + p * float(sh_V[u][lid + k * 32]);
            m_i = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint d = lid + k * 32;
        float attn_val = o_reg[k] * inv_l;
        float g = gate_in[(ulong)b * 4096 + h * 256 + d];
        out_h[(ulong)b * 4096 + h * 256 + d] = half(attn_val * pf_sigmoid(g));
    }
}

// ============================================================================
// 7. Bucketed 256-Expert Top-8 MoE Prefill on Metal 4.0 NAX!
// ============================================================================
// 1 TG of 256 threads: Top-8 softmax for all B tokens + 256-expert tile bucketing!
kernel void pf_moe_topk_bucket_kernel(
        const device float* logits  [[buffer(0)]], // [B, 257]
        device uint*        top_ids [[buffer(1)]], // [B, 8]
        device float*       top_wts [[buffer(2)]], // [B, 9]
        device PFMoeGroup*  grp     [[buffer(3)]],
        constant uint&      B       [[buffer(4)]],
        uint tid [[thread_position_in_threadgroup]],
        uint sid [[simdgroup_index_in_threadgroup]],
        uint lid [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint sh_cnt[256];
    threadgroup atomic_uint sh_cur[256];
    atomic_store_explicit(&sh_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: 8 SIMDgroups process all B tokens (exact Top-8 softmax)
    for (uint b = sid; b < B; b += 8) {
        const device float* lg = logits + (ulong)b * 257;
        float v[8];
        float lmax = -1e30f;
        #pragma unroll
        for (uint r = 0; r < 8; ++r) { float x = lg[r * 32 + lid]; v[r] = x; lmax = max(lmax, x); }
        float gmax = simd_max(lmax);

        float lsum = 0.0f;
        #pragma unroll
        for (uint r = 0; r < 8; ++r) { float p = exp(v[r] - gmax); v[r] = p; lsum += p; }
        float inv_sum = 1.0f / simd_sum(lsum);
        #pragma unroll
        for (uint r = 0; r < 8; ++r) v[r] *= inv_sum;

        float sum_top = 0.0f;
        float wts[8];
        uint  ids[8];
        for (uint k = 0; k < 8; ++k) {
            float bv = -1.0f; uint bi = 999u;
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                uint idx = r * 32 + lid;
                if (v[r] > bv) { bv = v[r]; bi = idx; }
            }
            float gbv = simd_max(bv);
            uint gbi = simd_min((bv == gbv) ? bi : 999u);
            ids[k] = gbi; wts[k] = gbv; sum_top += gbv;
            #pragma unroll
            for (uint r = 0; r < 8; ++r) { if (r * 32 + lid == gbi) v[r] = -1.0f; }
        }
        if (lid == 0) {
            float inv = (sum_top > 0.0f) ? (1.0f / sum_top) : 0.125f;
            for (uint k = 0; k < 8; ++k) {
                top_ids[b * 8 + k] = ids[k];
                top_wts[b * 9 + k] = wts[k] * inv;
                atomic_fetch_add_explicit(&sh_cnt[ids[k]], 1u, memory_order_relaxed);
            }
            top_wts[b * 9 + 8] = pf_sigmoid(lg[256]);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Phase 2: Prefix sum & 64-token tile construction across 256 experts
    if (tid == 0) {
        uint sum = 0, nt = 0;
        for (uint e = 0; e < 256; ++e) {
            uint c = atomic_load_explicit(&sh_cnt[e], memory_order_relaxed);
            grp->exp_off[e] = sum;
            grp->exp_cnt[e] = c;
            atomic_store_explicit(&sh_cur[e], sum, memory_order_relaxed);
            for (uint t0 = 0; t0 < c; t0 += 64) {
                uint rem = min(64u, c - t0);
                grp->tile_eid[nt] = uint16_t(e);
                grp->tile_off[nt] = uint16_t(sum + t0);
                grp->tile_cnt[nt] = uint16_t(rem);
                nt++;
            }
            sum += c;
        }
        grp->exp_off[256] = sum;
        grp->n_tiles = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Scatter token indices into contiguous expert buckets
    const uint total = B * 8;
    for (uint idx = tid; idx < total; idx += 256) {
        uint b = idx >> 3;
        uint k = idx & 7u;
        uint e = top_ids[idx];
        uint pos = atomic_fetch_add_explicit(&sh_cur[e], 1u, memory_order_relaxed);
        grp->pair_tok[pos] = uint16_t(b);
        grp->tok_slot_pos[idx] = uint16_t(pos);
    }
}

// Grid: (2048/4 = 512, B*8, 1) threads -> contiguous half X_pack[B*8, 2048]
kernel void pf_moe_gather_x_h_kernel(
        const device half4*     X_h    [[buffer(0)]], // [B, 2048] half
        const device PFMoeGroup* grp   [[buffer(1)]],
        device half4*           X_pack [[buffer(2)]], // [B*8, 2048] half
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 512) return;
    uint b = grp->pair_tok[gid.y];
    X_pack[(ulong)gid.y * 512 + gid.x] = X_h[(ulong)b * 512 + gid.x];
}

// Adaptive 16/32/64 x 64(32G + 32U) x 64 Metal 4.0 NAX MoE Gate+Up+SiLU!
// Grid: (512/32 = 16, max_tiles, 1), TG: 128 threads (4 simdgroups)
template<int BM_T>
static inline void run_pf_moe_gu_nax(
        const device uint4* Wg_q, const device half2* Wg_s,
        const device uint4* Wu_q, const device half2* Wu_s,
        device half* X_pack, device half* H_pack,
        threadgroup float* sh_GU,
        uint eid, uint base_off, uint t_rem, uint row0, uint tid) {
    threadgroup half* sh_W = (threadgroup half*)sh_GU; // 8 KB <= 16 KB!
    // Use 64 threads for Gate (lr=0..31, lc=0..1) and 64 threads for Up!
    const uint is_up = tid >> 6;        // 0 = Gate, 1 = Up
    const uint lr    = (tid >> 1) & 31u; // 0..31
    const uint lc    = tid & 1u;        // 0..1 (2 groups of 32 = 64 K)
    const ulong erow = (ulong)eid * 512 + (row0 + lr);

    auto gX = tensor<device half, dextents<int, 2>, tensor_inline>(
        X_pack + (ulong)base_off * 2048, dextents<int, 2>(2048, int(t_rem)));
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_W, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_T, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mX0 = gX.slice(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint ig0 = 0; ig0 < 64; ig0 += 2) {
        ulong idx = erow * 64 + ig0 + lc;
        uint4 q  = is_up ? Wu_q[idx] : Wg_q[idx];
        half2 sm = is_up ? Wu_s[idx] : Wg_s[idx];
        unpack_q4_1_32_h(q, sm, sh_W + (is_up * 32 + lr) * 64 + lc * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mX = gX.slice(int(ig0 * 32), 0);
        op.run(mX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tGU = tensor<threadgroup float, extents<int, 64, BM_T>, tensor_inline>(sh_GU, extents<int, 64, BM_T>());
    cT.store(tGU);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = (tid >> 5); t < t_rem; t += 4) {
        uint r = tid & 31u;
        float gv = sh_GU[t * 64 + r];
        float uv = sh_GU[t * 64 + 32 + r];
        H_pack[(ulong)(base_off + t) * 512 + row0 + r] = half(pf_silu(gv) * uv);
    }
}

kernel void pf_moe_gu_q4a_nax_kernel(
        const device uint4*      Wg_q   [[buffer(0)]],
        const device half2*      Wg_s   [[buffer(1)]],
        const device uint4*      Wu_q   [[buffer(2)]],
        const device half2*      Wu_s   [[buffer(3)]],
        device half*             X_pack [[buffer(4)]],
        device half*             H_pack [[buffer(5)]],
        const device PFMoeGroup* grp    [[buffer(6)]],
        uint2 tgp [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    uint tile = tgp.y;
    if (tile >= grp->n_tiles) return;
    uint row0     = tgp.x * 32;
    uint eid      = grp->tile_eid[tile];
    uint base_off = grp->tile_off[tile];
    uint t_rem    = grp->tile_cnt[tile];
    threadgroup float sh_GU[64 * 64]; // 16 KB (aliased as 8 KB sh_W during GEMM!)

    if (t_rem <= 16)      run_pf_moe_gu_nax<16>(Wg_q, Wg_s, Wu_q, Wu_s, X_pack, H_pack, sh_GU, eid, base_off, t_rem, row0, tid);
    else if (t_rem <= 32) run_pf_moe_gu_nax<32>(Wg_q, Wg_s, Wu_q, Wu_s, X_pack, H_pack, sh_GU, eid, base_off, t_rem, row0, tid);
    else                  run_pf_moe_gu_nax<64>(Wg_q, Wg_s, Wu_q, Wu_s, X_pack, H_pack, sh_GU, eid, base_off, t_rem, row0, tid);
}

// Adaptive 16/32/64 x 64 x 64 Metal 4.0 NAX MoE Down!
// Grid: (2048/64 = 32, max_tiles, 1), TG: 128 threads
template<int BM_T>
static inline void run_pf_moe_dn_nax(
        const device uint4* Wd_q, const device half2* Wd_s,
        device half* H_pack, device float* Y_pack,
        threadgroup half* sh_W,
        uint eid, uint base_off, uint t_rem, uint row0, uint tid) {
    const uint w_r = tid >> 1; // 0..63
    const uint w_c = tid & 1u; // 0..1 (2 groups of 32 = 64 K)
    const ulong erow = (ulong)eid * 2048 + (row0 + w_r);

    auto gH = tensor<device half, dextents<int, 2>, tensor_inline>(
        H_pack + (ulong)base_off * 512, dextents<int, 2>(512, int(t_rem)));
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_W, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_T, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mH0 = gH.slice(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mH0), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint ig0 = 0; ig0 < 16; ig0 += 2) {
        ulong idx = erow * 16 + ig0 + w_c;
        unpack_q4_1_32_h(Wd_q[idx], Wd_s[idx], sh_W + w_r * 64 + w_c * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mH = gH.slice(int(ig0 * 32), 0);
        op.run(mH, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto gY = tensor<device float, dextents<int, 2>, tensor_inline>(
        Y_pack + (ulong)base_off * 2048, dextents<int, 2>(2048, int(t_rem)));
    auto mY = gY.slice(int(row0), 0);
    cT.store(mY);
}

kernel void pf_moe_dn_q4a_nax_kernel(
        const device uint4*      Wd_q   [[buffer(0)]],
        const device half2*      Wd_s   [[buffer(1)]],
        device half*             H_pack [[buffer(2)]],
        device float*            Y_pack [[buffer(3)]],
        const device PFMoeGroup* grp    [[buffer(4)]],
        uint2 tgp [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    uint tile = tgp.y;
    if (tile >= grp->n_tiles) return;
    uint row0     = tgp.x * 64;
    uint eid      = grp->tile_eid[tile];
    uint base_off = grp->tile_off[tile];
    uint t_rem    = grp->tile_cnt[tile];
    threadgroup half sh_W[64 * 64]; // 8 KB

    if (t_rem <= 16)      run_pf_moe_dn_nax<16>(Wd_q, Wd_s, H_pack, Y_pack, sh_W, eid, base_off, t_rem, row0, tid);
    else if (t_rem <= 32) run_pf_moe_dn_nax<32>(Wd_q, Wd_s, H_pack, Y_pack, sh_W, eid, base_off, t_rem, row0, tid);
    else                  run_pf_moe_dn_nax<64>(Wd_q, Wd_s, H_pack, Y_pack, sh_W, eid, base_off, t_rem, row0, tid);
}

template<int BM_T>
static inline void run_pf_moe_dn_q8a_nax(
        const device char4* Wd_q, const device half* Wd_s,
        device half* H_pack, device float* Y_pack,
        threadgroup half* sh_W,
        uint eid, uint base_off, uint t_rem, uint row0, uint tid) {
    const uint w_r = tid >> 1; // 0..63
    const uint w_c = tid & 1u; // 0..1 (2 groups of 32 = 64 K)
    const ulong erow = (ulong)eid * 2048 + (row0 + w_r);

    auto gH = tensor<device half, dextents<int, 2>, tensor_inline>(
        H_pack + (ulong)base_off * 512, dextents<int, 2>(512, int(t_rem)));
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_W, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_T, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mH0 = gH.slice(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mH0), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint ig0 = 0; ig0 < 16; ig0 += 2) {
        ulong idx = erow * 16 + ig0 + w_c;
        unpack_q8a_32_h(Wd_q + idx * 8, Wd_s[idx], sh_W + w_r * 64 + w_c * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mH = gH.slice(int(ig0 * 32), 0);
        op.run(mH, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto gY = tensor<device float, dextents<int, 2>, tensor_inline>(
        Y_pack + (ulong)base_off * 2048, dextents<int, 2>(2048, int(t_rem)));
    auto mY = gY.slice(int(row0), 0);
    cT.store(mY);
}

kernel void pf_moe_dn_q8a_nax_kernel(
        const device char4*      Wd_q   [[buffer(0)]],
        const device half*       Wd_s   [[buffer(1)]],
        device half*             H_pack [[buffer(2)]],
        device float*            Y_pack [[buffer(3)]],
        const device PFMoeGroup* grp    [[buffer(4)]],
        uint2 tgp [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    uint tile = tgp.y;
    if (tile >= grp->n_tiles) return;
    uint row0     = tgp.x * 64;
    uint eid      = grp->tile_eid[tile];
    uint base_off = grp->tile_off[tile];
    uint t_rem    = grp->tile_cnt[tile];
    threadgroup half sh_W[64 * 64]; // 8 KB

    if (t_rem <= 16)      run_pf_moe_dn_q8a_nax<16>(Wd_q, Wd_s, H_pack, Y_pack, sh_W, eid, base_off, t_rem, row0, tid);
    else if (t_rem <= 32) run_pf_moe_dn_q8a_nax<32>(Wd_q, Wd_s, H_pack, Y_pack, sh_W, eid, base_off, t_rem, row0, tid);
    else                  run_pf_moe_dn_q8a_nax<64>(Wd_q, Wd_s, H_pack, Y_pack, sh_W, eid, base_off, t_rem, row0, tid);
}

// Shared Expert SiLU(gate)*up -> half [B, 512]: Grid (512/64 = 8, B, 1), TG: 64
kernel void pf_silu_mul_f16_kernel(
        const device float* gate  [[buffer(0)]],
        const device float* up    [[buffer(1)]],
        device half*        out_h [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, b = gid.y;
    if (j >= 512) return;
    ulong idx = (ulong)b * 512 + j;
    out_h[idx] = half(pf_silu(gate[idx]) * up[idx]);
}

// Final MoE Weighted Reduce (8 routed + 1 shared) + HC Inject! Grid: (2048/64 = 32, B, 1), TG: 64
kernel void pf_moe_reduce_hc_kernel(
        const device float*      Y_pack  [[buffer(0)]], // [B*8, 2048] float
        const device float*      sh_dn   [[buffer(1)]], // [B, 2048] float
        const device PFMoeGroup* grp     [[buffer(2)]],
        const device float*      top_wts [[buffer(3)]], // [B, 9]
        const device float*      lo_inj  [[buffer(4)]], // [B, 260]
        device float*            res_hc  [[buffer(5)]], // [B, 8192]
        uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.x, b = gid.y;
    if (row >= 2048) return;
    float tot = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        uint pos = grp->tok_slot_pos[b * 8 + k];
        tot += top_wts[b * 9 + k] * Y_pack[(ulong)pos * 2048 + row];
    }
    tot += top_wts[b * 9 + 8] * sh_dn[(ulong)b * 2048 + row];
    const device float* inj = lo_inj + (ulong)b * 260 + 256;
    device float* dst = res_hc + (ulong)b * 8192;
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        dst[c * 2048 + row] += (2.0f * pf_sigmoid(inj[c])) * tot;
    }
}

// ============================================================================
// 8. Batch-B MTP Input Prep (for blazing-fast NAX prefill of blk.40 MTP KV!)
// ============================================================================
// Grid: (2, B, 1), TG: 256 threads -> outputs e_norm_h [B, 2048] and h_norm_h [B, 4, 2048]
kernel void pf_mtp_eh_norm_f16_kernel(
        const device float* tok_emb [[buffer(0)]], // [B, 2048]
        const device float* h_in    [[buffer(1)]], // [B, 8192]
        const device float* w_enorm [[buffer(2)]],
        const device float* w_hnorm [[buffer(3)]],
        device half*        e_h     [[buffer(4)]], // [B, 2048]
        device half*        h_h     [[buffer(5)]], // [B, 4, 2048]
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sid  [[simdgroup_index_in_threadgroup]],
        uint  lid  [[thread_index_in_simdgroup]]) {
    threadgroup float s_sum[8];
    threadgroup float s_inv;
    uint kind = tgid.x, b = tgid.y;
    if (kind == 0) {
        const device float* src = tok_emb + (ulong)b * 2048;
        device half* dst = e_h + (ulong)b * 2048;
        float ps = 0.0f;
        for (uint i = tid; i < 2048; i += 256) { float v = src[i]; ps += v * v; }
        ps = simd_sum(ps);
        if (lid == 0) s_sum[sid] = ps;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) s_inv = rsqrt((s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7]) * (1.0f / 2048.0f) + PF_RMS_EPS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = s_inv;
        for (uint i = tid; i < 2048; i += 256) dst[i] = half(src[i] * inv * w_enorm[i]);
    } else {
        const device float* src = h_in + (ulong)b * 8192;
        device half* dst = h_h + (ulong)b * 8192;
        float ps = 0.0f;
        for (uint i = tid; i < 8192; i += 256) { float v = src[i]; ps += v * v; }
        ps = simd_sum(ps);
        if (lid == 0) s_sum[sid] = ps;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) s_inv = rsqrt((s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7]) * (1.0f / 8192.0f) + PF_RMS_EPS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = s_inv;
        for (uint i = tid; i < 8192; i += 256) dst[i] = half(src[i] * inv * w_hnorm[i]);
    }
}

// Pack [B*4, 4096] half = concat(e_h[b], h_h[b, c]) so eh_proj [2048, 4096] runs in 1 NAX GEMM!
// Grid: (4096/4 = 1024, B*4, 1)
kernel void pf_mtp_eh_concat_kernel(
        const device half4* e_h [[buffer(0)]], // [B, 512] half4
        const device half4* h_h [[buffer(1)]], // [B*4, 512] half4
        device half4*       cat [[buffer(2)]], // [B*4, 1024] half4
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1024) return;
    uint bc = gid.y;
    uint b  = bc >> 2;
    if (gid.x < 512) cat[(ulong)bc * 1024 + gid.x] = e_h[(ulong)b * 512 + gid.x];
    else             cat[(ulong)bc * 1024 + gid.x] = h_h[(ulong)bc * 512 + (gid.x - 512)];
}
