#pragma once
// ============================================================================
// Qwen4-35B-A3B Track E — Native Zero-Dependency Metal 4.0 NAX Vision Engine
//   Loads mmproj-F16.gguf (447M, 27L ViT, D=1152, FF=4304, H=16, HD=72,
//   patch=16, 48x48 pos embed, 2x2 qwen3vl_merger -> D_llm=2048).
//   Uses Apple ImageIO + CoreGraphics for decode/resize + Metal 4.0 NAX!
// ============================================================================
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>

#include "gguf.hpp"
#include "repack.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct VisPatchParamsHost {
    uint32_t W_new, H_new, gw, gh;
};
struct VisGemmParamsHost {
    uint32_t N, M, K, mode;
};
struct VisRopeParamsHost {
    uint32_t N, gw, gh;
    float    inv_sqrt_hd;
};
struct VisAttnParamsHost {
    uint32_t N;
};
struct VisMergeParamsHost {
    uint32_t gw, gh, mw, mh;
};

struct Qwen4VisionEngine {
    static constexpr uint32_t VIS_LAYERS  = 27;
    static constexpr uint32_t VIS_D       = 1152;
    static constexpr uint32_t VIS_FF      = 4304;
    static constexpr uint32_t VIS_H       = 16;
    static constexpr uint32_t VIS_HD      = 72;
    static constexpr uint32_t VIS_PATCH   = 16;
    static constexpr uint32_t VIS_MERGE   = 2;
    static constexpr uint32_t VIS_LLM_D   = 2048;
    static constexpr uint32_t VIS_MAX_PIX = 1024 * 1024; // 1,048,576 -> max 4,096 patches / 1,024 merged toks
    static constexpr uint32_t VIS_MIN_PIX = 32 * 32 * 4;

    bool ready = false;
    id<MTLDevice>       device  = nil;
    id<MTLCommandQueue> queue   = nil;
    id<MTLLibrary>      lib_vis = nil;

    id<MTLComputePipelineState> pso_extract_patches = nil;
    id<MTLComputePipelineState> pso_add_pos_embed   = nil;
    id<MTLComputePipelineState> pso_layernorm_f16   = nil;
    id<MTLComputePipelineState> pso_gemm_f16_nax    = nil;
    id<MTLComputePipelineState> pso_qkv_rope_pack   = nil;
    id<MTLComputePipelineState> pso_flash_attn_nax  = nil;
    id<MTLComputePipelineState> pso_spatial_merge   = nil;

    // Single contiguous GPU weight buffer holding all mmproj FP16 matrices & F32 norms/biases
    id<MTLBuffer> buf_weights = nil;
    size_t off_patch_w = 0, off_patch_b = 0;
    size_t off_pos_emb = 0;
    size_t off_post_ln_w = 0, off_post_ln_b = 0;
    size_t off_mm0_w = 0, off_mm0_b = 0;
    size_t off_mm2_w = 0, off_mm2_b = 0;

    struct VisLayerOffs {
        size_t ln1_w, ln1_b;
        size_t qkv_w, qkv_b;
        size_t out_w, out_b;
        size_t ln2_w, ln2_b;
        size_t up_w,  up_b;
        size_t dn_w,  dn_b;
    } layers[VIS_LAYERS] = {};

    // Reusable scratch buffers (sized for N_max = 4096 patches)
    uint32_t cap_patches = 0;
    id<MTLBuffer> buf_rgb       = nil; // [MAX_PIX * 3] u8 Shared
    id<MTLBuffer> buf_patches_h = nil; // [N, 768] f16
    id<MTLBuffer> buf_x_f32     = nil; // [N, 1152] f32
    id<MTLBuffer> buf_x_h       = nil; // [N, 1152] f16
    id<MTLBuffer> buf_qkv_f32   = nil; // [N, 3456] f32
    id<MTLBuffer> buf_q_h       = nil; // [16, N, 72] f16
    id<MTLBuffer> buf_k_h       = nil; // [16, N, 72] f16
    id<MTLBuffer> buf_v_h       = nil; // [16, N, 72] f16
    id<MTLBuffer> buf_attn_h    = nil; // [N, 1152] f16
    id<MTLBuffer> buf_ff_h      = nil; // [N, 4304] f16
    id<MTLBuffer> buf_merge_h   = nil; // [N/4, 4608] f16
    id<MTLBuffer> buf_mm0_h     = nil; // [N/4, 4608] f16
    id<MTLBuffer> buf_out_f32   = nil; // [N/4, 2048] f32 Shared

    // Content-hash LRU cache (8 images) -> < 0.01 ms on multi-turn image reuse!
    struct ImgCacheEntry {
        uint64_t hash = 0;
        uint32_t mh = 0, mw = 0;
        std::vector<float> embeds;
    };
    static constexpr size_t MAX_IMG_CACHE = 8;
    std::vector<ImgCacheEntry> img_cache;

    static inline uint64_t fnv1a_bytes(const uint8_t* p, size_t n) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
        return h ? h : 1ULL;
    }

    void ensure_scratch(uint32_t n_patches) {
        if (n_patches <= cap_patches) return;
        cap_patches = std::max<uint32_t>(4096, ((n_patches + 255) / 256) * 256);
        uint32_t n_m = (cap_patches + 3) / 4;
        auto mk = [&](size_t sz, MTLResourceOptions ro = MTLResourceStorageModePrivate) {
            return [device newBufferWithLength:std::max<size_t>(sz, 256) options:ro];
        };
        buf_rgb       = mk((size_t)cap_patches * 256 * 3, MTLResourceStorageModeShared);
        buf_patches_h = mk((size_t)cap_patches * 768 * sizeof(uint16_t));
        buf_x_f32     = mk((size_t)cap_patches * VIS_D * sizeof(float));
        buf_x_h       = mk((size_t)cap_patches * VIS_D * sizeof(uint16_t));
        buf_qkv_f32   = mk((size_t)cap_patches * 3 * VIS_D * sizeof(float));
        buf_q_h       = mk((size_t)VIS_H * cap_patches * VIS_HD * sizeof(uint16_t));
        buf_k_h       = mk((size_t)VIS_H * cap_patches * VIS_HD * sizeof(uint16_t));
        buf_v_h       = mk((size_t)VIS_H * cap_patches * VIS_HD * sizeof(uint16_t));
        buf_attn_h    = mk((size_t)cap_patches * VIS_D * sizeof(uint16_t));
        buf_ff_h      = mk((size_t)cap_patches * VIS_FF * sizeof(uint16_t));
        buf_merge_h   = mk((size_t)n_m * 4 * VIS_D * sizeof(uint16_t));
        buf_mm0_h     = mk((size_t)n_m * 4 * VIS_D * sizeof(uint16_t));
        buf_out_f32   = mk((size_t)n_m * VIS_LLM_D * sizeof(float), MTLResourceStorageModeShared);
    }

    void init(id<MTLDevice> dev, id<MTLCommandQueue> q,
              const std::string& mmproj_path,
              const std::string& vision_metal_path) {
        auto t0 = std::chrono::steady_clock::now();
        device = dev;
        queue  = q;

        // 1. Compile Metal 4.0 NAX Vision Shader
        {
            std::ifstream vf(vision_metal_path);
            if (!vf) throw std::runtime_error("Cannot open vision Metal shader: " + vision_metal_path);
            std::stringstream vss;
            vss << vf.rdbuf();
            NSString* src = [NSString stringWithUTF8String:vss.str().c_str()];
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.mathMode = MTLMathModeFast;
            opts.languageVersion = MTLLanguageVersion4_0;
            NSError* err = nil;
            lib_vis = [device newLibraryWithSource:src options:opts error:&err];
            if (!lib_vis) {
                throw std::runtime_error(std::string("Vision Metal 4.0 compile error: ") +
                                         [[err localizedDescription] UTF8String]);
            }
        }
        auto mk_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib_vis newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) throw std::runtime_error(std::string("Missing vision kernel: ") + name);
            NSError* err = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) throw std::runtime_error(std::string("Vision PSO failed: ") + name);
            return pso;
        };
        pso_extract_patches = mk_pso("vis_extract_patches_kernel");
        pso_add_pos_embed   = mk_pso("vis_add_pos_embed_kernel");
        pso_layernorm_f16   = mk_pso("vis_layernorm_f16_kernel");
        pso_gemm_f16_nax    = mk_pso("vis_gemm_f16_nax_kernel");
        pso_qkv_rope_pack   = mk_pso("vis_qkv_rope_pack_kernel");
        pso_flash_attn_nax  = mk_pso("vis_flash_attn_nax_kernel");
        pso_spatial_merge   = mk_pso("vis_spatial_merge_f16_kernel");

        // 2. Load mmproj-F16.gguf and pack into 1 aligned GPU buffer
        qwen4::GGUFModel mg;
        mg.open(mmproj_path);

        size_t cursor = 0;
        auto plan = [&](size_t bytes) -> size_t {
            cursor = (cursor + 255) & ~size_t(255);
            size_t off = cursor;
            cursor += bytes;
            return off;
        };

        off_patch_w   = plan((size_t)VIS_D * 768 * sizeof(uint16_t));
        off_patch_b   = plan((size_t)VIS_D * sizeof(float));
        off_pos_emb   = plan((size_t)2304 * VIS_D * sizeof(float));
        off_post_ln_w = plan((size_t)VIS_D * sizeof(float));
        off_post_ln_b = plan((size_t)VIS_D * sizeof(float));
        off_mm0_w     = plan((size_t)4608 * 4608 * sizeof(uint16_t));
        off_mm0_b     = plan((size_t)4608 * sizeof(float));
        off_mm2_w     = plan((size_t)VIS_LLM_D * 4608 * sizeof(uint16_t));
        off_mm2_b     = plan((size_t)VIS_LLM_D * sizeof(float));

        for (uint32_t il = 0; il < VIS_LAYERS; ++il) {
            auto& L = layers[il];
            L.ln1_w = plan(VIS_D * sizeof(float));
            L.ln1_b = plan(VIS_D * sizeof(float));
            L.qkv_w = plan((size_t)3 * VIS_D * VIS_D * sizeof(uint16_t));
            L.qkv_b = plan(3 * VIS_D * sizeof(float));
            L.out_w = plan((size_t)VIS_D * VIS_D * sizeof(uint16_t));
            L.out_b = plan(VIS_D * sizeof(float));
            L.ln2_w = plan(VIS_D * sizeof(float));
            L.ln2_b = plan(VIS_D * sizeof(float));
            L.up_w  = plan((size_t)VIS_FF * VIS_D * sizeof(uint16_t));
            L.up_b  = plan(VIS_FF * sizeof(float));
            L.dn_w  = plan((size_t)VIS_D * VIS_FF * sizeof(uint16_t));
            L.dn_b  = plan(VIS_D * sizeof(float));
        }

        buf_weights = [device newBufferWithLength:cursor options:MTLResourceStorageModeShared];
        if (!buf_weights) throw std::runtime_error("Failed to allocate vision weight buffer");
        uint8_t* dst_base = (uint8_t*)[buf_weights contents];

        auto copy_f32 = [&](size_t off, const std::string& name) {
            const auto& ti = mg.get_tensor(name);
            auto v = qwen4::dequantize_tensor_f32(ti, mg.tensor_ptr(name));
            std::memcpy(dst_base + off, v.data(), v.size() * sizeof(float));
        };
        auto copy_f16 = [&](size_t off, const std::string& name) {
            const auto& ti = mg.get_tensor(name);
            if (ti.type == qwen4::GGML_TYPE_F16) {
                std::memcpy(dst_base + off, mg.tensor_ptr(name), ti.nbytes);
            } else {
                auto v = qwen4::dequantize_tensor_f16(ti, mg.tensor_ptr(name));
                std::memcpy(dst_base + off, v.data(), v.size() * sizeof(uint16_t));
            }
        };

        // Pre-sum Conv3d temporal frame 0 + frame 1 weights for still images!
        {
            const auto& t0 = mg.get_tensor("v.patch_embd.weight");
            auto w0 = qwen4::dequantize_tensor_f32(t0, mg.tensor_ptr("v.patch_embd.weight"));
            if (mg.has_tensor("v.patch_embd.weight.1")) {
                const auto& t1 = mg.get_tensor("v.patch_embd.weight.1");
                auto w1 = qwen4::dequantize_tensor_f32(t1, mg.tensor_ptr("v.patch_embd.weight.1"));
                for (size_t i = 0; i < w0.size(); ++i) w0[i] += w1[i];
            }
            uint16_t* dst = (uint16_t*)(dst_base + off_patch_w);
            for (size_t i = 0; i < w0.size(); ++i) dst[i] = qwen4::fp32_to_fp16(w0[i]);
        }
        copy_f32(off_patch_b,   "v.patch_embd.bias");
        copy_f32(off_pos_emb,   "v.position_embd.weight");
        copy_f32(off_post_ln_w, "v.post_ln.weight");
        copy_f32(off_post_ln_b, "v.post_ln.bias");
        copy_f16(off_mm0_w,     "mm.0.weight");
        copy_f32(off_mm0_b,     "mm.0.bias");
        copy_f16(off_mm2_w,     "mm.2.weight");
        copy_f32(off_mm2_b,     "mm.2.bias");

        for (uint32_t il = 0; il < VIS_LAYERS; ++il) {
            std::string p = "v.blk." + std::to_string(il) + ".";
            auto& L = layers[il];
            copy_f32(L.ln1_w, p + "ln1.weight");
            copy_f32(L.ln1_b, p + "ln1.bias");
            copy_f16(L.qkv_w, p + "attn_qkv.weight");
            copy_f32(L.qkv_b, p + "attn_qkv.bias");
            copy_f16(L.out_w, p + "attn_out.weight");
            copy_f32(L.out_b, p + "attn_out.bias");
            copy_f32(L.ln2_w, p + "ln2.weight");
            copy_f32(L.ln2_b, p + "ln2.bias");
            copy_f16(L.up_w,  p + "ffn_up.weight");
            copy_f32(L.up_b,  p + "ffn_up.bias");
            copy_f16(L.dn_w,  p + "ffn_down.weight");
            copy_f32(L.dn_b,  p + "ffn_down.bias");
        }

        ensure_scratch(4096);
        ready = true;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[qwen4-vision] Ready on Metal 4.0 NAX (27L ViT, %.1f MB loaded in %.0f ms)\n",
                (double)cursor / 1e6, ms);
    }

    static void smart_resize(uint32_t W_orig, uint32_t H_orig, uint32_t& W_new, uint32_t& H_new) {
        const double factor = 32.0; // patch(16) * merge(2)
        // Round-to-even matches PyTorch / Qwen3-VL smart_resize (e.g. 720 -> 704, 900 -> 896)
        long h_bar = std::max<long>(32, (long)std::nearbyint((double)H_orig / factor) * 32);
        long w_bar = std::max<long>(32, (long)std::nearbyint((double)W_orig / factor) * 32);
        if ((uint64_t)h_bar * (uint64_t)w_bar > VIS_MAX_PIX) {
            double beta = std::sqrt((double)((uint64_t)H_orig * W_orig) / (double)VIS_MAX_PIX);
            h_bar = std::max<long>(32, (long)std::floor((double)H_orig / beta / factor) * 32);
            w_bar = std::max<long>(32, (long)std::floor((double)W_orig / beta / factor) * 32);
        } else if ((uint64_t)h_bar * (uint64_t)w_bar < VIS_MIN_PIX) {
            double beta = std::sqrt((double)VIS_MIN_PIX / (double)std::max<uint64_t>(1, (uint64_t)H_orig * W_orig));
            h_bar = std::max<long>(32, (long)std::ceil((double)H_orig * beta / factor) * 32);
            w_bar = std::max<long>(32, (long)std::ceil((double)W_orig * beta / factor) * 32);
        }
        W_new = (uint32_t)w_bar;
        H_new = (uint32_t)h_bar;
    }

    void encode_gemm(
            id<MTLComputeCommandEncoder> enc,
            id<MTLBuffer> X_h,
            size_t w_off, size_t b_off,
            id<MTLBuffer> res_in,
            id<MTLBuffer> Y_f32, id<MTLBuffer> Y_h,
            uint32_t N, uint32_t M, uint32_t K, uint32_t mode) {
        VisGemmParamsHost gp{N, M, K, mode};
        [enc setComputePipelineState:pso_gemm_f16_nax];
        [enc setBuffer:X_h offset:0 atIndex:0];
        [enc setBuffer:buf_weights offset:w_off atIndex:1];
        [enc setBuffer:buf_weights offset:b_off atIndex:2];
        [enc setBuffer:(res_in ? res_in : buf_x_f32) offset:0 atIndex:3];
        [enc setBuffer:(Y_f32  ? Y_f32  : buf_x_f32) offset:0 atIndex:4];
        [enc setBuffer:(Y_h    ? Y_h    : buf_x_h)   offset:0 atIndex:5];
        [enc setBytes:&gp length:sizeof(VisGemmParamsHost) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, (N + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Decode raw PNG/JPEG bytes & run full 27-layer Metal 4.0 NAX ViT + 2x2 Merger!
    // Returns merged embeddings [mh * mw, 2048] FP32.
    void encode_image_bytes(
            const uint8_t* img_bytes,
            size_t n_bytes,
            std::vector<float>& out_embeds,
            uint32_t& out_mh,
            uint32_t& out_mw,
            double& out_ms) {
        if (!ready) throw std::runtime_error("Vision encoder not loaded (--mmproj required)");
        auto t0 = std::chrono::steady_clock::now();

        // 0. Check content-hash LRU cache (< 0.01 ms on warm multi-turn reuse!)
        uint64_t h = fnv1a_bytes(img_bytes, n_bytes);
        for (const auto& e : img_cache) {
            if (e.hash == h) {
                out_embeds = e.embeds;
                out_mh     = e.mh;
                out_mw     = e.mw;
                out_ms     = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return;
            }
        }

        // 1. Decode & smart-resize via Apple ImageIO + CoreGraphics
        uint32_t W_new = 0, H_new = 0;
        @autoreleasepool {
            CFDataRef cfData = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, img_bytes, (CFIndex)n_bytes, kCFAllocatorNull);
            CGImageSourceRef src = cfData ? CGImageSourceCreateWithData(cfData, nullptr) : nullptr;
            CGImageRef cgImg = src ? CGImageSourceCreateImageAtIndex(src, 0, nullptr) : nullptr;
            if (!cgImg) {
                if (src) CFRelease(src);
                if (cfData) CFRelease(cfData);
                throw std::runtime_error("ImageIO failed to decode image bytes");
            }
            uint32_t W_orig = (uint32_t)CGImageGetWidth(cgImg);
            uint32_t H_orig = (uint32_t)CGImageGetHeight(cgImg);
            smart_resize(W_orig, H_orig, W_new, H_new);

            uint32_t n_patches = (W_new / VIS_PATCH) * (H_new / VIS_PATCH);
            ensure_scratch(n_patches);

            std::vector<uint8_t> rgba((size_t)W_new * H_new * 4, 255);
            CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
            CGContextRef ctx = CGBitmapContextCreate(
                rgba.data(), W_new, H_new, 8, (size_t)W_new * 4, cs,
                (uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big);
            // Composite onto white background before drawing (matches PIL/mtmd for transparent PNGs)
            CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
            CGContextFillRect(ctx, CGRectMake(0, 0, W_new, H_new));
            CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
            CGContextDrawImage(ctx, CGRectMake(0, 0, W_new, H_new), cgImg);

            CGContextRelease(ctx);
            CGColorSpaceRelease(cs);
            CGImageRelease(cgImg);
            CFRelease(src);
            CFRelease(cfData);

            // Strip alpha -> packed RGB directly in buf_rgb Shared buffer
            uint8_t* rgb_dst = (uint8_t*)[buf_rgb contents];
            const size_t npix = (size_t)W_new * H_new;
            for (size_t i = 0; i < npix; ++i) {
                rgb_dst[i * 3 + 0] = rgba[i * 4 + 0];
                rgb_dst[i * 3 + 1] = rgba[i * 4 + 1];
                rgb_dst[i * 3 + 2] = rgba[i * 4 + 2];
            }
        }

        const uint32_t gw = W_new / VIS_PATCH;
        const uint32_t gh = H_new / VIS_PATCH;
        const uint32_t N  = gw * gh;
        const uint32_t mw = gw / VIS_MERGE;
        const uint32_t mh = gh / VIS_MERGE;
        const uint32_t Nm = mw * mh;

        // 2. Execute entire 27-layer ViT + 2x2 Merger in ONE Metal 4.0 NAX command buffer!
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 2a. Patch extract + Patch Conv3d(sum) GEMM + 48x48 Bilinear Pos Embed
            VisPatchParamsHost pp{W_new, H_new, gw, gh};
            [enc setComputePipelineState:pso_extract_patches];
            [enc setBuffer:buf_rgb       offset:0 atIndex:0];
            [enc setBuffer:buf_patches_h offset:0 atIndex:1];
            [enc setBytes:&pp length:sizeof(VisPatchParamsHost) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_gemm(enc, buf_patches_h, off_patch_w, off_patch_b, nil, buf_x_f32, nil, N, VIS_D, 768, 0);

            [enc setComputePipelineState:pso_add_pos_embed];
            [enc setBuffer:buf_x_f32   offset:0 atIndex:0];
            [enc setBuffer:buf_weights offset:off_pos_emb atIndex:1];
            [enc setBytes:&pp length:sizeof(VisPatchParamsHost) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2b. All 27 ViT Transformer Blocks on Metal 4.0 NAX!
            VisRopeParamsHost rp{N, gw, gh, 1.0f / std::sqrt((float)VIS_HD)};
            VisAttnParamsHost ap{N};

            for (uint32_t il = 0; il < VIS_LAYERS; ++il) {
                const auto& L = layers[il];

                // LN1 -> x_h
                [enc setComputePipelineState:pso_layernorm_f16];
                [enc setBuffer:buf_x_f32   offset:0 atIndex:0];
                [enc setBuffer:buf_weights offset:L.ln1_w atIndex:1];
                [enc setBuffer:buf_weights offset:L.ln1_b atIndex:2];
                [enc setBuffer:buf_x_h     offset:0 atIndex:3];
                [enc setBytes:&N length:sizeof(uint32_t) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Fused QKV NAX GEMM [N, 1152] -> [N, 3456] FP32 (lossless pre-RoPE!)
                encode_gemm(enc, buf_x_h, L.qkv_w, L.qkv_b, nil, buf_qkv_f32, nil, N, 3 * VIS_D, VIS_D, 0);

                // 2D Vision RoPE + Head-Major Half Pack [16, N, 72]
                [enc setComputePipelineState:pso_qkv_rope_pack];
                [enc setBuffer:buf_qkv_f32 offset:0 atIndex:0];
                [enc setBuffer:buf_q_h     offset:0 atIndex:1];
                [enc setBuffer:buf_k_h     offset:0 atIndex:2];
                [enc setBuffer:buf_v_h     offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(VisRopeParamsHost) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(VIS_H, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                // Bidirectional Metal 4.0 NAX FlashAttention -> buf_attn_h [N, 1152] half
                [enc setComputePipelineState:pso_flash_attn_nax];
                [enc setBuffer:buf_q_h    offset:0 atIndex:0];
                [enc setBuffer:buf_k_h    offset:0 atIndex:1];
                [enc setBuffer:buf_v_h    offset:0 atIndex:2];
                [enc setBuffer:buf_attn_h offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(VisAttnParamsHost) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(VIS_H, (N + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // attn_out + residual -> buf_x_f32
                encode_gemm(enc, buf_attn_h, L.out_w, L.out_b, buf_x_f32, buf_x_f32, nil, N, VIS_D, VIS_D, 2);

                // LN2 -> x_h
                [enc setComputePipelineState:pso_layernorm_f16];
                [enc setBuffer:buf_x_f32   offset:0 atIndex:0];
                [enc setBuffer:buf_weights offset:L.ln2_w atIndex:1];
                [enc setBuffer:buf_weights offset:L.ln2_b atIndex:2];
                [enc setBuffer:buf_x_h     offset:0 atIndex:3];
                [enc setBytes:&N length:sizeof(uint32_t) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // ffn_up + gelu_tanh -> buf_ff_h [N, 4304] half
                encode_gemm(enc, buf_x_h, L.up_w, L.up_b, nil, nil, buf_ff_h, N, VIS_FF, VIS_D, 1);

                // ffn_down + residual -> buf_x_f32
                encode_gemm(enc, buf_ff_h, L.dn_w, L.dn_b, buf_x_f32, buf_x_f32, nil, N, VIS_D, VIS_FF, 2);
            }

            // 2c. v.post_ln -> x_h, then 2x2 Spatial Merge -> [Nm, 4608] half
            [enc setComputePipelineState:pso_layernorm_f16];
            [enc setBuffer:buf_x_f32   offset:0 atIndex:0];
            [enc setBuffer:buf_weights offset:off_post_ln_w atIndex:1];
            [enc setBuffer:buf_weights offset:off_post_ln_b atIndex:2];
            [enc setBuffer:buf_x_h     offset:0 atIndex:3];
            [enc setBytes:&N length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            VisMergeParamsHost mp{gw, gh, mw, mh};
            [enc setComputePipelineState:pso_spatial_merge];
            [enc setBuffer:buf_x_h     offset:0 atIndex:0];
            [enc setBuffer:buf_merge_h offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(VisMergeParamsHost) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(Nm, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2d. qwen3vl_merger MLP: mm.0 (4608->4608 + GELU) -> mm.2 (4608->2048 F32)
            encode_gemm(enc, buf_merge_h, off_mm0_w, off_mm0_b, nil, nil, buf_mm0_h, Nm, 4608, 4608, 1);
            encode_gemm(enc, buf_mm0_h,   off_mm2_w, off_mm2_b, nil, buf_out_f32, nil, Nm, VIS_LLM_D, 4608, 0);

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        out_mh = mh;
        out_mw = mw;
        out_embeds.resize((size_t)Nm * VIS_LLM_D);
        std::memcpy(out_embeds.data(), [buf_out_f32 contents], out_embeds.size() * sizeof(float));

        if (img_cache.size() >= MAX_IMG_CACHE) img_cache.erase(img_cache.begin());
        img_cache.push_back(ImgCacheEntry{h, mh, mw, out_embeds});

        out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
};
