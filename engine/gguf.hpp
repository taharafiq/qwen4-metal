#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace qwen4 {

enum GGMLType : uint32_t {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
    GGML_TYPE_MXFP4   = 39,
    GGML_TYPE_NVFP4   = 40,
};

inline size_t ggml_type_block_size(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:    return 1;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:   return 32;
        case GGML_TYPE_NVFP4:   return 64;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_M:   return 256;
        default:                return 1;
    }
}

inline size_t ggml_type_byte_size(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32:     return 4;
        case GGML_TYPE_F16:     return 2;
        case GGML_TYPE_BF16:    return 2;
        case GGML_TYPE_Q4_0:    return 18;
        case GGML_TYPE_Q4_1:    return 20;
        case GGML_TYPE_Q5_0:    return 22;
        case GGML_TYPE_Q5_1:    return 24;
        case GGML_TYPE_Q8_0:    return 34;
        case GGML_TYPE_Q8_1:    return 36;
        case GGML_TYPE_Q2_K:    return 84;
        case GGML_TYPE_Q3_K:    return 110;
        case GGML_TYPE_Q4_K:    return 144;
        case GGML_TYPE_Q5_K:    return 176;
        case GGML_TYPE_Q6_K:    return 210;
        case GGML_TYPE_Q8_K:    return 292;
        case GGML_TYPE_IQ2_XXS: return 66;
        case GGML_TYPE_IQ2_XS:  return 74;
        case GGML_TYPE_IQ3_XXS: return 98;
        case GGML_TYPE_IQ1_S:   return 50;
        case GGML_TYPE_IQ4_NL:  return 18;
        case GGML_TYPE_IQ3_S:   return 110;
        case GGML_TYPE_IQ2_S:   return 82;
        case GGML_TYPE_IQ4_XS:  return 136;
        case GGML_TYPE_IQ1_M:   return 56;
        case GGML_TYPE_MXFP4:   return 17;
        case GGML_TYPE_NVFP4:   return 36;
        default:                return 0;
    }
}

struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t abs_offset = 0;
    uint64_t nbytes = 0;
    int shard_idx = 0;
};

struct GGUFValue {
    uint32_t type = 0;
    int64_t i64 = 0;
    uint64_t u64 = 0;
    double f64 = 0.0;
    bool b = false;
    std::string str;
    std::vector<int64_t> arr_i;
    std::vector<uint64_t> arr_u;
    std::vector<double> arr_f;
    std::vector<bool> arr_b;
    std::vector<std::string> arr_s;
};

class GGUFShard {
public:
    int fd = -1;
    void* base = nullptr;
    size_t file_size = 0;
    uint64_t data_offset = 0;
    std::unordered_map<std::string, GGUFValue> kv;
    std::vector<GGUFTensorInfo> tensor_list;

    GGUFShard() = default;
    ~GGUFShard() { close_file(); }
    GGUFShard(const GGUFShard&) = delete;
    GGUFShard& operator=(const GGUFShard&) = delete;

    void close_file() {
        if (base && base != MAP_FAILED) { munmap(base, file_size); base = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
    }

    void open(const std::string& path, int shard_idx = 0, bool advise_willneed = false) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open GGUF: " + path);
        struct stat st;
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        file_size = (size_t)st.st_size;
        base = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { base = nullptr; throw std::runtime_error("mmap failed: " + path); }
        if (advise_willneed) madvise(base, file_size, MADV_WILLNEED);

        const uint8_t* p = (const uint8_t*)base;
        const uint8_t* end = p + file_size;
        auto read_pod = [&](auto& v) {
            if (p + sizeof(v) > end) throw std::runtime_error("GGUF truncated");
            std::memcpy(&v, p, sizeof(v));
            p += sizeof(v);
        };
        auto read_str = [&]() -> std::string {
            uint64_t len = 0;
            read_pod(len);
            if (p + len > end) throw std::runtime_error("GGUF string truncated");
            std::string s((const char*)p, (size_t)len);
            p += len;
            return s;
        };

        char magic[4];
        if (p + 4 > end) throw std::runtime_error("GGUF too small");
        std::memcpy(magic, p, 4);
        p += 4;
        if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Not a GGUF file: " + path);

        uint32_t version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        read_pod(version);
        read_pod(n_tensors);
        read_pod(n_kv);

        auto read_scalar = [&](uint32_t vt, GGUFValue& out, bool store) {
            out.type = vt;
            switch (vt) {
                case 0:  { uint8_t x;  read_pod(x); if (store) { out.u64 = x; out.i64 = x; } break; }
                case 1:  { int8_t x;   read_pod(x); if (store) { out.i64 = x; } break; }
                case 2:  { uint16_t x; read_pod(x); if (store) { out.u64 = x; out.i64 = x; } break; }
                case 3:  { int16_t x;  read_pod(x); if (store) { out.i64 = x; } break; }
                case 4:  { uint32_t x; read_pod(x); if (store) { out.u64 = x; out.i64 = x; } break; }
                case 5:  { int32_t x;  read_pod(x); if (store) { out.i64 = x; } break; }
                case 6:  { float x;    read_pod(x); if (store) { out.f64 = x; } break; }
                case 7:  { uint8_t x;  read_pod(x); if (store) { out.b = (x != 0); } break; }
                case 8:  { std::string s = read_str(); if (store) out.str = std::move(s); break; }
                case 10: { uint64_t x; read_pod(x); if (store) { out.u64 = x; out.i64 = (int64_t)x; } break; }
                case 11: { int64_t x;  read_pod(x); if (store) { out.i64 = x; out.u64 = (uint64_t)x; } break; }
                case 12: { double x;   read_pod(x); if (store) { out.f64 = x; } break; }
                default: throw std::runtime_error("Unsupported GGUF scalar type: " + std::to_string(vt));
            }
        };

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = read_str();
            uint32_t vt = 0;
            read_pod(vt);
            bool store = (key.rfind("tokenizer.ggml.", 0) != 0) ||
                         key == "tokenizer.ggml.eos_token_id" || key == "tokenizer.ggml.eot_token_id" ||
                         key == "tokenizer.ggml.bos_token_id" || key == "tokenizer.ggml.padding_token_id" ||
                         key == "tokenizer.ggml.pre" || key == "tokenizer.ggml.model";
            GGUFValue val;
            val.type = vt;
            if (vt == 9) {
                uint32_t et = 0;
                uint64_t cnt = 0;
                read_pod(et);
                read_pod(cnt);
                if (store) {
                    if (et == 8) val.arr_s.reserve((size_t)cnt);
                    else if (et == 6 || et == 12) val.arr_f.reserve((size_t)cnt);
                    else if (et == 7) val.arr_b.reserve((size_t)cnt);
                    else { val.arr_i.reserve((size_t)cnt); val.arr_u.reserve((size_t)cnt); }
                }
                for (uint64_t j = 0; j < cnt; ++j) {
                    GGUFValue elem;
                    read_scalar(et, elem, store);
                    if (store) {
                        if (et == 8) val.arr_s.push_back(std::move(elem.str));
                        else if (et == 6 || et == 12) val.arr_f.push_back(elem.f64);
                        else if (et == 7) val.arr_b.push_back(elem.b);
                        else { val.arr_i.push_back(elem.i64); val.arr_u.push_back(elem.u64); }
                    }
                }
            } else {
                read_scalar(vt, val, store);
            }
            if (store) kv[std::move(key)] = std::move(val);
        }

        uint64_t alignment = 32;
        if (kv.count("general.alignment")) alignment = kv["general.alignment"].u64;

        tensor_list.reserve((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GGUFTensorInfo ti;
            ti.name = read_str();
            ti.shard_idx = shard_idx;
            read_pod(ti.n_dims);
            for (uint32_t d = 0; d < ti.n_dims; ++d) read_pod(ti.ne[d]);
            read_pod(ti.type);
            read_pod(ti.offset);
            uint64_t nelems = ti.ne[0] * ti.ne[1] * ti.ne[2] * ti.ne[3];
            size_t bs = ggml_type_block_size(ti.type);
            size_t bsz = ggml_type_byte_size(ti.type);
            if (bsz > 0) ti.nbytes = (nelems / bs) * bsz;
            tensor_list.push_back(std::move(ti));
        }

        uint64_t cur = (uint64_t)(p - (const uint8_t*)base);
        data_offset = (cur + alignment - 1) / alignment * alignment;
        for (auto& ti : tensor_list) ti.abs_offset = data_offset + ti.offset;
    }
};

class GGUFModel {
public:
    std::vector<std::unique_ptr<GGUFShard>> shards;
    std::unordered_map<std::string, GGUFValue> kv;
    std::unordered_map<std::string, GGUFTensorInfo> tensors;
    std::vector<std::string> tensor_order;

    void open(const std::string& path) {
        std::vector<std::string> paths;
        std::regex split_re(R"(^(.*-)(\d{5})-of-(\d{5})\.gguf$)");
        std::smatch m;
        if (std::regex_match(path, m, split_re)) {
            int total = std::stoi(m[3].str());
            std::string prefix = m[1].str();
            for (int i = 1; i <= total; ++i) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%05d-of-%05d.gguf", i, total);
                paths.push_back(prefix + buf);
            }
        } else {
            paths.push_back(path);
        }

        for (size_t si = 0; si < paths.size(); ++si) {
            auto sh = std::make_unique<GGUFShard>();
            sh->open(paths[si], (int)si, false);
            for (auto& [k, v] : sh->kv) {
                if (!kv.count(k)) kv[k] = v;
            }
            for (auto& ti : sh->tensor_list) {
                tensor_order.push_back(ti.name);
                tensors[ti.name] = ti;
            }
            shards.push_back(std::move(sh));
        }
    }

    bool has_tensor(const std::string& name) const { return tensors.count(name) > 0; }

    const GGUFTensorInfo& get_tensor(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    const void* tensor_ptr(const std::string& name) const {
        const auto& ti = get_tensor(name);
        return (const uint8_t*)shards[ti.shard_idx]->base + ti.abs_offset;
    }

    int64_t get_i64(const std::string& k, int64_t def = 0) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second.i64;
    }
    double get_f64(const std::string& k, double def = 0.0) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second.f64;
    }
    std::string get_str(const std::string& k, const std::string& def = "") const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second.str;
    }
};

} // namespace qwen4
