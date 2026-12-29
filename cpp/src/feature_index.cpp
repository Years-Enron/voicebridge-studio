#include "avb/feature_index.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#endif

namespace avb {

namespace {

constexpr char kMagic[4] = {'V', 'B', 'I', '1'};
constexpr uint32_t kMaxIndexVectors = 65536;
constexpr uint32_t kExpectedDim = 768;
constexpr size_t kKnnK = 8;

} // namespace

void FeatureIndex::Clear() noexcept {
    num_vecs_ = 0;
    dim_ = 0;
    vectors_.clear();
    norms_sq_.clear();
}

bool FeatureIndex::Load(const std::string& path, std::string& out_error) {
    Clear();
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        out_error = "Failed to open feature index file: " + path;
        return false;
    }
    const std::streamoff file_size = in.tellg();
    if (file_size < 12) {
        out_error = "Feature index file too small: " + path;
        return false;
    }
    in.seekg(0, std::ios::beg);

    char magic[4]{};
    uint32_t n = 0;
    uint32_t d = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&n), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&d), sizeof(uint32_t));
    if (!in || std::memcmp(magic, kMagic, 4) != 0) {
        out_error = "Invalid feature index magic (expected VBI1): " + path;
        return false;
    }
    if (n == 0 || n > kMaxIndexVectors || d != kExpectedDim) {
        out_error = "Feature index dimensions out of bounds: N=" + std::to_string(n) +
                    " D=" + std::to_string(d);
        return false;
    }

    const uint64_t expected_bytes =
        12ULL + (static_cast<uint64_t>(n) * static_cast<uint64_t>(d) + static_cast<uint64_t>(n)) * sizeof(float);
    if (static_cast<uint64_t>(file_size) != expected_bytes) {
        out_error = "Feature index size mismatch: got " + std::to_string(file_size) +
                    " expected " + std::to_string(expected_bytes);
        return false;
    }

    std::vector<float> vecs(static_cast<size_t>(n) * static_cast<size_t>(d));
    std::vector<float> norms(static_cast<size_t>(n));
    in.read(reinterpret_cast<char*>(vecs.data()), static_cast<std::streamsize>(vecs.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(norms.data()), static_cast<std::streamsize>(norms.size() * sizeof(float)));
    if (!in) {
        out_error = "Truncated read while loading feature index: " + path;
        return false;
    }

    // Validate plausibility and sanitize norms
    for (size_t i = 0; i < norms.size(); ++i) {
        if (!std::isfinite(norms[i]) || norms[i] < 0.0f) {
            out_error = "Non-finite or negative norm in feature index: " + path;
            return false;
        }
    }

    num_vecs_ = n;
    dim_ = d;
    vectors_ = std::move(vecs);
    norms_sq_ = std::move(norms);
    return true;
}

void FeatureIndex::ApplyInPlace(
    float* feats_100hz,
    const float* f0_hz,
    size_t num_frames_100hz,
    size_t feat_dim,
    float index_rate,
    float protect_voiceless) const {
    if (!IsLoaded() || feats_100hz == nullptr || num_frames_100hz == 0 || feat_dim != dim_) {
        return;
    }
    const float rate = std::clamp(index_rate, 0.0f, 1.0f);
    if (rate <= 1e-4f) {
        return;
    }

    const size_t t50 = (num_frames_100hz + 1) / 2;
    const size_t n = static_cast<size_t>(num_vecs_);
    const size_t d = static_cast<size_t>(dim_);
    const size_t k = std::min<size_t>(kKnnK, n);

    if (query_50hz_.size() < t50 * d) {
        query_50hz_.resize(t50 * d);
    }
    if (query_norms_sq_.size() < t50) {
        query_norms_sq_.resize(t50);
    }
    if (dots_.size() < t50 * n) {
        dots_.resize(t50 * n);
    }
    if (blended_50hz_.size() < t50 * d) {
        blended_50hz_.resize(t50 * d);
    }

    // Gather native 50 Hz frames (even indices of 2x-upsampled ContentVec-768)
    for (size_t t = 0; t < t50; ++t) {
        const float* src = feats_100hz + (t * 2) * d;
        float* dst = query_50hz_.data() + t * d;
        float qn2 = 0.0f;
        for (size_t c = 0; c < d; ++c) {
            const float v = std::isfinite(src[c]) ? src[c] : 0.0f;
            dst[c] = v;
            qn2 += v * v;
        }
        query_norms_sq_[t] = qn2;
    }

    // Compute exact dot products: dots[t, j] = query_50hz[t] . vectors[j]
#if defined(__APPLE__)
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasTrans,
        static_cast<int>(t50),
        static_cast<int>(n),
        static_cast<int>(d),
        1.0f,
        query_50hz_.data(),
        static_cast<int>(d),
        vectors_.data(),
        static_cast<int>(d),
        0.0f,
        dots_.data(),
        static_cast<int>(n));
#else
    for (size_t t = 0; t < t50; ++t) {
        const float* q = query_50hz_.data() + t * d;
        float* dot_row = dots_.data() + t * n;
        for (size_t j = 0; j < n; ++j) {
            const float* b = vectors_.data() + j * d;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (size_t c = 0; c < d; c += 4) {
                s0 += q[c] * b[c];
                s1 += q[c + 1] * b[c + 1];
                s2 += q[c + 2] * b[c + 2];
                s3 += q[c + 3] * b[c + 3];
            }
            dot_row[j] = (s0 + s1) + (s2 + s3);
        }
    }
#endif

    // Official RVC v2 kNN retrieval (k=8, weight = (1 / squared_L2)^2, normalized)
    std::array<float, kKnnK> top_d2{};
    std::array<size_t, kKnnK> top_idx{};
    std::array<float, kKnnK> weights{};
    const float one_minus_rate = 1.0f - rate;

    for (size_t t = 0; t < t50; ++t) {
        top_d2.fill(std::numeric_limits<float>::infinity());
        top_idx.fill(0);
        const float qn2 = query_norms_sq_[t];
        const float* dot_row = dots_.data() + t * n;

        float worst_d2 = std::numeric_limits<float>::infinity();
        size_t worst_pos = 0;
        for (size_t j = 0; j < n; ++j) {
            const float d2 = std::max(qn2 + norms_sq_[j] - 2.0f * dot_row[j], 1e-6f);
            if (d2 < worst_d2) {
                top_d2[worst_pos] = d2;
                top_idx[worst_pos] = j;
                worst_d2 = top_d2[0];
                worst_pos = 0;
                for (size_t m = 1; m < k; ++m) {
                    if (top_d2[m] > worst_d2) {
                        worst_d2 = top_d2[m];
                        worst_pos = m;
                    }
                }
            }
        }

        double w_sum = 0.0;
        for (size_t m = 0; m < k; ++m) {
            const double inv = 1.0 / static_cast<double>(std::max(top_d2[m], 1e-6f));
            const double w = inv * inv;
            weights[m] = static_cast<float>(w);
            w_sum += w;
        }
        const float inv_w_sum = (w_sum > 1e-18) ? static_cast<float>(1.0 / w_sum) : (1.0f / static_cast<float>(k));
        for (size_t m = 0; m < k; ++m) {
            weights[m] *= inv_w_sum;
        }

        const float* orig = query_50hz_.data() + t * d;
        float* out = blended_50hz_.data() + t * d;
        for (size_t c = 0; c < d; ++c) {
            out[c] = orig[c] * one_minus_rate;
        }
        for (size_t m = 0; m < k; ++m) {
            const float wm = weights[m] * rate;
            const float* b = vectors_.data() + top_idx[m] * d;
            for (size_t c = 0; c < d; ++c) {
                out[c] += wm * b[c];
            }
        }
    }

    // Write back to 100 Hz with official RVC `protect_voiceless` on unvoiced/breath frames
    const bool use_protect = (f0_hz != nullptr) && (protect_voiceless < 0.5f);
    const float prot = std::clamp(protect_voiceless, 0.0f, 0.5f);
    const float one_minus_prot = 1.0f - prot;

    for (size_t f = 0; f < num_frames_100hz; ++f) {
        const size_t t = std::min(f / 2, t50 - 1);
        const float* b = blended_50hz_.data() + t * d;
        float* dst = feats_100hz + f * d;
        const bool voiced = (f0_hz == nullptr) || (f0_hz[f] > 10.0f);
        if (!use_protect || voiced) {
            std::memcpy(dst, b, d * sizeof(float));
        } else {
            // Unvoiced/consonant frame: preserve (1 - protect) of original source ContentVec features
            for (size_t c = 0; c < d; ++c) {
                dst[c] = b[c] * prot + dst[c] * one_minus_prot;
            }
        }
    }
}

} // namespace avb
