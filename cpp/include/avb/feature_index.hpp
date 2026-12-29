#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace avb {

// Lightweight, zero-dependency binary target-speaker ContentVec-768 feature index (`.vbidx`)
// implementing exact official RVC v2 kNN retrieval (k=8, inverse-squared-L2 weighting)
// plus `protect_voiceless` unvoiced/breath consonant preservation in < 1 ms per hop.
//
// Binary layout (little-endian):
//   char     magic[4] = {'V', 'B', 'I', '1'}
//   uint32_t num_vecs (1..65536)
//   uint32_t dim      (768)
//   float    vectors[num_vecs * dim]
//   float    norms_sq[num_vecs]   (precomputed ||v_i||^2)
class FeatureIndex {
public:
    bool Load(const std::string& path, std::string& out_error);
    void Clear() noexcept;

    bool IsLoaded() const noexcept { return num_vecs_ > 0 && dim_ > 0; }
    uint32_t NumVectors() const noexcept { return num_vecs_; }
    uint32_t Dim() const noexcept { return dim_; }

    // Blends target-speaker kNN centroids into 100 Hz ContentVec features (`[num_frames, feat_dim]`)
    // in-place, then applies official RVC `protect_voiceless` on unvoiced frames (`f0_hz <= 10 Hz`).
    // Runs retrieval at native 50 Hz (even frames) and repeats 2x to 100 Hz to halve compute and match RVC.
    void ApplyInPlace(
        float* feats_100hz,
        const float* f0_hz,
        size_t num_frames_100hz,
        size_t feat_dim,
        float index_rate,
        float protect_voiceless) const;

private:
    uint32_t num_vecs_ = 0;
    uint32_t dim_ = 0;
    std::vector<float> vectors_;
    std::vector<float> norms_sq_;

    // Pre-allocated scratch buffers (mutable so ApplyInPlace stays logically const; single-threaded audio worker)
    mutable std::vector<float> query_50hz_;
    mutable std::vector<float> query_norms_sq_;
    mutable std::vector<float> dots_;
    mutable std::vector<float> blended_50hz_;
};

} // namespace avb
