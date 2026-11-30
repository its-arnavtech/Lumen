// Counter-based random numbers (PDD decision D4).
//
// Every random number is a pure function of (pixel, sample, seed, dimension),
// so the CPU and GPU back ends draw identical streams no matter how work is
// scheduled across threads, and any pixel can be re-traced in isolation.
#pragma once

#include "lumen/core/hd.h"

namespace lumen {

// PCG hash (Jarzynski and Olano 2020, "Hash Functions for GPU Rendering").
LUMEN_HDI uint32_t pcg_hash(uint32_t v) {
  const uint32_t state = v * 747796405u + 2891336453u;
  const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

// Maps the top 24 bits of a hash to a float in [0, 1).
LUMEN_HDI float hash_to_unit_float(uint32_t h) { return static_cast<float>(h >> 8) * (1.0f / 16777216.0f); }

// Uniform float in [0, 1) keyed by pixel, sample and dimension (PoC §11 sketch).
LUMEN_HDI float rand01(uint32_t pixel, uint32_t sample, uint32_t dim) {
  const uint32_t h = pcg_hash(pixel ^ pcg_hash(sample ^ pcg_hash(dim)));
  return hash_to_unit_float(h);
}

// Per-path sampler. The path key (pixel, sample, seed) is hashed once; each
// call to next() hashes the key with an increasing dimension counter. The
// seed selects an independent stream, which the dataset generator uses for
// the 8 noisy renders and the reference of each frame.
struct Sampler {
  uint32_t key;
  uint32_t dim;

  LUMEN_HDI Sampler(uint32_t pixel, uint32_t sample, uint32_t seed)
      : key(pcg_hash(pixel ^ pcg_hash(sample ^ pcg_hash(seed ^ 0x6a09e667u)))), dim(0) {}

  LUMEN_HDI float next() {
    const uint32_t h = pcg_hash(key ^ pcg_hash(dim * 0x9e3779b9u + 0x7f4a7c15u));
    ++dim;
    return hash_to_unit_float(h);
  }
};

}  // namespace lumen
