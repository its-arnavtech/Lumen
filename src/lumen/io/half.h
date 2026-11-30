// IEEE 754 binary16 conversion (round to nearest even), after F. Giesen's
// public-domain float_to_half_fast3_rtne / half_to_float.
#pragma once

#include <cstdint>
#include <cstring>

namespace lumen {

inline uint16_t float_to_half(float value) {
  uint32_t f;
  std::memcpy(&f, &value, 4);
  const uint32_t f32_infinity = 255u << 23;
  const uint32_t f16_max = (127u + 16u) << 23;  // 65536: first value that is always Inf
  const uint32_t denorm_magic = ((127u - 15u) + (23u - 10u) + 1u) << 23;
  const uint32_t sign = f & 0x80000000u;
  f ^= sign;
  uint16_t out;
  if (f >= f16_max) {
    out = (f > f32_infinity) ? 0x7e00 : 0x7c00;  // NaN -> quiet NaN, overflow -> Inf
  } else if (f < (113u << 23)) {
    // Result is subnormal or zero: let the FPU do the rounding.
    float fv, magic;
    std::memcpy(&fv, &f, 4);
    std::memcpy(&magic, &denorm_magic, 4);
    fv += magic;
    uint32_t r;
    std::memcpy(&r, &fv, 4);
    out = static_cast<uint16_t>(r - denorm_magic);
  } else {
    const uint32_t mant_odd = (f >> 13) & 1u;
    f += 0xc8000000u + 0xfffu;  // rebias the exponent (15 - 127) << 23, plus rounding bias
    f += mant_odd;               // ties to even
    out = static_cast<uint16_t>(f >> 13);
  }
  return static_cast<uint16_t>(out | (sign >> 16));
}

inline float half_to_float(uint16_t h) {
  const uint32_t magic = 113u << 23;
  const uint32_t shifted_exp = 0x7c00u << 13;
  uint32_t o = (static_cast<uint32_t>(h) & 0x7fffu) << 13;
  const uint32_t exp = shifted_exp & o;
  o += (127u - 15u) << 23;
  if (exp == shifted_exp) {
    o += (128u - 16u) << 23;  // Inf / NaN
  } else if (exp == 0) {
    o += 1u << 23;  // subnormal: renormalize
    float f, m;
    std::memcpy(&f, &o, 4);
    std::memcpy(&m, &magic, 4);
    f -= m;
    std::memcpy(&o, &f, 4);
  }
  o |= (static_cast<uint32_t>(h) & 0x8000u) << 16;
  float r;
  std::memcpy(&r, &o, 4);
  return r;
}

constexpr float kHalfMax = 65504.f;

}  // namespace lumen
