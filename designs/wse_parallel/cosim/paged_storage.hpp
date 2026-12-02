#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace wse_decode {

// Functional storage only: allocation and generation never advance model time.
// The SoC must call write only at the transaction's data-visibility point.
// The byte generator is a bundle contract, independent of host RNG and reads.
class PagedStorage {
public:
  static constexpr uint64_t PageBytes = 4096;
  enum class Kind { Zero, FP32Dyadic, BF16Dyadic, FP4, FP8, E8M0 };
  struct GeneratedRange {
    uint64_t begin, bytes, seed;
    Kind kind;
  };

private:
  uint64_t bytes_;
  std::map<uint64_t, std::array<uint8_t, PageBytes>> pages_;
  std::vector<GeneratedRange> generated_;
  bool accessed_ = false;

  static uint64_t mix(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
  }
  uint8_t generated_byte(uint64_t address) const {
    auto it = std::upper_bound(generated_.begin(), generated_.end(), address,
        [](uint64_t a, const GeneratedRange &r) { return a < r.begin; });
    if (it == generated_.begin()) return 0;
    const auto &r = *--it;
    const uint64_t i = address - r.begin;
    if (i >= r.bytes || r.kind == Kind::Zero) return 0;
    if (r.kind == Kind::FP32Dyadic || r.kind == Kind::BF16Dyadic) {
      const unsigned width = r.kind == Kind::FP32Dyadic ? 4 : 2;
      const float value = (int(mix(r.seed + i / width) % 15) - 7) / 32.0f;
      uint32_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      if (width == 2) bits >>= 16;
      return uint8_t(bits >> (8 * (i % width)));
    }
    const uint64_t bits = mix(r.seed + i);
    if (r.kind == Kind::E8M0) return 123 + bits % 4; // 2^-4 .. 2^-1
    if (r.kind == Kind::FP8) return uint8_t((bits & 128) | (1 + (bits >> 8) % 126));
    const unsigned lo = unsigned(bits & 8) | (1 + (bits >> 8) % 7);
    const unsigned hi = unsigned((bits >> 16) & 8) | (1 + (bits >> 24) % 7);
    return uint8_t(lo | (hi << 4));
  }

public:
  explicit PagedStorage(uint64_t bytes) : bytes_(bytes) {}
  uint64_t size() const { return bytes_; }
  uint64_t materialized_bytes() const { return pages_.size() * PageBytes; }
  bool contains(uint64_t address, uint64_t size) const {
    return address <= bytes_ && size <= bytes_ - address;
  }
  void resize(uint64_t bytes) {
    if (accessed_ || !generated_.empty()) throw std::logic_error("resize after storage initialization");
    bytes_ = bytes;
  }
  static Kind parse_kind(const std::string &kind) {
    if (kind == "zero") return Kind::Zero;
    if (kind == "fp32-dyadic-v1") return Kind::FP32Dyadic;
    if (kind == "bf16-dyadic-v1") return Kind::BF16Dyadic;
    if (kind == "fp4-e2m1-v1") return Kind::FP4;
    if (kind == "fp8-e4m3fn-v1") return Kind::FP8;
    if (kind == "e8m0-v1") return Kind::E8M0;
    throw std::invalid_argument("unknown synthetic tensor generator");
  }
  void add_generated(GeneratedRange r) {
    if (accessed_ || !r.bytes || !contains(r.begin, r.bytes))
      throw std::invalid_argument("invalid or late generated range");
    const unsigned width = r.kind == Kind::FP32Dyadic ? 4 : r.kind == Kind::BF16Dyadic ? 2 : 1;
    if (r.begin % width || r.bytes % width) throw std::invalid_argument("unaligned generated dtype");
    auto it = std::lower_bound(generated_.begin(), generated_.end(), r.begin,
        [](const GeneratedRange &a, uint64_t b) { return a.begin < b; });
    if ((it != generated_.end() && r.begin + r.bytes > it->begin) ||
        (it != generated_.begin() && (it - 1)->begin + (it - 1)->bytes > r.begin))
      throw std::invalid_argument("overlapping generated tensor ranges");
    generated_.insert(it, r);
  }
  bool read(uint64_t address, void *output, uint64_t size) {
    if (!output || !contains(address, size)) return false;
    accessed_ = true;
    auto *out = static_cast<uint8_t *>(output);
    while (size) {
      const uint64_t page = address / PageBytes, offset = address % PageBytes;
      const uint64_t n = std::min(size, PageBytes - offset);
      auto found = pages_.find(page);
      if (found != pages_.end()) std::memcpy(out, found->second.data() + offset, n);
      else for (uint64_t i = 0; i < n; ++i) out[i] = generated_byte(address + i);
      address += n; out += n; size -= n;
    }
    return true;
  }
  bool write(uint64_t address, const void *input, uint64_t size, const uint64_t *mask = nullptr) {
    if (!input || !contains(address, size)) return false;
    accessed_ = true;
    const auto *in = static_cast<const uint8_t *>(input);
    uint64_t consumed = 0;
    while (consumed < size) {
      const uint64_t at = address + consumed, page = at / PageBytes;
      const uint64_t offset = at % PageBytes, n = std::min(size - consumed, PageBytes - offset);
      auto found = pages_.find(page);
      if (found == pages_.end()) {
        std::array<uint8_t, PageBytes> initial;
        for (uint64_t j = 0; j < PageBytes; ++j) initial[j] = generated_byte(page * PageBytes + j);
        found = pages_.emplace(page, initial).first;
      }
      if (!mask) std::memcpy(found->second.data() + offset, in + consumed, n);
      else for (uint64_t j = 0; j < n; ++j) {
        const uint64_t i = consumed + j;
        if (mask[i / 64] & (UINT64_C(1) << (i % 64))) found->second[offset + j] = in[i];
      }
      consumed += n;
    }
    return true;
  }
};

} // namespace wse_decode
