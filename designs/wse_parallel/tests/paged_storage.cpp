#include "../cosim/paged_storage.hpp"
#include <iostream>
#include <limits>

using wse_decode::PagedStorage;
static void check(bool value, const char *why) {
  if (!value) throw std::runtime_error(why);
}

int main() {
  try {
    // A 2 TiB address space with a 128 GB generated tensor, crossing 1 TiB.
    // Only writes materialize pages. Compare different read segmentation and
    // order, then update 256 bytes spanning a page with a nontrivial byte mask.
    const uint64_t base = (UINT64_C(1) << 40) - 4096;
    PagedStorage memory(UINT64_C(2) << 40);
    memory.add_generated({base, UINT64_C(128000000000), 1017, PagedStorage::Kind::FP32Dyadic});
    std::array<uint8_t, 8192> whole{}, split{};
    check(memory.read(base, whole.data(), whole.size()), "whole read");
    check(memory.read(base + 4093, split.data() + 4093, split.size() - 4093), "second split");
    check(memory.read(base, split.data(), 4093), "first split");
    check(whole == split && memory.materialized_bytes() == 0, "read order or lazy backing");
    for (unsigned i = 0; i < whole.size(); i += 4) {
      float value; std::memcpy(&value, whole.data() + i, 4);
      check(value >= -7.0f / 32 && value <= 7.0f / 32 && value * 32 == int(value * 32), "non-dyadic generator");
    }
    std::array<uint8_t, 256> update{};
    for (unsigned i = 0; i < update.size(); ++i) update[i] = uint8_t(i ^ 0xa5);
    const std::array<uint64_t, 4> mask{{0x5555555555555555ull, 0, UINT64_MAX, 0x8000000000000001ull}};
    check(memory.write(base + 4090, update.data(), update.size(), mask.data()), "masked write");
    check(memory.read(base, split.data(), split.size()), "read after commit");
    for (unsigned i = 0; i < whole.size(); ++i) {
      const unsigned j = i - 4090;
      const bool enabled = i >= 4090 && j < update.size() && ((mask[j / 64] >> (j % 64)) & 1);
      check(split[i] == (enabled ? update[j] : whole[i]), "partial-write visibility");
    }
    check(memory.materialized_bytes() == 8192, "unexpected materialized pages");
    check(!memory.contains(std::numeric_limits<uint64_t>::max() - 1, 16), "overflow range admitted");
    check(!memory.write(memory.size() - 1, update.data(), 2), "out-of-range write admitted");
    std::cout << "{\"passed\":true,\"seed\":1017,\"address_space_bytes\":" << memory.size()
              << ",\"generated_bytes\":128000000000,\"materialized_bytes\":" << memory.materialized_bytes()
              << ",\"checks\":[\"segmentation_and_order\",\"dyadic_values\",\"cross_page_byte_mask\",\"bounds\"]}\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
