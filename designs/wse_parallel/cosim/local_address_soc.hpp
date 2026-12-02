#pragma once

#include "soc_intf.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

namespace wse_decode {

// Explicit fixed address decode, not a paged MMU or an additional memory server.
// PV and timed accesses reach the same parent SoC and retain its visibility rules.
class LocalAddressSoc final : public soc_intf {
public:
  struct Alias {
    uint64_t logical, bytes, physical;
    std::string kind; // private, shared, or the explicitly declared control ABI
  };
  static constexpr uint64_t WaitAddress = 0x1000a000;
  static constexpr uint64_t CompleteAddress = 0x1000a004;

private:
  soc_intf &parent_;
  uint32_t core_, operation_offset_;
  std::vector<Alias> aliases_;
  struct Pending {
    uint64_t logical, physical;
    uint32_t size;
    bool is_read;
  };
  std::map<uint32_t, Pending> pending_;

  static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
  }
  const Alias &range(uint64_t address, uint32_t size) const {
    check(size != 0, "local address map: empty access");
    auto it = std::upper_bound(aliases_.begin(), aliases_.end(), address,
        [](uint64_t a, const Alias &row) { return a < row.logical; });
    check(it != aliases_.begin(), "local address map: undeclared address");
    --it;
    check(address >= it->logical && address - it->logical < it->bytes &&
          size <= it->bytes - (address - it->logical),
          "local address map: undeclared or crossing range");
    return *it;
  }
  soc_send_msg_t mapped(const soc_send_msg_t &message, uint32_t &operation) const {
    check(message.src_id == core_, "local address map: wrong source identity");
    const Alias &alias = range(message.addr, message.size);
    soc_send_msg_t result = message;
    result.addr = alias.physical + message.addr - alias.logical;
    if (alias.kind == "control") {
      check(!message.is_read && message.type == SOC_BUS_OP::WDAT &&
            message.size == 4 && message.data &&
            (message.addr == WaitAddress || message.addr == CompleteAddress) &&
            (message.byte_mask[0] & 15) == 15,
            "local address map: invalid operation doorbell");
      std::memcpy(&operation, message.data, 4);
      check(operation && operation <= UINT32_MAX - operation_offset_,
            "local address map: operation ID overflow");
      operation += operation_offset_;
      result.data = &operation;
    }
    return result;
  }

public:
  LocalAddressSoc(soc_intf &parent, uint32_t core, uint32_t operation_offset,
                  std::vector<Alias> aliases)
      : parent_(parent), core_(core), operation_offset_(operation_offset),
        aliases_(std::move(aliases)) {
    check(!aliases_.empty(), "local address map: empty declaration");
    std::sort(aliases_.begin(), aliases_.end(),
        [](const Alias &a, const Alias &b) { return a.logical < b.logical; });
    for (size_t i = 0; i < aliases_.size(); ++i) {
      const auto &a = aliases_[i];
      check(a.bytes && a.logical <= UINT64_MAX - a.bytes &&
            a.physical <= UINT64_MAX - a.bytes,
            "local address map: invalid extent");
      check(!i || aliases_[i-1].logical + aliases_[i-1].bytes <= a.logical,
            "local address map: overlapping logical ranges");
      check(a.kind == "private" || a.kind == "shared" || a.kind == "control",
            "local address map: unknown address class");
      if (a.kind != "private")
        check(a.logical == a.physical, "local address map: shared address must be identity");
      if (a.kind == "control")
        check(a.logical == WaitAddress && a.bytes == 8,
              "local address map: unknown control ABI");
      // Preserve the H/V bank-select low bits under fixed address decode.
      check((a.logical & 255) == (a.physical & 255),
            "local address map: bank alignment changed");
      for (size_t j = 0; j < i; ++j) {
        const auto &b = aliases_[j];
        check(a.physical + a.bytes <= b.physical || b.physical + b.bytes <= a.physical,
              "local address map: overlapping physical ranges");
      }
    }
  }
  uint64_t physical(uint64_t address, uint32_t size) const {
    const auto &a = range(address, size);
    return a.physical + address - a.logical;
  }
  bool drained() const { return pending_.empty(); }
  bool pv_read(void *data, uint64_t address, uint32_t size) override {
    return parent_.pv_read(data, physical(address, size), size);
  }
  bool pv_write(const void *data, uint64_t address, uint32_t size) override {
    return parent_.pv_write(data, physical(address, size), size);
  }
  uint64_t get_base_addr(uint32_t core) override {
    check(core == core_, "local address map: wrong base query source");
    return 0; // Explicit intervals already define the complete address mapping.
  }
  uint32_t get_port_id(uint64_t address) override {
    return parent_.get_port_id(physical(address, 1));
  }
  bool can_send_req(const soc_send_msg_t &message) override {
    uint32_t operation = 0;
    const auto translated = mapped(message, operation);
    return !pending_.count(message.txn_id) && parent_.can_send_req(translated);
  }
  uint32_t send_channel(const soc_send_msg_t &message) override {
    uint32_t operation = 0;
    const auto translated = mapped(message, operation);
    check(!pending_.count(message.txn_id), "local address map: duplicate transaction");
    check(parent_.can_send_req(translated), "local address map: send without ready");
    const auto status = parent_.send_channel(translated);
    pending_.emplace(message.txn_id,
        Pending{message.addr, translated.addr, message.size, message.is_read});
    return status;
  }
  uint32_t send_br_channel(const soc_send_msg_t &) override {
    throw std::runtime_error("local address map: core broadcast is not supported");
  }
  bool has_pop_req(const soc_recv_msg_t &message) override {
    check(message.src_id == core_, "local address map: wrong response source");
    return parent_.has_pop_req(message);
  }
  uint32_t recv_channel(soc_recv_msg_t *message) override {
    check(message && message->src_id == core_, "local address map: wrong response source");
    const auto status = parent_.recv_channel(message);
    auto it = pending_.find(message->txn_id);
    check(status && status == message->txn_id && it != pending_.end(),
          "local address map: unmatched response");
    const Pending &request = it->second;
    check(message->addr == request.physical && message->size == request.size &&
          message->is_read == request.is_read && message->src_id == core_,
          "local address map: response differs from its request");
    message->addr = request.logical;
    pending_.erase(it);
    return status;
  }
};
} // namespace wse_decode
