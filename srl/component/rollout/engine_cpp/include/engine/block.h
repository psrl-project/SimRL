// srl/component/rollout/engine_cpp/include/engine/block.h
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include "ankerl/unordered_dense.h"

namespace srl::engine {

struct BlockHash {
  // true = prompt block ("p" / "sp"), false = private ("r" / "sr")
  bool is_shared;
  // true = linear-state snapshot ("sp" / "sr"), false = attention block
  bool is_state;
  int id;     // source_group_id or rid
  int index;  // block index j

  bool operator==(const BlockHash& o) const {
    return is_shared == o.is_shared && is_state == o.is_state &&
           id == o.id && index == o.index;
  }
};

struct BlockHashHasher {
  // The mixer below spreads every input bit over the output, which is what
  // `is_avalanching` promises; the map then skips its own extra mixing.
  using is_avalanching = void;

  size_t operator()(const BlockHash& h) const {
    uint64_t x = (static_cast<uint64_t>(static_cast<uint32_t>(h.id)) << 32) |
                 static_cast<uint32_t>(h.index);
    if (h.is_shared) x ^= 0x9e3779b97f4a7c15ULL;
    if (h.is_state) x ^= 0x517cc1b727220a95ULL;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return static_cast<size_t>(x);
  }
};

static constexpr int kSentinelId = -1;

struct KvBlock {
  int block_id;
  int ref_cnt = 0;
  std::optional<BlockHash> block_hash;
  KvBlock* prev_free = nullptr;
  KvBlock* next_free = nullptr;

  explicit KvBlock(int id) : block_id(id) {}

  void incr_ref() { ++ref_cnt; }
  void decr_ref() { --ref_cnt; }

  void set_hash(const BlockHash& h) {
    if (block_hash.has_value()) {
      throw std::runtime_error(
          "Block " + std::to_string(block_id) + " already holds a hash; "
          "call reset_hash() before assigning.");
    }
    block_hash = h;
  }

  void reset_hash() { block_hash.reset(); }
};

// The pool's hash -> block map. Entries sit in one dense array, so iteration order
// is insertion order with erased slots refilled from the back; nothing may depend
// on it, and `BlockPool::state()` sorts for that reason.
using BlockHashMap = ankerl::unordered_dense::map<BlockHash, KvBlock*, BlockHashHasher>;

// A plain set of hashes, used for the snapshots one scheduler step published.
using BlockHashSet = std::unordered_set<BlockHash, BlockHashHasher>;

}  // namespace srl::engine
