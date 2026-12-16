// srl/component/rollout/engine_cpp/include/engine/free_list.h
#pragma once

#include <cassert>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "engine/block.h"
#include "engine/undo.h"

namespace srl::engine {

class FreeBlockList {
 public:
  explicit FreeBlockList(std::vector<KvBlock>& blocks);

  int num_free() const { return num_free_; }

  // Block ids from head to tail along `next_free`. Throws std::logic_error if
  // the walk takes more steps than the list can hold blocks, which only a cycle
  // in the links can cause.
  std::vector<int> ids() const;
  // Block ids from tail to head along `prev_free`, with the same bound. `ids()`
  // reads the list one way only, so a wrong `prev_free` is invisible to it.
  std::vector<int> ids_reversed() const;

  // Replace the list with `ids`, in order, and rewire every block's links.
  // Blocks outside `ids` end unlinked. The caller guarantees `ids` are distinct
  // indices into `blocks`: BlockPool::restore checks that before calling. Throws
  // std::invalid_argument if the rebuilt list does not read as `ids` from both
  // ends, and the list is then unusable.
  void rebuild(std::vector<KvBlock>& blocks, const std::vector<int>& ids);

  KvBlock* popleft(UndoLog& log);
  void append(KvBlock* block, UndoLog& log);
  void remove(KvBlock* block, UndoLog& log);

  // NullRecorder overloads for committed paths.
  KvBlock* popleft(NullRecorder&);
  void append(KvBlock* block, NullRecorder&);
  void remove(KvBlock* block, NullRecorder&);

  // Undo helpers (called by journal entries).
  void relink(KvBlock* block, KvBlock* prev, KvBlock* next);
  void detach(KvBlock* block);

 private:
  void unlink(KvBlock* block);

  KvBlock head_{kSentinelId};
  KvBlock tail_{kSentinelId};
  int num_free_ = 0;
  // The most blocks the list can hold, which bounds every walk.
  size_t capacity_ = 0;
};

}  // namespace srl::engine
