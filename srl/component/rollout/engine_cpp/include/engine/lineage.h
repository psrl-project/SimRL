// srl/component/rollout/engine_cpp/include/engine/lineage.h
//
// Block hashes derived from workload provenance.
//
// Port of srl/component/rollout/engine/kv/lineage.py. Two contexts agree on
// a prefix exactly when they agree on the provenance that produced it.
// Prompt blocks key on (is_shared=true, source_group_id, j). Response blocks
// key on (is_shared=false, rid, j).
#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/block.h"
#include "engine/request.h"

namespace srl::engine {

// How many full blocks this request's current context covers.
inline int block_count(const Request& req, int block_size) {
  return (req.prompt_len + req.generated) / block_size;
}

// Hash id of full block `j` of this request's context. Blocks inside the prompt
// key on source_group_id, the rest on rid. `block_size` must be positive.
inline BlockHash block_hash_at(const Request& req, int block_size, int j) {
  if (j < req.prompt_len / block_size) {
    return {true, false, req.source_group_id, j};
  }
  return {false, false, req.rid, j};
}

// Hash ids for full blocks [start, stop) of this request's context.
//
// A negative stop (the default) means "whole context". start is clamped to 0.
// An explicit stop past the context's own block count is trusted rather than
// clamped: allocate() asks for the range a decode call is about to fill
// before req.generated has moved to reflect it, which is the one legitimate
// reason to ask ahead of the request's current state.
inline std::vector<BlockHash> block_hashes(const Request& req, int block_size,
                                           int start = 0, int stop = -1) {
  if (block_size <= 0) {
    throw std::invalid_argument(
        "Expected block_size > 0, got " + std::to_string(block_size) + ".");
  }

  if (stop < 0) stop = block_count(req, block_size);
  if (start < 0) start = 0;
  if (start >= stop) return {};

  std::vector<BlockHash> result;
  result.reserve(stop - start);
  for (int j = start; j < stop; ++j) {
    result.push_back(block_hash_at(req, block_size, j));
  }
  return result;
}

// Hash id of the linear-state snapshot at the end of block `j`.
inline BlockHash state_block_hash_at(const Request& req, int block_size, int j) {
  if ((j + 1) * block_size <= req.prompt_len) {
    return {true, true, req.source_group_id, j};
  }
  return {false, true, req.rid, j};
}

// Hash ids for linear-state snapshots of blocks [start, stop).
inline std::vector<BlockHash> state_block_hashes(const Request& req,
                                                 int block_size, int start = 0,
                                                 int stop = -1) {
  if (block_size <= 0) {
    throw std::invalid_argument(
        "Expected block_size > 0, got " + std::to_string(block_size) + ".");
  }
  if (stop < 0) stop = block_count(req, block_size);
  if (start < 0) start = 0;
  if (start >= stop) return {};
  std::vector<BlockHash> result;
  result.reserve(stop - start);
  for (int j = start; j < stop; ++j) {
    result.push_back(state_block_hash_at(req, block_size, j));
  }
  return result;
}

}  // namespace srl::engine
