// Copyright 2026 Open Source Robotics Foundation, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef QC_BUFFER__IMPORT_CACHE_HPP_
#define QC_BUFFER__IMPORT_CACHE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "qc_buffer/block_slots.hpp"
#include "qc_buffer/qc_buffer.hpp"
#include "qc_buffer/qc_buffer_impl.hpp"
#include "qc_buffer/visibility_control.h"

namespace qc_buffer_backend
{

/// What a reader needs to take one publication of a pooled block.
struct BlockImportRequest
{
  std::string socket_path;      ///< publisher's FdBroker socket
  uint64_t pool_instance_id{0};
  uint64_t block_id{0};
  uint32_t slot_index{0};
  uint64_t uid{0};              ///< publication the reader received
  uint64_t dmabuf_size{0};      ///< bytes to map
  size_t element_count{0};      ///< elements exposed by the buffer
};

/// \brief Reader-side cache of imported pooled blocks.
///
/// The first publication of a block costs a broker round trip (the dma-buf fd and
/// the publisher's slot table arrive via SCM_RIGHTS) and an mmap; later
/// publications of the same block reuse the mapping, so the fd and the data
/// pointer stay the same and accelerator registrations can be cached on them.
///
/// Each delivered buffer holds a reference on its publication (see BlockSlots)
/// and drops it when destroyed, which is what lets the publisher recycle the
/// block. Mappings that no delivered buffer uses are evicted beyond the capacity
/// (least recently used first).
class QC_BUFFER_PUBLIC ImportCache
{
public:
  enum class Status
  {
    kOk,           ///< buffer delivered, zero-copy
    kStale,        ///< the block was recycled: this publication is gone
    kUnavailable,  ///< the block could not be imported (publisher gone, no memory, ...)
  };

  struct Result
  {
    Status status{Status::kUnavailable};
    std::unique_ptr<QcBufferImpl<uint8_t>> impl;
  };

  static constexpr size_t kDefaultCapacity = 64;

  static ImportCache & instance();

  /// Take publication \p request.uid of the requested block.
  Result take(const BlockImportRequest & request);

  /// Drop every mapping no delivered buffer uses.
  void clear();
  void set_capacity(size_t capacity);

  size_t size() const;
  uint64_t hits() const;
  uint64_t misses() const;
  uint64_t stale() const;

  ImportCache(const ImportCache &) = delete;
  ImportCache & operator=(const ImportCache &) = delete;

private:
  ImportCache() = default;

  struct Key
  {
    uint64_t pool_instance_id;
    uint64_t block_id;
    bool operator==(const Key & other) const
    {
      return pool_instance_id == other.pool_instance_id && block_id == other.block_id;
    }
  };
  struct KeyHash
  {
    size_t operator()(const Key & key) const
    {
      return std::hash<uint64_t>()(key.pool_instance_id * 0x9e3779b97f4a7c15ULL ^ key.block_id);
    }
  };
  struct Entry
  {
    std::shared_ptr<QcBuffer> mapping;
    std::shared_ptr<BlockSlots> slots;
    uint64_t last_used{0};
  };

  /// Import the block from the broker (no lock held). Returns false on failure.
  static bool fetch(const BlockImportRequest & request, int & block_fd, int & slots_fd);
  std::shared_ptr<BlockSlots> slots_for_locked(uint64_t pool_instance_id, int slots_fd);
  void evict_locked();

  mutable std::mutex mutex_;
  std::unordered_map<Key, Entry, KeyHash> entries_;
  std::unordered_map<uint64_t, std::weak_ptr<BlockSlots>> slots_by_instance_;
  size_t capacity_{kDefaultCapacity};
  uint64_t tick_{0};
  uint64_t hits_{0};
  uint64_t misses_{0};
  uint64_t stale_{0};
};

}  // namespace qc_buffer_backend

#endif  // QC_BUFFER__IMPORT_CACHE_HPP_
