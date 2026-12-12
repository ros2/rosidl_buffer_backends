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

#ifndef QC_BUFFER__BLOCK_SLOTS_HPP_
#define QC_BUFFER__BLOCK_SLOTS_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "qc_buffer/visibility_control.h"

namespace qc_buffer_backend
{

/// \brief Per-block state shared between a publisher process and its readers.
///
/// One slot describes one pooled publisher allocation ("block"). Readers in any
/// process take a reference on the publication they received and drop it when
/// they are done; the owner only reuses the block once no reference is left.
///
/// Protocol (all fields are lock-free atomics in shared memory):
///   - Reader: increment \c refcount only while it is not negative, *then* check
///     that \c block_id and \c uid still name the publication it received. If
///     they do not, the block was recycled: undo the increment and report the
///     publication as stale. Taking the reference before checking means the
///     owner can never recycle the block between the check and the read.
///   - Owner: recycle a block by moving \c refcount from 0 to kClaimed, store the
///     new publication (\c uid, \c published_ns, \c imported = 0) and release the
///     claim by storing 0. Readers holding the previous uid now fail the check.
struct alignas(64) BlockSlot
{
  /// >= 0: references held by readers; kClaimed: the owner is recycling the block.
  std::atomic<int32_t> refcount;
  /// 1 once a reader took a reference to the current publication.
  std::atomic<uint32_t> imported;
  /// Block that currently owns the slot (0: slot unused).
  std::atomic<uint64_t> block_id;
  /// Publication currently stored in the block.
  std::atomic<uint64_t> uid;
  /// CLOCK_MONOTONIC time (ns) the current publication was first offered to readers.
  std::atomic<int64_t> published_ns;
  /// 1 once a descriptor of the current publication was handed to the middleware.
  std::atomic<uint32_t> offered;
};

/// \brief Shared-memory table of BlockSlot entries owned by one publisher process.
///
/// Backed by an anonymous memfd, so nothing is left behind in /dev/shm; readers
/// receive the fd through the FdBroker together with the first block they import.
class QC_BUFFER_PUBLIC BlockSlots
{
public:
  static constexpr int32_t kClaimed = -1;
  static constexpr uint32_t kDefaultCapacity = 1024;

  /// Create a new table (owner side). Returns nullptr if shared memory is unavailable.
  static std::shared_ptr<BlockSlots> create(uint32_t capacity, uint64_t instance_id);

  /// Map a table received from its owner. Takes ownership of \p fd (closed on
  /// failure too). Returns nullptr if \p fd is not a valid table.
  static std::shared_ptr<BlockSlots> map(int fd);

  ~BlockSlots();
  BlockSlots(const BlockSlots &) = delete;
  BlockSlots & operator=(const BlockSlots &) = delete;

  /// Slot \p index, or nullptr if out of range.
  BlockSlot * slot(uint32_t index);
  uint32_t capacity() const {return capacity_;}
  uint64_t instance_id() const {return instance_id_;}
  /// fd of the shared memory (owned by this object).
  int fd() const {return fd_;}

  // Reader side --------------------------------------------------------------

  /// Take a reference on publication \p uid of block \p block_id.
  /// \return false if the publication is no longer stored in the block (stale).
  static bool acquire_reference(BlockSlot & slot, uint64_t block_id, uint64_t uid);
  /// Drop a reference taken with acquire_reference().
  static void release_reference(BlockSlot & slot);

  // Owner side ---------------------------------------------------------------

  /// Claim an unreferenced slot for recycling. \return false if referenced.
  static bool try_claim(BlockSlot & slot);
  /// Claim a slot whose references are known to belong to dead processes.
  static bool force_claim(BlockSlot & slot);
  /// Store publication \p uid of \p block_id in a claimed (or new) slot and release the claim.
  static void publish(BlockSlot & slot, uint64_t block_id, uint64_t uid);
  /// Record that the current publication is being offered to readers (idempotent).
  static void mark_offered(BlockSlot & slot);
  /// Current CLOCK_MONOTONIC time in nanoseconds.
  static int64_t now_ns();

private:
  BlockSlots(int fd, void * base, size_t bytes, uint32_t capacity, uint64_t instance_id);

  int fd_;
  void * base_;
  size_t bytes_;
  uint32_t capacity_;
  uint64_t instance_id_;
};

static_assert(std::atomic<int32_t>::is_always_lock_free, "shared atomics must be lock-free");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "shared atomics must be lock-free");
static_assert(std::atomic<int64_t>::is_always_lock_free, "shared atomics must be lock-free");

}  // namespace qc_buffer_backend

#endif  // QC_BUFFER__BLOCK_SLOTS_HPP_
