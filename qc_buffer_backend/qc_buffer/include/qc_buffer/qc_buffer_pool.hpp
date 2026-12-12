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

#ifndef QC_BUFFER__QC_BUFFER_POOL_HPP_
#define QC_BUFFER__QC_BUFFER_POOL_HPP_

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <vector>

#include "qc_buffer/block_slots.hpp"
#include "qc_buffer/visibility_control.h"

namespace qc_buffer_backend
{

/// \brief Process-wide pool of rpcmem (dma-buf) allocations owned by publishers.
///
/// Allocating a fresh rpcmem block for every message costs an rpcmem_alloc /
/// rpcmem_free pair plus first-touch page faults on the whole payload. The pool
/// keeps released blocks and hands them out again for allocations of the same
/// size.
///
/// Each block normally owns a BlockSlot in a shared table (see BlockSlots):
/// readers in any process take a reference on the publication they received and
/// drop it when the message is destroyed, and import the block once into a cache
/// (fd and mapping stay valid across publications). Such a block is reused when
///   1. its current publication, if it was offered to readers at all, has been
///      offered long enough (100 ms after a reader took it, 1 s if nobody did), and
///   2. no reader holds a reference to it (refcount 0), or every reference
///      belongs to a process that no longer has the dma-buf open (it died).
/// A reader that receives a publication after its block was recycled detects it
/// and drops the message instead of reading the new contents.
///
/// If the slot table is full or shared memory is unavailable, a block has no
/// slot and is reused only when its last publication is no longer offered by the
/// FdBroker and the kernel reference count of the dma-buf is back to the value it
/// had right after allocation.
///
/// When no released block is reusable a fresh one is allocated, so the pool never
/// changes what a subscriber observes. Freeing a block that is still referenced
/// elsewhere is safe: the kernel keeps the memory alive for the remaining holders.
///
/// QC_BUFFER_POOL_MAX_BYTES bounds the idle memory kept (default 256 MiB, 0
/// disables pooling).
class QC_BUFFER_PUBLIC QcBufferPool
{
public:
  static constexpr uint32_t kNoSlot = UINT32_MAX;

  struct Block
  {
    uint8_t * ptr{nullptr};
    int fd{-1};
    size_t size{0};
    /// dma-buf file reference count right after allocation (owner references only).
    int baseline_refcount{-1};
    /// Pool-unique block id (never reused within this pool instance).
    uint64_t block_id{0};
    /// Index of the block's BlockSlot, or kNoSlot.
    uint32_t slot_index{kNoSlot};
    /// uid of the last QcBuffer that used this block (0 if never published).
    uint64_t last_uid{0};
    std::chrono::steady_clock::time_point released_at{};
  };

  static constexpr size_t kDefaultMaxBytes = 256u * 1024u * 1024u;
  /// A publication that a reader took stays reusable-proof for at least this long,
  /// so other readers can still take it.
  static constexpr std::chrono::milliseconds kDefaultFetchedGrace{100};
  /// A publication that no reader took yet is kept this long.
  static constexpr std::chrono::milliseconds kDefaultUnfetchedGrace{1000};
  /// Released blocks that have not been reused for this long are freed.
  static constexpr std::chrono::seconds kIdleTrim{10};

  static QcBufferPool & instance();

  /// False before the singleton is created and after it is destroyed (process
  /// exit). Buffers released at that point are freed directly.
  static bool alive() {return alive_.load(std::memory_order_acquire);}

  /// Return a block of exactly \p byte_size bytes holding publication \p uid:
  /// a reusable released block or a new one.
  /// Throws QcError if rpcmem is unavailable or the allocation fails.
  Block acquire(size_t byte_size, uint64_t uid);

  /// Give a block back. \p last_uid is the uid it was published under. The block
  /// is kept for reuse or freed.
  void release(Block block, uint64_t last_uid);

  /// Free every pooled block.
  void clear();

  /// Random id of this pool instance; with a block id it names a block uniquely.
  uint64_t instance_id() const {return instance_id_;}
  /// Shared slot table, or nullptr if unavailable.
  std::shared_ptr<BlockSlots> slots() const;
  /// Record that the publication stored in slot \p slot_index is offered to
  /// readers; its grace period starts now.
  void mark_offered(uint32_t slot_index);

  /// Maximum bytes of released blocks kept for reuse (0 disables pooling).
  void set_max_bytes(size_t max_bytes);
  size_t max_bytes() const;

  /// Offer duration for publications that were / were not taken by a reader.
  void set_retire_grace(
    std::chrono::milliseconds fetched_grace,
    std::chrono::milliseconds unfetched_grace);

  /// Give new blocks a slot (default). Disabling it is meant for tests of the
  /// slot-less path.
  void set_use_slots(bool use_slots);

  /// Bytes currently held in released blocks.
  size_t pooled_bytes() const;
  /// Number of acquire() calls served from the pool.
  uint64_t reuse_count() const;
  /// Number of blocks recovered from readers that died while holding a reference.
  uint64_t reclaimed_count() const;

  /// Kernel file reference count of a dma-buf fd (from /proc/self/fdinfo),
  /// or -1 if the kernel does not report it.
  static int dmabuf_refcount(int fd);

  ~QcBufferPool();

  QcBufferPool(const QcBufferPool &) = delete;
  QcBufferPool & operator=(const QcBufferPool &) = delete;

private:
  QcBufferPool();

  static Block allocate_fresh(size_t byte_size);
  /// fork() child handler: the child must not share the parent's slot table or
  /// block ids, so it starts over with a new pool instance.
  static void reset_in_forked_child();
  void free_block_locked(const Block & block);
  bool claim_locked(const Block & block);
  bool claim_slotless(const Block & block) const;
  bool nobody_else_maps(const Block & block) const;
  uint32_t take_slot_locked();
  void trim_idle_locked(std::chrono::steady_clock::time_point now);

  mutable std::mutex mutex_;
  std::list<Block> free_;  // oldest release first
  size_t pooled_bytes_{0};
  size_t max_bytes_{kDefaultMaxBytes};
  std::chrono::milliseconds fetched_grace_{kDefaultFetchedGrace};
  std::chrono::milliseconds unfetched_grace_{kDefaultUnfetchedGrace};
  uint64_t reuse_count_{0};
  uint64_t reclaimed_count_{0};
  uint64_t instance_id_{0};
  uint64_t next_block_id_{1};
  bool use_slots_{true};
  bool slots_initialized_{false};
  std::shared_ptr<BlockSlots> slots_;
  uint32_t next_unused_slot_{0};
  std::vector<uint32_t> retired_slots_;  // slots of freed blocks, reusable once unreferenced
  static std::atomic<bool> alive_;
};

}  // namespace qc_buffer_backend

#endif  // QC_BUFFER__QC_BUFFER_POOL_HPP_
