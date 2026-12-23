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
#include <mutex>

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
/// A block is only reused when nobody else can still read it:
///   1. its last publication is no longer offered by the FdBroker (so no
///      subscriber can import it from now on), and
///   2. the kernel reference count of the dma-buf is back to the value it had
///      right after allocation (no other fd, mapping, in-flight SCM_RIGHTS
///      message or accelerator mapping refers to it, in any process).
/// When no released block satisfies both conditions a fresh block is allocated,
/// so the pool never changes what a subscriber observes.
///
/// Releasing a block that is still referenced elsewhere is always safe: it is
/// either kept until it becomes idle or freed with rpcmem_free, in which case
/// the kernel keeps the memory alive for the remaining holders.
///
/// The pool is bounded by QC_BUFFER_POOL_MAX_BYTES (bytes of released blocks it
/// may keep, default 256 MiB). Setting it to 0 disables pooling.
class QC_BUFFER_PUBLIC QcBufferPool
{
public:
  struct Block
  {
    uint8_t * ptr{nullptr};
    int fd{-1};
    size_t size{0};
    /// dma-buf file reference count right after allocation (owner references only).
    int baseline_refcount{-1};
    /// uid of the last QcBuffer that used this block (0 if never published).
    uint64_t last_uid{0};
    std::chrono::steady_clock::time_point released_at{};
  };

  static constexpr size_t kDefaultMaxBytes = 256u * 1024u * 1024u;
  /// A block whose last publication was fetched by a subscriber stays offered by
  /// the broker for at least this long, so other subscribers can still import it.
  static constexpr std::chrono::milliseconds kDefaultFetchedGrace{100};
  /// A block whose last publication was never fetched stays offered this long.
  static constexpr std::chrono::milliseconds kDefaultUnfetchedGrace{1000};
  /// Released blocks that have not been reused for this long are freed.
  static constexpr std::chrono::seconds kIdleTrim{10};

  static QcBufferPool & instance();

  /// False before the singleton is created and after it is destroyed (process
  /// exit). Buffers released at that point are freed directly.
  static bool alive() {return alive_.load(std::memory_order_acquire);}

  /// Return an idle block of exactly \p byte_size bytes, or allocate a new one.
  /// Throws QcError if rpcmem is unavailable or the allocation fails.
  Block acquire(size_t byte_size);

  /// Give a block back. \p last_uid is the uid it was published under (0 if it
  /// never was). The block is kept for reuse or freed.
  void release(Block block, uint64_t last_uid);

  /// Free every pooled block.
  void clear();

  /// Maximum bytes of released blocks kept for reuse (0 disables pooling).
  void set_max_bytes(size_t max_bytes);
  size_t max_bytes() const;

  /// Broker retention for blocks whose last publication was / was not fetched.
  void set_retire_grace(
    std::chrono::milliseconds fetched_grace,
    std::chrono::milliseconds unfetched_grace);

  /// Bytes currently held in released blocks.
  size_t pooled_bytes() const;
  /// Number of acquire() calls served from the pool.
  uint64_t reuse_count() const;

  /// Kernel file reference count of a dma-buf fd (from /proc/self/fdinfo),
  /// or -1 if the kernel does not report it.
  static int dmabuf_refcount(int fd);

  ~QcBufferPool();

  QcBufferPool(const QcBufferPool &) = delete;
  QcBufferPool & operator=(const QcBufferPool &) = delete;

private:
  QcBufferPool();

  static Block allocate_fresh(size_t byte_size);
  static void free_block(const Block & block);
  bool reusable(const Block & block) const;
  void trim_idle(std::chrono::steady_clock::time_point now);

  mutable std::mutex mutex_;
  std::list<Block> free_;  // oldest release first
  size_t pooled_bytes_{0};
  size_t max_bytes_{kDefaultMaxBytes};
  std::chrono::milliseconds fetched_grace_{kDefaultFetchedGrace};
  std::chrono::milliseconds unfetched_grace_{kDefaultUnfetchedGrace};
  uint64_t reuse_count_{0};
  static std::atomic<bool> alive_;
};

}  // namespace qc_buffer_backend

#endif  // QC_BUFFER__QC_BUFFER_POOL_HPP_
