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


#include "qc_buffer/qc_buffer_pool.hpp"

#include <pthread.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <string>
#include <utility>

#include "qc_buffer/fd_broker.hpp"
#include "qc_buffer/qc_error.hpp"
#include "qc_buffer/rpcmem_loader.hpp"
#include "qc_buffer/unmap_listeners.hpp"
#include "rcutils/logging_macros.h"

namespace qc_buffer_backend
{

namespace
{

size_t max_bytes_from_env()
{
  const char * value = std::getenv("QC_BUFFER_POOL_MAX_BYTES");
  if (value == nullptr || *value == '\0') {
    return QcBufferPool::kDefaultMaxBytes;
  }
  errno = 0;
  char * end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);  // NOLINT(runtime/int)
  if (errno != 0 || end == value || *end != '\0') {
    RCUTILS_LOG_WARN_NAMED(
      "qc_buffer_backend",
      "Ignoring invalid QC_BUFFER_POOL_MAX_BYTES='%s'; using %zu", value,
      QcBufferPool::kDefaultMaxBytes);
    return QcBufferPool::kDefaultMaxBytes;
  }
  return static_cast<size_t>(parsed);
}

uint64_t random_instance_id()
{
  std::random_device rd;
  uint64_t id = 0;
  while (id == 0) {
    id = (static_cast<uint64_t>(rd()) << 32) ^ rd();
  }
  return id;
}

}  // namespace

std::atomic<bool> QcBufferPool::alive_{false};

QcBufferPool & QcBufferPool::instance()
{
  static QcBufferPool pool;
  return pool;
}

QcBufferPool::QcBufferPool()
: max_bytes_(max_bytes_from_env()), instance_id_(random_instance_id())
{
  // Construct the loader first so that it is destroyed after the pool.
  (void)RpcMemLoader::instance();
  alive_.store(true, std::memory_order_release);
  ::pthread_atfork(nullptr, nullptr, &QcBufferPool::reset_in_forked_child);
}

void QcBufferPool::reset_in_forked_child()
{
  if (!alive()) {
    return;
  }
  QcBufferPool & pool = instance();
  // Another thread may have held the mutex when fork() was called.
  new (&pool.mutex_) std::mutex();
  // Released blocks and the slot table belong to the parent: forget them
  // without freeing anything the parent still uses.
  pool.free_.clear();
  pool.pooled_bytes_ = 0;
  pool.slots_.reset();  // unmaps the child's view only
  pool.slots_initialized_ = false;
  pool.next_unused_slot_ = 0;
  pool.retired_slots_.clear();
  pool.instance_id_ = random_instance_id();
}

QcBufferPool::~QcBufferPool()
{
  alive_.store(false, std::memory_order_release);
  clear();
}

int QcBufferPool::dmabuf_refcount(int fd)
{
  if (fd < 0) {
    return -1;
  }
  const std::string path = "/proc/self/fdinfo/" + std::to_string(fd);
  FILE * file = std::fopen(path.c_str(), "r");
  if (file == nullptr) {
    return -1;
  }
  int count = -1;
  char line[128];
  while (std::fgets(line, sizeof(line), file) != nullptr) {
    // dma-buf fdinfo reports "count:\t<file reference count>".
    if (std::strncmp(line, "count:", 6) == 0) {
      count = std::atoi(line + 6);
      break;
    }
  }
  std::fclose(file);
  return count;
}

QcBufferPool::Block QcBufferPool::allocate_fresh(size_t byte_size)
{
  auto & loader = RpcMemLoader::instance();
  if (!loader.available()) {
    throw QcError(
            "qc buffer allocation requested but rpcmem (libcdsprpc.so) is unavailable");
  }

  Block block;
  block.ptr = static_cast<uint8_t *>(
    loader.alloc(kRpcmemHeapIdSystem, kRpcmemDefaultFlags, byte_size));
  if (block.ptr == nullptr) {
    throw QcError("rpcmem_alloc failed for " + std::to_string(byte_size) + " bytes");
  }

  block.fd = loader.to_fd(block.ptr);
  if (block.fd < 0) {
    loader.free(block.ptr);
    throw QcError("rpcmem_to_fd failed");
  }

  block.size = byte_size;
  // Nothing outside rpcmem refers to the block yet, so this is the idle value.
  block.baseline_refcount = dmabuf_refcount(block.fd);
  return block;
}

uint32_t QcBufferPool::take_slot_locked()
{
  if (!slots_initialized_) {
    slots_initialized_ = true;
    slots_ = BlockSlots::create(BlockSlots::kDefaultCapacity, instance_id_);
    if (!slots_) {
      RCUTILS_LOG_WARN_NAMED(
        "qc_buffer_backend",
        "QcBufferPool: shared slot table unavailable (memfd); readers cannot "
        "cache imports and blocks are reused only when unmapped everywhere");
    }
  }
  if (!slots_) {
    return kNoSlot;
  }
  // Slots of freed blocks become available once no reader references them.
  for (auto it = retired_slots_.begin(); it != retired_slots_.end(); ++it) {
    BlockSlot * slot = slots_->slot(*it);
    if (BlockSlots::try_claim(*slot)) {
      const uint32_t index = *it;
      retired_slots_.erase(it);
      return index;  // claimed: publish() releases it
    }
  }
  if (next_unused_slot_ < slots_->capacity()) {
    return next_unused_slot_++;
  }
  return kNoSlot;
}

QcBufferPool::Block QcBufferPool::acquire(size_t byte_size, uint64_t uid)
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = free_.begin(); it != free_.end(); ++it) {
      if (it->size != byte_size || !claim_locked(*it)) {
        continue;
      }
      Block block = *it;
      free_.erase(it);
      pooled_bytes_ -= block.size;
      ++reuse_count_;
      block.last_uid = 0;
      if (block.slot_index != kNoSlot) {
        BlockSlots::publish(*slots_->slot(block.slot_index), block.block_id, uid);
      }
      return block;
    }
  }

  Block block = allocate_fresh(byte_size);
  std::lock_guard<std::mutex> lock(mutex_);
  block.block_id = next_block_id_++;
  if (use_slots_) {
    block.slot_index = take_slot_locked();
    if (block.slot_index != kNoSlot) {
      BlockSlots::publish(*slots_->slot(block.slot_index), block.block_id, uid);
    }
  }
  return block;
}

bool QcBufferPool::nobody_else_maps(const Block & block) const
{
  if (block.baseline_refcount < 0) {
    return false;
  }
  const int refcount = dmabuf_refcount(block.fd);
  if (refcount < 0) {
    return false;
  }
  const int broker_refs =
    (FdBroker::constructed() && FdBroker::instance().holds_block(block.block_id)) ? 1 : 0;
  return refcount <= block.baseline_refcount + broker_refs;
}

bool QcBufferPool::claim_slotless(const Block & block) const
{
  if (block.baseline_refcount < 0) {
    return false;  // The kernel does not report dma-buf references: never reuse.
  }
  // 1. Stop offering the block's last publication to new subscribers. The broker
  //    dups the fd under the same lock before sending it, so a concurrent import
  //    is either visible in the refcount below or answered with a miss.
  if (block.last_uid != 0 && FdBroker::constructed() &&
    !FdBroker::instance().try_retire(block.last_uid, fetched_grace_, unfetched_grace_))
  {
    return false;
  }
  // 2. No other fd, mapping, in-flight SCM_RIGHTS message or driver mapping.
  const int refcount = dmabuf_refcount(block.fd);
  return refcount >= 0 && refcount <= block.baseline_refcount;
}

bool QcBufferPool::claim_locked(const Block & block)
{
  if (block.slot_index == kNoSlot) {
    return claim_slotless(block);
  }
  BlockSlot & slot = *slots_->slot(block.slot_index);
  // A publication that was offered to readers stays available for a while so
  // that late readers can still take it. One that never left the process can
  // only be referenced by readers that already took it.
  if (slot.offered.load(std::memory_order_acquire)) {
    const auto grace = slot.imported.load(std::memory_order_acquire) ?
      fetched_grace_ : unfetched_grace_;
    const int64_t age_ns =
      BlockSlots::now_ns() - slot.published_ns.load(std::memory_order_acquire);
    if (age_ns < std::chrono::duration_cast<std::chrono::nanoseconds>(grace).count()) {
      return false;
    }
  }
  if (BlockSlots::try_claim(slot)) {
    return true;
  }
  // Referenced: recover it only if every holder is gone (a reader died while
  // holding a reference, so its decrement will never come).
  if (slot.refcount.load(std::memory_order_acquire) > 0 && nobody_else_maps(block) &&
    BlockSlots::force_claim(slot))
  {
    ++reclaimed_count_;
    RCUTILS_LOG_WARN_NAMED(
      "qc_buffer_backend",
      "QcBufferPool: recovered block %llu whose readers exited without releasing it",
      static_cast<unsigned long long>(block.block_id));  // NOLINT(runtime/int)
    return true;
  }
  return false;
}

void QcBufferPool::free_block_locked(const Block & block)
{
  if (block.ptr == nullptr) {
    return;
  }
  if (block.slot_index != kNoSlot && slots_) {
    // Readers that still hold a reference keep their mapping (the kernel keeps
    // the memory alive); new readers fail the block id check. The slot is
    // recycled once unreferenced.
    slots_->slot(block.slot_index)->block_id.store(0, std::memory_order_release);
    retired_slots_.push_back(block.slot_index);
  }
  if (FdBroker::constructed()) {
    FdBroker::instance().unregister_block(block.block_id);
  }
  detail::notify_unmap(block.ptr);
  RpcMemLoader::instance().free(block.ptr);
}

void QcBufferPool::trim_idle_locked(std::chrono::steady_clock::time_point now)
{
  for (auto it = free_.begin(); it != free_.end(); ) {
    if (now - it->released_at < kIdleTrim) {
      break;  // free_ is ordered by release time
    }
    pooled_bytes_ -= it->size;
    free_block_locked(*it);
    it = free_.erase(it);
  }
}

void QcBufferPool::release(Block block, uint64_t last_uid)
{
  if (block.ptr == nullptr) {
    return;
  }
  block.last_uid = last_uid;
  block.released_at = std::chrono::steady_clock::now();

  std::lock_guard<std::mutex> lock(mutex_);
  trim_idle_locked(block.released_at);
  const bool reusable = block.slot_index != kNoSlot || block.baseline_refcount >= 0;
  if (!reusable || pooled_bytes_ + block.size > max_bytes_) {
    free_block_locked(block);
    return;
  }
  free_.push_back(block);
  pooled_bytes_ += block.size;
}

void QcBufferPool::clear()
{
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto & block : free_) {
    free_block_locked(block);
  }
  free_.clear();
  pooled_bytes_ = 0;
}

void QcBufferPool::mark_offered(uint32_t slot_index)
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (slots_ && slot_index != kNoSlot) {
    if (BlockSlot * slot = slots_->slot(slot_index)) {
      BlockSlots::mark_offered(*slot);
    }
  }
}

std::shared_ptr<BlockSlots> QcBufferPool::slots() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return slots_;
}

void QcBufferPool::set_max_bytes(size_t max_bytes)
{
  std::lock_guard<std::mutex> lock(mutex_);
  max_bytes_ = max_bytes;
  while (pooled_bytes_ > max_bytes_ && !free_.empty()) {
    pooled_bytes_ -= free_.front().size;
    free_block_locked(free_.front());
    free_.pop_front();
  }
}

size_t QcBufferPool::max_bytes() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return max_bytes_;
}

void QcBufferPool::set_retire_grace(
  std::chrono::milliseconds fetched_grace,
  std::chrono::milliseconds unfetched_grace)
{
  std::lock_guard<std::mutex> lock(mutex_);
  fetched_grace_ = fetched_grace;
  unfetched_grace_ = unfetched_grace;
}

void QcBufferPool::set_use_slots(bool use_slots)
{
  std::lock_guard<std::mutex> lock(mutex_);
  use_slots_ = use_slots;
}

size_t QcBufferPool::pooled_bytes() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return pooled_bytes_;
}

uint64_t QcBufferPool::reuse_count() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return reuse_count_;
}

uint64_t QcBufferPool::reclaimed_count() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return reclaimed_count_;
}

}  // namespace qc_buffer_backend
