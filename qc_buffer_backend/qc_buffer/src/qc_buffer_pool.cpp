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

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include "qc_buffer/fd_broker.hpp"
#include "qc_buffer/qc_error.hpp"
#include "qc_buffer/rpcmem_loader.hpp"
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

}  // namespace

QcBufferPool & QcBufferPool::instance()
{
  static QcBufferPool pool;
  return pool;
}

std::atomic<bool> QcBufferPool::alive_{false};

QcBufferPool::QcBufferPool()
: max_bytes_(max_bytes_from_env())
{
  // Construct the loader first so that it is destroyed after the pool.
  (void)RpcMemLoader::instance();
  alive_.store(true, std::memory_order_release);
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

void QcBufferPool::free_block(const Block & block)
{
  if (block.ptr != nullptr) {
    RpcMemLoader::instance().free(block.ptr);
  }
}

bool QcBufferPool::reusable(const Block & block) const
{
  if (block.baseline_refcount < 0) {
    return false;  // The kernel does not report dma-buf references: never reuse.
  }
  // 1. Stop offering the block's last publication to new subscribers. Once the
  //    broker forgets the uid, the only way to reach the memory is through
  //    references that already exist, which step 2 accounts for. The broker dups
  //    the fd under the same lock before sending it, so a concurrent import is
  //    either visible in the refcount below or answered with a miss.
  if (block.last_uid != 0 && FdBroker::constructed() &&
    !FdBroker::instance().try_retire(block.last_uid, fetched_grace_, unfetched_grace_))
  {
    return false;
  }
  // 2. No other fd, mapping, in-flight SCM_RIGHTS message or driver mapping.
  const int refcount = dmabuf_refcount(block.fd);
  return refcount >= 0 && refcount <= block.baseline_refcount;
}

QcBufferPool::Block QcBufferPool::acquire(size_t byte_size)
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = free_.begin(); it != free_.end(); ++it) {
      if (it->size != byte_size || !reusable(*it)) {
        continue;
      }
      Block block = *it;
      free_.erase(it);
      pooled_bytes_ -= block.size;
      ++reuse_count_;
      block.last_uid = 0;
      return block;
    }
  }
  return allocate_fresh(byte_size);
}

void QcBufferPool::trim_idle(std::chrono::steady_clock::time_point now)
{
  for (auto it = free_.begin(); it != free_.end(); ) {
    if (now - it->released_at < kIdleTrim) {
      break;  // free_ is ordered by release time
    }
    pooled_bytes_ -= it->size;
    free_block(*it);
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
  trim_idle(block.released_at);
  if (block.baseline_refcount < 0 || pooled_bytes_ + block.size > max_bytes_) {
    // rpcmem_free is safe even if another process still maps the dma-buf: the
    // kernel keeps the memory alive until its last reference goes away.
    free_block(block);
    return;
  }
  free_.push_back(block);
  pooled_bytes_ += block.size;
}

void QcBufferPool::clear()
{
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto & block : free_) {
    free_block(block);
  }
  free_.clear();
  pooled_bytes_ = 0;
}

void QcBufferPool::set_max_bytes(size_t max_bytes)
{
  std::lock_guard<std::mutex> lock(mutex_);
  max_bytes_ = max_bytes;
  while (pooled_bytes_ > max_bytes_ && !free_.empty()) {
    pooled_bytes_ -= free_.front().size;
    free_block(free_.front());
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

}  // namespace qc_buffer_backend
