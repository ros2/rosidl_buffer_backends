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

#include "qc_buffer/qc_buffer.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <utility>

#include "qc_buffer/qc_buffer_pool.hpp"
#include "qc_buffer/rpcmem_loader.hpp"
#include "qc_buffer/unmap_listeners.hpp"

namespace qc_buffer_backend
{

namespace
{

uint64_t next_uid()
{
  static std::atomic<uint64_t> counter{1};
  return counter.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

QcBuffer::QcBuffer(size_t byte_size)
{
  if (byte_size == 0) {
    return;
  }

  const uint64_t uid = next_uid();
  auto & pool = QcBufferPool::instance();
  const QcBufferPool::Block block = pool.acquire(byte_size, uid);
  ptr_ = block.ptr;
  fd_ = block.fd;
  size_ = block.size;
  baseline_refcount_ = block.baseline_refcount;
  uid_ = uid;
  pool_instance_id_ = pool.instance_id();
  block_id_ = block.block_id;
  slot_index_ = block.slot_index;
  origin_ = Origin::kRpcmem;
}

QcBuffer::QcBuffer(uint8_t * ptr, size_t size, int fd)
: ptr_(ptr), fd_(fd), size_(size), uid_(next_uid()), origin_(Origin::kMmap)
{
}

QcBuffer::~QcBuffer()
{
  reset();
}

QcBuffer::QcBuffer(QcBuffer && other) noexcept
: ptr_(other.ptr_), fd_(other.fd_), size_(other.size_),
  uid_(other.uid_), baseline_refcount_(other.baseline_refcount_),
  pool_instance_id_(other.pool_instance_id_), block_id_(other.block_id_),
  slot_index_(other.slot_index_), origin_(other.origin_)
{
  other.ptr_ = nullptr;
  other.fd_ = -1;
  other.size_ = 0;
  other.uid_ = 0;
  other.baseline_refcount_ = -1;
  other.pool_instance_id_ = 0;
  other.block_id_ = 0;
  other.slot_index_ = UINT32_MAX;
}

QcBuffer & QcBuffer::operator=(QcBuffer && other) noexcept
{
  if (this != &other) {
    reset();
    ptr_ = other.ptr_;
    fd_ = other.fd_;
    size_ = other.size_;
    uid_ = other.uid_;
    baseline_refcount_ = other.baseline_refcount_;
    pool_instance_id_ = other.pool_instance_id_;
    block_id_ = other.block_id_;
    slot_index_ = other.slot_index_;
    origin_ = other.origin_;
    other.ptr_ = nullptr;
    other.fd_ = -1;
    other.size_ = 0;
    other.uid_ = 0;
    other.baseline_refcount_ = -1;
    other.pool_instance_id_ = 0;
    other.block_id_ = 0;
    other.slot_index_ = UINT32_MAX;
  }
  return *this;
}

void QcBuffer::reset() noexcept
{
  if (ptr_ != nullptr) {
    if (origin_ == Origin::kMmap) {
      detail::notify_unmap(ptr_);
      ::munmap(ptr_, size_);
      if (fd_ >= 0) {
        ::close(fd_);
      }
    } else {
      bool pooled = false;
      if (QcBufferPool::alive()) {
        QcBufferPool::Block block;
        block.ptr = ptr_;
        block.fd = fd_;
        block.size = size_;
        block.baseline_refcount = baseline_refcount_;
        block.block_id = block_id_;
        block.slot_index = slot_index_;
        try {
          QcBufferPool::instance().release(block, uid_);
          pooled = true;
        } catch (...) {
          // e.g. std::bad_alloc while recording the block: free it instead.
        }
      }
      if (!pooled) {
        detail::notify_unmap(ptr_);
        RpcMemLoader::instance().free(ptr_);
      }
    }
    ptr_ = nullptr;
  }
  fd_ = -1;
  size_ = 0;
  uid_ = 0;
  baseline_refcount_ = -1;
  pool_instance_id_ = 0;
  block_id_ = 0;
  slot_index_ = UINT32_MAX;
}

}  // namespace qc_buffer_backend
