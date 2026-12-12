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

#include "qc_buffer/block_slots.hpp"

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <ctime>
#include <new>

namespace qc_buffer_backend
{

namespace
{

constexpr uint64_t kMagic = 0x51434253'4c4f5431ULL;  // "QCBSLOT1"
constexpr uint32_t kVersion = 1;

struct alignas(64) Header
{
  uint64_t magic;
  uint32_t version;
  uint32_t capacity;
  uint64_t instance_id;
};

size_t table_bytes(uint32_t capacity)
{
  return sizeof(Header) + static_cast<size_t>(capacity) * sizeof(BlockSlot);
}

BlockSlot * slots_of(void * base)
{
  return reinterpret_cast<BlockSlot *>(static_cast<uint8_t *>(base) + sizeof(Header));
}

}  // namespace

BlockSlots::BlockSlots(int fd, void * base, size_t bytes, uint32_t capacity, uint64_t instance_id)
: fd_(fd), base_(base), bytes_(bytes), capacity_(capacity), instance_id_(instance_id)
{
}

BlockSlots::~BlockSlots()
{
  ::munmap(base_, bytes_);
  ::close(fd_);
}

std::shared_ptr<BlockSlots> BlockSlots::create(uint32_t capacity, uint64_t instance_id)
{
  if (capacity == 0) {
    return nullptr;
  }
  const int fd = ::memfd_create("qc_buffer_slots", MFD_CLOEXEC);
  if (fd < 0) {
    return nullptr;
  }
  const size_t bytes = table_bytes(capacity);
  if (::ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
    ::close(fd);
    return nullptr;
  }
  void * base = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (base == MAP_FAILED) {
    ::close(fd);
    return nullptr;
  }
  // ftruncate zero-fills: every slot starts with refcount 0 and block_id 0.
  auto * header = new (base) Header{kMagic, kVersion, capacity, instance_id};
  (void)header;
  BlockSlot * slots = slots_of(base);
  for (uint32_t i = 0; i < capacity; ++i) {
    new (&slots[i]) BlockSlot{};
  }
  return std::shared_ptr<BlockSlots>(new BlockSlots(fd, base, bytes, capacity, instance_id));
}

std::shared_ptr<BlockSlots> BlockSlots::map(int fd)
{
  if (fd < 0) {
    return nullptr;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) < sizeof(Header)) {
    ::close(fd);
    return nullptr;
  }
  const size_t bytes = static_cast<size_t>(st.st_size);
  void * base = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (base == MAP_FAILED) {
    ::close(fd);
    return nullptr;
  }
  const auto * header = static_cast<const Header *>(base);
  if (header->magic != kMagic || header->version != kVersion || header->capacity == 0 ||
    table_bytes(header->capacity) != bytes)
  {
    ::munmap(base, bytes);
    ::close(fd);
    return nullptr;
  }
  return std::shared_ptr<BlockSlots>(
    new BlockSlots(fd, base, bytes, header->capacity, header->instance_id));
}

BlockSlot * BlockSlots::slot(uint32_t index)
{
  return index < capacity_ ? &slots_of(base_)[index] : nullptr;
}

bool BlockSlots::acquire_reference(BlockSlot & slot, uint64_t block_id, uint64_t uid)
{
  int32_t refs = slot.refcount.load(std::memory_order_acquire);
  do {
    if (refs < 0) {
      return false;  // the owner is recycling the block
    }
  } while (!slot.refcount.compare_exchange_weak(
    refs, refs + 1, std::memory_order_acq_rel, std::memory_order_acquire));

  // The reference is held: the owner cannot recycle the block from now on, so a
  // matching publication stays valid until release_reference().
  if (slot.block_id.load(std::memory_order_acquire) != block_id ||
    slot.uid.load(std::memory_order_acquire) != uid)
  {
    slot.refcount.fetch_sub(1, std::memory_order_acq_rel);
    return false;
  }
  slot.imported.store(1, std::memory_order_release);
  return true;
}

void BlockSlots::release_reference(BlockSlot & slot)
{
  slot.refcount.fetch_sub(1, std::memory_order_acq_rel);
}

bool BlockSlots::try_claim(BlockSlot & slot)
{
  int32_t expected = 0;
  return slot.refcount.compare_exchange_strong(
    expected, kClaimed, std::memory_order_acq_rel, std::memory_order_acquire);
}

bool BlockSlots::force_claim(BlockSlot & slot)
{
  int32_t refs = slot.refcount.load(std::memory_order_acquire);
  while (refs >= 0) {
    if (slot.refcount.compare_exchange_weak(
        refs, kClaimed, std::memory_order_acq_rel, std::memory_order_acquire))
    {
      return true;
    }
  }
  return false;  // already claimed
}

void BlockSlots::publish(BlockSlot & slot, uint64_t block_id, uint64_t uid)
{
  slot.block_id.store(block_id, std::memory_order_relaxed);
  slot.uid.store(uid, std::memory_order_relaxed);
  slot.imported.store(0, std::memory_order_relaxed);
  slot.offered.store(0, std::memory_order_relaxed);
  slot.published_ns.store(now_ns(), std::memory_order_relaxed);
  // Release the claim last: a reader whose increment succeeds afterwards sees the
  // new publication and rejects the previous uid.
  slot.refcount.store(0, std::memory_order_release);
}

void BlockSlots::mark_offered(BlockSlot & slot)
{
  if (slot.offered.load(std::memory_order_acquire) == 0) {
    slot.published_ns.store(now_ns(), std::memory_order_relaxed);
    slot.offered.store(1, std::memory_order_release);
  }
}

int64_t BlockSlots::now_ns()
{
  struct timespec ts{};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

}  // namespace qc_buffer_backend
