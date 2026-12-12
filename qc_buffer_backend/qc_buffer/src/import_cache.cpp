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

#include "qc_buffer/import_cache.hpp"

#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <memory>
#include <utility>

#include "qc_buffer/fd_broker.hpp"

namespace qc_buffer_backend
{

ImportCache & ImportCache::instance()
{
  static ImportCache cache;
  return cache;
}

bool ImportCache::fetch(const BlockImportRequest & request, int & block_fd, int & slots_fd)
{
  block_fd = -1;
  slots_fd = -1;
  const int sock = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (sock < 0) {
    return false;
  }
  struct timeval tv{0, 500'000};
  ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  struct sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, request.socket_path.c_str(), sizeof(addr.sun_path) - 1);
  const uint64_t req[2] = {FdBroker::kBlockRequestMagic, request.block_id};
  if (::connect(sock, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) < 0 ||
    ::send(sock, req, sizeof(req), MSG_NOSIGNAL) != static_cast<ssize_t>(sizeof(req)))
  {
    ::close(sock);
    return false;
  }

  uint8_t status = 0;
  struct iovec iov{&status, 1};
  int fds[2] = {-1, -1};
  union {
    char buf[CMSG_SPACE(sizeof(fds))];
    struct cmsghdr align;
  } cmsg_buf{};
  struct msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = cmsg_buf.buf;
  msg.msg_controllen = sizeof(cmsg_buf.buf);
  const ssize_t r = ::recvmsg(sock, &msg, MSG_CMSG_CLOEXEC);
  ::close(sock);

  for (struct cmsghdr * c = CMSG_FIRSTHDR(&msg); c != nullptr; c = CMSG_NXTHDR(&msg, c)) {
    if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
      const size_t n = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
      std::memcpy(fds, CMSG_DATA(c), std::min<size_t>(n, 2) * sizeof(int));
    }
  }
  const bool ok = r > 0 && status == FdBroker::kStatusOk && !(msg.msg_flags & MSG_CTRUNC) &&
    fds[0] >= 0 && fds[1] >= 0;
  if (!ok) {
    for (int fd : fds) {
      if (fd >= 0) {
        ::close(fd);
      }
    }
    return false;
  }
  block_fd = fds[0];
  slots_fd = fds[1];
  return true;
}

std::shared_ptr<BlockSlots> ImportCache::slots_for_locked(uint64_t pool_instance_id, int slots_fd)
{
  auto it = slots_by_instance_.find(pool_instance_id);
  if (it != slots_by_instance_.end()) {
    if (auto existing = it->second.lock()) {
      ::close(slots_fd);
      return existing;
    }
  }
  auto slots = BlockSlots::map(slots_fd);  // takes ownership of slots_fd
  if (!slots || slots->instance_id() != pool_instance_id) {
    return nullptr;
  }
  slots_by_instance_[pool_instance_id] = slots;
  return slots;
}

void ImportCache::evict_locked()
{
  while (entries_.size() > capacity_) {
    auto victim = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      // Only the cache holds the mapping: no delivered buffer uses it.
      if (it->second.mapping.use_count() == 1 &&
        (victim == entries_.end() || it->second.last_used < victim->second.last_used))
      {
        victim = it;
      }
    }
    if (victim == entries_.end()) {
      break;
    }
    entries_.erase(victim);
  }
  for (auto it = slots_by_instance_.begin(); it != slots_by_instance_.end(); ) {
    it = it->second.expired() ? slots_by_instance_.erase(it) : std::next(it);
  }
}

ImportCache::Result ImportCache::take(const BlockImportRequest & request)
{
  Result result;
  if (request.block_id == 0 || request.element_count > request.dmabuf_size) {
    return result;
  }
  const Key key{request.pool_instance_id, request.block_id};
  std::shared_ptr<QcBuffer> mapping;
  std::shared_ptr<BlockSlots> slots;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
      if (it->second.mapping->size() != request.dmabuf_size) {
        return result;  // a block's size never changes: inconsistent descriptor
      }
      ++hits_;
      it->second.last_used = ++tick_;
      mapping = it->second.mapping;
      slots = it->second.slots;
    }
  }

  if (!mapping) {
    int block_fd = -1;
    int slots_fd = -1;
    if (!fetch(request, block_fd, slots_fd)) {
      return result;
    }
    void * ptr = ::mmap(
      nullptr, request.dmabuf_size, PROT_READ | PROT_WRITE, MAP_SHARED, block_fd, 0);
    if (ptr == MAP_FAILED) {
      ::close(block_fd);
      ::close(slots_fd);
      return result;
    }
    auto imported = std::make_shared<QcBuffer>(
      static_cast<uint8_t *>(ptr), request.dmabuf_size, block_fd);
    imported->set_block_identity(request.pool_instance_id, request.block_id, request.slot_index);

    std::lock_guard<std::mutex> lock(mutex_);
    ++misses_;
    auto it = entries_.find(key);
    if (it != entries_.end()) {
      // Another thread imported it meanwhile: keep a single mapping.
      ::close(slots_fd);
      if (it->second.mapping->size() != request.dmabuf_size) {
        return result;
      }
      mapping = it->second.mapping;
      slots = it->second.slots;
    } else {
      slots = slots_for_locked(request.pool_instance_id, slots_fd);
      if (!slots) {
        return result;
      }
      mapping = std::move(imported);
      entries_[key] = Entry{mapping, slots, ++tick_};
      evict_locked();
    }
  }

  BlockSlot * slot = slots->slot(request.slot_index);
  if (slot == nullptr) {
    return result;
  }
  if (!BlockSlots::acquire_reference(*slot, request.block_id, request.uid)) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++stale_;
    result.status = Status::kStale;
    return result;
  }

  // The reference is dropped when the last copy of the delivered buffer goes away.
  std::shared_ptr<void> lease(
    slot, [slots](BlockSlot * held) {BlockSlots::release_reference(*held);});
  result.impl = std::make_unique<QcBufferImpl<uint8_t>>(
    std::move(mapping), request.element_count, std::move(lease));
  result.status = Status::kOk;
  return result;
}

void ImportCache::clear()
{
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = entries_.begin(); it != entries_.end(); ) {
    it = it->second.mapping.use_count() == 1 ? entries_.erase(it) : std::next(it);
  }
  evict_locked();
}

void ImportCache::set_capacity(size_t capacity)
{
  std::lock_guard<std::mutex> lock(mutex_);
  capacity_ = capacity;
  evict_locked();
}

size_t ImportCache::size() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return entries_.size();
}

uint64_t ImportCache::hits() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return hits_;
}

uint64_t ImportCache::misses() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return misses_;
}

uint64_t ImportCache::stale() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return stale_;
}

}  // namespace qc_buffer_backend
