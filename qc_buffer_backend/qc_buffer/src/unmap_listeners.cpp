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

#include "qc_buffer/unmap_listeners.hpp"

#include <atomic>
#include <map>
#include <mutex>
#include <utility>

namespace qc_buffer_backend
{

namespace
{

struct Listeners
{
  // Recursive: a listener may release another buffer (and so unmap) while it
  // runs, for example by dropping the last reference to a message.
  std::recursive_mutex mutex;
  std::map<uint64_t, UnmapListener> by_id;
  uint64_t next_id{1};
  std::atomic<size_t> count{0};
};

Listeners & listeners()
{
  // Leaked on purpose: buffers can be released during static destruction.
  static auto * instance = new Listeners();
  return *instance;
}

}  // namespace

uint64_t add_unmap_listener(UnmapListener listener)
{
  auto & l = listeners();
  std::lock_guard<std::recursive_mutex> lock(l.mutex);
  const uint64_t id = l.next_id++;
  l.by_id.emplace(id, std::move(listener));
  l.count.store(l.by_id.size(), std::memory_order_release);
  return id;
}

void remove_unmap_listener(uint64_t id)
{
  auto & l = listeners();
  std::lock_guard<std::recursive_mutex> lock(l.mutex);
  l.by_id.erase(id);
  l.count.store(l.by_id.size(), std::memory_order_release);
}

namespace detail
{

void notify_unmap(const void * base) noexcept
{
  auto & l = listeners();
  if (base == nullptr || l.count.load(std::memory_order_acquire) == 0) {
    return;
  }
  std::lock_guard<std::recursive_mutex> lock(l.mutex);
  for (auto & entry : l.by_id) {
    try {
      entry.second(base);
    } catch (...) {
      // A listener must not stop the release of the memory.
    }
  }
}

}  // namespace detail

}  // namespace qc_buffer_backend
