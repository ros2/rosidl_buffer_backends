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

#ifndef QC_BUFFER__UNMAP_LISTENERS_HPP_
#define QC_BUFFER__UNMAP_LISTENERS_HPP_

#include <cstdint>
#include <functional>

#include "qc_buffer/visibility_control.h"

namespace qc_buffer_backend
{

/// Called with the CPU address of a dma-buf mapping right before qc_buffer
/// unmaps or frees it.
using UnmapListener = std::function<void (const void * base)>;

/// Register \p listener; returns an id for remove_unmap_listener().
///
/// Accelerator registrations made on a block's mapping (see get_block_mapping())
/// must be released before the mapping goes away: a later mapping can reuse the
/// address for another dma-buf. Listeners run synchronously, on the thread that
/// releases the mapping, possibly with qc_buffer's internal locks held: they
/// must not call back into qc_buffer and should return quickly. They are called
/// for every mapping qc_buffer releases, also ones the listener never saw.
QC_BUFFER_PUBLIC uint64_t add_unmap_listener(UnmapListener listener);

/// Remove a listener. When this returns, the listener is not running and will
/// not be called again.
QC_BUFFER_PUBLIC void remove_unmap_listener(uint64_t id);

namespace detail
{
/// Run the listeners for \p base (qc_buffer internal).
void notify_unmap(const void * base) noexcept;
}  // namespace detail

}  // namespace qc_buffer_backend

#endif  // QC_BUFFER__UNMAP_LISTENERS_HPP_
