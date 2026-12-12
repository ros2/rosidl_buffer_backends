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

#ifndef QC_BUFFER__QC_BUFFER_API_HPP_
#define QC_BUFFER__QC_BUFFER_API_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "qc_buffer/qc_buffer.hpp"
#include "qc_buffer/qc_buffer_impl.hpp"
#include "qc_buffer/unmap_listeners.hpp"
#include "rosidl_buffer/buffer.hpp"

namespace qc_buffer_backend
{

/// \brief Allocate a fresh qc-backed rosidl::Buffer<uint8_t> of \p count
/// bytes. Pure allocation: no data is copied. The caller owns the returned
/// buffer and assigns it wherever the message schema needs it. Throws
/// QcError if the rpcmem allocation fails.
inline rosidl::Buffer<uint8_t> allocate_buffer(size_t count)
{
  return rosidl::Buffer<uint8_t>(
    std::make_unique<QcBufferImpl<uint8_t>>(count));
}

namespace detail
{

inline QcBufferImpl<uint8_t> * qc_impl_of(rosidl::Buffer<uint8_t> & buffer)
{
  return dynamic_cast<QcBufferImpl<uint8_t> *>(buffer.get_impl());
}

inline const QcBufferImpl<uint8_t> * qc_impl_of(const rosidl::Buffer<uint8_t> & buffer)
{
  return dynamic_cast<const QcBufferImpl<uint8_t> *>(buffer.get_impl());
}

}  // namespace detail

/// \brief Return the dma-buf fd backing \p buffer, or -1 if the buffer is not
/// qc-backed (e.g. a CPU buffer) or has no allocation.
///
/// This is the integration point for HTP zero-copy: the application passes
/// this fd to the HTP accelerator so it reads the same physical memory the
/// CPU wrote, without a copy. The backend itself stays independent of any
/// accelerator SDK.
inline int get_dmabuf_fd(const rosidl::Buffer<uint8_t> & buffer)
{
  const auto * impl = detail::qc_impl_of(buffer);
  if (!impl) {
    return -1;
  }
  const auto & qc = impl->get_qc_buffer();
  return qc ? qc->dmabuf_fd() : -1;
}

/// \brief Return the CPU-accessible pointer backing \p buffer, or nullptr if
/// the buffer is not qc-backed. The bytes are directly readable/writable.
inline uint8_t * get_data_ptr(rosidl::Buffer<uint8_t> & buffer)
{
  auto * impl = detail::qc_impl_of(buffer);
  if (!impl) {
    return nullptr;
  }
  auto & qc = impl->get_qc_buffer();
  return qc ? qc->data() : nullptr;
}

/// \brief Return a read-only CPU-accessible pointer backing \p buffer, or
/// nullptr if the buffer is not qc-backed.
inline const uint8_t * get_data_ptr(const rosidl::Buffer<uint8_t> & buffer)
{
  const auto * impl = detail::qc_impl_of(buffer);
  if (!impl) {
    return nullptr;
  }
  const auto & qc = impl->get_qc_buffer();
  return qc ? qc->data() : nullptr;
}

/// Identity of the pooled block that holds a buffer's data.
struct BlockIdentity
{
  uint64_t pool_instance_id;  ///< random id of the publisher's buffer pool
  uint64_t block_id;          ///< block within that pool
};

/// Identity of the pooled block behind \p buffer, if any.
///
/// A publisher's pool reuses blocks across publications, and a subscriber maps
/// each block once, so consecutive messages often share a block. The identity,
/// together with get_dmabuf_fd() and get_data_ptr(), stays the same for every
/// message backed by that block in this process: accelerator registrations (for
/// example QnnMem_register) can be cached per identity instead of being redone
/// for every message. Keep the message alive while the accelerator uses it; the
/// publisher may rewrite the block once every message referencing it is gone.
inline std::optional<BlockIdentity> get_block_identity(const rosidl::Buffer<uint8_t> & buffer)
{
  const auto * impl = detail::qc_impl_of(buffer);
  if (!impl || !impl->get_qc_buffer() || impl->get_qc_buffer()->block_id() == 0) {
    return std::nullopt;
  }
  const auto & qc = impl->get_qc_buffer();
  return BlockIdentity{qc->pool_instance_id(), qc->block_id()};
}

/// CPU mapping of the pooled block behind a buffer.
struct BlockMapping
{
  void * base;   ///< start of the block's mapping in this process
  int fd;        ///< the block's dma-buf, owned by qc_buffer
  size_t bytes;  ///< size of the mapping
};

/// Mapping of the pooled block behind \p buffer, if any.
///
/// The buffer's data starts at \p base. The mapping stays valid, at the same
/// address, until qc_buffer releases the block, which it announces to the
/// listeners registered with add_unmap_listener() (see unmap_listeners.hpp):
/// accelerator registrations of the mapping can be kept until then.
inline std::optional<BlockMapping> get_block_mapping(const rosidl::Buffer<uint8_t> & buffer)
{
  const auto * impl = detail::qc_impl_of(buffer);
  if (!impl || !impl->get_qc_buffer() || impl->get_qc_buffer()->block_id() == 0) {
    return std::nullopt;
  }
  const auto & qc = impl->get_qc_buffer();
  return BlockMapping{const_cast<uint8_t *>(qc->data()), qc->dmabuf_fd(), qc->size()};
}

}  // namespace qc_buffer_backend

#endif  // QC_BUFFER__QC_BUFFER_API_HPP_
