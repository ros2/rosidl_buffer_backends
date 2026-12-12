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

#include "cuda_buffer_rs/src/bridge.rs.h"

#include <new>
#include <stdexcept>

namespace cuda_buffer_rs
{
namespace
{
template<typename Function>
auto checked(NativeErrorKind & error, Function && function) -> decltype(function())
{
  try {
    return function();
  } catch (const std::bad_alloc &) {
    error = NativeErrorKind::BadAlloc;
    throw;
  } catch (const cuda_buffer_backend::CudaError &) {
    error = NativeErrorKind::Cuda;
    throw;
  } catch (const std::invalid_argument &) {
    error = NativeErrorKind::InvalidArgument;
    throw;
  } catch (const std::exception &) {
    error = NativeErrorKind::Other;
    throw;
  } catch (...) {
    error = NativeErrorKind::Other;
    throw std::runtime_error("unknown native CUDA error");
  }
}

// from_output_buffer stores the stream in the buffer for later host copies and
// clones, even when it then throws. Rust callers own the stream and may destroy
// it once the call fails or the handle is released, so the buffer must not keep
// it. Later operations use the backend's internal stream and still wait on the
// write event.
struct StoredStreamReset
{
  CxxBuffer & buffer;

  ~StoredStreamReset()
  {
    auto * impl = dynamic_cast<cuda_buffer_backend::CudaBufferImpl<uint8_t> *>(
      buffer.get_impl());
    if (impl) {
      impl->set_stream(nullptr);
    }
  }
};

}  // namespace

uintptr_t internal_stream(NativeErrorKind & error)
{
  return checked(error, []() {
             return reinterpret_cast<uintptr_t>(cuda_buffer_backend::get_internal_stream());
    });
}

std::unique_ptr<CxxBuffer> allocate(size_t size, NativeErrorKind & error)
{
  return checked(error, [&]() {
             return std::make_unique<CxxBuffer>(cuda_buffer_backend::allocate_buffer(size));
    });
}

bool is_cuda_backed(const CxxBuffer & buffer) noexcept
{
  return dynamic_cast<const cuda_buffer_backend::CudaBufferImpl<uint8_t> *>(
    buffer.get_impl()) != nullptr;
}

int32_t device_id(const CxxBuffer & buffer, NativeErrorKind & error)
{
  return checked(error, [&]() {
             const auto * impl = dynamic_cast<const cuda_buffer_backend::CudaBufferImpl<uint8_t> *>(
               buffer.get_impl());
             if (!impl) {
               throw std::invalid_argument("expected a CUDA-backed buffer");
             }
             return impl->get_device_id();
    });
}

std::unique_ptr<CxxReadHandle> acquire_read(
  const CxxBuffer & buffer, uintptr_t stream, NativeErrorKind & error)
{
  return checked(error, [&]() {
             return std::make_unique<CxxReadHandle>(
        cuda_buffer_backend::from_input_buffer(buffer, reinterpret_cast<cudaStream_t>(stream)),
        buffer.size());
    });
}

std::unique_ptr<CxxWriteHandle> acquire_write(
  CxxBuffer & buffer, uintptr_t stream, NativeErrorKind & error)
{
  return checked(error, [&]() {
             StoredStreamReset reset{buffer};
             auto handle = cuda_buffer_backend::from_output_buffer(
               buffer, reinterpret_cast<cudaStream_t>(stream));
             return std::make_unique<CxxWriteHandle>(std::move(handle), buffer.size());
    });
}

void CxxWriteHandle::copy_from(
  const uint8_t * source, size_t size, uintptr_t stream, int32_t kind)
{
  cuda_buffer_backend::to_buffer(
    source, size, handle_, reinterpret_cast<cudaStream_t>(stream),
    static_cast<cudaMemcpyKind>(kind));
}

void copy_to_buffer(
  CxxWriteHandle & handle, const uint8_t * source, size_t size,
  uintptr_t stream, int32_t kind, NativeErrorKind & error)
{
  checked(error, [&]() {handle.copy_from(source, size, stream, kind);});
}
}  // namespace cuda_buffer_rs
