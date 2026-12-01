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

#ifndef CUDA_DRIVER_HPP_
#define CUDA_DRIVER_HPP_

#include <cuda.h>

#include <string>
#include <utility>

namespace cuda_buffer_backend
{

/// \brief CUDA driver API, resolved from libcuda.so.1 at run time.
/// \details The driver library belongs to the installed NVIDIA driver, and
/// which package ships it differs between driver flavors. Linking it would
/// make a binary package of this library depend on the one flavor present
/// where it was built. The CUDA runtime loads the driver the same way.
namespace cuda_driver
{

// Every driver function this library calls. Add new ones here and call them
// as cuda_driver::<name>; a direct call does not link.
#define CUDA_BUFFER_DRIVER_FUNCTIONS(X) \
  X(cuInit) \
  X(cuGetErrorName) \
  X(cuGetErrorString) \
  X(cuMemGetAllocationGranularity) \
  X(cuMemCreate) \
  X(cuMemRelease) \
  X(cuMemAddressReserve) \
  X(cuMemAddressFree) \
  X(cuMemMap) \
  X(cuMemUnmap) \
  X(cuMemSetAccess) \
  X(cuMemExportToShareableHandle) \
  X(cuMemImportFromShareableHandle)

struct Api
{
#define CUDA_BUFFER_DRIVER_MEMBER(name) decltype(&::name) name = nullptr;
  CUDA_BUFFER_DRIVER_FUNCTIONS(CUDA_BUFFER_DRIVER_MEMBER)
#undef CUDA_BUFFER_DRIVER_MEMBER
};

/// \brief The loaded driver, or nullptr if libcuda.so.1 or one of the
/// functions above is not available. Loaded once, on first use.
const Api * api();

/// \brief Why api() returned nullptr. Empty if the driver is loaded.
const std::string & load_error();

/// \brief What the functions below return when the driver is not loaded.
constexpr CUresult kUnavailable = CUDA_ERROR_SHARED_OBJECT_INIT_FAILED;

#define CUDA_BUFFER_DRIVER_WRAPPER(name) \
  template<typename ... Args> \
  CUresult name(Args && ... args) \
  { \
    const Api * driver = api(); \
    return driver ? driver->name(std::forward<Args>(args)...) : kUnavailable; \
  }
CUDA_BUFFER_DRIVER_FUNCTIONS(CUDA_BUFFER_DRIVER_WRAPPER)
#undef CUDA_BUFFER_DRIVER_WRAPPER

}  // namespace cuda_driver
}  // namespace cuda_buffer_backend

#endif  // CUDA_DRIVER_HPP_
