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

#include "cuda_driver.hpp"

#include <dlfcn.h>

#include <string>

#include "cuda_buffer/cuda_error.hpp"

namespace cuda_buffer_backend
{
namespace cuda_driver
{

namespace
{

constexpr const char * kLibraryName = "libcuda.so.1";

// Expands the argument before making it a string, so a function that <cuda.h>
// renames with a macro is looked up under its real symbol name.
#define CUDA_BUFFER_STRINGIFY_EXPANDED(x) #x
#define CUDA_BUFFER_STRINGIFY(x) CUDA_BUFFER_STRINGIFY_EXPANDED(x)

struct Driver
{
  Api api;
  std::string error;

  Driver()
  {
    // Never closed: the CUDA runtime uses the same library until the process exits.
    void * library = dlopen(kLibraryName, RTLD_LAZY | RTLD_LOCAL);
    if (library == nullptr) {
      const char * reason = dlerror();
      error = std::string("cannot load the CUDA driver library: ") +
        (reason ? reason : kLibraryName);
      return;
    }
#define CUDA_BUFFER_DRIVER_RESOLVE(name) \
  api.name = reinterpret_cast<decltype(api.name)>( \
    dlsym(library, CUDA_BUFFER_STRINGIFY(name))); \
  if (api.name == nullptr && error.empty()) { \
    error = std::string(kLibraryName) + " has no " CUDA_BUFFER_STRINGIFY(name); \
  }
    CUDA_BUFFER_DRIVER_FUNCTIONS(CUDA_BUFFER_DRIVER_RESOLVE)
#undef CUDA_BUFFER_DRIVER_RESOLVE
  }
};

const Driver & driver()
{
  // Intentionally leaked: used from destructors that can run during static destruction.
  static const Driver * const instance = new Driver();
  return *instance;
}

}  // namespace

const Api * api()
{
  const Driver & loaded = driver();
  return loaded.error.empty() ? &loaded.api : nullptr;
}

const std::string & load_error()
{
  return driver().error;
}

}  // namespace cuda_driver

std::string CudaError::format_driver_error(
  const char * file, int line, const char * expr, CUresult err)
{
  if (cuda_driver::api() == nullptr) {
    return format_error(
      file, line, expr, "CUDA driver unavailable", cuda_driver::load_error().c_str());
  }
  const char * name = nullptr;
  const char * desc = nullptr;
  cuda_driver::cuGetErrorName(err, &name);
  cuda_driver::cuGetErrorString(err, &desc);
  return format_error(
    file, line, expr,
    name ? name : "UNKNOWN",
    desc ? desc : "no description");
}

}  // namespace cuda_buffer_backend
