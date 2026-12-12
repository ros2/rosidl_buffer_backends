# Copyright 2026 Open Source Robotics Foundation, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.28)
project(executorch_qnn_vendor)

find_package(ament_cmake REQUIRED)
# The linters run also when this package skips and installs no backend.
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

# ExecuTorch's Qualcomm delegate (libexecutorch_backend_qnn.so) for Linux on
# Qualcomm SoCs with a Hexagon HTP. The ExecuTorch wheels ship it only for
# x86_64, where it serves ahead-of-time compilation, so it is built here from
# the ExecuTorch release that executorch_vendor uses, against the QNN SDK found
# on the system, and it links executorch_vendor's runtime (one backend registry
# per process).
#
# The build applies two patches:
# - patches/0001-*.patch keeps the delegate's shared-buffer manager alive until
#   the process exits, so freeing or deregistering memory from a static
#   destructor or an atexit handler is safe.
# - patches/0002-*.patch lets an application register memory it already owns
#   (a dma-buf it imported, for example) as QNN shared memory:
#   QnnExecuTorchRegisterExternalMem / QnnExecuTorchDeRegisterExternalMem.

find_package(executorch_vendor REQUIRED)

set(_version "1.6.0")
set(_commit "4776f71b6f0daa5dfc7d758d5836fc1cc0d40154")  # v1.6.0

set(EXECUTORCH_QNN_VENDOR_SKIPPED "")
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _arch)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT _arch MATCHES "^(aarch64|arm64)$")
  set(EXECUTORCH_QNN_VENDOR_SKIPPED
    "the Qualcomm delegate runs on Linux aarch64, and this is ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
elseif(NOT _version STREQUAL EXECUTORCH_VENDOR_SELECTED_VERSION)
  set(EXECUTORCH_QNN_VENDOR_SKIPPED
    "it builds ExecuTorch ${_version}, and executorch_vendor uses ${EXECUTORCH_VENDOR_SELECTED_VERSION}")
endif()

# The QNN SDK: QNN_SDK_ROOT (CMake or environment variable) with include/QNN,
# else the headers that the Qualcomm Ubuntu packages (qairt-headers) install.
if(NOT EXECUTORCH_QNN_VENDOR_SKIPPED)
  if(NOT DEFINED QNN_SDK_ROOT AND DEFINED ENV{QNN_SDK_ROOT})
    set(QNN_SDK_ROOT "$ENV{QNN_SDK_ROOT}")
  endif()
  if(DEFINED QNN_SDK_ROOT)
    set(_qnn_include "${QNN_SDK_ROOT}/include/QNN")
  else()
    find_path(_qnn_include_parent QNN/QnnInterface.h PATHS /usr/include NO_DEFAULT_PATH)
    set(_qnn_include "${_qnn_include_parent}/QNN")
  endif()
  if(NOT EXISTS "${_qnn_include}/QnnInterface.h")
    set(EXECUTORCH_QNN_VENDOR_SKIPPED
      "no QNN SDK headers were found (set QNN_SDK_ROOT, or install qairt-headers)")
  else()
    file(STRINGS "${_qnn_include}/QnnSdkBuildId.h" _qnn_build_id
      REGEX "#define QNN_SDK_BUILD_ID \"")
    string(REGEX REPLACE ".*\"(.*)\".*" "\\1" _qnn_build_id "${_qnn_build_id}")
  endif()
endif()

if(EXECUTORCH_QNN_VENDOR_SKIPPED)
  message(WARNING "${PROJECT_NAME}: skipping the ExecuTorch ${_version} Qualcomm delegate, "
    "because ${EXECUTORCH_QNN_VENDOR_SKIPPED}.")
  ament_package(CONFIG_EXTRAS_POST "executorch_qnn_vendor-extras.cmake.in")
  return()
endif()

find_package(executorch ${EXECUTORCH_VENDOR_VERSION_RANGE} REQUIRED CONFIG)
get_target_property(_runtime executorch::runtime IMPORTED_LOCATION)
get_filename_component(_runtime_dir "${_runtime}" DIRECTORY)
get_filename_component(_runtime_dir "${_runtime_dir}" REALPATH)
message(STATUS "${PROJECT_NAME}: building the Qualcomm delegate of ExecuTorch ${_version} "
  "against QNN ${_qnn_build_id} (${_qnn_include}) for the runtime in ${_runtime_dir}")

# ExecuTorch's build looks for ${QNN_SDK_ROOT}/include/QNN, so a system install
# is presented through a small root of its own.
set(_qnn_root "${CMAKE_CURRENT_BINARY_DIR}/qnn_sdk_root")
file(MAKE_DIRECTORY "${_qnn_root}/include")
file(CREATE_LINK "${_qnn_include}" "${_qnn_root}/include/QNN" SYMBOLIC)

include(ExternalProject)
find_package(Git REQUIRED)
# ExecuTorch generates code with Python at configure time.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
# ExecuTorch requires its source tree to be named executorch.
set(_source "${CMAKE_CURRENT_BINARY_DIR}/src/executorch")
set(_build "${CMAKE_CURRENT_BINARY_DIR}/executorch-build")
set(_library "${_build}/backends/qualcomm/libexecutorch_backend_qnn.so")
externalproject_add(executorch_qnn
  GIT_REPOSITORY https://github.com/pytorch/executorch.git
  GIT_TAG ${_commit}
  GIT_PROGRESS FALSE
  # Only what the runtime and the Qualcomm delegate build needs.
  GIT_SUBMODULES
    shim third-party/flatbuffers third-party/flatcc third-party/json
    third-party/gflags third-party/pocketfft
    kernels/optimized/third-party/eigen
    backends/xnnpack/third-party/pthreadpool backends/xnnpack/third-party/cpuinfo
    backends/xnnpack/third-party/FXdiv backends/xnnpack/third-party/FP16
  GIT_SUBMODULES_RECURSE FALSE
  SOURCE_DIR "${_source}"
  BINARY_DIR "${_build}"
  PATCH_COMMAND ${GIT_EXECUTABLE} apply --whitespace=nowarn
    "${CMAKE_CURRENT_SOURCE_DIR}/patches/0001-qualcomm-keep-shared-buffer-alive-until-exit.patch"
    "${CMAKE_CURRENT_SOURCE_DIR}/patches/0002-qualcomm-register-external-memory-as-shared-buffers.patch"
  # The checkout holds XML test data that colcon test-result would read as
  # test results, since it scans the build folder.
  COMMAND ${CMAKE_COMMAND} -DDIR=<SOURCE_DIR> -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/remove_xml.cmake"
  UPDATE_COMMAND ""
  CMAKE_ARGS
    -DCMAKE_BUILD_TYPE=Release
    -DEXECUTORCH_BUILD_QNN=ON
    -DQNN_SDK_ROOT=${_qnn_root}
    # Link the shared runtime, named like the wheel's (libexecutorch.so).
    -DEXECUTORCH_BUILD_SHARED=ON
    -DCMAKE_PLATFORM_NO_VERSIONED_SONAME=ON
    -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON
    -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON
    -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON
    -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON
    -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON
    -DEXECUTORCH_BUILD_XNNPACK=OFF
    -DEXECUTORCH_BUILD_PYBIND=OFF
    -DEXECUTORCH_ENABLE_LOGGING=ON
    -DPYTHON_EXECUTABLE=${Python3_EXECUTABLE}
  BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target qnn_executorch_backend
  INSTALL_COMMAND ""
  BUILD_BYPRODUCTS "${_library}")

# A target so the build of this package waits for the delegate.
add_custom_target(${PROJECT_NAME}_backend ALL DEPENDS executorch_qnn)

set(_lib_dir "opt/${PROJECT_NAME}/lib")
install(FILES "${_library}" DESTINATION "${_lib_dir}"
  PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE
  WORLD_READ WORLD_EXECUTE)
# The delegate finds libexecutorch.so in executorch_vendor, not in the build
# tree it was linked in.
install(CODE "
  file(RPATH_SET FILE \"\$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/${_lib_dir}/libexecutorch_backend_qnn.so\"
    NEW_RPATH \"${_runtime_dir}\")")
install(FILES "${_source}/backends/qualcomm/runtime/QnnExecuTorch.h"
  DESTINATION "opt/${PROJECT_NAME}/include/executorch/backends/qualcomm/runtime")
install(FILES NOTICE DESTINATION "share/${PROJECT_NAME}")

set(EXECUTORCH_QNN_VENDOR_QNN_BUILD_ID "${_qnn_build_id}")
ament_package(CONFIG_EXTRAS_POST "executorch_qnn_vendor-extras.cmake.in")
