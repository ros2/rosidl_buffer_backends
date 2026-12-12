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
project(executorch_conversions_qc)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(executorch_conversions REQUIRED)
find_package(pluginlib REQUIRED)
find_package(qc_buffer REQUIRED)
# Without the Qualcomm delegate, views still work and HTP programs copy.
find_package(executorch_qnn_vendor QUIET)
if(executorch_qnn_vendor_FOUND)
  message(STATUS "${PROJECT_NAME}: registering message storage with ${EXECUTORCH_QNN_VENDOR_BACKEND_LIBRARY}")
else()
  message(STATUS "${PROJECT_NAME}: no ExecuTorch Qualcomm delegate (${EXECUTORCH_QNN_VENDOR_SKIPPED}); "
    "Qualcomm programs will copy message storage")
endif()

add_library(${PROJECT_NAME} SHARED src/qc_conversion_plugin.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE
  executorch_conversions::executorch_conversions
  pluginlib::pluginlib
  qc_buffer::qc_buffer
  ${CMAKE_DL_LIBS}
)
if(executorch_qnn_vendor_FOUND)
  target_compile_definitions(${PROJECT_NAME} PRIVATE
    EXECUTORCH_CONVERSIONS_QC_DELEGATE_LIBRARY="${EXECUTORCH_QNN_VENDOR_BACKEND_LIBRARY}")
endif()
set_target_properties(${PROJECT_NAME} PROPERTIES
  INSTALL_RPATH_USE_LINK_PATH TRUE)

pluginlib_export_plugin_description_file(
  executorch_conversions
  executorch_conversions_qc.xml
)

install(
  TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

if(BUILD_TESTING)
  find_package(ament_cmake_cppcheck REQUIRED)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(launch_testing_ament_cmake REQUIRED)
  find_package(ament_cmake_ros REQUIRED)
  find_package(ament_lint_auto REQUIRED)
  list(APPEND AMENT_LINT_AUTO_EXCLUDE ament_cmake_cppcheck)
  ament_cppcheck(LIBRARIES googletest)
  ament_lint_auto_find_test_dependencies()

  # The test provides QnnExecuTorch{,De}RegisterExternalMem itself to watch the
  # plugin's registrations, so it must not load the real delegate.
  ament_add_gtest(test_executorch_conversions_qc test/test_executorch_conversions_qc.cpp)
  if(TARGET test_executorch_conversions_qc)
    target_link_libraries(test_executorch_conversions_qc
      executorch_conversions::executorch_conversions
      qc_buffer::qc_buffer)
    set_target_properties(test_executorch_conversions_qc PROPERTIES ENABLE_EXPORTS ON)
  endif()

  # Runs an exported HTP program on qc messages through the real delegate.
  if(executorch_qnn_vendor_FOUND)
    ament_add_gtest(test_executorch_conversions_qc_htp test/test_executorch_conversions_qc_htp.cpp
      TIMEOUT 120)
    if(TARGET test_executorch_conversions_qc_htp)
      target_link_libraries(test_executorch_conversions_qc_htp
        executorch_conversions::executorch_conversions
        qc_buffer::qc_buffer
        ${CMAKE_DL_LIBS})
      target_compile_definitions(test_executorch_conversions_qc_htp PRIVATE
        QNN_DELEGATE_LIBRARY="${EXECUTORCH_QNN_VENDOR_BACKEND_LIBRARY}")
    endif()
  endif()

  # qc messages need rpcmem (libcdsprpc, from the Qualcomm FastRPC packages);
  # the unit tests skip themselves without it, the launch tests are left out.
  find_library(CDSPRPC_LIBRARY NAMES cdsprpc libcdsprpc.so.1)
  if(CDSPRPC_LIBRARY)
    add_launch_test(test/test_et_tensor_intra_pubsub_fastrtps_launch.py
      TARGET test_et_tensor_qc_intra_pubsub_fastrtps_launch TIMEOUT 30
      RUNNER "${ament_cmake_ros_DIR}/run_test_isolated.py")
    add_launch_test(test/test_et_tensor_inter_pubsub_fastrtps_launch.py
      TARGET test_et_tensor_qc_inter_pubsub_fastrtps_launch TIMEOUT 30
      RUNNER "${ament_cmake_ros_DIR}/run_test_isolated.py")
  else()
    message(STATUS "${PROJECT_NAME}: no libcdsprpc, so the qc launch tests are not built")
  endif()
endif()

ament_package()
