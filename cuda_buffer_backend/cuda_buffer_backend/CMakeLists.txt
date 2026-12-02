cmake_minimum_required(VERSION 3.20)
project(cuda_buffer_backend)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()

find_package(CUDAToolkit REQUIRED)
message(STATUS "${PROJECT_NAME}: CUDA ${CUDAToolkit_VERSION} from ${CUDAToolkit_BIN_DIR}")

ament_auto_add_library(${PROJECT_NAME} SHARED
  src/cuda_buffer_backend_plugin.cpp
)

target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
)

target_link_libraries(${PROJECT_NAME}
  ${cuda_buffer_backend_msgs_TARGETS}
  rosidl_buffer_backend::rosidl_buffer_backend
  rosidl_runtime_cpp::rosidl_runtime_cpp
  rosidl_buffer_backend_registry::rosidl_buffer_backend_registry
  rosidl_typesupport_cpp::rosidl_typesupport_cpp
  pluginlib::pluginlib
  cuda_buffer::cuda_buffer
  rcutils::rcutils
  CUDA::cudart
)

# The install RPATH includes the CUDA runtime library directory.
set_target_properties(${PROJECT_NAME} PROPERTIES
  INSTALL_RPATH_USE_LINK_PATH TRUE
)

pluginlib_export_plugin_description_file(rosidl_buffer_backend cuda_buffer_plugin.xml)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()

  find_package(ament_cmake_gtest REQUIRED)
  find_package(rclcpp REQUIRED)
  find_package(rclcpp_components REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(std_msgs REQUIRED)
  find_package(launch_testing_ament_cmake REQUIRED)

  ament_add_gtest(test_cuda_buffer_backend
    test/test_cuda_buffer_backend.cpp
  )
  if(TARGET test_cuda_buffer_backend)
    target_link_libraries(test_cuda_buffer_backend
      ${PROJECT_NAME}
      rosidl_buffer_backend::rosidl_buffer_backend
      rosidl_runtime_cpp::rosidl_runtime_cpp
      rosidl_buffer_backend_registry::rosidl_buffer_backend_registry
      ${cuda_buffer_backend_msgs_TARGETS}
      CUDA::cudart
    )
  endif()

  ament_auto_add_library(cuda_image_publisher_component SHARED
    test/src/cuda_image_publisher_node.cpp
  )
  target_link_libraries(cuda_image_publisher_component
    cuda_buffer::cuda_buffer
    CUDA::cudart
    rclcpp::rclcpp
    rclcpp_components::component
    ${sensor_msgs_TARGETS}
    ${std_msgs_TARGETS}
    rosidl_runtime_cpp::rosidl_runtime_cpp
  )
  rclcpp_components_register_nodes(cuda_image_publisher_component
    "CudaImagePublisher")

  ament_auto_add_library(cuda_image_dso_publisher_component SHARED
    test/src/cuda_image_dso_publisher_node.cpp
  )
  set_target_properties(cuda_image_dso_publisher_component PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
  )
  target_link_libraries(cuda_image_dso_publisher_component
    cuda_buffer::cuda_buffer
    CUDA::cudart
    rclcpp::rclcpp
    rclcpp_components::component
    ${sensor_msgs_TARGETS}
    rosidl_runtime_cpp::rosidl_runtime_cpp
  )
  rclcpp_components_register_nodes(cuda_image_dso_publisher_component
    "CudaImageDsoPublisher")

  ament_auto_add_library(cuda_image_subscriber_component SHARED
    test/src/cuda_image_subscriber_node.cpp
  )
  target_link_libraries(cuda_image_subscriber_component
    cuda_buffer::cuda_buffer
    CUDA::cudart
    rclcpp::rclcpp
    rclcpp_components::component
    ${sensor_msgs_TARGETS}
    ${std_msgs_TARGETS}
    rosidl_runtime_cpp::rosidl_runtime_cpp
  )
  rclcpp_components_register_nodes(cuda_image_subscriber_component
    "CudaImageSubscriber")

  ament_auto_add_library(cuda_image_gpu_relay_component SHARED
    test/src/cuda_image_gpu_relay_node.cpp
  )
  target_link_libraries(cuda_image_gpu_relay_component
    cuda_buffer::cuda_buffer
    CUDA::cudart
    rclcpp::rclcpp
    rclcpp_components::component
    ${sensor_msgs_TARGETS}
    ${std_msgs_TARGETS}
    rosidl_runtime_cpp::rosidl_runtime_cpp
  )
  rclcpp_components_register_nodes(cuda_image_gpu_relay_component
    "CudaImageGpuRelay")

  # Exits with 77 when no CUDA device is usable; the launch tests then skip.
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/check_cuda_available.cpp"
    CONTENT [=[
#include <cuda_runtime.h>

int main()
{
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0 ? 0 : 77;
}
]=])
  add_executable(check_cuda_available "${CMAKE_CURRENT_BINARY_DIR}/check_cuda_available.cpp")
  target_link_libraries(check_cuda_available CUDA::cudart)

  add_launch_test(test/test_cuda_image_inter_pubsub_fastrtps_launch.py
    TARGET test_cuda_image_inter_pubsub_fastrtps_launch
    TIMEOUT 30
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  )

  add_launch_test(test/test_cuda_image_intra_pubsub_fastrtps_launch.py
    TARGET test_cuda_image_intra_pubsub_fastrtps_launch
    TIMEOUT 30
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  )

  add_launch_test(test/test_cuda_image_mixed_pubsub_fastrtps_launch.py
    TARGET test_cuda_image_mixed_pubsub_fastrtps_launch
    TIMEOUT 30
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  )

  add_launch_test(test/test_cuda_image_multiprocess_fastrtps_launch.py
    TARGET test_cuda_image_multiprocess_fastrtps_launch
    TIMEOUT 45
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  )

  add_launch_test(test/test_cuda_image_pool_dso_fastrtps_launch.py
    TARGET test_cuda_image_pool_dso_fastrtps_launch
    TIMEOUT 45
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  )

  add_launch_test(test/test_cuda_image_cpu_fallback_fastrtps_launch.py
    TARGET test_cuda_image_cpu_fallback_fastrtps_launch
    TIMEOUT 60
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  )

  add_launch_test(test/test_cuda_image_mixed_no_duplicate_fastrtps_launch.py
    TARGET test_cuda_image_mixed_no_duplicate_fastrtps_launch
    TIMEOUT 45
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  )

  add_launch_test(test/test_cuda_image_multi_pub_fastrtps_launch.py
    TARGET test_cuda_image_multi_pub_fastrtps_launch
    TIMEOUT 45
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  )

  add_launch_test(test/test_cuda_image_gpu_pipeline_fastrtps_launch.py
    TARGET test_cuda_image_gpu_pipeline_fastrtps_launch
    TIMEOUT 45
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  )
endif()

ament_auto_package(USE_SCOPED_HEADER_INSTALL_DIR)
