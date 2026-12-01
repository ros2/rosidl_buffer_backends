cmake_minimum_required(VERSION 3.20)
project(cuda_buffer)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_buffer REQUIRED)
find_package(cuda_buffer_backend_msgs REQUIRED)
find_package(rmw REQUIRED)
find_package(rcutils REQUIRED)

find_package(CUDAToolkit REQUIRED)
message(STATUS "${PROJECT_NAME}: CUDA ${CUDAToolkit_VERSION} from ${CUDAToolkit_BIN_DIR}")

add_library(${PROJECT_NAME} SHARED
  src/cuda_buffer.cpp
  src/cuda_buffer_impl.cpp
  src/cuda_buffer_ipc_manager.cpp
  src/cuda_driver.cpp
  src/cuda_memory_pool.cpp
  src/host_endpoint_manager.cpp
)

target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
  ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(${PROJECT_NAME}
  PUBLIC
    rosidl_buffer::rosidl_buffer
    rmw::rmw
    rcutils::rcutils
    ${cuda_buffer_backend_msgs_TARGETS}
  PRIVATE
    CUDA::cudart
    ${CMAKE_DL_LIBS}
    rt
)

# CUDA::cuda_driver is deliberately not linked: src/cuda_driver.hpp loads it at
# run time. Reject undefined symbols so that a direct driver call fails here
# rather than when the library is loaded. Sanitizer builds are exempt: Clang
# leaves the sanitizer runtime undefined in shared libraries.
if(NOT CMAKE_CXX_FLAGS MATCHES "-fsanitize=")
  target_link_options(${PROJECT_NAME} PRIVATE "LINKER:--no-undefined")
endif()

install(
  DIRECTORY include/
  DESTINATION include/${PROJECT_NAME}
)

install(
  TARGETS ${PROJECT_NAME}
  EXPORT ${PROJECT_NAME}
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
  INCLUDES DESTINATION include/${PROJECT_NAME}
)

ament_export_targets(${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(rosidl_buffer cuda_buffer_backend_msgs rmw rcutils)
ament_export_libraries(${PROJECT_NAME})
ament_export_include_directories(include/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()

  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_ipc_dispatcher_lifetime
    test/test_ipc_dispatcher_lifetime.cpp
  )
  if(TARGET test_ipc_dispatcher_lifetime)
    target_link_libraries(test_ipc_dispatcher_lifetime ${PROJECT_NAME})
  endif()

  ament_add_gtest(test_cuda_buffer
    test/test_cuda_buffer.cpp
  )
  if(TARGET test_cuda_buffer)
    target_link_libraries(test_cuda_buffer
      ${PROJECT_NAME}
      rosidl_buffer::rosidl_buffer
      CUDA::cudart
      rt
    )
  endif()

endif()

ament_package()
