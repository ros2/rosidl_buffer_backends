^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package cuda_buffer_backend_msgs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

0.1.3 (2026-12-23)
------------------
* Split CudaBuffer into an abstract base and a VmmBuffer backend (`#38 <https://github.com/ros2/rosidl_buffer_backends/issues/38>`_)
* Upgrade publishers and subscribers that share CUDA buffers between processes together. A 0.1.3
  subscriber cannot read CUDA messages from a 0.1.2 publisher, and with Fast DDS it aborts on the
  first one. A 0.1.3 publisher sends to 0.1.2 subscribers on the CPU path.
* Contributors: Ayusman Saha

0.1.2 (2026-06-05)
------------------
* Add tegra support (`#3 <https://github.com/ros2/rosidl_buffer_backends/issues/3>`_)
  * add tegra support
  * remove stale serialized_data field
* Contributors: yuanknv

0.1.1 (2026-05-18)
------------------

0.1.0 (2026-05-13)
------------------
* Merge pull request `#1 <https://github.com/ros2/rosidl_buffer_backends/issues/1>`_ from yuanknv/native_buffer_backends
  Add cuda_buffer_backend and torch_buffer_backend for rosidl::Buffer
* Contributors: Yuankun Zhu, yuanknv
