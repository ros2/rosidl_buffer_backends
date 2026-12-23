^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package libtorch_vendor
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

0.1.3 (2026-12-23)
------------------
* Refactor torch_conversions to use plugin interface and add torch_conversions_py (`#11 <https://github.com/ros2/rosidl_buffer_backends/issues/11>`_)
* Contributors: Yuankun Zhu

0.1.2 (2026-06-05)
------------------
* Add tegra support (`#3 <https://github.com/ros2/rosidl_buffer_backends/issues/3>`_)
  * add tegra support
  * remove stale serialized_data field
* Contributors: yuanknv

0.1.1 (2026-05-18)
------------------
* Fix buildfarm failures on Ubuntu Resolute (`#2 <https://github.com/ros2/rosidl_buffer_backends/issues/2>`_)
  * Fix buildfarm failures on Ubuntu Resolute
* Contributors: yuanknv

0.1.0 (2026-05-13)
------------------
* Merge pull request `#1 <https://github.com/ros2/rosidl_buffer_backends/issues/1>`_ from yuanknv/native_buffer_backends
  Add cuda_buffer_backend and torch_buffer_backend for rosidl::Buffer
* Contributors: Yuankun Zhu, yuanknv
