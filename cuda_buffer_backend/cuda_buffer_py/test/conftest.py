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

import ctypes
import ctypes.util

import pytest


def _cuda_device_count():
    runtime = ctypes.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so')
    count = ctypes.c_int(0)
    if runtime.cudaGetDeviceCount(ctypes.byref(count)) != 0:
        return 0
    return count.value


def pytest_collection_modifyitems(items):
    """Skip every test in this directory when there is no CUDA device."""
    if _cuda_device_count() > 0:
        return
    skip = pytest.mark.skip(reason='no CUDA device: these tests need a GPU')
    for item in items:
        item.add_marker(skip)
