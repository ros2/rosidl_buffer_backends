# ExecuTorch conversions

A C++ library with a device-neutral API for converting between
`tensor_msgs/msg/ExperimentalTensor` messages and
[ExecuTorch](https://github.com/pytorch/executorch) tensors. CPU and accelerator
support comes from separately installed plugins, so applications use the same
conversion API on every device. The plugin interface and package layout follow
`torch_conversions`.

ExecuTorch runs exported PyTorch programs (`.pte` files) without PyTorch. These
packages link only the ExecuTorch runtime libraries, so a node that runs a policy
does not load LibTorch.

The API writes directly into message storage, reads received messages as tensor
views, and copies existing tensors into messages. With the CUDA plugin, message
storage is a `cuda_buffer_backend` buffer, so a program reads its inputs from the
publisher's GPU memory and writes its outputs into the memory the next node
receives, with no copy through the CPU. That holds when both nodes run on one
host as the same user and use the same GPU; otherwise `cuda_buffer` delivers a
host message instead. CUDA messages need a driver with CUDA virtual memory
management: without it, allocating one throws. The
ExecuTorch CUDA backend may still copy on the GPU, for example when it replays
CUDA graphs.

## Running a program on messages

This subscriber runs an ExecuTorch program on every received tensor and
publishes the result. The output is written straight into the outgoing
message's storage. Its subscription sets
`options.acceptable_buffer_backends = "any"`, as in the `torch_conversions`
example; with the default, every message arrives in host memory:

```cpp
#include <executorch/extension/module/module.h>

#include "executorch_conversions/executorch_conversions.hpp"

using namespace executorch::aten;
using namespace executorch::runtime;

void PolicyNode::receive(const tensor_msgs::msg::ExperimentalTensor & received)
{
  std::unique_ptr<executorch_conversions::TensorMsg> reply;
  try {
    // Allocate the reply on the device the program writes to.
    reply = executorch_conversions::allocate_tensor_msg(
      {1, 100, 14}, ScalarType::Float, Device(DeviceType::CUDA, 0));
    // Views borrow message storage; no bytes are copied.
    auto input = executorch_conversions::from_input_tensor_msg(received);
    if (!input) {
      return;  // the message has no data
    }
    // A CPU program does not check where its input lives and crashes on a GPU
    // tensor. This CUDA program would return an error for a host message.
    if (input->device().type() != DeviceType::CUDA) {
      RCLCPP_WARN_ONCE(get_logger(), "Skipping a message in host memory");
      return;
    }
    auto output = executorch_conversions::from_output_tensor_msg(*reply);

    // The program writes into the reply. A Method keeps the pointer it was
    // given, so set the output again for every message.
    if (module_->set_output(*output) != Error::Ok || !module_->forward(*input).ok()) {
      return;
    }
  } catch (const std::exception & error) {
    // Any publisher can send a message the library cannot view, and the
    // allocation needs a usable CUDA plugin.
    RCLCPP_ERROR(get_logger(), "Skipping a message: %s", error.what());
    return;
  }  // The views are released here, before the message goes to the publisher.

  publisher_->publish(std::move(reply));
}
```

To run a program in place on message storage, export it so the runtime does
not plan its own buffers for inputs and outputs:

```python
import torch
from executorch.exir import ExecutorchBackendConfig, to_edge_transform_and_lower
from executorch.exir.passes import MemoryPlanningPass

edge = to_edge_transform_and_lower(torch.export.export(model, example_inputs))
program = edge.to_executorch(ExecutorchBackendConfig(
    memory_planning_pass=MemoryPlanningPass(
        alloc_graph_input=False, alloc_graph_output=False)))
```

For the CUDA backend, also pass
`partitioner=[CudaPartitioner([CudaBackend.generate_method_name_compile_spec('forward')])]`
(from `executorch.backends.cuda.cuda_partitioner` and
`executorch.backends.cuda.cuda_backend`) to `to_edge_transform_and_lower`, and keep inputs
and outputs in device memory with `propagate_device_config=PropagateDeviceConfig(skip_h2d_for_method_inputs=True,
skip_d2h_for_method_outputs=True)` (from `executorch.exir.passes.propagate_device_config`)
and `enable_non_cpu_memory_planning=True`, as
`executorch_conversions_cpu/test/export_add_one.py --cuda` does. The CUDA backend
keeps its compiled kernels in a separate `.ptd` data file: write it with
`program.write_tensor_data_to_file(directory)`, and pass its path to the `Module`
with the program.

A program run in place must not change its inputs. Its input is the received
message, which other subscriptions in the same process may share. A CUDA message
is the publisher's GPU memory, so on the CUDA path subscribers in other processes
share it too. Copy the input with `to_tensor_msg` first for a program that changes it.

## Example nodes

The core package installs a publisher and a subscriber:

```bash
ros2 run executorch_conversions et_tensor_publisher_node --ros-args -p device:=cuda
ros2 run executorch_conversions et_tensor_subscriber_node
```

The publisher copies a host frame into a newly allocated message with
`to_tensor_msg`. The subscriber views the received storage with
`from_input_tensor_msg` and copies it to a host message to print it.

## Streams

The CUDA plugin follows the stream ExecuTorch's CUDA backend runs on. When an
`executorch::extension::cuda::CallerStreamGuard` is active, both use that
stream. Otherwise both use the per-thread default stream. So the wait on the
publisher's write and the program's kernels are ordered without extra
synchronization.

The per-thread default stream is a different stream on each thread. So make, use
and release a view on the per-thread stream on the thread that runs the program.
When views may be released on another thread, use a `CallerStreamGuard` with a
stream you created instead. A view on the per-thread stream that is released on
another thread anyway first waits for all work on its GPU. While any thread in the
process records a CUDA graph, CUDA refuses that wait and the recording fails, so
the release waits until the recording has stopped. If the recording is still
running after 30 seconds, the release stops the process. The failed recording
makes ExecuTorch's CUDA backend run that method without CUDA graphs for the rest
of the process. A thread that is recording a graph must not
release such a view: its release can never wait, so it stops the process. A
stream passed to a conversion call orders the message's reads and writes, and `to_tensor_msg` also copies on it. So
it must be the stream the program runs on, and it must outlive the view. A view
waits for the message's producer only on its own stream, so copy it with
`to_tensor_msg` on that stream, or synchronize with it first.

The stream is chosen when the view is made, and the CUDA backend chooses its own
again when the program runs. So a `CallerStreamGuard` must already be active when
the views are made, not only around `forward()`. A stream on another GPU than the
message is refused.

```cpp
using namespace executorch::extension::cuda;

// Same null checks and exception handling as the example above.
bool ran = false;
{
  CallerStreamGuard guard(stream);
  auto input = executorch_conversions::from_input_tensor_msg(*request);
  auto output = executorch_conversions::from_output_tensor_msg(*reply);
  ran = module_->set_output(*output) == Error::Ok && module_->forward(*input).ok();
}  // The views are released before the reply is published.
if (ran) {
  publisher_->publish(std::move(reply));
}
```

ExecuTorch's CUDA backend refuses to run a program that uses CUDA graphs under a
`CallerStreamGuard`, so leave the stream unset for such a program.

## Qualcomm HTP

With `executorch_conversions_qc`, message storage can be a `qc_buffer`
(rpcmem / dma-buf memory that the Hexagon HTP addresses), and a program
exported for ExecuTorch's Qualcomm delegate reads its inputs from, and writes
its outputs into, that storage on the HTP without copies, also across
processes. The delegate comes from `executorch_qnn_vendor`, which builds it
against the QNN SDK installed on the device (the `qairt-*` Ubuntu packages on
Qualcomm Linux images) and adds the external-memory registration the plugin
uses.

qc storage is host memory, so the plugin serves ExecuTorch's CPU device type,
but it is not the default for it: name its backend to allocate a qc message.

```cpp
auto reply = executorch_conversions::allocate_tensor_msg(shape, ScalarType::Float, "qc");
auto input = executorch_conversions::from_input_tensor_msg(received);  // received qc message
auto output = executorch_conversions::from_output_tensor_msg(*reply);
module->set_output(*output);
module->forward(*input);
```

- Export the program for the device's SoC with shared buffers, and leave
  inputs and outputs unplanned, so the runtime uses message storage:
  `generate_qnn_executorch_compiler_spec(..., shared_buffer=True)` and
  `MemoryPlanningPass(alloc_graph_input=False, alloc_graph_output=False)`.
  Without `shared_buffer`, the delegate copies.
- The plugin registers each pooled `qc_buffer` block with the delegate once
  (`QnnExecuTorchRegisterExternalMem`) and releases the registration when
  `qc_buffer` unmaps the block. Messages outside the pool are copied.
  `EXECUTORCH_CONVERSIONS_QC_REGISTER=0` turns registration off.
- The plugin loads the delegate on its first view, which also registers it
  with the ExecuTorch runtime: load it (or make a qc view) before loading a
  Qualcomm program's method.
- The delegate loads the QNN libraries of the device (`libQnnHtp.so`, ...):
  export with the same QNN SDK release. A program exported with another
  release can fail to load.
- Subscribers set `acceptable_buffer_backends = "any"` to receive qc messages.

`colcon test` cannot export a Qualcomm program, so it skips
`test_executorch_conversions_qc_htp`. To run it, export the program on an
x86_64 host with ExecuTorch 1.6 and the QNN SDK of the device, then run the
test on the device:

```bash
# On the host. ExecuTorch's x86_64 Qualcomm adapter must match the QNN SDK
# release; the 1.6 wheel's is built for QNN 2.51.
QNN_SDK_ROOT=<qairt> LD_LIBRARY_PATH=<qairt>/lib/x86_64-linux-clang \
  python3 executorch_conversions/executorch_conversions_qc/test/export_scale_shift.py \
  scale_shift.pte --soc QCS9100
# On the device.
EXECUTORCH_CONVERSIONS_TEST_QNN_PTE=$PWD/scale_shift.pte \
  colcon test --packages-select executorch_conversions_qc
```

## Limits

- A message view must have a contiguous (row-major) layout, because an
  ExecuTorch program reads its inputs in that layout whatever their strides
  say. Other strides are rejected with an exception.
- A view is on the device of the message storage. A node whose program runs on
  one device should check the view's device before running the program, because
  a CPU program does not. Subscribing only to the CUDA buffer backend is not enough:
  `cuda_buffer` sends CPU messages when it cannot share GPU memory.
  `allocate_tensor_msg` without a device
  allocates host memory, whichever plugins are installed. Pass the device the
  program expects. A CUDA device without an index means GPU 0, and
  `cuda_buffer` must serve that GPU.
- A program with dynamic output shapes can write fewer elements than the reply
  holds. Set the reply's `shape` from the program's output after running it,
  and clear its `strides`.
- `to_tensor_msg` throws for a tensor that is not contiguous, for example a
  channels-last one, because the views could not read the message.
- ExecuTorch does not compare a tensor's layout with the one the program was
  exported for, so a program exported with channels-last inputs reads a
  contiguous view wrongly. Export programs with contiguous inputs and outputs.
- Sizes, and the contiguous strides computed from them, must fit in 32 bits, and
  a tensor has at most 16 dimensions. These are ExecuTorch limits.
- `set_output` checks only that the message holds at least the output's bytes,
  not its dtype or shape.
- A process that also loads LibTorch must not use the ExecuTorch CUDA backend:
  both export the same `aoti_torch_*` functions, and the program can bind to
  LibTorch's copies and crash.
- The installed libraries find the ExecuTorch runtime through an absolute RUNPATH,
  so moving an install tree breaks them. Build it where it will run.
- `cuda_buffer` serves one GPU per process: the current one when the process
  creates its first CUDA buffer, publisher or subscription.
- On x86_64 with glibc 2.41 or newer, for example on Ubuntu 26.04, a CUDA program
  exported with ExecuTorch 1.6 fails to load, because its compiled kernels ask for
  an executable stack (pytorch/pytorch#203463). Until that is fixed, run the node
  with `GLIBC_TUNABLES=glibc.rtld.execstack=2`, which needs glibc 2.42 or newer.
  glibc 2.41 has no setting that allows it. The setting makes the process's stacks
  executable, which removes a protection against memory bugs in a node that reads
  messages from other processes, so set it only for the processes that run such a
  program, not in a shell profile. An older glibc loads such a program without
  any setting and makes the stacks executable on its own.
- The supported dtypes are the ones `torch_conversions` supports: uint8, int8,
  int16, int32, int64, float16, bfloat16, float32, float64 and bool. Values are
  not checked, and any publisher can send a bool byte other than 0 or 1, which
  program kernels do not handle. Check such inputs, or read them as uint8 as the
  example subscriber does.

## Build

From this repository's root after sourcing a ROS 2 Lyrical or Rolling
environment:

```bash
colcon build --merge-install --packages-up-to executorch_conversions_cuda executorch_conversions_cpu
source install/setup.bash
```

`executorch_vendor` and `executorch_cuda_vendor` reuse an installed
ExecuTorch 1.6 (for example from `pip install executorch`). That pip package
requires torch 2.15, while the torch packages here pin 2.14 and may reuse the torch
in the same Python. When a workspace builds both, leave ExecuTorch out of that
Python and let the vendors download the pinned wheel. A nightly build
reports itself as 1.6 too, but only one from 2026-09-30 to 2026-10-25 has every
API these packages use and nothing past the 1.6 release, so other nightlies are
not reused. Without a usable
ExecuTorch 1.6, they
download a pinned wheel and install only its C++ runtime: the CPU build for
`executorch_vendor`, and the CUDA 13 build for `executorch_cuda_vendor`, which
runs on GPUs of compute capability 8.0 or newer on x86_64 and on Jetson Orin
and Thor on aarch64, and which also
installs a copy of the toolkit's CUDA runtime (`libcudart`, under the NVIDIA CUDA
EULA). The CUDA plugin, and any package that runs a CUDA program,
needs `executorch_cuda_vendor` and a matching CUDA toolkit: CUDA 13 for the
downloaded wheel, or the CUDA version a reused install was built for.
With a toolkit of another CUDA version, or when `executorch_vendor` uses another
ExecuTorch release, both CUDA packages print a warning and build nothing. A reused
source build does not name its CUDA version, so it is not
checked, and it counts as the release its version file names, so give both vendors
the same build. The CUDA plugin also needs CUDA 12.8 or newer, and skips itself the same
way on an older toolkit. Without any CUDA toolkit, `cuda_buffer` cannot build, so build the CPU
packages alone:

```bash
colcon build --merge-install --packages-up-to executorch_conversions_cpu
```

A package that uses both vendors must find `executorch_cuda_vendor` before
`find_package(executorch)` runs, directly or through `executorch_conversions`.
Otherwise configure stops with an error instead of linking both vendors' copies of
the runtime into one library. One process can still load both packages: the two
vendors use the same ExecuTorch release, so the runtime loaded first serves both. With
`ament_auto_find_build_dependencies()`, list both with the same tag, for example
`<depend>`, and `executorch_cuda_vendor` first: it finds packages in `package.xml`
order, but every `<build_depend>` before any `<depend>`. When
`executorch_cuda_vendor` installed nothing, it reports itself not found, so
`find_package` with `REQUIRED` stops, and `EXECUTORCH_CUDA_VENDOR_SKIPPED` says
why. A package that should skip itself instead does what
`executorch_conversions_cuda` does:

```cmake
find_package(executorch_cuda_vendor QUIET)
if(EXECUTORCH_CUDA_VENDOR_SKIPPED)
  message(WARNING "${PROJECT_NAME}: skipping: ${EXECUTORCH_CUDA_VENDOR_SKIPPED}")
  ament_package()
  return()
endif()
find_package(executorch_cuda_vendor REQUIRED)
```

A node that runs a program also links the operators and backends the program
uses, because the ExecuTorch runtime carries only primitive operators. For
example, link `executorch::kernels_optimized` for CPU operators and
`executorch::backend_cuda` for the CUDA backend. Without them, `forward()` fails
with a missing operator or an unregistered backend. A node that uses
`CallerStreamGuard` also links `executorch::extension_cuda`, which defines it.

CMake 3.28 or newer is required.

`colcon test` cannot export a program, so it skips
`CudaBackendReadsAndWritesMessageStorage`, the only test that runs ExecuTorch's
CUDA backend on message storage and checks that both use the same stream. To run
it, export the program with ExecuTorch 1.6 and PyTorch installed, and pass both
files:

```bash
dir=$(mktemp -d)
python3 executorch_conversions/executorch_conversions_cpu/test/export_add_one.py --cuda $dir/add_one.pte
EXECUTORCH_CONVERSIONS_TEST_CUDA_ADD_ONE_PTE=$dir/add_one.pte \
EXECUTORCH_CONVERSIONS_TEST_CUDA_ADD_ONE_PTD=$dir/aoti_cuda_blob.ptd \
  colcon test --merge-install --packages-select executorch_conversions_cuda
```

## Package structure

| Role | Package |
| --- | --- |
| ExecuTorch provider | `executorch_vendor`, `executorch_cuda_vendor`, `executorch_qnn_vendor` (Qualcomm delegate) |
| Public API and plugin registry | `executorch_conversions` |
| CPU plugin | `executorch_conversions_cpu` |
| CUDA plugin | `executorch_conversions_cuda` |
| Qualcomm plugin | `executorch_conversions_qc` |

## License

Apache-2.0
