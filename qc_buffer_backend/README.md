# qc_buffer_backend

A `rosidl::Buffer<T>` storage backend for Qualcomm platforms that delivers message payloads with **HTP–CPU zero-copy** in ROS2 pipeline.

Payloads are allocated in Qualcomm dma-buf memory. This memory is directly readable/writable by the CPU and, through its dma-buf fd, can be shared with the HTP(Qualcomm NPU) accelerator so it reads the exact same physical pages — no copy. When zero-copy is not possible (cross-device, or not QC device), the backend transparently falls back to the default CPU serialization path, so functionality is always correct.

The QC backend has no compile-time dependency on any Qualcomm SDK. The only dependency is `libcdsprpc.so`, and it is resolved entirely at runtime via dlopen. This means the package can be built on any standard Linux host without any Qualcomm-specific toolchain installed. On Qualcomm platforms, libcdsprpc.so ships as part of the board support package and is available by default on virtually all Qualcomm Linux targets, so no additional installation step is required at runtime either.

## Layout

```
qc_buffer_backend/
├── qc_buffer/               Core library (no accelerator SDK dependency)
│   ├── include/qc_buffer/
│   │   ├── rpcmem_loader.hpp           dlopen(libcdsprpc.so) + rpcmem_* symbols
│   │   ├── qc_buffer.hpp               RAII holder for one ION/dma-buf allocation
│   │   ├── qc_buffer_pool.hpp          process-wide pool that reuses released allocations
│   │   ├── block_slots.hpp             shared per-block state of the release protocol
│   │   ├── import_cache.hpp            subscriber-side cache of imported blocks
│   │   ├── qc_buffer_impl.hpp          rosidl::BufferImplBase<uint8_t> implementation
│   │   ├── qc_buffer_api.hpp           user API: allocate_buffer / get_data_ptr / get_dmabuf_fd
│   │   ├── fd_broker.hpp               per-publisher fd broker (SCM_RIGHTS delivery)
│   │   ├── intra_process_registry.hpp  uid -> shared_ptr<QcBuffer> table (retained for testing)
│   │   ├── qc_error.hpp                exception type
│   │   └── visibility_control.h
│   └── src/                            implementations of the above
├── qc_buffer_backend/                  pluginlib backend plugin (rosidl::BufferBackend)
│   ├── include/qc_buffer_backend/qc_buffer_backend.hpp
│   ├── src/qc_buffer_backend_plugin.cpp
│   └── qc_buffer_plugin.xml            plugin description registered with pluginlib
├── qc_buffer_backend_msgs/             QcBufferDescriptor.msg (published during serialization)
├── docs/                               design document
└── tutorial/                           minimal publisher/subscriber example (see tutorial/README.md)
```

## Using it in a publisher

Allocate a qc-backed buffer, write into it through the CPU pointer, and publish as usual. No handles or streams are needed — the memory is plain CPU memory.

```cpp
#include "qc_buffer/qc_buffer_api.hpp"

sensor_msgs::msg::Image msg;
msg.data = qc_buffer_backend::allocate_buffer(width * height * 3);
// ... set msg.width / height / encoding / step ...

uint8_t * p = qc_buffer_backend::get_data_ptr(msg.data);   // CPU pointer into ION memory
// ... fill p[0 .. size) ...

publisher_->publish(msg);
```

`allocate_buffer()` throws `qc_buffer_backend::QcError` if an explicit qc allocation fails. On a device without `libcdsprpc.so`, prefer writing through the normal `msg.data[i]` accessor so the code also works on the CPU fallback path (see the tutorial publisher for both branches).

## Using it in a subscriber

Accept any backend, then branch on `get_backend_type()`. When it is `"qc"` the payload is the same memory the publisher wrote (zero-copy); read it directly and/or hand its dma-buf fd to the HTP.

```cpp
#include "qc_buffer/qc_buffer_api.hpp"

rclcpp::SubscriptionOptions sub_opts;
sub_opts.acceptable_buffer_backends = "any";   // accept qc or cpu
subscription_ = create_subscription<sensor_msgs::msg::Image>(
  "qc_image", 10, callback, sub_opts);

// in the callback:
if (msg->data.get_backend_type() == "qc") {
  int fd = qc_buffer_backend::get_dmabuf_fd(msg->data);   // pass to the HTP accelerator
  const uint8_t * p = qc_buffer_backend::get_data_ptr(msg->data);  // CPU read, no copy
  // ... use p / fd ...
} else {
  const std::vector<uint8_t> & data = msg->data;   // CPU fallback
  // ... use data ...
}
```

The backend is loaded by `pluginlib` at runtime; the subscriber only needs `acceptable_buffer_backends = "any"` (or `"qc"`) to receive qc-backed messages.

## Buffer pool and release protocol

Publishers usually allocate a new payload for every message. Allocating fresh
rpcmem memory each time costs an `rpcmem_alloc` / `rpcmem_free` pair plus a page
fault on every page of the payload, so `allocate_buffer()` hands out released
allocations ("blocks") of the same size from a process-wide pool
(`QcBufferPool`) instead.

Readers and the publisher agree on when a block can be rewritten through a small
table in shared memory (`BlockSlots`, an anonymous memfd, so nothing is left in
`/dev/shm`):

- A subscriber imports each block once (`ImportCache`): the first message backed
  by a block costs a broker round trip and an `mmap`; later messages backed by
  the same block reuse the mapping, so the dma-buf fd and the data pointer stay
  the same.
- Every received buffer holds a reference on its publication and drops it when
  the message is destroyed. The publisher rewrites a block only when no reference
  is left. A subscriber takes its reference *before* checking that the block
  still holds the publication it received, so it can never read a newer one: a
  publication whose block was already recycled is dropped (the message arrives
  with an empty payload and a warning is logged).
- A publication that was offered to subscribers stays available for 100 ms after
  a subscriber took it (so other subscribers can still take it), and for 1 s if
  nobody did.
- If a subscriber dies while holding a reference, the publisher recovers the
  block once no other process has the dma-buf open.

When no released block is reusable a new one is allocated, so the pool never
changes what subscribers see. The pool keeps at most `QC_BUFFER_POOL_MAX_BYTES`
bytes of released blocks (default 268435456, i.e. 256 MiB); blocks that are not
reused for 10 s are freed. Set `QC_BUFFER_POOL_MAX_BYTES=0` to disable pooling.

### Caching accelerator registrations

Because a block keeps its fd and mapping across messages, accelerator
registrations can be cached per block instead of being redone for every message:

```cpp
// in the subscriber callback
if (auto id = qc_buffer_backend::get_block_identity(msg->data)) {
  auto key = std::make_pair(id->pool_instance_id, id->block_id);
  auto it = registrations.find(key);
  if (it == registrations.end()) {
    it = registrations.emplace(key, register_with_htp(
      qc_buffer_backend::get_dmabuf_fd(msg->data))).first;  // e.g. QnnMem_register
  }
  run_on_htp(it->second);  // keep `msg` alive until the HTP is done with it
}
```

Keep the message alive while the accelerator uses its memory: the publisher may
rewrite the block once every message referencing it has been destroyed.

### Relaying received buffers

A received buffer backed by another process's pooled block is not offered again
zero-copy: its publisher may recycle the block as soon as the relay drops its
reference. Republishing it falls back to CPU serialization.

## Build

```bash
colcon build --packages-select qc_buffer_backend_msgs qc_buffer qc_buffer_backend
```

See `docs/qc_buffer_backend_design.md` for the design and `tutorial/README.md` for a runnable end-to-end example.
