# Sample visual analytcs ROS2 Workload (the pipeline uses intel buffer backend)

Intel Buffer backend implementation is tested with a four-nodes ROS2 pipeline, each node a separate process:

This ROS2 pipeline has 4 nodes.
1. Camera node (simulator of camera using static video file and actual USB camera) 
2. Openvino inference node - Runs SSD (single shot detection) model on GPU/NPU
3. Detection_visualizer  — Imports buffer, draws bounding boxes, publishes annotated sensensor_msgs/Image
4. Rviz2 node - Displays the annotated image

| # | Node | Role | Buffer interaction |
|---|------|------|--------------------|
| 1 | `video_dmabuf_sim` (`video_publisher_node`) | Source. `simulated` = video file → `allocate_buffer` + one `write_to_buffer` memcpy; `camera` = V4L2 → `wrap_dmabuf` (zero copy) | **Produces** `sensor_msgs/Image` whose `data` is an IntelBuffer (sent as an `IntelBufferDescriptor`) |
| 2 | `openvino_pipeline` (`openvino_pipeline_node`) | Imports frame, runs SSD object detection on the iGPU via OpenVINO, publishes `vision_msgs/Detection2DArray` | **Imports** frame (zero copy → `ov::Tensor`) |
| 3 | `detection_visualizer` (`detection_visualizer_node`) | Imports frame + detections, draws boxes, publishes annotated `sensor_msgs/Image` | **Imports** frame |
| 4 | `rviz2` | Displays annotated image | standard ROS |

Frame data lives in one shared buffer for its whole life; nodes 2 and 3 read the
publisher's pages directly. Only the descriptor and the (small) detection /
annotated messages traverse DDS.

## High-Level Design of ROS2 pipeline where it uses the Intel memory buffer backend

```mermaid
flowchart LR
  subgraph PUB["Publisher ROS node"]
    SRC["Source\n(video file / V4L2 camera)"]
    POOL["IntelMemoryBufferPool\n(alloc / recycle / refcount)"]
    BK1["IntelMemoryBufferBackend\n(create descriptor)"]
    SRC --> POOL --> BK1
  end

  DDS(["DDS control plane\nsensor_msgs/Image fields +\nIntelBufferDescriptor ~200 B"])
  SHM[["Shared physical DRAM\n(USM alloc / dma_buf pages)"]]

  subgraph SUB1["OpenVINO process"]
    BK2["backend: import descriptor"]
    OV["OpenVINO GPU\nSSD detection"]
    BK2 --> OV
  end

  subgraph SUB2["Visualizer process"]
    BK3["backend: import descriptor"]
    VIZ["draw boxes → Image"]
    BK3 --> VIZ
  end

  BK1 -->|"publish"| DDS
  POOL -. "writes pixels" .-> SHM
  DDS -->|"metadata"| BK2
  DDS -->|"metadata"| BK3
  SHM -. "zero-copy mapping" .-> OV
  SHM -. "zero-copy mapping" .-> VIZ
```

## Test the workload

### Install OpenVINO

The OpenVINO inference node needs the OpenVINO runtime. It has no rosdep key, so
install it from Intel's apt repository
([instructions](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-apt.html)).
Without it the package still builds, along with the camera publisher, the
visualizer and the end-to-end test, but `openvino_pipeline_node` is skipped
(CMake prints a warning) and the launch file below can't run.

### Build

Follow the [build steps](../README.md#build) of the backend (including
`rosdep install`), then build the sample package:

```bash
colcon build --symlink-install --packages-up-to test_intel_buffer_backend
source install/setup.bash
```

### Run

Complete the [DMA-BUF setup](../README.md#dma-buf-setup-required) first. To use a
USB camera, also add your user to the `video` group (log out and back in
afterwards):

```bash
sudo usermod -aG render,video $USER
```

Launch the ROS2 workload

```bash
ros2 launch test_intel_buffer_backend test_intel_buffer_backend_openvino.launch.py \
  source_mode:=<simulated/camera> \
  video_path:=<mp4-video-path> \
  transport_mode:=<L0_USM/DMA_BUF/EXTERNAL_MEMMAP> \
  device:=<GPU/NPU> \
  model:=<model xml file path>
```

- If the `source_mode` is `simulated` then `video_path` is required.
- If `source_mode` is `camera` then don't need to pass `video_path`, but `camera_device`
camera device path(which supports NV12) has to be passed, example /dev/video0.
- In `camera` mode, low light can make the camera's auto-exposure drop its frame
rate (e.g. 30 → 15 fps), which adds a full frame period to the end-to-end
capture→visualized latency. The publisher logs the delivered fps every 100 frames;
pass `camera_fixed_framerate:=true` to keep the configured rate (images may be
darker; the camera setting is restored on exit).
- Tested this ROS2 pipeline with UVC webcam.

### Models

`openvino_pipeline_node` reads two output formats: a single `[1, 1, N, 7]`
tensor from a `DetectionOutput` op (`image_id, label, conf, x_min, y_min, x_max, y_max`),
and the multi-output format of the TensorFlow Object Detection API (boxes,
classes, scores, count).

Tested with OpenVINO 2026.4.0 and NPU driver 1.35.0:

| Model | Output | GPU | NPU |
|---|---|---|---|
| [face-detection-retail-0004](https://docs.openvino.ai/2023.3/omz_models_model_face_detection_retail_0004.html) (FP16, FP16-INT8) | `DetectionOutput`, `[1,1,200,7]` | yes | yes |
| [person-vehicle-bike-detection-crossroad-1016](https://docs.openvino.ai/2023.3/omz_models_model_person_vehicle_bike_detection_crossroad_1016.html) (FP16-INT8) | `DetectionOutput`, `[1,1,200,7]` | yes | yes |
| [ssdlite_mobilenet_v2](https://docs.openvino.ai/2023.3/omz_models_model_ssdlite_mobilenet_v2.html) (FP16) | TF Object Detection API, 4 outputs | yes | **no**: the NPU compiler fails (see below) |

#### Why ssdlite_mobilenet_v2 fails on the NPU

The NPU compiles the whole model ahead of time into a fixed schedule. Every
tensor, including the intermediate ones, needs a static shape, or at least a
small upper bound, at compile time. Setting a static input shape isn't
enough. This conversion of ssdlite_mobilenet_v2 keeps TensorFlow's
post-processing (`BatchMultiClassNonMaxSuppression`) as ordinary ops:
- 90 `NonMaxSuppression` ops, one per class;
- 180 `NonZero` ops;
- 2 `Loop` ops;
- a final `TopK` over up to 1917 anchors × 90 classes = 172530 candidates.

How many boxes survive each step is only known at runtime. These shapes are
data-dependent. The NPU compiler can't infer a result type for that `TopK`,
and fails:

```
LLVM ERROR: Failed to infer result type(s):
"IE.TopK"(...) {} : (tensor<?xf32, {bounds = ... [172530] ...}>, tensor<1xsi32>) -> ( ??? )
```

OpenVINO has two NPU compilers. `NPU_COMPILER_TYPE` selects one, and the
default is `PREFER_PLUGIN`:

| Compiler | Comes from | What happens with this model |
|---|---|---|
| Plugin compiler | OpenVINO | It hits an LLVM fatal error, which aborts the process (exit code -6). This can't be caught as an exception. |
| Driver compiler (`NPU_COMPILER_TYPE=DRIVER`) | `intel-driver-compiler-npu`, the NPU driver | It rejects the model with a catchable exception (`ZE_RESULT_ERROR_INVALID_ARGUMENT`). |

`HETERO:NPU,CPU` doesn't help either. With the plugin compiler, its support
query aborts in the same way. With the driver compiler, the query reports
every op as supported, and compiling still fails.

The GPU plugin runs this model, because it executes dynamic shapes at runtime.

#### What the NPU needs from a detection model

- **Static shapes everywhere:** a static input shape (the node sets one for
  the NPU), and no data-dependent shapes inside the model.
- **Fixed-size post-processing:** the boxes are decoded and suppressed by a
  `DetectionOutput` op, with a fixed `keep_top_k` and a fixed-size output
  such as `[1,1,200,7]`. Unused rows are padded, with `image_id = -1`. The
  alternative is no NMS in the model at all, with NMS done on the CPU.
- **None of these ops:** `NonMaxSuppression` (with dynamic output),
  `NonZero`, `Loop`/`TensorIterator`, or a `TopK` whose `k` comes from the
  data.

#### NPU-friendly models

- **Open Model Zoo SSD models with `DetectionOutput`.** These are the
  `*-detection-*` models from Intel, such as face-detection-retail-0004 and
  person-vehicle-bike-detection-crossroad-1016 above. They meet the
  requirements and work with this node as they are.
- **Public SSD models converted with `DetectionOutput`.** The legacy Model
  Optimizer can replace the TensorFlow post-processing with a single
  `DetectionOutput` op (`--transformations_config` with
  `ssd_support_api_v*.json`). Recent OpenVINO releases convert with `ovc`,
  which has no such option, so use a pre-converted IR of that kind.
- **Detectors without NMS in the graph,** such as YOLOX/YOLOv8 with a raw
  `[1, anchors, 4+classes]` output. They compile on the NPU, and NMS runs on
  the CPU. This node doesn't decode that format.

To check a model before running it, look for these op types in the `.xml`:
`DetectionOutput` is fine; `NonMaxSuppression`, `NonZero` and `Loop` aren't.

```bash
grep -oE 'type="(DetectionOutput|NonMaxSuppression|NonZero|Loop|TopK)"' model.xml | sort | uniq -c
```

## End-to-end integration test

`test_intel_buffer_e2e` checks the standard-message path automatically. A separate
publisher process (`intel_buffer_e2e_publisher`) publishes `sensor_msgs/msg/Image`
with IntelBuffer-backed `data`, and the test subscribes through RMW, so descriptor
creation and import happen only in the RMW/backend callbacks. It runs once per
transport (`L0_USM`, `DMA_BUF`, `EXTERNAL_MEMMAP`, and `WRAP_DMABUF`, which
uses the camera's `wrap_dmabuf()` path) and checks that:

- a subscriber accepting `intel_buffer` receives the data on that backend, through
  the requested transport, with intact content and `Image` metadata;
- a default (CPU-only) subscriber on the same topic receives the same bytes,
  converted automatically;
- subscriber references are released, so the publisher's buffer pool doesn't grow.

Transports the machine can't provide are skipped.

```bash
colcon test --packages-select test_intel_buffer_backend
colcon test-result --verbose
```
