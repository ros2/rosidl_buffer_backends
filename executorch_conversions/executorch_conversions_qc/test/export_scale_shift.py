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

"""Export scale_shift.pte, the program test_executorch_conversions_qc_htp runs."""

# A small FP16 program for the Qualcomm HTP with shared buffers enabled:
# out = in * 2 + 1 over a (1, 3, H, W) float tensor. Inputs and outputs are not
# memory-planned, so the runtime reads and writes the caller's storage, and
# shared_buffer lets the QNN backend register that storage instead of copying.
# Needs ExecuTorch 1.6 and the QNN SDK (x86_64 libraries) in QNN_SDK_ROOT.

import argparse

from executorch.backends.qualcomm.serialization.qc_schema import (
    QcomChipset, QnnExecuTorchHtpPerformanceMode)
from executorch.backends.qualcomm.utils.utils import (
    generate_htp_compiler_spec, generate_qnn_executorch_compiler_spec,
    to_edge_transform_and_lower_to_qnn)
from executorch.exir import ExecutorchBackendConfig
from executorch.exir.passes import MemoryPlanningPass
import torch


class ScaleShift(torch.nn.Module):
    """out = in * 2 + 1."""

    def forward(self, x):  # noqa: D102
        return x * 2.0 + 1.0


def main():  # noqa: D103
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--soc', default='QCS9100', help='QcomChipset name (v73: QCS9100, SA8255)')
    parser.add_argument('--no-shared-buffer', action='store_true')
    parser.add_argument('--perf', default='kHtpDefault',
                        help='QnnExecuTorchHtpPerformanceMode (kHtpBurst adds FastRPC polling)')
    args = parser.parse_args()

    example = (torch.zeros(1, 3, args.height, args.width),)
    backend_options = generate_htp_compiler_spec(
        use_fp16=True, htp_performance_mode=QnnExecuTorchHtpPerformanceMode[args.perf])
    specs = generate_qnn_executorch_compiler_spec(
        soc_model=QcomChipset[args.soc], backend_options=backend_options,
        shared_buffer=not args.no_shared_buffer)
    edge = to_edge_transform_and_lower_to_qnn(ScaleShift().eval(), example, specs)
    unplanned = MemoryPlanningPass(alloc_graph_input=False, alloc_graph_output=False)
    program = edge.to_executorch(ExecutorchBackendConfig(memory_planning_pass=unplanned))
    with open(args.output, 'wb') as f:
        program.write_to_file(f)
    print(edge.exported_program().graph_module.graph)


if __name__ == '__main__':
    main()
