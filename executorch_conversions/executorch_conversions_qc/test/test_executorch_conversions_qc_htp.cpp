// Copyright 2026 Open Source Robotics Foundation, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Runs a program exported for the Hexagon HTP on qc messages, through the real
// ExecuTorch Qualcomm delegate. colcon test cannot export the program, so the
// test is skipped unless EXECUTORCH_CONVERSIONS_TEST_QNN_PTE points at one made
// by spikes/executorch_qnn/export_qnn_program.py style code: out = in * 2 + 1
// on a float (1, 3, H, W) tensor, exported with shared_buffer=True and inputs
// and outputs left unplanned. EXECUTORCH_CONVERSIONS_TEST_QNN_HW gives "HxW"
// (default 1080x1920).

#include <dlfcn.h>
#include <gtest/gtest.h>

#include <executorch/extension/module/module.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "executorch_conversions/executorch_conversions.hpp"
#include "qc_buffer/qc_buffer_api.hpp"
#include "qc_buffer/rpcmem_loader.hpp"

using executorch::aten::ScalarType;
using executorch::extension::Module;

TEST(QcConversionsHtp, ProgramReadsAndWritesMessageStorage)
{
  const char * pte = std::getenv("EXECUTORCH_CONVERSIONS_TEST_QNN_PTE");
  if (pte == nullptr) {
    GTEST_SKIP() << "EXECUTORCH_CONVERSIONS_TEST_QNN_PTE is not set";
  }
  if (!qc_buffer_backend::RpcMemLoader::instance().available() ||
    !executorch_conversions::backend_available("qc"))
  {
    GTEST_SKIP() << "rpcmem or the qc conversion plugin is not available";
  }
  int64_t height = 1080, width = 1920;
  if (const char * hw = std::getenv("EXECUTORCH_CONVERSIONS_TEST_QNN_HW")) {
    ASSERT_EQ(std::sscanf(hw, "%ldx%ld", &height, &width), 2);
  }
  // The plugin loads the delegate on its first view; load it before the program.
  ASSERT_NE(dlopen(QNN_DELEGATE_LIBRARY, RTLD_NOW | RTLD_GLOBAL), nullptr) << dlerror();

  Module module(pte);
  ASSERT_EQ(module.load_method("forward"), executorch::runtime::Error::Ok);

  const std::vector<int64_t> shape{1, 3, height, width};
  const size_t numel = static_cast<size_t>(3 * height * width);
  for (int frame = 0; frame < 4; ++frame) {
    auto input = executorch_conversions::allocate_tensor_msg(shape, ScalarType::Float, "qc");
    auto output = executorch_conversions::allocate_tensor_msg(shape, ScalarType::Float, "qc");
    auto * in = reinterpret_cast<float *>(qc_buffer_backend::get_data_ptr(input->data));
    for (size_t i = 0; i < numel; ++i) {
      in[i] = static_cast<float>((i + frame) % 64) * 0.25f;
    }
    {
      auto in_view = executorch_conversions::from_input_tensor_msg(*input);
      auto out_view = executorch_conversions::from_output_tensor_msg(*output);
      ASSERT_EQ(module.set_output(*out_view), executorch::runtime::Error::Ok);
      auto result = module.forward(*in_view);
      ASSERT_TRUE(result.ok()) << static_cast<int>(result.error());
    }
    const auto * out = reinterpret_cast<const float *>(
      qc_buffer_backend::get_data_ptr(output->data));
    size_t bad = 0;
    for (size_t i = 0; i < numel; i += 997) {
      // The HTP computes in FP16 and converts back to float.
      const float expected = in[i] * 2.0f + 1.0f;
      if (std::fabs(out[i] - expected) > 1e-3f * std::max(1.0f, std::fabs(expected))) {
        ++bad;
      }
    }
    EXPECT_EQ(bad, 0u) << "frame " << frame << ": out[0..2] = " << out[0] << ", " << out[1] <<
      ", " << out[2] << ", expected " << in[0] * 2.0f + 1.0f << ", " << in[1] * 2.0f + 1.0f <<
      ", " << in[2] * 2.0f + 1.0f;
  }
}
