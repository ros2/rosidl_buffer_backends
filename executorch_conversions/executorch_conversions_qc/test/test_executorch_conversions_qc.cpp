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

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "executorch_conversions/executorch_conversions.hpp"
#include "qc_buffer/qc_buffer_api.hpp"
#include "qc_buffer/qc_buffer_pool.hpp"
#include "qc_buffer/rpcmem_loader.hpp"

using executorch::aten::Device;
using executorch::aten::DeviceType;
using executorch::aten::ScalarType;
using executorch::extension::make_tensor_ptr;

// The plugin looks these up in the process before loading ExecuTorch's
// Qualcomm delegate, so defining them here (the test exports its symbols)
// stands in for the delegate and records what the plugin registers.
namespace
{
struct FakeDelegate
{
  std::mutex mutex;
  std::map<void *, std::pair<int, size_t>> registered;
  int registrations{0};
  std::vector<void *> deregistered;
};

FakeDelegate & fake()
{
  static FakeDelegate instance;
  return instance;
}
}  // namespace

extern "C" bool QnnExecuTorchRegisterExternalMem(void * base, int fd, size_t bytes)
{
  std::lock_guard<std::mutex> lock(fake().mutex);
  ++fake().registrations;
  fake().registered[base] = {fd, bytes};
  return true;
}

extern "C" void QnnExecuTorchDeRegisterExternalMem(void * base)
{
  std::lock_guard<std::mutex> lock(fake().mutex);
  fake().registered.erase(base);
  fake().deregistered.push_back(base);
}

namespace
{

class QcConversions : public ::testing::Test
{
protected:
  void SetUp() override
  {
    if (!qc_buffer_backend::RpcMemLoader::instance().available()) {
      GTEST_SKIP() << "rpcmem not available";
    }
    if (!executorch_conversions::backend_available("qc")) {
      GTEST_SKIP() << "the qc conversion plugin is not available";
    }
    qc_buffer_backend::QcBufferPool::instance().clear();
    std::lock_guard<std::mutex> lock(fake().mutex);
    fake().registrations = 0;
    fake().deregistered.clear();
  }
};

}  // namespace

TEST_F(QcConversions, HostAllocationsStayWithTheCpuPlugin)
{
  EXPECT_EQ(executorch_conversions::backend_for_device(DeviceType::CPU), "cpu");
  auto msg = executorch_conversions::allocate_tensor_msg({4}, ScalarType::Float);
  EXPECT_EQ(msg->data.get_backend_type(), "cpu");
  msg = executorch_conversions::allocate_tensor_msg(
    {4}, ScalarType::Float, Device(DeviceType::CPU));
  EXPECT_EQ(msg->data.get_backend_type(), "cpu");
}

TEST_F(QcConversions, AllocatesQcStorageByName)
{
  auto msg = executorch_conversions::allocate_tensor_msg({2, 3}, ScalarType::Float, "qc");
  EXPECT_EQ(msg->data.get_backend_type(), "qc");
  EXPECT_EQ(msg->data.size(), 6u * sizeof(float));
  EXPECT_EQ(msg->shape, (std::vector<int64_t>{2, 3}));
  EXPECT_NE(qc_buffer_backend::get_data_ptr(msg->data), nullptr);
}

TEST_F(QcConversions, ViewsAliasMessageStorage)
{
  auto msg = executorch_conversions::allocate_tensor_msg({8}, ScalarType::Float, "qc");
  auto * storage = reinterpret_cast<float *>(qc_buffer_backend::get_data_ptr(msg->data));
  {
    auto output = executorch_conversions::from_output_tensor_msg(*msg);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->const_data_ptr(), storage);
    EXPECT_TRUE(output->device().is_cpu());
    output->mutable_data_ptr<float>()[3] = 42.0f;
  }
  EXPECT_EQ(storage[3], 42.0f);
  auto input = executorch_conversions::from_input_tensor_msg(*msg);
  ASSERT_NE(input, nullptr);
  EXPECT_EQ(input->const_data_ptr(), storage);
  EXPECT_EQ(input->const_data_ptr<float>()[3], 42.0f);
}

TEST_F(QcConversions, CopiesIntoQcMessages)
{
  std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
  auto host = make_tensor_ptr({4}, std::vector<float>(values));
  auto msg = executorch_conversions::allocate_tensor_msg({4}, ScalarType::Float, "qc");
  executorch_conversions::to_tensor_msg(*msg, *host);
  EXPECT_EQ(
    std::memcmp(qc_buffer_backend::get_data_ptr(msg->data), values.data(), sizeof(float) * 4), 0);
}

TEST_F(QcConversions, RegistersEachPooledBlockOnce)
{
  void * base = nullptr;
  for (int i = 0; i < 3; ++i) {
    // The pool hands the same block to every message of this size once the
    // previous one is gone.
    auto msg = executorch_conversions::allocate_tensor_msg({1024}, ScalarType::Float, "qc");
    auto mapping = qc_buffer_backend::get_block_mapping(msg->data);
    ASSERT_TRUE(mapping.has_value());
    if (i == 0) {
      base = mapping->base;
    } else {
      ASSERT_EQ(mapping->base, base) << "the pool did not reuse the block";
    }
    executorch_conversions::from_input_tensor_msg(*msg);
    executorch_conversions::from_output_tensor_msg(*msg);
    std::lock_guard<std::mutex> lock(fake().mutex);
    ASSERT_EQ(fake().registered.count(base), 1u);
    EXPECT_EQ(fake().registered[base].first, mapping->fd);
    EXPECT_EQ(fake().registered[base].second, mapping->bytes);
  }
  std::lock_guard<std::mutex> lock(fake().mutex);
  EXPECT_EQ(fake().registrations, 1) << "a block must be registered once";
}

TEST_F(QcConversions, ReleasesTheRegistrationWhenTheBlockIsFreed)
{
  void * base = nullptr;
  {
    auto msg = executorch_conversions::allocate_tensor_msg({1024}, ScalarType::Float, "qc");
    base = qc_buffer_backend::get_block_mapping(msg->data)->base;
    executorch_conversions::from_input_tensor_msg(*msg);
  }
  {
    std::lock_guard<std::mutex> lock(fake().mutex);
    EXPECT_EQ(fake().registered.count(base), 1u) << "a pooled block stays registered";
  }
  qc_buffer_backend::QcBufferPool::instance().clear();
  std::lock_guard<std::mutex> lock(fake().mutex);
  EXPECT_EQ(fake().registered.count(base), 0u);
  ASSERT_EQ(fake().deregistered.size(), 1u);
  EXPECT_EQ(fake().deregistered.front(), base);
}
