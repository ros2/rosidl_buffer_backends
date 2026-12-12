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

// Conversion plugin for messages whose storage is a qc_buffer: rpcmem / dma-buf
// host memory that the Qualcomm Hexagon HTP can address.
//
// Views are CPU tensors over the buffer's mapping, so any ExecuTorch program
// can read and write them. When ExecuTorch's Qualcomm delegate is available
// (executorch_qnn_vendor), the plugin registers the mapping of each pooled
// qc_buffer block with it once (QnnExecuTorchRegisterExternalMem), so a program
// exported with shared buffers reads its inputs from, and writes its outputs
// into, message storage on the HTP without a copy. Registrations are released
// when qc_buffer unmaps the block.

#include <dlfcn.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include <pluginlib/class_list_macros.hpp>

#include "executorch_conversions/conversion_plugin.hpp"
#include "qc_buffer/qc_buffer_api.hpp"
#include "qc_buffer/rpcmem_loader.hpp"
#include "qc_buffer/unmap_listeners.hpp"

namespace executorch_conversions_qc
{

namespace
{

using RegisterFn = bool (*)(void *, int, size_t);
using DeRegisterFn = void (*)(void *);

/// Entry points of the patched ExecuTorch Qualcomm delegate, if it can be found.
struct QnnDelegate
{
  RegisterFn register_mem{nullptr};
  DeRegisterFn deregister_mem{nullptr};

  static const QnnDelegate & instance()
  {
    static const QnnDelegate delegate = load();
    return delegate;
  }

private:
  static QnnDelegate load()
  {
    QnnDelegate delegate;
    // A process that links the delegate (or provides these functions) wins.
    void * reg = dlsym(RTLD_DEFAULT, "QnnExecuTorchRegisterExternalMem");
    void * dereg = dlsym(RTLD_DEFAULT, "QnnExecuTorchDeRegisterExternalMem");
#ifdef EXECUTORCH_CONVERSIONS_QC_DELEGATE_LIBRARY
    if (reg == nullptr || dereg == nullptr) {
      // Loading the delegate also registers it with the ExecuTorch runtime, so a
      // node can run Qualcomm programs without linking it. Never unloaded.
      void * handle = dlopen(EXECUTORCH_CONVERSIONS_QC_DELEGATE_LIBRARY, RTLD_NOW | RTLD_GLOBAL);
      if (handle != nullptr) {
        reg = dlsym(handle, "QnnExecuTorchRegisterExternalMem");
        dereg = dlsym(handle, "QnnExecuTorchDeRegisterExternalMem");
      }
    }
#endif
    const char * enabled = std::getenv("EXECUTORCH_CONVERSIONS_QC_REGISTER");
    if (enabled != nullptr && std::string(enabled) == "0") {
      return delegate;  // delegate loaded, copy path only (to measure the difference)
    }
    if (reg != nullptr && dereg != nullptr) {
      delegate.register_mem = reinterpret_cast<RegisterFn>(reg);
      delegate.deregister_mem = reinterpret_cast<DeRegisterFn>(dereg);
    }
    return delegate;
  }
};

// Set at exit before the delegate's statics are destroyed (see register_block):
// qc_buffer releases its mappings during static destruction, and calling into a
// destroyed delegate then corrupts the heap.
std::atomic<bool> g_exiting{false};

void mark_exiting()
{
  g_exiting.store(true);
}

}  // namespace

class QcConversionPlugin final
  : public executorch_conversions::ConversionPlugin
{
public:
  QcConversionPlugin()
  {
    listener_id_ = qc_buffer_backend::add_unmap_listener(
      [this](const void * base) {forget(base);});
  }

  // The registry keeps plugins until the process exits, when the delegate may be
  // gone already: registrations are left to it.
  ~QcConversionPlugin() override
  {
    qc_buffer_backend::remove_unmap_listener(listener_id_);
  }

  std::string backend() const override
  {
    return "qc";
  }

  // Message storage is host memory; ExecuTorch's Qualcomm delegate treats graph
  // inputs and outputs as CPU tensors.
  DeviceType device_type() const override
  {
    return DeviceType::CPU;
  }

  bool available() const override
  {
    return qc_buffer_backend::RpcMemLoader::instance().available();
  }

  int priority() const override
  {
    return 50;
  }

  // Host messages stay with the CPU plugin; qc storage is used when named.
  bool serves_device_by_default() const override
  {
    return false;
  }

  void allocate(TensorMsg & msg, size_t byte_count, Device device) override
  {
    if (!device.is_cpu()) {
      throw std::runtime_error("qc plugin received a non-CPU device");
    }
    msg.data = qc_buffer_backend::allocate_buffer(byte_count);
  }

  executorch_conversions::StorageView from_input(const TensorMsg & msg, void *) override
  {
    require_qc_storage(msg);
    register_block(msg.data);
    return {
      const_cast<uint8_t *>(qc_buffer_backend::get_data_ptr(msg.data)), DeviceType::CPU,
      nullptr};
  }

  executorch_conversions::StorageView from_output(TensorMsg & msg, void *) override
  {
    require_qc_storage(msg);
    register_block(msg.data);
    return {qc_buffer_backend::get_data_ptr(msg.data), DeviceType::CPU, nullptr};
  }

  void copy_to(
    TensorMsg & msg, const void * source, size_t byte_count, Device source_device,
    void *) override
  {
    require_qc_storage(msg);
    if (!source_device.is_cpu()) {
      throw std::runtime_error("qc plugin cannot read a non-CPU tensor");
    }
    // The source can be a view of this same message.
    std::memmove(qc_buffer_backend::get_data_ptr(msg.data), source, byte_count);
  }

private:
  static void require_qc_storage(const TensorMsg & msg)
  {
    if (msg.data.get_backend_type() != "qc" ||
      qc_buffer_backend::get_data_ptr(msg.data) == nullptr)
    {
      throw std::runtime_error(
              "qc plugin cannot handle buffer backend '" +
              msg.data.get_backend_type() + "'");
    }
  }

  // Register the pooled block behind buffer with the Qualcomm delegate, once per
  // mapping. Buffers outside the pool are left to the delegate's copy path: their
  // mapping would be registered for a single message.
  void register_block(const rosidl::Buffer<uint8_t> & buffer)
  {
    const auto & delegate = QnnDelegate::instance();
    if (delegate.register_mem == nullptr) {
      return;
    }
    const auto mapping = qc_buffer_backend::get_block_mapping(buffer);
    if (!mapping) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (registered_.count(mapping->base) != 0) {
      return;
    }
    if (g_exiting.load()) {
      return;
    }
    if (delegate.register_mem(mapping->base, mapping->fd, mapping->bytes)) {
      registered_.insert(mapping->base);
      // The delegate built its singletons on this first call, so a handler
      // registered now runs before they are destroyed (atexit handlers and static
      // destructors run in reverse order of registration).
      static const bool once = (std::atexit(mark_exiting), true);
      (void)once;
    }
  }

  // qc_buffer is about to unmap base.
  void forget(const void * base)
  {
    if (g_exiting.load()) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = registered_.find(const_cast<void *>(base));
    if (found == registered_.end()) {
      return;
    }
    QnnDelegate::instance().deregister_mem(*found);
    registered_.erase(found);
  }

  uint64_t listener_id_{0};
  std::mutex mutex_;
  std::unordered_set<void *> registered_;
};

}  // namespace executorch_conversions_qc

PLUGINLIB_EXPORT_CLASS(
  executorch_conversions_qc::QcConversionPlugin,
  executorch_conversions::ConversionPlugin)
