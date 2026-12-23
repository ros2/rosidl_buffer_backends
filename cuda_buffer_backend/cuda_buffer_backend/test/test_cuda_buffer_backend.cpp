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
#include <cuda_runtime.h>
#include <rcutils/logging.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cuda_buffer/cuda_buffer_impl.hpp"
#include "cuda_buffer/host_endpoint_manager.hpp"
#include "cuda_buffer_backend/cuda_buffer_backend.hpp"
#include "cuda_buffer_backend_msgs/msg/cuda_buffer_descriptor.hpp"
#include "rosidl_buffer/buffer_impl_base.hpp"

using cuda_buffer_backend::CudaBufferBackend;
using cuda_buffer_backend::CudaBufferImpl;
using cuda_buffer_backend_msgs::msg::CudaBufferDescriptor;
using host_endpoint_manager::HostEndpointManager;

namespace
{

// When set, the test binary runs as a peer process instead of the tests:
// the value is "<ready_fd>,<done_fd>,<gid_byte>,<late_ipc>,<storage_kinds>",
// where a negative storage_kinds keeps the default capability.
constexpr const char * kPeerEnv = "CUDA_BUFFER_BACKEND_TEST_PEER";
constexpr uint8_t kPeerGidByte = 0x6b;
constexpr uint8_t kLatePeerGidByte = 0x6c;
constexpr uint8_t kImportingPeerGidByte = 0x6d;
constexpr uint8_t kNvSciOnlyPeerGidByte = 0x6e;
constexpr uint8_t kVmmOnlyPeerGidByte = 0x6f;
constexpr uint8_t kVersionedPeerGidByte = 0x70;
constexpr uint8_t kUnversionedPeerGidByte = 0x71;
constexpr uint8_t kOtherVersionPeerGidByte = 0x72;

// Register a subscription as a separate process on this host, tell the
// parent, and stay registered until the parent closes done_fd. It is IPC
// capable, unless late_ipc is set: then it registers as not IPC capable,
// and once the parent writes a byte to done_fd it registers again, now IPC
// capable, and tells the parent again.
int run_peer(const char * args)
{
  int ready_fd = -1;
  int done_fd = -1;
  int gid_byte = 0;
  int late_ipc = 0;
  int storage_kinds = -1;
  if (std::sscanf(
      args, "%d,%d,%d,%d,%d", &ready_fd, &done_fd, &gid_byte, &late_ipc, &storage_kinds) != 5)
  {
    return 1;
  }

  auto manager = HostEndpointManager::get_instance(0);
  manager->set_ipc_capable(!late_ipc);
  if (storage_kinds >= 0) {
    manager->set_storage_kinds(static_cast<uint32_t>(storage_kinds));
  }

  rmw_gid_t gid;
  gid.implementation_identifier = "";
  std::memset(gid.data, gid_byte, RMW_GID_STORAGE_SIZE);
  if (!manager->register_subscription(gid, "test_type")) {
    return 1;
  }

  char c = 1;
  if (write(ready_fd, &c, 1) != 1) {
    return 1;
  }
  if (late_ipc) {
    if (read(done_fd, &c, 1) != 1) {
      return 1;
    }
    manager->set_ipc_capable(true);
    if (!manager->register_subscription(gid, "test_type") || write(ready_fd, &c, 1) != 1) {
      return 1;
    }
  }
  ssize_t n = read(done_fd, &c, 1);
  (void)n;
  return 0;
}

// Start this binary as a peer process whose uid is this one's plus uid_offset.
pid_t start_peer(
  uint8_t gid_byte, bool late_ipc, uint32_t uid_offset, int ready[2], int done[2],
  int storage_kinds = -1)
{
  if (pipe(ready) != 0 || pipe(done) != 0) {
    return -1;
  }

  auto manager = HostEndpointManager::get_instance(0);

  // Build the peer's environment before fork: only exec runs in the child.
  std::vector<std::string> extra_env = {
    std::string(kPeerEnv) + "=" + std::to_string(ready[1]) + "," + std::to_string(done[0]) +
    "," + std::to_string(gid_byte) + "," + std::to_string(late_ipc ? 1 : 0) +
    "," + std::to_string(storage_kinds),
    "CUDA_BUFFER_UID_OVERRIDE=" + std::to_string(manager->get_uid() + uid_offset),
  };
  std::vector<char *> envp;
  for (auto & e : extra_env) {
    envp.push_back(e.data());
  }
  for (char ** e = environ; *e != nullptr; ++e) {
    envp.push_back(*e);
  }
  envp.push_back(nullptr);
  char exe[] = "/proc/self/exe";
  char * argv[] = {exe, nullptr};

  pid_t pid = fork();
  if (pid == 0) {
    close(ready[0]);
    close(done[1]);
    execve(exe, argv, envp.data());
    _exit(127);
  }
  close(ready[1]);
  close(done[0]);
  return pid;
}

}  // namespace

class CudaBufferBackendTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    backend_ = std::make_unique<CudaBufferBackend>();
  }
  void TearDown() override {}

  std::unique_ptr<CudaBufferBackend> backend_;
};

TEST_F(CudaBufferBackendTest, BackendTypeName)
{
  EXPECT_EQ(backend_->get_backend_type(), "cuda");
}

// The descriptor version travels in the endpoint's user data as
// "buffer_backends=<name>:<metadata>,...;", so it must not contain the
// separators of that encoding.
TEST_F(CudaBufferBackendTest, MetadataIsTheDescriptorVersion)
{
  const std::string metadata = backend_->get_backend_metadata();
  EXPECT_EQ(std::string(CudaBufferBackend::kDescriptorVersion), metadata);
  EXPECT_FALSE(metadata.empty());
  EXPECT_EQ(std::string::npos, metadata.find_first_of(",;="));
}

TEST_F(CudaBufferBackendTest, OnDiscoveringEndpointWithoutCudaSupport)
{
  rmw_topic_endpoint_info_t endpoint_info;
  std::memset(&endpoint_info, 0, sizeof(endpoint_info));
  endpoint_info.topic_type = "test_type";

  std::vector<rmw_topic_endpoint_info_t> existing_endpoints;
  std::unordered_map<std::string, std::string> supported_backends;
  supported_backends["demo"] = "version=1.0";

  std::pair<bool, std::vector<std::set<uint32_t>>> result =
    backend_->on_discovering_endpoint(
      endpoint_info, existing_endpoints, supported_backends);
  EXPECT_FALSE(result.first);
}

// These tests need no CUDA device: when none is usable, the endpoint hooks
// must report "not IPC capable" instead of throwing out of the RMW.
TEST_F(CudaBufferBackendTest, OnCreatingEndpointDoesNotThrow)
{
  rmw_topic_endpoint_info_t endpoint_info;
  std::memset(&endpoint_info, 0, sizeof(endpoint_info));
  endpoint_info.topic_type = "test_type";
  endpoint_info.endpoint_type = RMW_ENDPOINT_PUBLISHER;

  EXPECT_NO_THROW(backend_->on_creating_endpoint(endpoint_info));
}

TEST_F(CudaBufferBackendTest, OnDiscoveringEndpointDoesNotThrow)
{
  rmw_topic_endpoint_info_t endpoint_info;
  std::memset(&endpoint_info, 0, sizeof(endpoint_info));
  endpoint_info.topic_type = "test_type";

  std::vector<rmw_topic_endpoint_info_t> existing_endpoints;
  std::unordered_map<std::string, std::string> supported_backends;
  supported_backends["cuda"] = CudaBufferBackend::kDescriptorVersion;

  EXPECT_NO_THROW(
    backend_->on_discovering_endpoint(
      endpoint_info, existing_endpoints, supported_backends));
}

// Needs a CUDA device. A subscriber missing from the local endpoint registry
// is on another host or has not registered yet (a peer with no usable device
// is found, with ipc_capable=false). Either way it must not be sent a CUDA
// descriptor yet: the publisher falls back to the host path, which
// create_descriptor_with_endpoint signals with nullptr. The miss is not
// cached, so a same-host peer gets a CUDA descriptor once it registers.
TEST_F(CudaBufferBackendTest, NoDescriptorForUnknownSubscriber)
{
  rmw_topic_endpoint_info_t endpoint_info;
  std::memset(&endpoint_info, 0, sizeof(endpoint_info));
  endpoint_info.topic_type = "test_type";
  endpoint_info.endpoint_type = RMW_ENDPOINT_SUBSCRIPTION;
  std::memset(endpoint_info.endpoint_gid, 0x5a, sizeof(endpoint_info.endpoint_gid));

  std::vector<rmw_topic_endpoint_info_t> existing_endpoints;
  std::unordered_map<std::string, std::string> supported_backends;
  supported_backends["cuda"] = CudaBufferBackend::kDescriptorVersion;
  auto result = backend_->on_discovering_endpoint(
    endpoint_info, existing_endpoints, supported_backends);
  EXPECT_FALSE(result.first);

  CudaBufferImpl<uint8_t> impl(1024);
  EXPECT_EQ(nullptr, backend_->create_descriptor_with_endpoint(&impl, endpoint_info));
}

// Needs a CUDA device. A subscriber on this host under another uid cannot
// import a CUDA descriptor. It must get the host path even when
// on_discovering_endpoint has not classified it yet.
TEST_F(CudaBufferBackendTest, NoDescriptorForSameHostPeerUnderAnotherUid)
{
  if (!CudaBufferImpl<uint8_t>::is_pool_ipc_capable()) {
    GTEST_SKIP() << "needs an IPC-capable CUDA device";
  }

  auto manager = HostEndpointManager::get_instance(0);

  int ready[2];
  int done[2];
  pid_t pid = start_peer(kPeerGidByte, false, 1, ready, done);
  ASSERT_GE(pid, 0);

  char c = 0;
  const bool registered = read(ready[0], &c, 1) == 1;

  host_endpoint_manager::LocalityInfo peer{};
  std::shared_ptr<void> descriptor;
  if (registered) {
    rmw_gid_t gid;
    gid.implementation_identifier = "";
    std::memset(gid.data, kPeerGidByte, RMW_GID_STORAGE_SIZE);
    manager->refresh_from_remote();
    peer = manager->query_endpoint_locality(gid);

    rmw_topic_endpoint_info_t endpoint_info;
    std::memset(&endpoint_info, 0, sizeof(endpoint_info));
    endpoint_info.topic_type = "test_type";
    endpoint_info.endpoint_type = RMW_ENDPOINT_SUBSCRIPTION;
    std::memset(endpoint_info.endpoint_gid, kPeerGidByte, sizeof(endpoint_info.endpoint_gid));

    CudaBufferImpl<uint8_t> impl(1024);
    descriptor = backend_->create_descriptor_with_endpoint(&impl, endpoint_info);
  }

  close(ready[0]);
  close(done[1]);
  int status = 0;
  waitpid(pid, &status, 0);

  ASSERT_TRUE(registered);
  ASSERT_TRUE(peer.found);
  EXPECT_TRUE(peer.ipc_capable);
  EXPECT_EQ(host_endpoint_manager::EndpointLocality::INTER_PROCESS_SAME_HOST, peer.locality);
  EXPECT_NE(manager->get_uid(), peer.uid);
  EXPECT_EQ(nullptr, descriptor);
}

// Needs a CUDA device. A subscriber found in the local endpoint registry
// but not importable yet (it registered as not IPC capable) is cached by
// create_descriptor_with_endpoint, like on_discovering_endpoint does. The
// peer then registers as IPC capable, and the registry says so, yet the
// cached decision still gives the host path.
TEST_F(CudaBufferBackendTest, UncachedDecisionIsCached)
{
  if (!CudaBufferImpl<uint8_t>::is_pool_ipc_capable()) {
    GTEST_SKIP() << "needs an IPC-capable CUDA device";
  }

  auto manager = HostEndpointManager::get_instance(0);

  int ready[2];
  int done[2];
  pid_t pid = start_peer(kLatePeerGidByte, true, 0, ready, done);
  ASSERT_GE(pid, 0);

  rmw_topic_endpoint_info_t endpoint_info;
  std::memset(&endpoint_info, 0, sizeof(endpoint_info));
  endpoint_info.topic_type = "test_type";
  endpoint_info.endpoint_type = RMW_ENDPOINT_SUBSCRIPTION;
  std::memset(endpoint_info.endpoint_gid, kLatePeerGidByte, sizeof(endpoint_info.endpoint_gid));
  rmw_gid_t gid;
  gid.implementation_identifier = "";
  std::memset(gid.data, kLatePeerGidByte, RMW_GID_STORAGE_SIZE);

  CudaBufferImpl<uint8_t> impl(1024);
  host_endpoint_manager::LocalityInfo before{};
  host_endpoint_manager::LocalityInfo after{};
  std::shared_ptr<void> first;
  std::shared_ptr<void> second;

  char c = 0;
  const bool registered = read(ready[0], &c, 1) == 1;
  if (registered) {
    first = backend_->create_descriptor_with_endpoint(&impl, endpoint_info);
    manager->refresh_from_remote();
    before = manager->query_endpoint_locality(gid);
  }
  c = 1;
  const bool reregistered = registered && write(done[1], &c, 1) == 1 &&
    read(ready[0], &c, 1) == 1;
  if (reregistered) {
    manager->refresh_from_remote();
    after = manager->query_endpoint_locality(gid);
    second = backend_->create_descriptor_with_endpoint(&impl, endpoint_info);
  }

  close(ready[0]);
  close(done[1]);
  int status = 0;
  waitpid(pid, &status, 0);

  ASSERT_TRUE(registered);
  ASSERT_TRUE(reregistered);
  ASSERT_TRUE(before.found);
  EXPECT_FALSE(before.ipc_capable);
  EXPECT_EQ(nullptr, first);
  ASSERT_TRUE(after.found);
  EXPECT_TRUE(after.ipc_capable);
  EXPECT_EQ(manager->get_uid(), after.uid);
  EXPECT_EQ(manager->get_device_id(), after.device_id);
  EXPECT_EQ(nullptr, second);
}

// Needs a VMM IPC-capable device. What a subscriber can import is decided per
// storage kind: a peer that advertises only NvSci gets no descriptor for a
// VMM buffer, while one that advertises VMM does.
TEST_F(CudaBufferBackendTest, DescriptorOnlyForKindsThePeerImports)
{
  if (!cuda_buffer_backend::vmm_ipc_supported()) {
    GTEST_SKIP() << "needs an IPC-capable CUDA device";
  }
  using cuda_buffer_backend::StorageKind;
  using cuda_buffer_backend::storage_kind_bit;

  auto manager = HostEndpointManager::get_instance(0);
  struct Case
  {
    uint8_t gid_byte;
    uint32_t kinds;
    bool expect_descriptor;
  };
  const Case cases[] = {
    {kNvSciOnlyPeerGidByte, storage_kind_bit(StorageKind::NvSci), false},
    {kVmmOnlyPeerGidByte, storage_kind_bit(StorageKind::Vmm), true},
  };

  for (const Case & c : cases) {
    int ready[2];
    int done[2];
    pid_t pid = start_peer(c.gid_byte, false, 0, ready, done, static_cast<int>(c.kinds));
    ASSERT_GE(pid, 0);

    char byte = 0;
    const bool registered = read(ready[0], &byte, 1) == 1;
    host_endpoint_manager::LocalityInfo peer{};
    std::shared_ptr<void> descriptor;
    if (registered) {
      rmw_gid_t gid;
      gid.implementation_identifier = "";
      std::memset(gid.data, c.gid_byte, RMW_GID_STORAGE_SIZE);
      manager->refresh_from_remote();
      peer = manager->query_endpoint_locality(gid);

      rmw_topic_endpoint_info_t endpoint_info;
      std::memset(&endpoint_info, 0, sizeof(endpoint_info));
      endpoint_info.topic_type = "test_type";
      endpoint_info.endpoint_type = RMW_ENDPOINT_SUBSCRIPTION;
      std::memset(endpoint_info.endpoint_gid, c.gid_byte, sizeof(endpoint_info.endpoint_gid));

      CudaBufferImpl<uint8_t> impl(1024, StorageKind::Vmm);
      descriptor = backend_->create_descriptor_with_endpoint(&impl, endpoint_info);
    }

    close(ready[0]);
    close(done[1]);
    int status = 0;
    waitpid(pid, &status, 0);

    ASSERT_TRUE(registered);
    ASSERT_TRUE(peer.found);
    EXPECT_EQ(c.kinds, peer.storage_kinds);
    EXPECT_EQ(c.expect_descriptor, descriptor != nullptr) << "peer kinds " << c.kinds;
  }
}

// Needs an IPC-capable CUDA device. A descriptor for a same-host peer that can
// import it names the storage kind of the buffer and carries only that
// kind's entry, and the import path that storage_kind selects maps the
// buffer back.
TEST_F(CudaBufferBackendTest, DescriptorNamesItsStorageKind)
{
  if (!cuda_buffer_backend::vmm_ipc_supported()) {
    GTEST_SKIP() << "needs an IPC-capable CUDA device";
  }
  using cuda_buffer_backend::StorageKind;
  using cuda_buffer_backend::storage_kind_bit;

  int ready[2];
  int done[2];
  // VMM only, so that no NvSci channel is opened to the peer.
  pid_t pid = start_peer(
    kImportingPeerGidByte, false, 0, ready, done,
    static_cast<int>(storage_kind_bit(StorageKind::Vmm)));
  ASSERT_GE(pid, 0);

  rmw_topic_endpoint_info_t endpoint_info;
  std::memset(&endpoint_info, 0, sizeof(endpoint_info));
  endpoint_info.topic_type = "test_type";
  endpoint_info.endpoint_type = RMW_ENDPOINT_SUBSCRIPTION;
  std::memset(
    endpoint_info.endpoint_gid, kImportingPeerGidByte, sizeof(endpoint_info.endpoint_gid));

  CudaBufferImpl<uint8_t> impl(1024, StorageKind::Vmm);
  std::shared_ptr<void> descriptor;
  size_t imported_size = 0;

  char c = 0;
  const bool registered = read(ready[0], &c, 1) == 1;
  if (registered) {
    descriptor = backend_->create_descriptor_with_endpoint(&impl, endpoint_info);
    if (descriptor) {
      auto imported = backend_->from_descriptor_with_endpoint(descriptor.get(), endpoint_info);
      if (imported) {
        imported_size = static_cast<rosidl::BufferImplBase<uint8_t> *>(imported.get())->size();
      }
    }
  }

  close(ready[0]);
  close(done[1]);
  int status = 0;
  waitpid(pid, &status, 0);

  ASSERT_TRUE(registered);
  ASSERT_NE(nullptr, descriptor);
  const auto & d = *std::static_pointer_cast<CudaBufferDescriptor>(descriptor);
  EXPECT_EQ(CudaBufferDescriptor::STORAGE_KIND_VMM, d.storage_kind);
  EXPECT_EQ(1024u, d.size);
  ASSERT_EQ(1u, d.vmm.size());
  EXPECT_TRUE(d.nvsci.empty());
  EXPECT_EQ(static_cast<int32_t>(getpid()), d.vmm[0].pid);
  EXPECT_FALSE(d.vmm[0].socket_path.empty());
  EXPECT_EQ(1024u, imported_size);
}

// Needs a VMM IPC-capable device. Two same-host peers that can import VMM
// differ only in the descriptor version they advertise. The one with this
// build's version gets a descriptor holding just the VMM entry; the one
// without a version (a build from before it existed) and one with another
// version get the CPU path, also once the RMW asks for a descriptor after
// discovery said no.
TEST_F(CudaBufferBackendTest, DescriptorOnlyForPeersWithThisDescriptorVersion)
{
  if (!cuda_buffer_backend::vmm_ipc_supported()) {
    GTEST_SKIP() << "needs an IPC-capable CUDA device";
  }
  using cuda_buffer_backend::StorageKind;
  using cuda_buffer_backend::storage_kind_bit;

  struct Case
  {
    uint8_t gid_byte;
    const char * metadata;
    bool expect_descriptor;
  };
  const Case cases[] = {
    {kVersionedPeerGidByte, CudaBufferBackend::kDescriptorVersion, true},
    {kUnversionedPeerGidByte, "", false},
    {kOtherVersionPeerGidByte, "descriptor-v0", false},
  };

  for (const Case & c : cases) {
    int ready[2];
    int done[2];
    // VMM only, so that no NvSci channel is opened to the peer.
    pid_t pid = start_peer(
      c.gid_byte, false, 0, ready, done, static_cast<int>(storage_kind_bit(StorageKind::Vmm)));
    ASSERT_GE(pid, 0);

    char byte = 0;
    const bool registered = read(ready[0], &byte, 1) == 1;
    std::pair<bool, std::vector<std::set<uint32_t>>> discovered{};
    std::shared_ptr<void> descriptor;
    if (registered) {
      rmw_topic_endpoint_info_t endpoint_info;
      std::memset(&endpoint_info, 0, sizeof(endpoint_info));
      endpoint_info.topic_type = "test_type";
      endpoint_info.endpoint_type = RMW_ENDPOINT_SUBSCRIPTION;
      std::memset(endpoint_info.endpoint_gid, c.gid_byte, sizeof(endpoint_info.endpoint_gid));

      std::vector<rmw_topic_endpoint_info_t> existing_endpoints;
      std::unordered_map<std::string, std::string> supported_backends;
      supported_backends["cuda"] = c.metadata;
      discovered = backend_->on_discovering_endpoint(
        endpoint_info, existing_endpoints, supported_backends);

      CudaBufferImpl<uint8_t> impl(1024, StorageKind::Vmm);
      descriptor = backend_->create_descriptor_with_endpoint(&impl, endpoint_info);
    }

    close(ready[0]);
    close(done[1]);
    int status = 0;
    waitpid(pid, &status, 0);

    ASSERT_TRUE(registered);
    EXPECT_EQ(c.expect_descriptor, discovered.first) << "metadata '" << c.metadata << "'";
    ASSERT_EQ(c.expect_descriptor, descriptor != nullptr) << "metadata '" << c.metadata << "'";
    if (descriptor) {
      const auto & d = *std::static_pointer_cast<CudaBufferDescriptor>(descriptor);
      EXPECT_EQ(CudaBufferDescriptor::STORAGE_KIND_VMM, d.storage_kind);
      EXPECT_EQ(1024u, d.size);
      EXPECT_NE(0u, d.ipc_uid);
      ASSERT_EQ(1u, d.vmm.size());
      EXPECT_TRUE(d.nvsci.empty());
      EXPECT_EQ(static_cast<int32_t>(getpid()), d.vmm[0].pid);
      EXPECT_FALSE(d.vmm[0].socket_path.empty());
    }
  }
}

namespace
{
std::vector<std::string> g_warnings;
rcutils_logging_output_handler_t g_previous_handler = nullptr;

void collect_warnings(
  const rcutils_log_location_t * location, int severity, const char * name,
  rcutils_time_point_value_t timestamp, const char * format, va_list * args)
{
  if (severity == RCUTILS_LOG_SEVERITY_WARN) {
    va_list copy;
    va_copy(copy, *args);
    char text[512];
    std::vsnprintf(text, sizeof(text), format, copy);
    va_end(copy);
    g_warnings.emplace_back(text);
  }
  g_previous_handler(location, severity, name, timestamp, format, args);
}
}  // namespace

// Needs a CUDA device. The subscriber selects the import path by the
// descriptor's storage_kind. A kind it does not know is not handed to the VMM
// import, even with the VMM entry filled in: the descriptor is dropped like
// a failed import, and the subscriber gets an empty buffer instead of an
// exception out of the RMW.
TEST_F(CudaBufferBackendTest, DescriptorOfUnknownStorageKindIsDropped)
{
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    (void)cudaGetLastError();
    GTEST_SKIP() << "needs a CUDA device";
  }
  rmw_topic_endpoint_info_t endpoint_info;
  std::memset(&endpoint_info, 0, sizeof(endpoint_info));

  CudaBufferDescriptor descriptor;
  descriptor.size = 1024;
  descriptor.element_type_name = typeid(uint8_t).name();
  descriptor.storage_kind = 0xff;
  descriptor.vmm.resize(1);
  descriptor.vmm[0].pid = static_cast<int32_t>(getpid());
  descriptor.vmm[0].block_size = 1024;
  descriptor.vmm[0].socket_path = "/nonexistent/cuda_buffer_backend_test.sock";

  ASSERT_EQ(RCUTILS_RET_OK, rcutils_logging_initialize());
  g_warnings.clear();
  g_previous_handler = rcutils_logging_get_output_handler();
  rcutils_logging_set_output_handler(collect_warnings);

  std::unique_ptr<void, void (*)(void *)> impl{nullptr, [](void *) {}};
  EXPECT_NO_THROW(impl = backend_->from_descriptor_with_endpoint(&descriptor, endpoint_info));

  rcutils_logging_set_output_handler(g_previous_handler);

  ASSERT_NE(nullptr, impl.get());
  EXPECT_EQ(0u, static_cast<rosidl::BufferImplBase<uint8_t> *>(impl.get())->size());

  bool refused_by_kind = false;
  for (const std::string & warning : g_warnings) {
    refused_by_kind = refused_by_kind ||
      warning.find("storage kind this process cannot import") != std::string::npos;
  }
  EXPECT_TRUE(refused_by_kind) << "the descriptor was not refused for its storage kind";
}

namespace
{
std::vector<std::pair<int, std::string>> g_log;
rcutils_logging_output_handler_t g_previous_log_handler = nullptr;

void collect_log(
  const rcutils_log_location_t * location, int severity, const char * name,
  rcutils_time_point_value_t timestamp, const char * format, va_list * args)
{
  if (severity >= RCUTILS_LOG_SEVERITY_WARN) {
    va_list copy;
    va_copy(copy, *args);
    char text[512];
    std::vsnprintf(text, sizeof(text), format, copy);
    va_end(copy);
    g_log.emplace_back(severity, text);
  }
  g_previous_log_handler(location, severity, name, timestamp, format, args);
}
}  // namespace

// Needs no CUDA device: the version check comes before anything else. A
// descriptor version mismatch is reported according to who is affected. A
// subscription gets the CPU path from this process, and so does this process
// from a versioned publisher, which makes the same check. A publisher from
// before the version existed does not check it and keeps sending descriptors
// this process cannot read: that is an error that asks for both sides to be
// upgraded together.
TEST_F(CudaBufferBackendTest, DescriptorVersionMismatchIsReportedPerPeerKind)
{
  struct Case
  {
    rmw_endpoint_type_t endpoint_type;
    const char * metadata;
    int expect_severity;
    const char * expect_text;
  };
  const Case cases[] = {
    {RMW_ENDPOINT_SUBSCRIPTION, "", RCUTILS_LOG_SEVERITY_WARN,
      "publishing to it on the CPU path"},
    {RMW_ENDPOINT_SUBSCRIPTION, "descriptor-v0", RCUTILS_LOG_SEVERITY_WARN,
      "publishing to it on the CPU path"},
    {RMW_ENDPOINT_PUBLISHER, "descriptor-v0", RCUTILS_LOG_SEVERITY_WARN,
      "it publishes to this process on the CPU path"},
    {RMW_ENDPOINT_PUBLISHER, "", RCUTILS_LOG_SEVERITY_ERROR,
      "Upgrade the publisher and the subscribers together"},
  };

  ASSERT_EQ(RCUTILS_RET_OK, rcutils_logging_initialize());
  for (const Case & c : cases) {
    rmw_topic_endpoint_info_t endpoint_info;
    std::memset(&endpoint_info, 0, sizeof(endpoint_info));
    endpoint_info.topic_type = "test_type";
    endpoint_info.endpoint_type = c.endpoint_type;
    std::memset(endpoint_info.endpoint_gid, 0x73, sizeof(endpoint_info.endpoint_gid));

    std::vector<rmw_topic_endpoint_info_t> existing_endpoints;
    std::unordered_map<std::string, std::string> supported_backends;
    supported_backends["cuda"] = c.metadata;

    g_log.clear();
    g_previous_log_handler = rcutils_logging_get_output_handler();
    rcutils_logging_set_output_handler(collect_log);
    std::pair<bool, std::vector<std::set<uint32_t>>> result =
      backend_->on_discovering_endpoint(endpoint_info, existing_endpoints, supported_backends);
    rcutils_logging_set_output_handler(g_previous_log_handler);

    const std::string label = std::string(
      c.endpoint_type == RMW_ENDPOINT_PUBLISHER ? "publisher" : "subscription") +
      " with metadata '" + c.metadata + "'";
    EXPECT_FALSE(result.first) << label;
    ASSERT_EQ(1u, g_log.size()) << label;
    EXPECT_EQ(c.expect_severity, g_log[0].first) << label << ": " << g_log[0].second;
    EXPECT_NE(std::string::npos, g_log[0].second.find(c.expect_text))
      << label << ": " << g_log[0].second;
  }
}

// Needs a CUDA device. A descriptor that names a kind but carries no entry
// for it is dropped like a failed import: the subscriber gets an empty buffer
// instead of an exception out of the RMW.
TEST_F(CudaBufferBackendTest, DescriptorWithoutKindEntryIsDropped)
{
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    (void)cudaGetLastError();
    GTEST_SKIP() << "needs a CUDA device";
  }
  rmw_topic_endpoint_info_t endpoint_info;
  std::memset(&endpoint_info, 0, sizeof(endpoint_info));

  for (uint8_t kind : {CudaBufferDescriptor::STORAGE_KIND_VMM,
      CudaBufferDescriptor::STORAGE_KIND_NVSCI, uint8_t{0xff}})
  {
    CudaBufferDescriptor descriptor;
    descriptor.size = 1024;
    descriptor.element_type_name = typeid(uint8_t).name();
    descriptor.storage_kind = kind;

    std::unique_ptr<void, void (*)(void *)> impl{nullptr, [](void *) {}};
    ASSERT_NO_THROW(impl = backend_->from_descriptor_with_endpoint(&descriptor, endpoint_info))
      << "kind " << static_cast<int>(kind);
    ASSERT_NE(nullptr, impl.get());
    EXPECT_EQ(0u, static_cast<rosidl::BufferImplBase<uint8_t> *>(impl.get())->size())
      << "kind " << static_cast<int>(kind);
  }
}

int main(int argc, char ** argv)
{
  if (const char * fds = std::getenv(kPeerEnv)) {
    return run_peer(fds);
  }
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
