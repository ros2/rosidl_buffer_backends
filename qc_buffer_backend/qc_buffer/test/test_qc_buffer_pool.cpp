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

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>

#include "qc_buffer/fd_broker.hpp"
#include "qc_buffer/qc_buffer.hpp"
#include "qc_buffer/qc_buffer_pool.hpp"
#include "qc_buffer/rpcmem_loader.hpp"

using qc_buffer_backend::FdBroker;
using qc_buffer_backend::QcBuffer;
using qc_buffer_backend::QcBufferPool;
using qc_buffer_backend::RpcMemLoader;
using std::chrono::milliseconds;

namespace
{

constexpr size_t kSize = 1u << 20;

/// Import \p uid from the broker at \p socket_path, the way a subscriber does.
/// Returns the received fd, or -1 on a miss or error.
int fetch_from_broker(const std::string & socket_path, uint64_t uid)
{
  int sock = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (sock < 0) {
    return -1;
  }
  struct timeval tv{1, 0};
  ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  struct sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);
  if (::connect(sock, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) < 0 ||
    ::send(sock, &uid, sizeof(uid), 0) != static_cast<ssize_t>(sizeof(uid)))
  {
    ::close(sock);
    return -1;
  }
  uint8_t status = 0;
  struct iovec iov{&status, 1};
  union {
    char buf[CMSG_SPACE(sizeof(int))];
    struct cmsghdr align;
  } cmsg_buf{};
  struct msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = cmsg_buf.buf;
  msg.msg_controllen = sizeof(cmsg_buf.buf);
  const ssize_t r = ::recvmsg(sock, &msg, 0);
  ::close(sock);
  if (r <= 0 || status != 0x01) {
    return -1;
  }
  int fd = -1;
  struct cmsghdr * cmsg = CMSG_FIRSTHDR(&msg);
  if (cmsg != nullptr && cmsg->cmsg_type == SCM_RIGHTS) {
    std::memcpy(&fd, CMSG_DATA(cmsg), sizeof(int));
  }
  return fd;
}

class QcBufferPoolTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    if (!RpcMemLoader::instance().available()) {
      GTEST_SKIP() << "rpcmem not available";
    }
    auto & pool = QcBufferPool::instance();
    pool.clear();
    // These tests cover blocks without a shared slot (slot table full or
    // unavailable), which are reused based on the kernel dma-buf refcount.
    pool.set_use_slots(false);
    pool.set_max_bytes(QcBufferPool::kDefaultMaxBytes);
    pool.set_retire_grace(milliseconds(0), milliseconds(0));
    // The kernel must report dma-buf references for the pool to reuse anything.
    QcBuffer probe(kSize);
    if (QcBufferPool::dmabuf_refcount(probe.dmabuf_fd()) < 0) {
      GTEST_SKIP() << "kernel does not report dma-buf reference counts";
    }
  }

  void TearDown() override
  {
    auto & pool = QcBufferPool::instance();
    pool.clear();
    pool.set_use_slots(true);
    pool.set_max_bytes(QcBufferPool::kDefaultMaxBytes);
    pool.set_retire_grace(
      QcBufferPool::kDefaultFetchedGrace, QcBufferPool::kDefaultUnfetchedGrace);
  }
};

}  // namespace

TEST(QcBufferPoolRefcount, ReportsReferencesOfDmabuf)
{
  if (!RpcMemLoader::instance().available()) {
    GTEST_SKIP() << "rpcmem not available";
  }
  QcBuffer buf(kSize);
  const int base = QcBufferPool::dmabuf_refcount(buf.dmabuf_fd());
  if (base < 0) {
    GTEST_SKIP() << "kernel does not report dma-buf reference counts";
  }
  const int dup_fd = ::dup(buf.dmabuf_fd());
  EXPECT_EQ(QcBufferPool::dmabuf_refcount(buf.dmabuf_fd()), base + 1);
  void * map = ::mmap(nullptr, kSize, PROT_READ, MAP_SHARED, dup_fd, 0);
  ASSERT_NE(map, MAP_FAILED);
  EXPECT_EQ(QcBufferPool::dmabuf_refcount(buf.dmabuf_fd()), base + 2);
  ::munmap(map, kSize);
  ::close(dup_fd);
  EXPECT_EQ(QcBufferPool::dmabuf_refcount(buf.dmabuf_fd()), base);
}

TEST(QcBufferPoolRefcount, NonDmabufFdIsUnknown)
{
  const int fd = ::open("/dev/null", O_RDONLY);
  ASSERT_GE(fd, 0);
  EXPECT_EQ(QcBufferPool::dmabuf_refcount(fd), -1);
  ::close(fd);
  EXPECT_EQ(QcBufferPool::dmabuf_refcount(-1), -1);
}

TEST_F(QcBufferPoolTest, ReusesReleasedBlockOfSameSize)
{
  auto & pool = QcBufferPool::instance();
  uint8_t * first_ptr = nullptr;
  uint64_t first_uid = 0;
  {
    QcBuffer a(kSize);
    first_ptr = a.data();
    first_uid = a.uid();
  }
  EXPECT_EQ(pool.pooled_bytes(), kSize);
  const uint64_t reuses = pool.reuse_count();

  QcBuffer b(kSize);
  EXPECT_EQ(b.data(), first_ptr);
  EXPECT_NE(b.uid(), first_uid);
  EXPECT_GE(b.dmabuf_fd(), 0);
  EXPECT_EQ(b.size(), kSize);
  EXPECT_EQ(pool.reuse_count(), reuses + 1);
  EXPECT_EQ(pool.pooled_bytes(), 0u);
}

TEST_F(QcBufferPoolTest, DoesNotMixSizes)
{
  uint8_t * first_ptr = nullptr;
  {
    QcBuffer a(kSize);
    first_ptr = a.data();
  }
  QcBuffer b(2 * kSize);
  EXPECT_NE(b.data(), first_ptr);
  EXPECT_EQ(b.size(), 2 * kSize);
}

TEST_F(QcBufferPoolTest, DoesNotReuseWhileAnotherFdIsOpen)
{
  uint8_t * first_ptr = nullptr;
  int importer_fd = -1;
  {
    QcBuffer a(kSize);
    first_ptr = a.data();
    importer_fd = ::dup(a.dmabuf_fd());  // e.g. a subscriber that still holds it
  }
  {
    QcBuffer b(kSize);
    EXPECT_NE(b.data(), first_ptr);
    ::close(importer_fd);
    QcBuffer c(kSize);
    EXPECT_EQ(c.data(), first_ptr);
  }
}

TEST_F(QcBufferPoolTest, DoesNotReuseWhileMappedInAnotherProcess)
{
  int to_child[2];
  int to_parent[2];
  ASSERT_EQ(::pipe(to_child), 0);
  ASSERT_EQ(::pipe(to_parent), 0);
  uint8_t * first_ptr = nullptr;
  pid_t child = -1;
  {
    QcBuffer a(kSize);
    first_ptr = a.data();
    child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
      // Child keeps a private mapping of the dma-buf until told to exit.
      void * map = ::mmap(nullptr, kSize, PROT_READ, MAP_SHARED, a.dmabuf_fd(), 0);
      char ready = map == MAP_FAILED ? 'e' : 'r';
      (void)!::write(to_parent[1], &ready, 1);
      char go = 0;
      (void)!::read(to_child[0], &go, 1);
      _exit(0);
    }
    char ready = 0;
    ASSERT_EQ(::read(to_parent[0], &ready, 1), 1);
    ASSERT_EQ(ready, 'r');
  }
  {
    QcBuffer b(kSize);
    EXPECT_NE(b.data(), first_ptr) << "reused a block still mapped by another process";
  }
  char go = 'x';
  ASSERT_EQ(::write(to_child[1], &go, 1), 1);
  int status = 0;
  ASSERT_EQ(::waitpid(child, &status, 0), child);
  // Both blocks are idle now; the oldest release is handed out first.
  QcBuffer c(kSize);
  EXPECT_EQ(c.data(), first_ptr);
  for (int fd : {to_child[0], to_child[1], to_parent[0], to_parent[1]}) {
    ::close(fd);
  }
}

TEST_F(QcBufferPoolTest, UnfetchedPublicationIsOfferedForItsGracePeriod)
{
  auto & broker = FdBroker::instance();
  if (!broker.running()) {
    GTEST_SKIP() << "FdBroker not running";
  }
  auto & pool = QcBufferPool::instance();
  pool.set_retire_grace(milliseconds(0), milliseconds(300));
  uint8_t * first_ptr = nullptr;
  uint64_t first_uid = 0;
  {
    QcBuffer a(kSize);
    first_ptr = a.data();
    first_uid = a.uid();
    broker.register_buffer(a.uid(), a.dmabuf_fd(), a.size());
  }
  {
    QcBuffer b(kSize);
    EXPECT_NE(b.data(), first_ptr) << "a late subscriber could no longer import it";
    EXPECT_TRUE(broker.offers(first_uid));
  }
  std::this_thread::sleep_for(milliseconds(350));
  QcBuffer c(kSize);
  EXPECT_EQ(c.data(), first_ptr);
  EXPECT_FALSE(broker.offers(first_uid));
  EXPECT_EQ(fetch_from_broker(broker.socket_path(), first_uid), -1);
}

TEST_F(QcBufferPoolTest, FetchedPublicationUsesTheShorterGrace)
{
  auto & broker = FdBroker::instance();
  if (!broker.running()) {
    GTEST_SKIP() << "FdBroker not running";
  }
  auto & pool = QcBufferPool::instance();
  pool.set_retire_grace(milliseconds(0), milliseconds(60000));
  uint8_t * first_ptr = nullptr;
  uint64_t first_uid = 0;
  {
    QcBuffer a(kSize);
    first_ptr = a.data();
    first_uid = a.uid();
    broker.register_buffer(a.uid(), a.dmabuf_fd(), a.size());
    const int imported = fetch_from_broker(broker.socket_path(), first_uid);
    ASSERT_GE(imported, 0);
    ::close(imported);  // the subscriber is done with it
  }
  QcBuffer b(kSize);
  EXPECT_EQ(b.data(), first_ptr);
  EXPECT_FALSE(broker.offers(first_uid));
}

TEST_F(QcBufferPoolTest, MaxBytesZeroDisablesPooling)
{
  auto & pool = QcBufferPool::instance();
  pool.set_max_bytes(0);
  const uint64_t reuses = pool.reuse_count();
  for (int i = 0; i < 3; ++i) {
    QcBuffer a(kSize);
    EXPECT_NE(a.data(), nullptr);
  }
  EXPECT_EQ(pool.pooled_bytes(), 0u);
  EXPECT_EQ(pool.reuse_count(), reuses);
}

TEST_F(QcBufferPoolTest, KeepsAtMostMaxBytes)
{
  auto & pool = QcBufferPool::instance();
  pool.set_max_bytes(2 * kSize);
  {
    QcBuffer a(kSize);
    QcBuffer b(kSize);
    QcBuffer c(kSize);
  }
  EXPECT_EQ(pool.pooled_bytes(), 2 * kSize);
}

// A subscriber process imports every published buffer through the broker, holds
// it for a random time and checks that the publisher never rewrote it meanwhile.
// The publisher releases each buffer as soon as the subscriber has imported it and
// immediately publishes the next one, so the pool is asked for a block while the
// previous ones may still be held.
TEST_F(QcBufferPoolTest, NeverRewritesABufferASubscriberStillHolds)
{
  auto & broker = FdBroker::instance();
  if (!broker.running()) {
    GTEST_SKIP() << "FdBroker not running";
  }
  auto & pool = QcBufferPool::instance();
  pool.set_retire_grace(milliseconds(0), milliseconds(2000));
  constexpr int kFrames = 200;
  constexpr size_t kFrameSize = 256 * 1024;
  int uids[2];
  int acks[2];
  int results[2];
  ASSERT_EQ(::pipe(uids), 0);
  ASSERT_EQ(::pipe(acks), 0);
  ASSERT_EQ(::pipe(results), 0);
  const std::string socket_path = broker.socket_path();

  const pid_t child = ::fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    int corrupted = 0;
    int missed = 0;
    unsigned seed = 1234;
    for (int i = 0; i < kFrames; ++i) {
      uint64_t uid = 0;
      if (::read(uids[0], &uid, sizeof(uid)) != static_cast<ssize_t>(sizeof(uid))) {
        break;
      }
      const int fd = fetch_from_broker(socket_path, uid);
      auto * p = fd < 0 ? static_cast<uint8_t *>(MAP_FAILED) : static_cast<uint8_t *>(
        ::mmap(nullptr, kFrameSize, PROT_READ, MAP_SHARED, fd, 0));
      const char ack = 'a';
      (void)!::write(acks[1], &ack, 1);  // imported (or not): publisher may go on
      if (p == MAP_FAILED) {
        ++missed;
        if (fd >= 0) {
          ::close(fd);
        }
        continue;
      }
      const uint8_t expected = static_cast<uint8_t>(i & 0xff);
      std::this_thread::sleep_for(std::chrono::microseconds(rand_r(&seed) % 3000));
      for (size_t k = 0; k < kFrameSize; k += 4093) {
        if (p[k] != expected) {
          ++corrupted;
          break;
        }
      }
      if (p[kFrameSize - 1] != expected) {
        ++corrupted;
      }
      ::munmap(p, kFrameSize);
      ::close(fd);
    }
    int out[2] = {corrupted, missed};
    (void)!::write(results[1], out, sizeof(out));
    _exit(0);
  }

  const uint64_t reuses = pool.reuse_count();
  for (int i = 0; i < kFrames; ++i) {
    QcBuffer frame(kFrameSize);
    std::memset(frame.data(), i & 0xff, kFrameSize);
    broker.register_buffer(frame.uid(), frame.dmabuf_fd(), frame.size());
    const uint64_t uid = frame.uid();
    ASSERT_EQ(::write(uids[1], &uid, sizeof(uid)), static_cast<ssize_t>(sizeof(uid)));
    char ack = 0;
    ASSERT_EQ(::read(acks[0], &ack, 1), 1);
  }  // each frame is released while the subscriber may still hold it

  int out[2] = {-1, -1};
  ASSERT_EQ(::read(results[0], out, sizeof(out)), static_cast<ssize_t>(sizeof(out)));
  int status = 0;
  ASSERT_EQ(::waitpid(child, &status, 0), child);
  EXPECT_EQ(out[0], 0) << "subscriber observed a rewritten buffer";
  EXPECT_EQ(out[1], 0) << "subscriber could not import a buffer";
  EXPECT_GT(pool.reuse_count(), reuses) << "the pool was not exercised";
  for (int fd : {uids[0], uids[1], acks[0], acks[1], results[0], results[1]}) {
    ::close(fd);
  }
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
