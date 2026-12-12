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

// Explicit release protocol between a publisher's QcBufferPool and readers
// (BlockSlots + ImportCache + FdBroker block imports).

#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>

#include "qc_buffer/block_slots.hpp"
#include "qc_buffer/fd_broker.hpp"
#include "qc_buffer/import_cache.hpp"
#include "qc_buffer/qc_buffer.hpp"
#include "qc_buffer/qc_buffer_api.hpp"
#include "qc_buffer/qc_buffer_pool.hpp"
#include "qc_buffer/rpcmem_loader.hpp"
#include "qc_buffer/unmap_listeners.hpp"

using qc_buffer_backend::BlockImportRequest;
using qc_buffer_backend::BlockSlot;
using qc_buffer_backend::BlockSlots;
using qc_buffer_backend::FdBroker;
using qc_buffer_backend::ImportCache;
using qc_buffer_backend::QcBuffer;
using qc_buffer_backend::QcBufferPool;
using qc_buffer_backend::RpcMemLoader;
using std::chrono::milliseconds;

namespace
{

constexpr size_t kSize = 1u << 20;

/// What the plugin does in create_descriptor_with_endpoint for a pooled block.
BlockImportRequest offer(const QcBuffer & buffer)
{
  auto & pool = QcBufferPool::instance();
  auto slots = pool.slots();
  FdBroker::instance().register_block(
    buffer.block_id(), buffer.dmabuf_fd(), buffer.size(), slots->fd());
  pool.mark_offered(buffer.slot_index());
  BlockImportRequest request;
  request.socket_path = FdBroker::instance().socket_path();
  request.pool_instance_id = pool.instance_id();
  request.block_id = buffer.block_id();
  request.slot_index = buffer.slot_index();
  request.uid = buffer.uid();
  request.dmabuf_size = buffer.size();
  request.element_count = buffer.size();
  return request;
}

/// Fixed-size copy of a request that can cross a pipe.
struct WireRequest
{
  uint64_t pool_instance_id;
  uint64_t block_id;
  uint32_t slot_index;
  uint64_t uid;
  uint64_t dmabuf_size;
  int32_t frame;
};

class ReleaseProtocolTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    if (!RpcMemLoader::instance().available()) {
      GTEST_SKIP() << "rpcmem not available";
    }
    if (!FdBroker::instance().running()) {
      GTEST_SKIP() << "FdBroker not running";
    }
    auto & pool = QcBufferPool::instance();
    pool.clear();
    pool.set_use_slots(true);
    pool.set_max_bytes(QcBufferPool::kDefaultMaxBytes);
    pool.set_retire_grace(milliseconds(0), milliseconds(0));
    ImportCache::instance().clear();
    QcBuffer probe(kSize);
    if (probe.slot_index() == QcBufferPool::kNoSlot) {
      GTEST_SKIP() << "shared slot table unavailable";
    }
  }

  void TearDown() override
  {
    ImportCache::instance().clear();
    auto & pool = QcBufferPool::instance();
    pool.clear();
    pool.set_retire_grace(
      QcBufferPool::kDefaultFetchedGrace, QcBufferPool::kDefaultUnfetchedGrace);
  }
};

}  // namespace

// ── BlockSlots protocol ──────────────────────────────────────────────────────

TEST(BlockSlotsTest, ReaderReferencesAndOwnerClaims)
{
  auto slots = BlockSlots::create(4, 42);
  ASSERT_NE(slots, nullptr);
  BlockSlot & slot = *slots->slot(1);
  BlockSlots::publish(slot, 7, 100);

  ASSERT_TRUE(BlockSlots::acquire_reference(slot, 7, 100));
  EXPECT_EQ(slot.imported.load(), 1u);
  EXPECT_FALSE(BlockSlots::try_claim(slot)) << "a referenced block must not be recycled";
  BlockSlots::release_reference(slot);
  ASSERT_TRUE(BlockSlots::try_claim(slot));
  EXPECT_FALSE(BlockSlots::acquire_reference(slot, 7, 100)) << "claimed slot";

  BlockSlots::publish(slot, 7, 101);
  EXPECT_FALSE(BlockSlots::acquire_reference(slot, 7, 100)) << "stale uid accepted";
  EXPECT_EQ(slot.refcount.load(), 0) << "a rejected reader must undo its increment";
  EXPECT_FALSE(BlockSlots::acquire_reference(slot, 8, 101)) << "wrong block accepted";
  EXPECT_TRUE(BlockSlots::acquire_reference(slot, 7, 101));
  BlockSlots::release_reference(slot);
  EXPECT_EQ(slots->slot(4), nullptr);
}

TEST(BlockSlotsTest, MappedTableSharesState)
{
  auto owner = BlockSlots::create(8, 1234);
  ASSERT_NE(owner, nullptr);
  auto reader = BlockSlots::map(::dup(owner->fd()));
  ASSERT_NE(reader, nullptr);
  EXPECT_EQ(reader->instance_id(), 1234u);
  EXPECT_EQ(reader->capacity(), 8u);
  BlockSlots::publish(*owner->slot(3), 5, 50);
  ASSERT_TRUE(BlockSlots::acquire_reference(*reader->slot(3), 5, 50));
  EXPECT_EQ(owner->slot(3)->refcount.load(), 1);
  BlockSlots::release_reference(*reader->slot(3));
  EXPECT_EQ(owner->slot(3)->refcount.load(), 0);
}

TEST(BlockSlotsTest, RejectsInvalidTables)
{
  EXPECT_EQ(BlockSlots::map(-1), nullptr);
  EXPECT_EQ(BlockSlots::map(::open("/dev/null", O_RDONLY)), nullptr);
  EXPECT_EQ(BlockSlots::create(0, 1), nullptr);
}

// ── Pool + import cache ──────────────────────────────────────────────────────

TEST_F(ReleaseProtocolTest, ReaderReferenceBlocksReuseAndCachedMappingDoesNot)
{
  uint8_t * first_ptr = nullptr;
  ImportCache::Result taken;
  {
    QcBuffer a(kSize);
    first_ptr = a.data();
    taken = ImportCache::instance().take(offer(a));
    ASSERT_EQ(taken.status, ImportCache::Status::kOk);
  }
  {
    QcBuffer b(kSize);
    EXPECT_NE(b.data(), first_ptr) << "recycled a block a reader still references";
  }
  taken.impl.reset();  // the reader is done; its cache keeps the fd and mapping
  EXPECT_EQ(ImportCache::instance().size(), 1u);
  QcBuffer c(kSize);
  EXPECT_EQ(c.data(), first_ptr) << "a cached mapping without references must not block reuse";
}

TEST_F(ReleaseProtocolTest, LaterPublicationsOfABlockHitTheCache)
{
  auto & cache = ImportCache::instance();
  const uint64_t misses = cache.misses();
  const uint64_t hits = cache.hits();
  const uint8_t * mapped = nullptr;
  int mapped_fd = -1;
  for (int i = 0; i < 5; ++i) {
    QcBuffer frame(kSize);
    std::memset(frame.data(), i, kSize);
    auto taken = cache.take(offer(frame));
    ASSERT_EQ(taken.status, ImportCache::Status::kOk);
    const auto & qc = taken.impl->get_qc_buffer();
    EXPECT_EQ(qc->data()[kSize - 1], i);
    if (i == 0) {
      mapped = qc->data();
      mapped_fd = qc->dmabuf_fd();
    } else {
      EXPECT_EQ(qc->data(), mapped) << "the mapping of a block must be stable";
      EXPECT_EQ(qc->dmabuf_fd(), mapped_fd);
    }
    EXPECT_EQ(qc->block_id(), frame.block_id());
  }
  EXPECT_EQ(cache.misses(), misses + 1) << "one broker round trip per block";
  EXPECT_EQ(cache.hits(), hits + 4);
}

TEST_F(ReleaseProtocolTest, BlockMappingDescribesTheBufferStorage)
{
  rosidl::Buffer<uint8_t> published = qc_buffer_backend::allocate_buffer(kSize);
  auto mapping = qc_buffer_backend::get_block_mapping(published);
  ASSERT_TRUE(mapping.has_value());
  EXPECT_EQ(mapping->base, qc_buffer_backend::get_data_ptr(published));
  EXPECT_EQ(mapping->fd, qc_buffer_backend::get_dmabuf_fd(published));
  EXPECT_GE(mapping->bytes, kSize);
  rosidl::Buffer<uint8_t> cpu;
  EXPECT_FALSE(qc_buffer_backend::get_block_mapping(cpu).has_value());
}

TEST_F(ReleaseProtocolTest, UnmapListenersSeeEveryReleasedMapping)
{
  std::set<const void *> released;
  const uint64_t id = qc_buffer_backend::add_unmap_listener(
    [&released](const void * base) {released.insert(base);});
  auto & cache = ImportCache::instance();
  const void * owned = nullptr;
  const void * imported = nullptr;
  {
    QcBuffer frame(kSize);
    owned = frame.data();
    auto taken = cache.take(offer(frame));
    ASSERT_EQ(taken.status, ImportCache::Status::kOk);
    imported = taken.impl->get_qc_buffer()->data();
    ASSERT_NE(imported, owned) << "the reader maps the block on its own";
  }
  EXPECT_TRUE(released.empty()) << "a block back in the pool or the cache is still mapped";

  cache.clear();
  EXPECT_EQ(released.count(imported), 1u) << "evicted import not announced";
  QcBufferPool::instance().clear();
  EXPECT_EQ(released.count(owned), 1u) << "freed pooled block not announced";

  qc_buffer_backend::remove_unmap_listener(id);
  released.clear();
  {
    QcBuffer frame(kSize);
  }
  QcBufferPool::instance().clear();
  EXPECT_TRUE(released.empty()) << "a removed listener was called";
}

TEST_F(ReleaseProtocolTest, IdentityIsStableAcrossPublicationsOfABlock)
{
  std::optional<qc_buffer_backend::BlockIdentity> first;
  for (int i = 0; i < 3; ++i) {
    rosidl::Buffer<uint8_t> published = qc_buffer_backend::allocate_buffer(kSize);
    auto id = qc_buffer_backend::get_block_identity(published);
    ASSERT_TRUE(id.has_value());
    if (!first) {
      first = id;
    }
    EXPECT_EQ(id->pool_instance_id, first->pool_instance_id);
    EXPECT_EQ(id->block_id, first->block_id);
  }
  rosidl::Buffer<uint8_t> cpu;
  EXPECT_FALSE(qc_buffer_backend::get_block_identity(cpu).has_value());
}

// Issue ros2/rosidl_buffer_backends#40 for this backend: a reader that receives a
// publication after its block was recycled must not read the new contents.
TEST_F(ReleaseProtocolTest, LateReaderOfARecycledBlockSeesItAsStale)
{
  auto & cache = ImportCache::instance();
  BlockImportRequest old_request;
  uint8_t * first_ptr = nullptr;
  {
    QcBuffer a(kSize);
    first_ptr = a.data();
    std::memset(a.data(), 0xAA, kSize);
    old_request = offer(a);
  }
  QcBuffer b(kSize);
  ASSERT_EQ(b.data(), first_ptr) << "test needs the block to be recycled";
  std::memset(b.data(), 0xBB, kSize);
  const BlockImportRequest new_request = offer(b);

  const uint64_t stale = cache.stale();
  auto late = cache.take(old_request);
  EXPECT_EQ(late.status, ImportCache::Status::kStale);
  EXPECT_EQ(late.impl, nullptr);
  EXPECT_EQ(cache.stale(), stale + 1);

  auto current = cache.take(new_request);
  ASSERT_EQ(current.status, ImportCache::Status::kOk);
  EXPECT_EQ(current.impl->get_qc_buffer()->data()[0], 0xBB);
  // The stale attempt was cached as a mapping, so the late reader from before
  // the recycle also hits the stale path via the cache:
  auto late_again = cache.take(old_request);
  EXPECT_EQ(late_again.status, ImportCache::Status::kStale);
}

TEST_F(ReleaseProtocolTest, UnofferedPublicationIsReusedImmediately)
{
  QcBufferPool::instance().set_retire_grace(milliseconds(60000), milliseconds(60000));
  uint8_t * first_ptr = nullptr;
  {
    QcBuffer a(kSize);  // never offered: no reader can reference it
    first_ptr = a.data();
  }
  QcBuffer b(kSize);
  EXPECT_EQ(b.data(), first_ptr);
}

TEST_F(ReleaseProtocolTest, OfferedPublicationIsKeptForItsGracePeriod)
{
  QcBufferPool::instance().set_retire_grace(milliseconds(0), milliseconds(300));
  uint8_t * first_ptr = nullptr;
  BlockImportRequest request;
  {
    QcBuffer a(kSize);
    first_ptr = a.data();
    request = offer(a);
  }
  {
    QcBuffer b(kSize);
    EXPECT_NE(b.data(), first_ptr) << "a reader that has not taken it yet would miss it";
  }
  std::this_thread::sleep_for(milliseconds(350));
  QcBuffer c(kSize);
  EXPECT_EQ(c.data(), first_ptr);
  EXPECT_EQ(ImportCache::instance().take(request).status, ImportCache::Status::kStale);
}

TEST_F(ReleaseProtocolTest, TakenPublicationUsesTheShorterGrace)
{
  QcBufferPool::instance().set_retire_grace(milliseconds(200), milliseconds(60000));
  uint8_t * first_ptr = nullptr;
  {
    QcBuffer a(kSize);
    first_ptr = a.data();
    auto taken = ImportCache::instance().take(offer(a));
    ASSERT_EQ(taken.status, ImportCache::Status::kOk);
  }
  {
    QcBuffer b(kSize);
    EXPECT_NE(b.data(), first_ptr) << "other readers may still take it";
  }
  std::this_thread::sleep_for(milliseconds(250));
  QcBuffer c(kSize);
  EXPECT_EQ(c.data(), first_ptr);
}

TEST_F(ReleaseProtocolTest, ReaderInAnotherProcessHoldsAndReleases)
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
    std::memset(a.data(), 0x5A, kSize);
    const BlockImportRequest request = offer(a);
    child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
      auto taken = ImportCache::instance().take(request);
      char state = taken.status == ImportCache::Status::kOk &&
        taken.impl->get_qc_buffer()->data()[0] == 0x5A ? 't' : 'e';
      (void)!::write(to_parent[1], &state, 1);
      char cmd = 0;
      (void)!::read(to_child[0], &cmd, 1);  // 'r': release
      taken.impl.reset();
      state = 'r';
      (void)!::write(to_parent[1], &state, 1);
      (void)!::read(to_child[0], &cmd, 1);  // 'x': exit (mapping cached until then)
      _exit(0);
    }
    char state = 0;
    ASSERT_EQ(::read(to_parent[0], &state, 1), 1);
    ASSERT_EQ(state, 't');
  }
  {
    QcBuffer b(kSize);
    EXPECT_NE(b.data(), first_ptr) << "recycled a block referenced by another process";
  }
  char cmd = 'r';
  ASSERT_EQ(::write(to_child[1], &cmd, 1), 1);
  char state = 0;
  ASSERT_EQ(::read(to_parent[0], &state, 1), 1);
  ASSERT_EQ(state, 'r');
  {
    // The child still has the block cached (fd + mapping) but no reference.
    QcBuffer c(kSize);
    EXPECT_EQ(c.data(), first_ptr);
  }
  cmd = 'x';
  ASSERT_EQ(::write(to_child[1], &cmd, 1), 1);
  int status = 0;
  ASSERT_EQ(::waitpid(child, &status, 0), child);
  for (int fd : {to_child[0], to_child[1], to_parent[0], to_parent[1]}) {
    ::close(fd);
  }
}

TEST_F(ReleaseProtocolTest, BlockOfAReaderThatDiedHoldingItIsRecovered)
{
  auto & pool = QcBufferPool::instance();
  int to_parent[2];
  ASSERT_EQ(::pipe(to_parent), 0);
  uint8_t * first_ptr = nullptr;
  {
    QcBuffer a(kSize);
    first_ptr = a.data();
    const BlockImportRequest request = offer(a);
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
      auto taken = ImportCache::instance().take(request);
      char state = taken.status == ImportCache::Status::kOk ? 't' : 'e';
      (void)!::write(to_parent[1], &state, 1);
      _exit(0);  // dies holding its reference: the decrement never happens
    }
    char state = 0;
    ASSERT_EQ(::read(to_parent[0], &state, 1), 1);
    ASSERT_EQ(state, 't');
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, 0), child);
  }
  const uint64_t reclaimed = pool.reclaimed_count();
  QcBuffer b(kSize);
  EXPECT_EQ(b.data(), first_ptr) << "block leaked by a dead reader was not recovered";
  EXPECT_EQ(pool.reclaimed_count(), reclaimed + 1);
  ::close(to_parent[0]);
  ::close(to_parent[1]);
}

TEST_F(ReleaseProtocolTest, ForkedChildDoesNotShareThePoolOfItsParent)
{
  auto & pool = QcBufferPool::instance();
  QcBuffer parent_block(kSize);  // make sure the parent's slot table exists
  ASSERT_NE(pool.slots(), nullptr);
  const uint64_t parent_instance = pool.instance_id();
  int to_parent[2];
  ASSERT_EQ(::pipe(to_parent), 0);
  const pid_t child = ::fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    auto & child_pool = QcBufferPool::instance();
    const char ok = child_pool.instance_id() != parent_instance &&
      child_pool.slots() == nullptr && child_pool.pooled_bytes() == 0 ? 'y' : 'n';
    (void)!::write(to_parent[1], &ok, 1);
    _exit(0);
  }
  char ok = 0;
  ASSERT_EQ(::read(to_parent[0], &ok, 1), 1);
  EXPECT_EQ(ok, 'y') << "a forked child must start with its own pool instance";
  int status = 0;
  ASSERT_EQ(::waitpid(child, &status, 0), child);
  EXPECT_EQ(pool.instance_id(), parent_instance);
  ::close(to_parent[0]);
  ::close(to_parent[1]);
}

// A reader process takes every publication through the broker and its import
// cache, holds it for a random time and checks that the publisher never rewrote
// it meanwhile. The publisher releases each frame as soon as the reader took it
// and immediately publishes the next one into a recycled block when it can.
TEST_F(ReleaseProtocolTest, NeverRewritesAPublicationAReaderStillHolds)
{
  auto & pool = QcBufferPool::instance();
  constexpr int kFrames = 300;
  constexpr size_t kFrameSize = 256 * 1024;
  int requests[2];
  int acks[2];
  int results[2];
  ASSERT_EQ(::pipe(requests), 0);
  ASSERT_EQ(::pipe(acks), 0);
  ASSERT_EQ(::pipe(results), 0);
  const std::string socket_path = FdBroker::instance().socket_path();

  const pid_t child = ::fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    auto & cache = ImportCache::instance();
    int corrupted = 0;
    int not_taken = 0;
    unsigned seed = 4321;
    std::unique_ptr<qc_buffer_backend::QcBufferImpl<uint8_t>> held;
    int held_frame = -1;
    for (int i = 0; i < kFrames; ++i) {
      WireRequest wire{};
      if (::read(requests[0], &wire, sizeof(wire)) != static_cast<ssize_t>(sizeof(wire))) {
        break;
      }
      BlockImportRequest request;
      request.socket_path = socket_path;
      request.pool_instance_id = wire.pool_instance_id;
      request.block_id = wire.block_id;
      request.slot_index = wire.slot_index;
      request.uid = wire.uid;
      request.dmabuf_size = wire.dmabuf_size;
      request.element_count = wire.dmabuf_size;
      auto taken = cache.take(request);
      const char ack = 'a';
      (void)!::write(acks[1], &ack, 1);
      if (taken.status != ImportCache::Status::kOk) {
        ++not_taken;
        continue;
      }
      // Keep the previous frame a little longer too, so two frames overlap.
      if (held) {
        const uint8_t * p = held->get_qc_buffer()->data();
        const uint8_t expected = static_cast<uint8_t>(held_frame & 0xff);
        for (size_t k = 0; k < kFrameSize; k += 4093) {
          if (p[k] != expected) {
            ++corrupted;
            break;
          }
        }
      }
      std::this_thread::sleep_for(std::chrono::microseconds(rand_r(&seed) % 2000));
      const uint8_t * p = taken.impl->get_qc_buffer()->data();
      const uint8_t expected = static_cast<uint8_t>(wire.frame & 0xff);
      for (size_t k = 0; k < kFrameSize; k += 4093) {
        if (p[k] != expected) {
          ++corrupted;
          break;
        }
      }
      if (p[kFrameSize - 1] != expected) {
        ++corrupted;
      }
      held = std::move(taken.impl);
      held_frame = wire.frame;
    }
    held.reset();
    int out[3] = {corrupted, not_taken, static_cast<int>(cache.hits())};
    (void)!::write(results[1], out, sizeof(out));
    _exit(0);
  }

  const uint64_t reuses = pool.reuse_count();
  for (int i = 0; i < kFrames; ++i) {
    QcBuffer frame(kFrameSize);
    std::memset(frame.data(), i & 0xff, kFrameSize);
    const BlockImportRequest request = offer(frame);
    WireRequest wire{request.pool_instance_id, request.block_id, request.slot_index,
      request.uid, request.dmabuf_size, i};
    ASSERT_EQ(::write(requests[1], &wire, sizeof(wire)), static_cast<ssize_t>(sizeof(wire)));
    char ack = 0;
    ASSERT_EQ(::read(acks[0], &ack, 1), 1);
  }  // each frame is released while the reader may still hold it

  int out[3] = {-1, -1, -1};
  ASSERT_EQ(::read(results[0], out, sizeof(out)), static_cast<ssize_t>(sizeof(out)));
  int status = 0;
  ASSERT_EQ(::waitpid(child, &status, 0), child);
  EXPECT_EQ(out[0], 0) << "reader observed a rewritten publication";
  EXPECT_EQ(out[1], 0) << "reader could not take a publication";
  EXPECT_GT(out[2], 0) << "the reader's import cache was not exercised";
  EXPECT_GT(pool.reuse_count(), reuses) << "the pool was not exercised";
  for (int fd : {requests[0], requests[1], acks[0], acks[1], results[0], results[1]}) {
    ::close(fd);
  }
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
