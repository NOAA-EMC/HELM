// test_staging_pool.cpp
//
// Unit tests for `amio::detail::StagingPool` covering the buffer pool
// contract: lazy slot storage, best-fit acquisition, grow-to-required,
// auto-grow slot count, condition-variable backpressure timeout
// (Bounded mode / at the hard ceiling), release, and ref-counting.
//
// Because the StagingPool is private to the AMIO_Core build (its
// header lives under `src/staging/`), this test target compiles
// `staging_pool.cpp` directly into the test binary.
//
// Test scope:
//
//   * Construction allocates the correct number of buffers with
//     the specified capacity (R1.3, R1.5).
//   * acquire returns a buffer with capacity >= requested bytes
//     and sets ref_count=1, seq incremented (R2.2, R2.9).
//   * Best-fit-or-larger selection: smallest sufficient buffer is
//     chosen from the free list.
//   * release decrements ref_count; when it reaches 0 the buffer
//     returns to the free list (R3.10, R5.6, R5.9).
//   * add_ref increments ref_count; release only returns buffer
//     when ref_count drops to 0.
//   * In the default Grow mode an exhausted pool appends a new slot
//     (up to max_buffer_count) instead of failing, so a host model
//     cannot crash on an under-provisioned buffer_count.
//   * In Bounded mode (and at the Grow ceiling), acquire blocks and
//     returns nullptr after the configured timeout (R2.6 backpressure).
//   * When a buffer is released while another thread is waiting,
//     the waiting thread wakes and acquires it (Bounded pool).
//   * Generation counter (seq) increments on each acquire.
//   * max_idle_bytes bounds the storage kept on free buffers: release
//     frees free buffers' storage, largest first, down to the bound;
//     0 leaves nothing committed once every buffer is released; the
//     default keeps everything; buffers in use are never touched.

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#include "staging/staging_pool.hpp"

namespace {

using amio::detail::StagingBuffer;
using amio::detail::StagingPool;
using amio::detail::StagingPoolOptions;

struct TestResult {
    int passed = 0;
    int failed = 0;
};

TestResult g_result{};

void report_failure(const char *expr, const char *file, int line, const std::string &context) {
    std::fprintf(stderr, "FAIL %s:%d: %s   (%s)\n", file, line, expr, context.c_str());
    ++g_result.failed;
}

#define EXPECT_TRUE(cond, ctx)                                \
    do {                                                      \
        if (!(cond)) {                                        \
            report_failure(#cond, __FILE__, __LINE__, (ctx)); \
        } else {                                              \
            ++g_result.passed;                                \
        }                                                     \
    } while (0)

// ---- Test: construction allocates correct buffers ----

void test_construction_allocates_buffers() {
    constexpr std::size_t count = 8;
    constexpr std::size_t capacity = 1024;
    constexpr std::int64_t timeout = 100;

    StagingPool pool(count, capacity, timeout);

    EXPECT_TRUE(pool.total_buffer_count() == count, "total_buffer_count mismatch");
    EXPECT_TRUE(pool.free_buffer_count() == count, "all buffers should be free after construction");
    EXPECT_TRUE(pool.buffer_capacity() == capacity, "buffer_capacity mismatch");
    EXPECT_TRUE(pool.timeout_ms() == timeout, "timeout_ms mismatch");
}

// ---- Test: acquire returns valid buffer ----

void test_acquire_returns_valid_buffer() {
    StagingPool pool(4, 2048, 100);

    StagingBuffer *buf = pool.acquire(512);
    EXPECT_TRUE(buf != nullptr, "acquire returned nullptr for available pool");
    EXPECT_TRUE(buf->capacity_bytes >= 512, "acquired buffer capacity < requested");
    EXPECT_TRUE(buf->capacity_bytes == 2048, "acquired buffer should have pool's capacity");
    EXPECT_TRUE(buf->ref_count == 1, "acquired buffer ref_count should be 1");
    EXPECT_TRUE(buf->seq == 1, "first acquire should set seq to 1");
    EXPECT_TRUE(buf->data != nullptr, "acquired buffer data pointer is null");
    EXPECT_TRUE(pool.free_buffer_count() == 3, "free count should decrease by 1 after acquire");

    pool.release(buf);
}

// ---- Test: acquire all buffers exhausts pool (Bounded mode) ----

void test_acquire_all_buffers_exhausts_pool() {
    constexpr std::size_t count = 3;
    StagingPool pool(count, 512, 50, count, StagingPool::GrowMode::Bounded);

    StagingBuffer *bufs[3];
    for (std::size_t i = 0; i < count; ++i) {
        bufs[i] = pool.acquire(256);
        EXPECT_TRUE(bufs[i] != nullptr, "acquire failed before pool exhaustion");
    }

    EXPECT_TRUE(pool.free_buffer_count() == 0, "free count should be 0 after acquiring all");

    // Release all.
    for (std::size_t i = 0; i < count; ++i) {
        pool.release(bufs[i]);
    }

    EXPECT_TRUE(pool.free_buffer_count() == count, "free count should be restored after releasing all");
}

// ---- Test: backpressure timeout returns nullptr (Bounded mode) ----

void test_backpressure_timeout_returns_nullptr() {
    // Bounded pool with 1 buffer and a short timeout: the historical
    // hard-limit contract, preserved for callers that opt out of auto-grow.
    StagingPool pool(1, 1024, 10, 1, StagingPool::GrowMode::Bounded);  // 10ms timeout

    StagingBuffer *buf = pool.acquire(512);
    EXPECT_TRUE(buf != nullptr, "first acquire should succeed");

    auto start = std::chrono::steady_clock::now();
    StagingBuffer *timeout_buf = pool.acquire(512);
    auto elapsed = std::chrono::steady_clock::now() - start;

    EXPECT_TRUE(timeout_buf == nullptr, "acquire should return nullptr on timeout");

    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
    EXPECT_TRUE(elapsed_ms >= 9,  // allow 1ms jitter
                "timeout should wait at least ~10ms, got " + std::to_string(elapsed_ms) + "ms");

    pool.release(buf);
}

// ---- Test: release wakes waiting thread ----

void test_release_wakes_waiting_thread() {
    // Bounded: with auto-grow the waiter would simply get a new slot and
    // this test would not exercise the condition-variable wake path.
    StagingPool pool(1, 1024, 5000, 1, StagingPool::GrowMode::Bounded);  // 5s timeout (long)

    StagingBuffer *buf = pool.acquire(512);
    EXPECT_TRUE(buf != nullptr, "first acquire should succeed");

    std::atomic<bool> acquired{false};
    std::atomic<bool> started{false};

    // Spawn a thread that will block on acquire.
    std::thread waiter([&]() {
        started.store(true, std::memory_order_release);
        StagingBuffer *b = pool.acquire(256);
        if (b != nullptr) {
            acquired.store(true, std::memory_order_release);
            pool.release(b);
        }
    });

    // Wait for the waiter thread to start.
    while (!started.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // Give it a moment to actually block on the CV.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    // Release the buffer -- this should wake the waiter.
    pool.release(buf);

    waiter.join();

    EXPECT_TRUE(acquired.load(std::memory_order_acquire), "waiter should have acquired buffer after release");
}

// ---- Test: ref_count and add_ref ----

void test_ref_count_and_add_ref() {
    StagingPool pool(2, 512, 100);

    StagingBuffer *buf = pool.acquire(256);
    EXPECT_TRUE(buf != nullptr, "acquire should succeed");
    EXPECT_TRUE(buf->ref_count == 1, "initial ref_count should be 1");

    // Add a reference (simulating multi-view sharing).
    pool.add_ref(buf);
    EXPECT_TRUE(buf->ref_count == 2, "ref_count should be 2 after add_ref");

    // First release: ref_count drops to 1, buffer stays in-use.
    pool.release(buf);
    EXPECT_TRUE(buf->ref_count == 1, "ref_count should be 1 after first release");
    EXPECT_TRUE(pool.free_buffer_count() == 1, "buffer should NOT be on free list with ref_count=1");

    // Second release: ref_count drops to 0, buffer returns to pool.
    pool.release(buf);
    EXPECT_TRUE(pool.free_buffer_count() == 2, "buffer should be on free list after final release");
}

// ---- Test: generation counter increments on each acquire ----

void test_generation_counter_increments() {
    StagingPool pool(1, 1024, 100);

    StagingBuffer *buf = pool.acquire(512);
    EXPECT_TRUE(buf != nullptr, "first acquire");
    EXPECT_TRUE(buf->seq == 1, "seq should be 1 on first acquire");

    pool.release(buf);

    buf = pool.acquire(512);
    EXPECT_TRUE(buf != nullptr, "second acquire");
    EXPECT_TRUE(buf->seq == 2, "seq should be 2 on second acquire");

    pool.release(buf);

    buf = pool.acquire(512);
    EXPECT_TRUE(buf != nullptr, "third acquire");
    EXPECT_TRUE(buf->seq == 3, "seq should be 3 on third acquire");

    pool.release(buf);
}

// ---- Test: buffer data is writable ----

void test_buffer_data_is_writable() {
    StagingPool pool(2, 256, 100);

    StagingBuffer *buf = pool.acquire(128);
    EXPECT_TRUE(buf != nullptr, "acquire should succeed");

    // Write to the buffer (simulating a snapshot copy).
    std::memset(buf->data, 0xAB, 128);
    buf->used_bytes = 128;

    // Verify the write.
    EXPECT_TRUE(static_cast<unsigned char>(buf->data[0]) == 0xAB, "buffer data should be writable and readable");
    EXPECT_TRUE(static_cast<unsigned char>(buf->data[127]) == 0xAB, "buffer data end should be writable");
    EXPECT_TRUE(buf->used_bytes == 128, "used_bytes should reflect the payload size");

    pool.release(buf);
}

// ---- Test: acquire with required_bytes > nominal capacity grows --------
//
// Grow-to-required: a pool provisioned with a small nominal capacity still
// serves an oversized slab by expanding a free buffer's storage to the
// requested size, rather than returning AMIO_ERR_STAGING_BACKPRESSURE.  This
// is what lets CECE lower the read-pool default capacity without risking a
// failure on an unexpectedly large record.

void test_acquire_oversized_request_grows() {
    // All buffers nominally 512 bytes; requesting 1024 should grow one and
    // succeed (not time out).
    StagingPool pool(2, 512, 10);  // 10ms timeout

    StagingBuffer *buf = pool.acquire(1024);
    EXPECT_TRUE(buf != nullptr, "acquire for oversized request should grow and succeed");
    EXPECT_TRUE(buf->capacity_bytes >= 1024, "grown buffer capacity < requested");
    EXPECT_TRUE(buf->data != nullptr, "grown buffer data pointer is null");
    EXPECT_TRUE(pool.committed_bytes() >= 1024, "committed_bytes should reflect the grown buffer");

    pool.release(buf);
    // The grown capacity persists after release (no shrink).
    EXPECT_TRUE(pool.committed_bytes() >= 1024, "grown buffer should retain capacity after release");
}

// ---- Test: oversized request still backpressures at the hard ceiling ----

void test_acquire_oversized_backpressures_when_exhausted() {
    // Bounded pool: no free buffer and no growth allowed, so even a
    // growable request must time out.
    StagingPool pool(1, 512, 10, 1, StagingPool::GrowMode::Bounded);  // one buffer, 10ms timeout

    StagingBuffer *held = pool.acquire(256);
    EXPECT_TRUE(held != nullptr, "first acquire should succeed");

    StagingBuffer *buf = pool.acquire(4096);
    EXPECT_TRUE(buf == nullptr, "oversized acquire with no free buffer should return nullptr");

    pool.release(held);
}

// ---- Test: exhausted pool auto-grows a new slot instead of failing ----
//
// This is the "it should always work" property: buffer_count is a
// provisioning hint, not a limit a host model can crash on.  When every
// slot is busy and the ceiling has not been reached, acquire appends a
// fresh slot (committed lazily at the requested size) and succeeds
// immediately rather than waiting out the staging timeout.

void test_exhausted_pool_auto_grows_slot() {
    constexpr std::size_t count = 2;
    constexpr std::size_t ceiling = 6;
    StagingPool pool(count, 512, 10, ceiling);  // 10ms timeout: a failure would be fast

    EXPECT_TRUE(pool.total_buffer_count() == count, "initial slots == buffer_count");
    EXPECT_TRUE(pool.max_buffer_count() == ceiling, "max_buffer_count reported");
    EXPECT_TRUE(pool.initial_buffer_count() == count, "initial_buffer_count reported");

    StagingBuffer *b1 = pool.acquire(256);
    StagingBuffer *b2 = pool.acquire(256);
    EXPECT_TRUE(b1 != nullptr && b2 != nullptr, "within-count acquires should succeed");
    EXPECT_TRUE(pool.free_buffer_count() == 0, "pool exhausted after count acquires");

    // The contract under test: an exhausted pool must NOT fail.
    auto start = std::chrono::steady_clock::now();
    StagingBuffer *b3 = pool.acquire(256);
    auto elapsed = std::chrono::steady_clock::now() - start;

    EXPECT_TRUE(b3 != nullptr, "exhausted pool should auto-grow a slot, not return nullptr");
    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
    EXPECT_TRUE(elapsed_ms < 10, "auto-grow must not wait out the staging timeout, got " + std::to_string(elapsed_ms) + "ms");

    EXPECT_TRUE(pool.total_buffer_count() == count + 1, "a slot was appended");
    EXPECT_TRUE(pool.allocated_buffer_count() == count + 1, "the new slot committed its storage");

    // Grown slots are independent buffers with distinct storage.
    EXPECT_TRUE(b3->data != nullptr, "grown slot has data");
    EXPECT_TRUE(b3->data != b1->data && b3->data != b2->data, "grown slot must not alias an in-use buffer");
    EXPECT_TRUE(b3->capacity_bytes >= 256, "grown slot sized to the request");

    // Held pointers stay valid after growth (vectors are reserved to the
    // ceiling), so release by pointer arithmetic still works.
    pool.release(b1);
    pool.release(b2);
    pool.release(b3);
    EXPECT_TRUE(pool.free_buffer_count() == count + 1, "all slots returned after growth");
}

// ---- Test: auto-grow honours the hard ceiling ----
//
// At max_buffer_count the pool stops growing and the original
// backpressure contract returns: the request blocks and then yields
// nullptr, which now signals genuine saturation (stuck IO / leaked
// views) rather than a sizing mistake.

void test_auto_grow_stops_at_ceiling() {
    constexpr std::size_t count = 1;
    constexpr std::size_t ceiling = 2;
    StagingPool pool(count, 512, 10, ceiling);  // 10ms timeout

    StagingBuffer *b1 = pool.acquire(256);
    EXPECT_TRUE(b1 != nullptr, "first acquire should succeed");

    StagingBuffer *b2 = pool.acquire(256);
    EXPECT_TRUE(b2 != nullptr, "second acquire should auto-grow");
    EXPECT_TRUE(pool.total_buffer_count() == ceiling, "grown to the ceiling");

    // Ceiling reached: backpressure is preserved.
    StagingBuffer *b3 = pool.acquire(256);
    EXPECT_TRUE(b3 == nullptr, "acquire at the ceiling should return nullptr (backpressure)");
    EXPECT_TRUE(pool.total_buffer_count() == ceiling, "no slots appended past the ceiling");

    pool.release(b1);
    pool.release(b2);

    // Once a slot frees up, service resumes without further growth.
    StagingBuffer *b4 = pool.acquire(256);
    EXPECT_TRUE(b4 != nullptr, "acquire should succeed again after a release");
    EXPECT_TRUE(pool.total_buffer_count() == ceiling, "total count unchanged after release + acquire");
    pool.release(b4);
}

// ---- Test: auto-grown slot keeps earlier buffers' pointers valid ----
//
// Guards the reserve()-to-ceiling invariant: release() recovers a slot's
// index from its pointer, so a reallocation during growth would corrupt
// the free list.  Interleave acquires, a growth event, and releases.

void test_growth_preserves_outstanding_pointers() {
    StagingPool pool(1, 256, 50, 8);

    StagingBuffer *held[6];
    held[0] = pool.acquire(64);
    EXPECT_TRUE(held[0] != nullptr, "acquire 0");

    for (int i = 1; i < 6; ++i) {
        held[i] = pool.acquire(64);
        EXPECT_TRUE(held[i] != nullptr, "acquire should succeed via auto-grow");
    }

    EXPECT_TRUE(pool.total_buffer_count() == 6, "five slots auto-grown");
    EXPECT_TRUE(pool.free_buffer_count() == 0, "all slots in use");

    // Release in a scrambled order; each must find its own slot.
    pool.release(held[3]);
    pool.release(held[0]);
    pool.release(held[5]);
    EXPECT_TRUE(pool.free_buffer_count() == 3, "three slots returned");

    // Re-acquire must reuse the freed slots, not grow further.
    StagingBuffer *again = pool.acquire(64);
    EXPECT_TRUE(again != nullptr, "re-acquire after release");
    EXPECT_TRUE(pool.total_buffer_count() == 6, "reuse must not grow the pool");
    pool.release(again);

    pool.release(held[1]);
    pool.release(held[2]);
    pool.release(held[4]);
    EXPECT_TRUE(pool.free_buffer_count() == 6, "all slots free at the end");
}

// ---- Test: lazy allocation commits nothing until first acquire -----------

void test_lazy_allocation_commits_on_demand() {
    // A pool with a large count and capacity must not reserve count*capacity
    // bytes up front; that eager reservation is the OOM this change removes.
    constexpr std::size_t count = 8;
    constexpr std::size_t capacity = 1024 * 1024;  // 1 MiB nominal
    StagingPool pool(count, capacity, 100);

    EXPECT_TRUE(pool.committed_bytes() == 0, "construction must not commit any byte storage");
    EXPECT_TRUE(pool.allocated_buffer_count() == 0, "construction must allocate no buffer storage");
    EXPECT_TRUE(pool.free_buffer_count() == count, "all slots should be free after construction");

    StagingBuffer *b1 = pool.acquire(512);
    EXPECT_TRUE(b1 != nullptr, "first acquire should succeed");
    EXPECT_TRUE(pool.allocated_buffer_count() == 1, "exactly one buffer committed after one acquire");
    EXPECT_TRUE(pool.committed_bytes() == capacity, "a within-nominal acquire commits the nominal capacity");

    // A second small acquire commits a second buffer.
    StagingBuffer *b2 = pool.acquire(512);
    EXPECT_TRUE(b2 != nullptr, "second acquire should succeed");
    EXPECT_TRUE(pool.allocated_buffer_count() == 2, "two buffers committed after two acquires");

    pool.release(b1);
    pool.release(b2);
    // Released buffers keep their committed storage (they stay in the pool).
    EXPECT_TRUE(pool.allocated_buffer_count() == 2, "released buffers retain committed storage");
    EXPECT_TRUE(pool.free_buffer_count() == count, "all slots free again after release");
}

// ---- Test: concurrent acquire and release ----

void test_concurrent_acquire_release() {
    constexpr std::size_t count = 4;
    StagingPool pool(count, 1024, 2000);

    constexpr int kThreads = 4;
    constexpr int kIterations = 200;

    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (int tid = 0; tid < kThreads; ++tid) {
        workers.emplace_back([&]() {
            for (int i = 0; i < kIterations; ++i) {
                StagingBuffer *buf = pool.acquire(256);
                if (buf == nullptr) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (buf->ref_count != 1) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                // Simulate brief work.
                buf->used_bytes = 256;
                std::this_thread::yield();
                pool.release(buf);
            }
        });
    }

    for (auto &w : workers) {
        w.join();
    }

    EXPECT_TRUE(failures.load(std::memory_order_relaxed) == 0, "concurrent acquire/release had " + std::to_string(failures.load()) + " failures");
    EXPECT_TRUE(pool.free_buffer_count() == count, "all buffers should be free after concurrent test");
}

void test_retained_byte_ceiling_bounds_and_reclaims_free_capacity() {
    StagingPool pool(2, 512, 10, 2, StagingPool::GrowMode::Grow, 768);
    StagingBuffer *active = pool.acquire(512);
    EXPECT_TRUE(active != nullptr, "first buffer fits retained byte budget");
    EXPECT_TRUE(pool.acquire(512) == nullptr, "active capacity prevents exceeding aggregate retained-byte ceiling");
    EXPECT_TRUE(pool.committed_bytes() == 512, "failed admission does not commit over-budget capacity");
    pool.release(active);

    StagingBuffer *grown = pool.acquire(768);
    EXPECT_TRUE(grown != nullptr, "free cached capacity can be reclaimed for a larger bounded buffer");
    EXPECT_TRUE(pool.committed_bytes() == 768, "retained capacity remains at or below configured ceiling");
    EXPECT_TRUE(pool.acquire(769) == nullptr, "a request larger than the entire budget is rejected");
    pool.release(grown);
}

// ---- Tests: the constructor refuses arguments outside its ranges in every build type ----

template <typename Construct>
bool throws_invalid_argument(Construct &&construct) {
    try {
        construct();
    } catch (const std::invalid_argument &) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

void test_constructor_refuses_out_of_range_arguments() {
    EXPECT_TRUE(throws_invalid_argument([] { StagingPool pool(0, 1024, 100); }), "a buffer_count of 0 is refused");
    EXPECT_TRUE(throws_invalid_argument([] { StagingPool pool(StagingPool::kMaxBufferCount + 1, 1024, 100); }),
                "a buffer_count above the hard limit is refused");
    EXPECT_TRUE(throws_invalid_argument([] { StagingPool pool(2, 0, 100); }), "a buffer_capacity of 0 is refused");
    EXPECT_TRUE(throws_invalid_argument([] { StagingPool pool(2, StagingPool::kMaxBufferCapacity + 1, 100); }),
                "a buffer_capacity above 1 GiB is refused");
    EXPECT_TRUE(throws_invalid_argument([] { StagingPool pool(2, 1024, 0); }), "a timeout of 0 ms is refused");
    EXPECT_TRUE(throws_invalid_argument([] { StagingPool pool(2, 1024, StagingPool::kMaxTimeoutMs + 1); }), "a timeout above the limit is refused");
    EXPECT_TRUE(throws_invalid_argument([] { StagingPool pool(4, 1024, 100, 2); }), "a slot ceiling below buffer_count is refused");
    EXPECT_TRUE(throws_invalid_argument([] { StagingPool pool(4, 1024, 100, StagingPool::kMaxBufferCount + 1); }),
                "a slot ceiling above the hard limit is refused");
    EXPECT_TRUE(throws_invalid_argument([] { StagingPool pool(2, 1024, 100, 8, StagingPool::GrowMode::Grow, 512); }),
                "a retained-byte ceiling below one nominal buffer is refused");

    // The limits themselves are accepted (nothing is committed at construction).
    StagingPool at_limits(StagingPool::kMaxBufferCount, StagingPool::kMaxBufferCapacity, StagingPool::kMaxTimeoutMs);
    EXPECT_TRUE(at_limits.total_buffer_count() == StagingPool::kMaxBufferCount, "the largest buffer_count is accepted");
    EXPECT_TRUE(at_limits.committed_bytes() == 0, "and commits no storage");
}

// ---- Tests: StagingPoolOptions names every setting ----

void test_options_defaults_match_the_short_constructor() {
    StagingPool by_position(2, 1024);
    StagingPool by_name(StagingPoolOptions{.buffer_count = 2, .buffer_capacity = 1024});
    EXPECT_TRUE(by_name.total_buffer_count() == by_position.total_buffer_count(), "same slot count");
    EXPECT_TRUE(by_name.buffer_capacity() == by_position.buffer_capacity(), "same nominal capacity");
    EXPECT_TRUE(by_name.timeout_ms() == StagingPool::kDefaultTimeoutMs && by_position.timeout_ms() == StagingPool::kDefaultTimeoutMs,
                "the default timeout");
    EXPECT_TRUE(by_name.max_buffer_count() == StagingPool::kMaxBufferCount && by_position.max_buffer_count() == StagingPool::kMaxBufferCount,
                "the default slot ceiling");
    EXPECT_TRUE(by_name.max_retained_bytes() == by_position.max_retained_bytes(), "no retained-byte ceiling");
    EXPECT_TRUE(by_name.max_idle_bytes() == StagingPool::kKeepAllIdleBytes && by_position.max_idle_bytes() == StagingPool::kKeepAllIdleBytes,
                "every released buffer keeps its storage");
}

void test_options_set_each_field() {
    StagingPool pool(StagingPoolOptions{.buffer_count = 2,
                                        .buffer_capacity = 512,
                                        .timeout_ms = 10,
                                        .max_buffer_count = 8,
                                        .mode = StagingPool::GrowMode::Bounded,
                                        .max_retained_bytes = 4096,
                                        .max_idle_bytes = 1024});
    EXPECT_TRUE(pool.initial_buffer_count() == 2, "buffer_count");
    EXPECT_TRUE(pool.buffer_capacity() == 512, "buffer_capacity");
    EXPECT_TRUE(pool.timeout_ms() == 10, "timeout_ms");
    EXPECT_TRUE(pool.max_buffer_count() == 2, "Bounded mode makes buffer_count the ceiling");
    EXPECT_TRUE(pool.max_retained_bytes() == 4096, "max_retained_bytes");
    EXPECT_TRUE(pool.max_idle_bytes() == 1024, "max_idle_bytes");
}

// ---- Tests: max_idle_bytes bounds the storage kept on free buffers ----

void test_idle_bound_default_keeps_released_storage() {
    StagingPool pool(2, 1024, 100);
    EXPECT_TRUE(pool.max_idle_bytes() == StagingPool::kKeepAllIdleBytes, "the default idle bound keeps everything");
    EXPECT_TRUE(pool.idle_committed_bytes() == 0, "nothing is committed, idle or not, before the first acquire");

    StagingBuffer *big = pool.acquire(8192);
    EXPECT_TRUE(big != nullptr, "an oversized acquire succeeds");
    EXPECT_TRUE(pool.idle_committed_bytes() == 0, "a held buffer is not idle");
    pool.release(big);
    EXPECT_TRUE(pool.committed_bytes() == 8192, "by default a released buffer keeps its storage");
    EXPECT_TRUE(pool.idle_committed_bytes() == 8192, "and that storage is what the pool holds idle");
}

void test_idle_bound_zero_frees_storage_on_release() {
    StagingPool pool(StagingPoolOptions{.buffer_count = 2, .buffer_capacity = 1024, .timeout_ms = 100, .max_buffer_count = 8, .max_idle_bytes = 0});
    EXPECT_TRUE(pool.max_idle_bytes() == 0, "the idle bound is the one given");

    StagingBuffer *big = pool.acquire(8192);
    EXPECT_TRUE(big != nullptr && big->data != nullptr, "an oversized acquire succeeds");
    EXPECT_TRUE(pool.committed_bytes() == 8192, "the held buffer is committed at the requested size");
    pool.release(big);

    EXPECT_TRUE(pool.committed_bytes() == 0, "with an idle bound of 0 the released buffer's storage is freed");
    EXPECT_TRUE(pool.idle_committed_bytes() == 0, "nothing is held idle");
    EXPECT_TRUE(pool.allocated_buffer_count() == 0, "no buffer has storage once all are released");
    EXPECT_TRUE(pool.free_buffer_count() == 2, "the slot itself goes back on the free list");
    EXPECT_TRUE(pool.total_buffer_count() == 2, "freeing storage does not remove slots");

    // The slot is usable again: storage is committed afresh, at the size asked for.
    StagingBuffer *again = pool.acquire(2048);
    EXPECT_TRUE(again != nullptr && again->data != nullptr, "a buffer whose storage was freed can be acquired again");
    EXPECT_TRUE(again->capacity_bytes >= 2048, "it is committed at least at the requested size");
    EXPECT_TRUE(pool.committed_bytes() == 2048, "and not at the size it had before it was freed");
    std::memset(again->data, 0x5A, 2048);
    pool.release(again);
    EXPECT_TRUE(pool.committed_bytes() == 0, "and is freed again on release");
}

void test_idle_bound_frees_largest_first_down_to_the_bound() {
    StagingPool pool(
        StagingPoolOptions{.buffer_count = 3, .buffer_capacity = 1024, .timeout_ms = 100, .max_buffer_count = 8, .max_idle_bytes = 4096});
    StagingBuffer *a = pool.acquire(4096);
    StagingBuffer *b = pool.acquire(2048);
    StagingBuffer *c = pool.acquire(1024);
    EXPECT_TRUE(a != nullptr && b != nullptr && c != nullptr, "three buffers acquired");
    EXPECT_TRUE(pool.committed_bytes() == 4096 + 2048 + 1024, "all three committed at their sizes");

    pool.release(a);
    EXPECT_TRUE(pool.idle_committed_bytes() == 4096, "idle storage exactly at the bound is kept");
    EXPECT_TRUE(pool.committed_bytes() == 4096 + 2048 + 1024, "nothing freed while within the bound");

    pool.release(b);
    // Idle would be 4096 + 2048 > 4096: the largest idle buffer (4096) is freed, leaving 2048.
    EXPECT_TRUE(pool.idle_committed_bytes() == 2048, "over the bound, the largest idle buffer is freed first");
    EXPECT_TRUE(pool.committed_bytes() == 2048 + 1024, "the freed storage is no longer committed");

    pool.release(c);
    EXPECT_TRUE(pool.idle_committed_bytes() == 2048 + 1024, "idle storage within the bound is kept");
    EXPECT_TRUE(pool.allocated_buffer_count() == 2, "two free buffers keep their storage");
    EXPECT_TRUE(pool.free_buffer_count() == 3, "all three slots are free");

    // A kept buffer is reused without a new commit.
    StagingBuffer *reused = pool.acquire(2048);
    EXPECT_TRUE(reused != nullptr && reused->capacity_bytes == 2048, "a kept idle buffer that fits is reused");
    EXPECT_TRUE(pool.committed_bytes() == 2048 + 1024, "reuse commits nothing new");
    pool.release(reused);
}

void test_idle_bound_never_touches_held_buffers() {
    StagingPool pool(StagingPoolOptions{.buffer_count = 2, .buffer_capacity = 1024, .timeout_ms = 100, .max_buffer_count = 8, .max_idle_bytes = 0});
    StagingBuffer *held = pool.acquire(4096);
    StagingBuffer *other = pool.acquire(4096);
    EXPECT_TRUE(held != nullptr && other != nullptr, "two buffers acquired");
    std::memset(held->data, 0x3C, 4096);
    std::byte *held_data = held->data;

    pool.release(other);
    EXPECT_TRUE(pool.committed_bytes() == 4096, "only the released buffer's storage is freed");
    EXPECT_TRUE(held->data == held_data && held->capacity_bytes == 4096, "the held buffer keeps its storage");
    bool intact = true;
    for (std::size_t i = 0; i < 4096; ++i) {
        if (held->data[i] != std::byte{0x3C}) intact = false;
    }
    EXPECT_TRUE(intact, "and its contents");

    // A buffer with a second reference is still held after one release.
    pool.add_ref(held);
    pool.release(held);
    EXPECT_TRUE(pool.committed_bytes() == 4096, "a buffer another view still references is not freed");
    pool.release(held);
    EXPECT_TRUE(pool.committed_bytes() == 0, "it is freed when the last reference goes");
}

// A trim that frees some free buffers and keeps others leaves the free list in
// the order the best-fit search relies on: the smallest kept buffer that fits
// is the one reused, and the freed slots are the ones committed afresh.
void test_idle_trim_keeps_the_free_list_in_best_fit_order() {
    StagingPool pool(
        StagingPoolOptions{.buffer_count = 4, .buffer_capacity = 1024, .timeout_ms = 100, .max_buffer_count = 8, .max_idle_bytes = 3072});
    StagingBuffer *huge = pool.acquire(8192);
    StagingBuffer *large = pool.acquire(4096);
    StagingBuffer *medium = pool.acquire(2048);
    StagingBuffer *small = pool.acquire(1024);
    EXPECT_TRUE(huge != nullptr && large != nullptr && medium != nullptr && small != nullptr, "four buffers acquired");

    pool.release(small);
    pool.release(medium);
    EXPECT_TRUE(pool.idle_committed_bytes() == 1024 + 2048, "idle storage at the bound is kept");
    // Two releases that each put the list over the bound: each frees the buffer just released, the largest.
    pool.release(huge);
    pool.release(large);
    EXPECT_TRUE(pool.idle_committed_bytes() == 1024 + 2048, "the two largest idle buffers were freed");
    EXPECT_TRUE(pool.allocated_buffer_count() == 2, "two free buffers keep their storage, two do not");
    EXPECT_TRUE(pool.free_buffer_count() == 4, "all four slots are free");

    StagingBuffer *fits_small = pool.acquire(1024);
    EXPECT_TRUE(fits_small != nullptr && fits_small->capacity_bytes == 1024, "the smallest kept buffer that fits is reused, not the 2048 one");
    StagingBuffer *fits_medium = pool.acquire(1500);
    EXPECT_TRUE(fits_medium != nullptr && fits_medium->capacity_bytes == 2048, "then the 2048 one");
    EXPECT_TRUE(pool.committed_bytes() == 1024 + 2048, "neither reuse commits anything new");
    StagingBuffer *fresh = pool.acquire(4096);
    EXPECT_TRUE(fresh != nullptr && fresh->capacity_bytes == 4096, "a freed slot is committed afresh at the size asked for");
    EXPECT_TRUE(pool.total_buffer_count() == 4, "without growing the pool");

    pool.release(fits_small);
    pool.release(fits_medium);
    pool.release(fresh);
    EXPECT_TRUE(pool.idle_committed_bytes() == 1024 + 2048, "and the bound holds again once everything is released");
}

}  // namespace

int main() {
    test_construction_allocates_buffers();
    test_acquire_returns_valid_buffer();
    test_acquire_all_buffers_exhausts_pool();
    test_backpressure_timeout_returns_nullptr();
    test_release_wakes_waiting_thread();
    test_ref_count_and_add_ref();
    test_generation_counter_increments();
    test_buffer_data_is_writable();
    test_acquire_oversized_request_grows();
    test_acquire_oversized_backpressures_when_exhausted();
    test_lazy_allocation_commits_on_demand();
    test_exhausted_pool_auto_grows_slot();
    test_auto_grow_stops_at_ceiling();
    test_growth_preserves_outstanding_pointers();
    test_concurrent_acquire_release();
    test_retained_byte_ceiling_bounds_and_reclaims_free_capacity();
    test_constructor_refuses_out_of_range_arguments();
    test_options_defaults_match_the_short_constructor();
    test_options_set_each_field();
    test_idle_bound_default_keeps_released_storage();
    test_idle_bound_zero_frees_storage_on_release();
    test_idle_bound_frees_largest_first_down_to_the_bound();
    test_idle_bound_never_touches_held_buffers();
    test_idle_trim_keeps_the_free_list_in_best_fit_order();

    std::fprintf(stdout, "test_staging_pool: passed=%d failed=%d\n", g_result.passed, g_result.failed);

    return g_result.failed == 0 ? 0 : 1;
}
