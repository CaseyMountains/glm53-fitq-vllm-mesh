#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fitq {
namespace {

constexpr uint16_t kFp16NaN = 0x7E00u;
constexpr uint16_t kFp16Zero = 0x0000u;
constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ull;
constexpr int64_t kReadRetries = 3;
constexpr int64_t kMaxThreads = 8;

enum EngramCounterIdx : int64_t {
  kCntLookups = 0,
  kCntRowsRequested,
  kCntRowsUnowned,
  kCntRowsUnique,
  kCntCacheHits,
  kCntCacheMisses,
  kCntCacheEvictions,
  kCntRowsFailed,
  kCntStorageBytes,
  kCntReadNs,
  kCntFetchNs,
  kCntTotal
};

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

bool pread_exact(int fd, void* dst, int64_t nbytes, int64_t offset) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  int64_t done = 0;
  while (done < nbytes) {
    ssize_t r = ::pread(fd, p + done, static_cast<size_t>(nbytes - done),
                        static_cast<off_t>(offset + done));
    if (r > 0) {
      done += r;
      continue;
    }
    if (r < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

bool read_row_with_retries(int fd, int64_t abs_offset, int64_t row_bytes, void* dst) {
  for (int64_t attempt = 0; attempt <= kReadRetries; ++attempt) {
    if (pread_exact(fd, dst, row_bytes, abs_offset)) return true;
    if (attempt < kReadRetries) {
      ::usleep(static_cast<useconds_t>(1000 << attempt));
    }
  }
  return false;
}

struct RowCache {
  RowCache(int64_t capacity_bytes, int64_t row_bytes)
      : row_bytes(row_bytes) {
    if (capacity_bytes >= row_bytes && row_bytes > 0) {
      const int64_t total_slots = capacity_bytes / row_bytes;
      ways = std::min<int64_t>(8, std::max<int64_t>(1, total_slots));
      num_sets = std::max<int64_t>(1, total_slots / ways);
      data_bytes = num_sets * ways * row_bytes;
      tags.assign(static_cast<size_t>(num_sets * ways), -1);
      stamps.assign(static_cast<size_t>(num_sets * ways), 0);
      void* map = mmap(nullptr, static_cast<size_t>(data_bytes),
                       PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (map != MAP_FAILED) {
        data = static_cast<uint8_t*>(map);
      } else {
        num_sets = 0;
        ways = 0;
        data_bytes = 0;
        tags.clear();
        stamps.clear();
      }
    }
  }

  ~RowCache() {
    if (data != nullptr) {
      munmap(data, static_cast<size_t>(data_bytes));
      data = nullptr;
    }
  }

  int64_t set_of(int64_t local_row) const {
    const uint64_t mixed = (static_cast<uint64_t>(local_row) * kGolden) >> 32;
    return static_cast<int64_t>(mixed % static_cast<uint64_t>(num_sets));
  }

  int64_t nbytes() const { return data_bytes; }

  int64_t row_bytes = 0;
  int64_t ways = 0;
  int64_t num_sets = 0;
  std::vector<int64_t> tags;
  std::vector<int64_t> stamps;
  uint8_t* data = nullptr;
  int64_t data_bytes = 0;
  int64_t clock = 0;
};

struct FitqEngramState;

struct FixedBuffers {
  torch::Tensor in_ids, out_ids, data, scales, failed_total;
  int64_t* p_in_ids = nullptr;
  int64_t* p_out_ids = nullptr;
  uint8_t* p_data = nullptr;
  uint16_t* p_scales = nullptr;
  int64_t* p_failed = nullptr;
  int64_t capacity = 0;
};

struct FixedJob {
  FitqEngramState* state = nullptr;
  int64_t count = 0;
};

struct EagerJob {
  FitqEngramState* state = nullptr;
  int64_t* p_in_ids = nullptr;
  int64_t* p_out_ids = nullptr;
  uint8_t* p_data = nullptr;
  uint16_t* p_scales = nullptr;
  int64_t count = 0;
};

struct FitqEngramState {
  FitqEngramState(int fd_in, int64_t data_abs_offset, int64_t row_bytes,
                  int64_t vocab_start, int64_t vocab_end,
                  torch::Tensor scales_cpu, torch::Tensor table_cpu,
                  int64_t cache_bytes, int64_t capacity)
      : data_abs_offset(data_abs_offset),
        row_bytes(row_bytes),
        vocab_start(vocab_start),
        vocab_end(vocab_end),
        capacity(capacity),
        scales_cpu(std::move(scales_cpu)),
        table_cpu(std::move(table_cpu)),
        cache((this->table_cpu.numel() > 0) ? 0 : cache_bytes, row_bytes),
        positions(static_cast<size_t>(capacity)),
        keys(static_cast<size_t>(capacity)),
        order(static_cast<size_t>(capacity)),
        unique_rows(static_cast<size_t>(capacity)),
        slot_of(static_cast<size_t>(capacity)),
        hit_way(static_cast<size_t>(capacity)),
        miss_slot(static_cast<size_t>(capacity)),
        miss_local(static_cast<size_t>(capacity)),
        miss_ok(static_cast<size_t>(capacity)),
        rows_buf(static_cast<size_t>(capacity * row_bytes)),
        missed_buf(static_cast<size_t>(capacity * row_bytes)) {
    if (fd_in >= 0) {
      fd = ::fcntl(fd_in, F_DUPFD_CLOEXEC, 0);
      TORCH_CHECK(fd >= 0, "Failed to dup FITQ Engram fd: ", std::strerror(errno));
    }
    for (auto& c : counters) c.store(0);
  }

  ~FitqEngramState() {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }

  int64_t fetch(int64_t count, const int64_t* ids, int64_t* out_ids,
                uint8_t* out_data, uint16_t* out_scales);

  int fd = -1;
  int64_t data_abs_offset = 0;
  int64_t row_bytes = 0;
  int64_t vocab_start = 0;
  int64_t vocab_end = 0;
  int64_t capacity = 0;
  torch::Tensor scales_cpu;
  torch::Tensor table_cpu;
  RowCache cache;

  std::mutex mutex;
  std::atomic<int64_t> counters[kCntTotal];
  std::atomic<int64_t> fixed_failed{0};
  std::atomic<bool> fixed_queued{false};
  std::unique_ptr<FixedBuffers> fixed;
  std::vector<std::unique_ptr<FixedJob>> fixed_jobs;
  // Single in-flight eager job record per stream-ordered call.
  EagerJob eager_job{};

  // Scratch vectors sized to capacity (guarded by mutex).
  std::vector<int64_t> positions, keys, order, unique_rows, slot_of, hit_way,
      miss_slot, miss_local;
  std::vector<uint8_t> miss_ok;
  std::vector<uint8_t> rows_buf, missed_buf;
};

int64_t FitqEngramState::fetch(int64_t count, const int64_t* ids, int64_t* out_ids,
                               uint8_t* out_data, uint16_t* out_scales) {
  std::lock_guard<std::mutex> lock(mutex);
  const int64_t t_start = now_ns();
  int64_t c[kCntTotal] = {};
  c[kCntLookups] = 1;
  c[kCntRowsRequested] = count;

  const uint16_t* resident_scales =
      reinterpret_cast<const uint16_t*>(scales_cpu.data_ptr());

  int64_t owned = 0;
  for (int64_t i = 0; i < count; ++i) {
    const int64_t row = ids[i];
    if (row < vocab_start || row >= vocab_end) {
      out_ids[i] = -1;
      out_scales[i] = kFp16Zero;
      std::memset(out_data + i * row_bytes, 0, static_cast<size_t>(row_bytes));
      continue;
    }
    const int64_t local = row - vocab_start;
    out_ids[i] = i;
    out_scales[i] = resident_scales[local];
    positions[owned] = i;
    keys[owned] = local;
    ++owned;
  }
  c[kCntRowsUnowned] = count - owned;

  if (owned == 0) {
    c[kCntFetchNs] = now_ns() - t_start;
    for (int64_t i = 0; i < kCntTotal; ++i) {
      counters[i].fetch_add(c[i], std::memory_order_relaxed);
    }
    return 0;
  }

  int64_t failed = 0;
  if (table_cpu.numel() > 0) {
    const uint8_t* resident = static_cast<const uint8_t*>(table_cpu.data_ptr());
    for (int64_t k = 0; k < owned; ++k) {
      std::memcpy(out_data + positions[k] * row_bytes,
                  resident + keys[k] * row_bytes,
                  static_cast<size_t>(row_bytes));
    }
    c[kCntCacheHits] = owned;
  } else {
    for (int64_t k = 0; k < owned; ++k) order[k] = k;
    std::sort(order.begin(), order.begin() + owned, [&](int64_t a, int64_t b) {
      return keys[a] < keys[b];
    });
    int64_t num_unique = 0;
    for (int64_t k = 0; k < owned; ++k) {
      const int64_t key = keys[order[k]];
      if (num_unique == 0 || unique_rows[num_unique - 1] != key) {
        unique_rows[num_unique++] = key;
      }
      slot_of[order[k]] = num_unique - 1;
    }
    c[kCntRowsUnique] = num_unique;

    const int64_t ways = cache.ways;
    int64_t hits = 0;
    int64_t misses = 0;
    for (int64_t j = 0; j < num_unique; ++j) {
      hit_way[j] = -1;
      if (cache.num_sets > 0) {
        const int64_t base = cache.set_of(unique_rows[j]) * ways;
        for (int64_t w = 0; w < ways; ++w) {
          if (cache.tags[base + w] == unique_rows[j]) {
            hit_way[j] = w;
            std::memcpy(rows_buf.data() + j * row_bytes,
                        cache.data + (base + w) * row_bytes,
                        static_cast<size_t>(row_bytes));
            ++hits;
            break;
          }
        }
      }
      if (hit_way[j] < 0) {
        miss_slot[misses] = j;
        miss_local[misses] = unique_rows[j];
        ++misses;
      }
    }
    if (hits > 0) {
      ++cache.clock;
      for (int64_t j = 0; j < num_unique; ++j) {
        if (hit_way[j] >= 0) {
          cache.stamps[cache.set_of(unique_rows[j]) * ways + hit_way[j]] =
              cache.clock;
        }
      }
    }
    c[kCntCacheHits] = hits;
    c[kCntCacheMisses] = misses;

    if (misses > 0) {
      const int64_t read_start = now_ns();
      const int64_t nthreads = std::min<int64_t>(kMaxThreads, misses);
      if (nthreads <= 1) {
        for (int64_t m = 0; m < misses; ++m) {
          const int64_t abs_off =
              data_abs_offset + (vocab_start + miss_local[m]) * row_bytes;
          uint8_t* dst = missed_buf.data() + m * row_bytes;
          const bool ok = (fd >= 0) && read_row_with_retries(fd, abs_off, row_bytes, dst);
          miss_ok[m] = ok ? 1 : 0;
          if (!ok) {
            std::memset(dst, 0, static_cast<size_t>(row_bytes));
          }
        }
      } else {
        std::atomic<int64_t> next_m{0};
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nthreads));
        for (int64_t t = 0; t < nthreads; ++t) {
          workers.emplace_back([&]() {
            while (true) {
              const int64_t m = next_m.fetch_add(1, std::memory_order_relaxed);
              if (m >= misses) break;
              const int64_t abs_off =
                  data_abs_offset + (vocab_start + miss_local[m]) * row_bytes;
              uint8_t* dst = missed_buf.data() + m * row_bytes;
              const bool ok =
                  (fd >= 0) && read_row_with_retries(fd, abs_off, row_bytes, dst);
              miss_ok[m] = ok ? 1 : 0;
              if (!ok) {
                std::memset(dst, 0, static_cast<size_t>(row_bytes));
              }
            }
          });
        }
        for (auto& w : workers) w.join();
      }
      c[kCntReadNs] = now_ns() - read_start;
      c[kCntStorageBytes] = misses * row_bytes;

      for (int64_t m = 0; m < misses; ++m) {
        if (!miss_ok[m]) ++failed;
        std::memcpy(rows_buf.data() + miss_slot[m] * row_bytes,
                    missed_buf.data() + m * row_bytes,
                    static_cast<size_t>(row_bytes));
      }
      c[kCntRowsFailed] = failed;

      if (cache.num_sets > 0) {
        ++cache.clock;
        int64_t evictions = 0;
        for (int64_t m = 0; m < misses; ++m) {
          if (!miss_ok[m]) continue;
          const int64_t lr = miss_local[m];
          const int64_t base = cache.set_of(lr) * ways;
          int64_t victim = 0;
          int64_t best_stamp = cache.stamps[base];
          for (int64_t w = 1; w < ways; ++w) {
            if (cache.stamps[base + w] < best_stamp) {
              best_stamp = cache.stamps[base + w];
              victim = w;
            }
          }
          if (cache.tags[base + victim] >= 0) ++evictions;
          cache.tags[base + victim] = lr;
          cache.stamps[base + victim] = cache.clock;
          std::memcpy(cache.data + (base + victim) * row_bytes,
                      missed_buf.data() + m * row_bytes,
                      static_cast<size_t>(row_bytes));
        }
        c[kCntCacheEvictions] = evictions;
      }
    }

    for (int64_t k = 0; k < owned; ++k) {
      const int64_t pos = positions[k];
      const int64_t slot = slot_of[k];
      std::memcpy(out_data + pos * row_bytes,
                  rows_buf.data() + slot * row_bytes,
                  static_cast<size_t>(row_bytes));
      // Mark failed slots with FP16 NaN scale so mask_failed_rows detects them.
      if (misses > 0) {
        for (int64_t m = 0; m < misses; ++m) {
          if (miss_slot[m] == slot && !miss_ok[m]) {
            out_scales[pos] = kFp16NaN;
            break;
          }
        }
      }
    }
  }

  c[kCntFetchNs] = now_ns() - t_start;
  for (int64_t i = 0; i < kCntTotal; ++i) {
    counters[i].fetch_add(c[i], std::memory_order_relaxed);
  }
  return failed;
}

void CUDART_CB run_fixed_cb(void* arg) noexcept {
  const FixedJob* job = static_cast<const FixedJob*>(arg);
  FitqEngramState* s = job->state;
  FixedBuffers* f = s->fixed.get();
  try {
    const int64_t failed = s->fetch(job->count, f->p_in_ids, f->p_out_ids,
                                    f->p_data, f->p_scales);
    if (failed > 0) {
      s->fixed_failed.fetch_add(failed, std::memory_order_relaxed);
      __atomic_fetch_add(f->p_failed, failed, __ATOMIC_RELEASE);
    }
  } catch (...) {
    for (int64_t i = 0; i < job->count; ++i) {
      f->p_out_ids[i] = i;
      f->p_scales[i] = kFp16NaN;
      std::memset(f->p_data + i * s->row_bytes, 0, static_cast<size_t>(s->row_bytes));
    }
    s->fixed_failed.fetch_add(job->count, std::memory_order_relaxed);
    __atomic_fetch_add(f->p_failed, job->count, __ATOMIC_RELEASE);
  }
}

void CUDART_CB run_eager_cb(void* arg) noexcept {
  const EagerJob* job = static_cast<const EagerJob*>(arg);
  FitqEngramState* s = job->state;
  try {
    s->fetch(job->count, job->p_in_ids, job->p_out_ids, job->p_data, job->p_scales);
  } catch (...) {
    for (int64_t i = 0; i < job->count; ++i) {
      job->p_out_ids[i] = i;
      job->p_scales[i] = kFp16NaN;
      std::memset(job->p_data + i * s->row_bytes, 0, static_cast<size_t>(s->row_bytes));
    }
  }
}

void check_cuda_error(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    TORCH_CHECK(false, "FITQ Engram: ", msg, ": ", cudaGetErrorString(err));
  }
}

std::mutex g_registry_mutex;
int64_t g_next_handle = 1;
std::unordered_map<int64_t, std::unique_ptr<FitqEngramState>> g_registry;

FitqEngramState* get_state(int64_t handle) {
  std::lock_guard<std::mutex> lock(g_registry_mutex);
  auto it = g_registry.find(handle);
  TORCH_CHECK(it != g_registry.end(), "Invalid FITQ Engram handle: ", handle);
  return it->second.get();
}

}  // namespace

int64_t fitq_engram_create(
    int64_t fd, int64_t data_abs_offset, int64_t row_bytes,
    int64_t vocab_start, int64_t vocab_end,
    torch::Tensor scales_cpu, torch::Tensor table_cpu,
    int64_t cache_bytes, int64_t capacity) {
  TORCH_CHECK(row_bytes > 0 && vocab_start >= 0 && vocab_end >= vocab_start &&
                  capacity > 0,
              "Invalid fitq_engram_create arguments");
  TORCH_CHECK(scales_cpu.device().is_cpu() && scales_cpu.is_contiguous() &&
                  scales_cpu.scalar_type() == at::kHalf &&
                  scales_cpu.numel() == (vocab_end - vocab_start),
              "scales_cpu must be contiguous CPU float16 [vocab_end - vocab_start]");
  TORCH_CHECK(table_cpu.device().is_cpu() && table_cpu.is_contiguous(),
              "table_cpu must be contiguous CPU tensor");
  auto state = std::make_unique<FitqEngramState>(
      static_cast<int>(fd), data_abs_offset, row_bytes, vocab_start, vocab_end,
      scales_cpu, table_cpu, cache_bytes, capacity);
  std::lock_guard<std::mutex> lock(g_registry_mutex);
  const int64_t h = g_next_handle++;
  g_registry.emplace(h, std::move(state));
  return h;
}

void fitq_engram_destroy(int64_t handle) {
  std::lock_guard<std::mutex> lock(g_registry_mutex);
  auto it = g_registry.find(handle);
  if (it == g_registry.end()) return;
  if (it->second->fixed_queued.load()) {
    // Keep alive if a captured CUDA graph may still invoke its host callback.
    static_cast<void>(it->second.release());
  }
  g_registry.erase(it);
}

void fitq_engram_add_fixed(
    int64_t handle, torch::Tensor in_ids, torch::Tensor out_ids,
    torch::Tensor data, torch::Tensor scales, torch::Tensor failed_total) {
  FitqEngramState* s = get_state(handle);
  std::lock_guard<std::mutex> lock(s->mutex);
  TORCH_CHECK(!s->fixed, "FITQ Engram fixed staging already added");
  TORCH_CHECK(in_ids.device().is_cpu() && in_ids.is_contiguous() && in_ids.scalar_type() == at::kLong,
              "fixed in_ids must be contiguous CPU int64");
  TORCH_CHECK(out_ids.device().is_cpu() && out_ids.is_contiguous() && out_ids.scalar_type() == at::kLong,
              "fixed out_ids must be contiguous CPU int64");
  TORCH_CHECK(data.device().is_cpu() && data.is_contiguous() &&
                  static_cast<int64_t>(data.nbytes()) >= in_ids.numel() * s->row_bytes,
              "fixed data staging too small");
  TORCH_CHECK(scales.device().is_cpu() && scales.is_contiguous() &&
                  scales.scalar_type() == at::kHalf && scales.numel() >= in_ids.numel(),
              "fixed scales staging too small");
  TORCH_CHECK(failed_total.device().is_cpu() && failed_total.scalar_type() == at::kLong &&
                  failed_total.numel() == 1,
              "failed_total must be 1 CPU int64");

  auto fb = std::make_unique<FixedBuffers>();
  fb->in_ids = in_ids;
  fb->out_ids = out_ids;
  fb->data = data;
  fb->scales = scales;
  fb->failed_total = failed_total;
  fb->p_in_ids = in_ids.data_ptr<int64_t>();
  fb->p_out_ids = out_ids.data_ptr<int64_t>();
  fb->p_data = static_cast<uint8_t*>(data.data_ptr());
  fb->p_scales = reinterpret_cast<uint16_t*>(scales.data_ptr());
  fb->p_failed = failed_total.data_ptr<int64_t>();
  fb->capacity = in_ids.numel();
  s->fixed = std::move(fb);
}

void fitq_engram_enqueue_fixed(
    int64_t handle, torch::Tensor dev_in_ids, torch::Tensor dev_out_ids,
    torch::Tensor dev_data, torch::Tensor dev_scales, int64_t count) {
  FitqEngramState* s = get_state(handle);
  TORCH_CHECK(s->fixed, "FITQ Engram fixed staging not added");
  TORCH_CHECK(count > 0 && count <= s->fixed->capacity && count <= s->capacity,
              "FITQ Engram count exceeds fixed staging capacity");
  TORCH_CHECK(dev_in_ids.is_cuda() && dev_in_ids.is_contiguous() &&
                  static_cast<int64_t>(dev_in_ids.nbytes()) >= count * 8,
              "dev_in_ids invalid");
  TORCH_CHECK(dev_out_ids.is_cuda() && dev_out_ids.is_contiguous() &&
                  static_cast<int64_t>(dev_out_ids.nbytes()) >= count * 8,
              "dev_out_ids invalid");
  TORCH_CHECK(dev_data.is_cuda() && dev_data.is_contiguous() &&
                  static_cast<int64_t>(dev_data.nbytes()) >= count * s->row_bytes,
              "dev_data invalid");
  TORCH_CHECK(dev_scales.is_cuda() && dev_scales.is_contiguous() &&
                  static_cast<int64_t>(dev_scales.nbytes()) >= count * 2,
              "dev_scales invalid");

  FixedJob* job_ptr = nullptr;
  {
    std::lock_guard<std::mutex> lock(s->mutex);
    auto job = std::make_unique<FixedJob>();
    job->state = s;
    job->count = count;
    s->fixed_jobs.push_back(std::move(job));
    job_ptr = s->fixed_jobs.back().get();
    s->fixed_queued.store(true);
  }

  const c10::cuda::CUDAGuard device_guard(dev_in_ids.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  FixedBuffers* f = s->fixed.get();

  check_cuda_error(
      cudaMemcpyAsync(f->p_in_ids, dev_in_ids.data_ptr(), static_cast<size_t>(count * 8),
                      cudaMemcpyDeviceToHost, stream),
      "D2H fixed ids");
  check_cuda_error(
      cudaLaunchHostFunc(stream, &run_fixed_cb, job_ptr),
      "launch fixed host fetch");
  check_cuda_error(
      cudaMemcpyAsync(dev_out_ids.data_ptr(), f->p_out_ids, static_cast<size_t>(count * 8),
                      cudaMemcpyHostToDevice, stream),
      "H2D fixed valid ids");
  check_cuda_error(
      cudaMemcpyAsync(dev_data.data_ptr(), f->p_data, static_cast<size_t>(count * s->row_bytes),
                      cudaMemcpyHostToDevice, stream),
      "H2D fixed data");
  check_cuda_error(
      cudaMemcpyAsync(dev_scales.data_ptr(), f->p_scales, static_cast<size_t>(count * 2),
                      cudaMemcpyHostToDevice, stream),
      "H2D fixed scales");
}

void fitq_engram_enqueue_eager(
    int64_t handle, torch::Tensor dev_in_ids, torch::Tensor dev_out_ids,
    torch::Tensor dev_data, torch::Tensor dev_scales,
    torch::Tensor pinned_in_ids, torch::Tensor pinned_out_ids,
    torch::Tensor pinned_data, torch::Tensor pinned_scales, int64_t count) {
  FitqEngramState* s = get_state(handle);
  TORCH_CHECK(count > 0 && count <= s->capacity, "FITQ Engram eager count exceeds capacity");

  const c10::cuda::CUDAGuard device_guard(dev_in_ids.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  s->eager_job.state = s;
  s->eager_job.p_in_ids = pinned_in_ids.data_ptr<int64_t>();
  s->eager_job.p_out_ids = pinned_out_ids.data_ptr<int64_t>();
  s->eager_job.p_data = static_cast<uint8_t*>(pinned_data.data_ptr());
  s->eager_job.p_scales = reinterpret_cast<uint16_t*>(pinned_scales.data_ptr());
  s->eager_job.count = count;

  check_cuda_error(
      cudaMemcpyAsync(s->eager_job.p_in_ids, dev_in_ids.data_ptr(),
                      static_cast<size_t>(count * 8), cudaMemcpyDeviceToHost, stream),
      "D2H eager ids");
  check_cuda_error(
      cudaLaunchHostFunc(stream, &run_eager_cb, &s->eager_job),
      "launch eager host fetch");
  check_cuda_error(
      cudaMemcpyAsync(dev_out_ids.data_ptr(), s->eager_job.p_out_ids,
                      static_cast<size_t>(count * 8), cudaMemcpyHostToDevice, stream),
      "H2D eager valid ids");
  check_cuda_error(
      cudaMemcpyAsync(dev_data.data_ptr(), s->eager_job.p_data,
                      static_cast<size_t>(count * s->row_bytes), cudaMemcpyHostToDevice, stream),
      "H2D eager data");
  check_cuda_error(
      cudaMemcpyAsync(dev_scales.data_ptr(), s->eager_job.p_scales,
                      static_cast<size_t>(count * 2), cudaMemcpyHostToDevice, stream),
      "H2D eager scales");
}

void fitq_engram_run_cpu(
    int64_t handle, torch::Tensor in_ids, torch::Tensor out_ids,
    torch::Tensor out_data, torch::Tensor out_scales, int64_t count) {
  FitqEngramState* s = get_state(handle);
  TORCH_CHECK(count >= 0 && count <= s->capacity, "FITQ Engram count exceeds capacity");
  if (count == 0) return;
  s->fetch(count, in_ids.data_ptr<int64_t>(), out_ids.data_ptr<int64_t>(),
           static_cast<uint8_t*>(out_data.data_ptr()),
           reinterpret_cast<uint16_t*>(out_scales.data_ptr()));
}

torch::Tensor fitq_engram_counters(int64_t handle) {
  FitqEngramState* s = get_state(handle);
  torch::Tensor out = torch::empty({kCntTotal + 1}, torch::dtype(torch::kLong).device(torch::kCPU));
  int64_t* ptr = out.data_ptr<int64_t>();
  for (int64_t i = 0; i < kCntTotal; ++i) {
    ptr[i] = s->counters[i].load(std::memory_order_relaxed);
  }
  ptr[kCntTotal] = s->cache.nbytes();
  return out;
}

}  // namespace fitq
