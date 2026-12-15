#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <unordered_map>
#include <functional>
#include <x86intrin.h>
#include <utility>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "async/context.hpp"
#include "mm/cache/cache.hpp"
#include "async/spinlock.hpp"
#include "lib/cpu_cycles.hpp"
#include "async/parallel.hpp"
#include "data_structure/ordinal_table.hpp"
#include "ft/recompute/partition_recipes.hpp"

namespace starfish {
struct LockedScanStats {
  uint64_t items_visited{0};
  uint64_t total_cycles{0};
  uint64_t access_cycles{0};
  uint64_t callback_cycles{0};
  double elapsed_seconds{0.0};
};
struct ParallelScanStats {
  size_t readers{0};
  size_t items_visited{0};
  size_t batches{0};
  size_t batch_limit{0};
  size_t peak_items{0};
  size_t staging_capacity_bytes{0};
  double elapsed_seconds{0.0};
  double gather_seconds{0.0};
  double fetch_seconds{0.0};
  double callback_seconds{0.0};
  int64_t rdma_read_posts{0};
  int64_t rdma_read_bytes{0};
  int64_t rdma_write_posts{0};
  int64_t rdma_write_bytes{0};
};

namespace detail {
// A single owner walks a quiescent table. Keep each entry's home bucket
// alongside it, including for a displaced entry in the final neighborhood.
// Copying finishes before any callback can allocate, yield, or retire rows.
template <size_t Capacity, class Bucket, class Copy, class Visit, class Retire>
void visit_hash_windows(Bucket *buckets, size_t homes, size_t window,
                        Copy copy, Visit visit, Retire retire) {
  assert(window && window <= Capacity);
  std::array<Bucket *, Capacity> entries, owners;
  size_t count = 0;
  auto flush = [&] {
    copy(entries.data(), count);
    for (size_t i = 0; i < count; ++i) {
      visit(i);
      retire(owners[i], entries[i]);
    }
    count = 0;
  };
  for (size_t index = 0; index < homes; ++index) {
    for (auto bits = buckets[index].load_bitmap(); bits; bits &= bits - 1) {
      auto *entry = &buckets[index + std::countr_zero(bits)];
      if (entry->ptr.is_null()) continue;
      owners[count] = buckets + index;
      entries[count++] = entry;
      if (count == window) flush();
    }
  }
  if (count) flush();
}
}  // namespace detail

template <typename Key, typename Val, typename Hash = std::hash<Key>>
class ConcurrentHashMap {
 private:
  template <class Map> friend class PartitionedHashMaps;

  using object_allocated_hook_t = void (*)(far_obj_t);

  // Allocated only for maps enrolled in a recipe-enabled collection. The
  // callback captures weak references so neither the map nor its job cycles.
  struct PendingPartitionRecipe {
    enum class State { unmarked, pending, consumed, ordinary_started };

    std::mutex mutex;
    std::weak_ptr<recompute::PartitionRecipes> plans;
    size_t partition;
    State state = State::unmarked;
    std::function<recompute::Inputs(size_t)> prepare;

    PendingPartitionRecipe(
        const std::shared_ptr<recompute::PartitionRecipes> &job, size_t id)
        : plans(job), partition(id) {}
  };
  std::unique_ptr<PendingPartitionRecipe> partition_recipe_;

  // Collection construction finishes enrollment before exposing any maps.
  void enable_partition_recipes(
      const std::shared_ptr<recompute::PartitionRecipes> &plans, size_t id) {
    partition_recipe_ = std::make_unique<PendingPartitionRecipe>(plans, id);
  }

 private:
  struct KVData {
    Key key;
    Val val;
  };

  struct BucketEntry {
    constexpr static uintptr_t kBusyPtr = 0x1;
    std::atomic_uint32_t bitmap;
    Spinlock spin;
    std::atomic_uint64_t timestamp;
    UniqueFarPtr<KVData> ptr;

    BucketEntry() : bitmap(0), timestamp(0) {}

    uint32_t load_bitmap() const {
      return bitmap.load(std::memory_order_acquire);
    }

    bool has_bitmap(uint32_t mask) const { return (load_bitmap() & mask) != 0; }

    void add_bitmap(uint32_t mask) {
      bitmap.fetch_or(mask, std::memory_order_acq_rel);
    }

    void remove_bitmap(uint32_t mask) {
      bitmap.fetch_and(~mask, std::memory_order_acq_rel);
    }

    uint64_t get_timestamp() {
      return timestamp.load(std::memory_order::seq_cst);
    }

    void set_timestamp(uint64_t v) {
      timestamp.store(v, std::memory_order::relaxed);
    }

    void bump_timestamp() { timestamp.fetch_add(1, std::memory_order_seq_cst); }

    bool cas_busy() { return ptr.cas_null_to_busy(); }
  };

  constexpr static uint32_t kNeighborhood = 32;
  constexpr static uint32_t kMaxRetries = 2;

  const uint32_t kHashMask_;
  const uint32_t kNumEntries_;
  std::unique_ptr<BucketEntry[]> buckets_;
  object_allocated_hook_t object_allocated_hook_;

  void invoke_allocation_hook(far_obj_t obj) {
    if (object_allocated_hook_ != nullptr) object_allocated_hook_(obj);
  }

  using ScanItem = std::pair<Key, Val>;
  static constexpr size_t kReadWindowLimit = 32;

  // The table's entry array is stable during a quiescent scan. A prefetch
  // may yield or trigger eviction, so keep only entry pointers across
  // requests. The normal demand path must still fetch and validate each row.
  void copy_read_window(BucketEntry *const *entries, size_t count,
                        ScanItem *out, DereferenceScope &scope) {
    assert(count <= kReadWindowLimit);
#ifndef NO_REMOTE
    if (count > 1) {
      for (size_t i = 0; i < count; ++i) {
        const auto &ptr = entries[i]->ptr;
        if (!cache::at_local(ptr.obj())) ptr.prefetch(scope);
      }
    }
#endif
    for (size_t i = 0; i < count; ++i) {
      ON_MISS_BEGIN
      ON_MISS_END
      auto data = access_entry(entries[i], __on_miss__, scope);
      ASSERT(!data.is_null());
      out[i] = {data->key, data->val};
    }
  }

  template <bool ObserveRemote>
  bool get_impl(const Key &key, Val *val, __DMH__, DereferenceScope &scope,
                bool debug_locked, bool *was_remote);

  template <typename Combine = std::nullptr_t>
  bool put_impl(const Key &key, Val val, __DMH__, DereferenceScope &scope,
                const recompute::Inputs *recipe_inputs, uint64_t recipe_arg,
                Combine combine = nullptr);
  bool put_recomputable(const Key &key, Val val,
                        const recompute::Inputs &inputs, uint64_t locator,
                        __DMH__, DereferenceScope &scope);
  bool put_recomputable(const Key &key, Val val,
                        const recompute::Inputs &inputs, uint64_t locator,
                        DereferenceScope &scope) {
    ON_MISS_BEGIN
    ON_MISS_END
    return put_recomputable(key, std::move(val), inputs, locator,
                            __on_miss__, scope);
  }
#ifndef NO_REMOTE
  bool has_lost_recipe_output(size_t endpoint) const {
    auto *cache = Cache::get_default();
    for (size_t i = 0; i < kNumEntries_; ++i) {
      if (cache->has_lost_recipe_backing(buckets_[i].ptr.get_entry(), endpoint))
        return true;
    }
    return false;
  }
#else
  bool has_lost_recipe_output(size_t) const { return false; }
#endif

  void do_remove(BucketEntry *bucket, BucketEntry *entry);

  static bool restore_kv_image(void *dst, size_t bytes, const Key &key,
                               const Val &value)
      requires(std::is_standard_layout_v<KVData> &&
               std::is_trivially_copyable_v<KVData>) {
    if (!dst || bytes != sizeof(KVData)) return false;
    auto *image = static_cast<unsigned char *>(dst);
    std::memset(image, 0, bytes);
    std::memcpy(image + offsetof(KVData, key), &key, sizeof(key));
    std::memcpy(image + offsetof(KVData, val), &value, sizeof(value));
    return true;
  }

  size_t get_hash(const Key &key) { return Hash{}(key); }

  static inline std::atomic_uint64_t local_deref_count_{0};
  static inline std::atomic_uint64_t remote_deref_count_{0};

  static void record_deref(bool at_local) {
    if (at_local) {
      local_deref_count_.fetch_add(1, std::memory_order_relaxed);
    } else {
      remote_deref_count_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  LiteAccessor<KVData> access_entry(BucketEntry *entry, __DMH__,
                                    DereferenceScope &scope) {
    if (deref_stats_enabled()) {
      bool at_local = cache::at_local(entry->ptr.obj());
      record_deref(at_local);
    }
    return entry->ptr.access(__on_miss__, scope);
  }

 public:
  template <bool Track>
  using PublicationTable =
      recompute::OrdinalTable<Key, Val, Hash, recompute::publication_mode(Track)>;
  using DefaultRecipeTable = PublicationTable<true>;

  // Observational counters only; leave other benchmarks' reporting enabled
  // by default. OFF skips both the locality probe and the global atomic RMW.
  static bool deref_stats_enabled() {
    static const bool enabled = [] {
      const char *env = std::getenv("FARLIB_HASHMAP_DEREF_STATS");
      return env == nullptr || std::strtoull(env, nullptr, 10) != 0;
    }();
    return enabled;
  }
  ConcurrentHashMap(uint32_t num_entries_shift,
                    object_allocated_hook_t object_allocated_hook = nullptr);
  ~ConcurrentHashMap() = default;

  template <class Table, class Input, class Producer>
  bool arm_partition_recipe(const std::shared_ptr<ConcurrentHashMap> &map,
                            Input input, Producer producer) {
    // std::function stores a copyable closure, including the input snapshot
    // and producer. Replay invokes the producer through a const closure.
    static_assert(std::is_copy_constructible_v<Input> &&
                  std::is_copy_constructible_v<Producer>,
                  "partition recipe input and producer must be copyable");
    starfish::get_config().require_partition_recipe_support();
    if (!partition_recipe_)
      throw std::invalid_argument(
          "partition recipes require an output owned by PartitionedHashMaps");
    if (uthread::get_application_worker_count() == 0)
      throw std::logic_error(
          "partition recipes require an initialized application worker pool");
    if (map.get() != this)
      throw std::invalid_argument("recipe annotation refers to a different map");
    auto &pending = *partition_recipe_;
    std::lock_guard<std::mutex> lock(pending.mutex);
    using State = PendingPartitionRecipe::State;
    if (pending.state == State::ordinary_started)
      throw std::logic_error(
          "late partition recipe registration after ordinary publication has started");
    if (pending.state != State::unmarked)
      throw std::logic_error("partition recipe has already been marked");
    if (pending.plans.expired())
      throw std::logic_error("partition recipe job has expired");
    pending.prepare =
        [weak_map = std::weak_ptr<ConcurrentHashMap>(map),
         weak_plans = pending.plans, partition = pending.partition,
         input = std::move(input), producer = std::move(producer)](
            size_t expected_rows) mutable {
          auto output = weak_map.lock();
          auto plans = weak_plans.lock();
          if (!output || !plans)
            throw std::logic_error("partition recipe map or job has expired");
          return prepare_recomputable<Table>(
              *plans, partition, output, std::move(input),
              std::move(producer), expected_rows);
        };
    pending.state = State::pending;
    return true;
  }

  template <class Table>
  bool publish_partition(const Table &rows, DereferenceScope &scope) {
    // OFF selects the ordinary loop once, without a per-entry mode check.
    if (!partition_recipe_) return publish_ordinary(*this, rows, scope);
    decltype(PendingPartitionRecipe::prepare) prepare;
    {
      auto &pending = *partition_recipe_;
      std::lock_guard<std::mutex> lock(pending.mutex);
      using State = PendingPartitionRecipe::State;
      switch (pending.state) {
        case State::unmarked:
          pending.state = State::ordinary_started;
          break;
        case State::ordinary_started:
          break;
        case State::pending:
          prepare = std::move(pending.prepare);
          pending.prepare = nullptr;
          // Consumption is final even if preparation or publication fails.
          pending.state = State::consumed;
          break;
        case State::consumed:
          throw std::logic_error("duplicate partition recipe consumption");
      }
    }
    // Never hold the annotation mutex across far-memory operations or yields.
    if (!prepare) return publish_ordinary(*this, rows, scope);
    if constexpr (requires { requires Table::tracks_ordinals; }) {
      auto inputs = prepare(rows.size());
      return publish_recomputable_rows(*this, rows, inputs, scope);
    } else {
      throw std::invalid_argument("partition recipes require first-insertion ordinals");
    }
  }

  class OrdinaryWriter {
   public:
    bool put(const Key &key, Val value, uint64_t,
             DereferenceScope &scope) const {
      return map_->put(key, std::move(value), scope);
    }

   private:
    friend class ConcurrentHashMap;
    explicit OrdinaryWriter(ConcurrentHashMap &map) : map_(&map) {}

    ConcurrentHashMap *map_;
  };

  static OrdinaryWriter ordinary_output(ConcurrentHashMap &map) {
    return OrdinaryWriter(map);
  }

  class RecomputableWriter {
   public:
    bool put(const Key &key, Val value, uint64_t locator,
             DereferenceScope &scope) {
      return map_->put_recomputable(key, std::move(value), inputs_, locator,
                                    scope);
    }

   private:
    friend class ConcurrentHashMap;
    RecomputableWriter(std::shared_ptr<ConcurrentHashMap> map,
                       recompute::Inputs inputs)
        : map_(std::move(map)), inputs_(std::move(inputs)) {}

    std::shared_ptr<ConcurrentHashMap> map_;
    recompute::Inputs inputs_;
  };

  template <typename Input, typename Build, typename Project>
  static RecomputableWriter mark_recomputable(
      recompute::PartitionRecipes &plans, size_t partition,
      const std::shared_ptr<ConcurrentHashMap> &map, Input input,
      Build build, Project project) {
    using Prepared = typename std::remove_reference_t<decltype(
        std::declval<Build &>()(std::declval<const Input &>()))>::element_type;
    assert(map != nullptr);
    std::weak_ptr<ConcurrentHashMap> weak_map(map);
    auto lost_output = [weak_map](size_t endpoint) {
      auto output = weak_map.lock();
      return output != nullptr && output->has_lost_recipe_output(endpoint);
    };
    auto project_kv =
        [project = std::move(project)](const Input &source,
                                       const Prepared &prepared,
                                       uint64_t locator, void *destination,
                                       size_t bytes) {
          auto emit = [destination, bytes](const Key &key, const Val &value) {
            return restore_kv_image(destination, bytes, key, value);
          };
          return project(source, prepared, locator, emit);
        };
    auto inputs = plans.bind(partition, std::move(input), std::move(build),
                             std::move(lost_output), std::move(project_kv));
    return RecomputableWriter(map, std::move(inputs));
  }

  // Publish either a standard unordered map or an ordinal table through the
  // same container path. The generic table visits its canonical stored key.
  template <class Table, class Scope>
  static bool publish_ordinary(ConcurrentHashMap &map, const Table &rows,
                               Scope &scope) {
    if constexpr (requires {
                    rows.visit([](const Key &, const Val &, uint64_t) {
                      return true;
                    });
                  }) {
      return rows.visit([&](const Key &key, const Val &value, uint64_t) {
        return map.put(key, value, scope);
      });
    } else {
      for (const auto &[key, value] : rows) {
        if (!map.put(key, value, scope)) return false;
      }
      return true;
    }
  }

  struct NoRecipeObserver {
    void operator()(const Key &, const Val &, uint64_t) const noexcept {}
  };

  // The producer must enumerate each input deterministically. Ordinals follow
  // each key's first insertion, and replay uses that producer to recover them.
  // ReplayTable adds the dense lookup after the replay producer completes.
  template <class Table, class Input, class Producer,
            class Observer = NoRecipeObserver>
  static recompute::Inputs prepare_recomputable(
      recompute::PartitionRecipes &plans, size_t partition,
      const std::shared_ptr<ConcurrentHashMap> &map, Input input,
      Producer producer, size_t expected_rows, Observer observer = {}) {
    static_assert(Table::tracks_ordinals,
                  "recomputable publication requires tracked ordinals");
    using ReplayTable = typename Table::ReplayTable;
    static_assert(ReplayTable::replay_build,
                  "ordinal table must expose a replay specialization");
    if (!map) return {};

    auto build = [producer = std::move(producer), expected_rows](
                     const Input &source) {
      auto replay = std::make_unique<ReplayTable>();
      replay->reserve(expected_rows);
      producer(*replay, source);
      if (replay->size() != expected_rows) return std::unique_ptr<ReplayTable>{};
      replay->seal_replay();
      return replay;
    };
    auto project = [observer = std::move(observer)](
                       const Input &, const ReplayTable &replay,
                       uint64_t ordinal, auto &&emit) {
      return replay.visit_ordinal(
          ordinal, [&](const Key &key, const Val &value, uint64_t id) {
            if (!emit(key, value)) return false;
            std::invoke(observer, key, value, id);
            return true;
          });
    };
    auto writer = ConcurrentHashMap::mark_recomputable(
        plans, partition, map, std::move(input), std::move(build),
        std::move(project));
    return std::move(writer.inputs_);
  }

  // Rows stay typed here; the pending callback only prepares shared inputs.
  template <class Table, class Scope>
  static bool publish_recomputable_rows(
      ConcurrentHashMap &map, const Table &rows,
      const recompute::Inputs &inputs, Scope &scope) {
    static_assert(Table::tracks_ordinals,
                  "recomputable publication requires tracked ordinals");
    return rows.visit([&](const Key &key, const Val &value, uint64_t ordinal) {
      return map.put_recomputable(key, value, inputs, ordinal, scope);
    });
  }

  template <class Table, class Scope, class Input, class Producer,
            class Observer = NoRecipeObserver>
  static bool publish_recomputable(
      recompute::PartitionRecipes &plans, size_t partition,
      const std::shared_ptr<ConcurrentHashMap> &map, const Table &rows,
      Scope &scope, Input input, Producer producer, Observer observer = {}) {
    const auto output = map;
    if (!output) return false;
    auto inputs = prepare_recomputable<Table>(
        plans, partition, output, std::move(input), std::move(producer),
        rows.size(), std::move(observer));
    return publish_recomputable_rows(*output, rows, inputs, scope);
  }

  bool get(const Key &key, Val *val, __DMH__, DereferenceScope &scope,
           bool debug_locked = false);
  bool put(const Key &key, Val val, __DMH__, DereferenceScope &scope);

  // For a copied input row, combine with an existing value under the same
  // bucket lock as insertion. The callback must not block, retain references
  // or access the cache. A new key is inserted with the incoming value.
  template <typename Combine>
  bool insert_or_combine(const Key &key, Val incoming, Combine combine,
                         DereferenceScope &scope) {
    static_assert(std::is_nothrow_invocable_v<Combine &, Val &, const Val &>);
    ON_MISS_BEGIN
    ON_MISS_END
    return put_impl(key, std::move(incoming), __on_miss__, scope, nullptr, 0,
                    std::move(combine));
  }
  bool remove(const Key &key, __DMH__, DereferenceScope &scope);
  template <typename Fn>
  void for_each_locked(Fn &&fn, __DMH__, DereferenceScope &scope,
                       LockedScanStats *stats = nullptr);
  template <typename Fn>
  void for_each_snapshot(Fn &&fn, __DMH__, DereferenceScope &scope);
 private:
  template <typename Fn, typename Retire>
  void visit_windows(Fn &&fn, DereferenceScope &scope, size_t window,
                     Retire retire) {
    window = std::clamp<size_t>(window, 1, kReadWindowLimit);
    std::vector<ScanItem> rows(window);
    detail::visit_hash_windows<kReadWindowLimit>(
        buckets_.get(), static_cast<size_t>(kHashMask_) + 1, window,
        [&](BucketEntry *const *entries, size_t count) {
          copy_read_window(entries, count, rows.data(), scope);
        },
        [&](size_t i) { fn(rows[i].first, rows[i].second, scope); }, retire);
  }

 public:
  // One reader per independent input map. No concurrent table mutation is
  // permitted. Callbacks see owned copies in bucket order and can allocate
  // in another map without holding an input lock or a far-memory accessor.
  template <typename Fn>
  void for_each_readonly_window(Fn &&fn, DereferenceScope &scope, size_t window) {
    visit_windows(fn, scope, window, [](BucketEntry *, BucketEntry *) {});
  }

  // Requires exclusive ownership. A normal callback return consumes the
  // row. If it throws, that row and the remaining suffix are still present.
  // The bucket array and the replay ordinals of surviving entries stay put.
  template <typename Fn>
  void drain_window(Fn &&fn, DereferenceScope &scope, size_t window) {
    visit_windows(fn, scope, window, [&](BucketEntry *home, BucketEntry *entry) {
      do_remove(home, entry);
      size.fetch_sub(1, std::memory_order_relaxed);
    });
  }

  // Quiescent-table API: no concurrent insert/remove/update is permitted.
  // Reads are parallel; callbacks run serially in the original bucket order.
  template <typename Fn>
  ParallelScanStats for_each_readonly_parallel(Fn &&fn, size_t readers,
                                              size_t read_window = 1);
  static uint64_t local_deref_count() {
    return local_deref_count_.load(std::memory_order_relaxed);
  }
  static uint64_t remote_deref_count() {
    return remote_deref_count_.load(std::memory_order_relaxed);
  }
  static void reset_deref_counts() {
    local_deref_count_.store(0, std::memory_order_relaxed);
    remote_deref_count_.store(0, std::memory_order_relaxed);
  }

  bool get(const Key &key, Val *val, DereferenceScope &scope) {
    ON_MISS_BEGIN
    ON_MISS_END
    return get(key, val, __on_miss__, scope);
  }
  // Report the matched record's location just before the lookup fetched it.
  bool get_with_remote_status(const Key &key, Val *val, bool &was_remote,
                              DereferenceScope &scope) {
    ON_MISS_BEGIN
    ON_MISS_END
    was_remote = false;
    return get_impl<true>(key, val, __on_miss__, scope, false, &was_remote);
  }

  bool put(const Key &key, Val val, DereferenceScope &scope) {
    ON_MISS_BEGIN
    ON_MISS_END
    return put(key, val, __on_miss__, scope);
  }
  bool remove(const Key &key, DereferenceScope &scope) {
    ON_MISS_BEGIN
    ON_MISS_END
    return remove(key, __on_miss__, scope);
  }
  template <typename Fn>
  void for_each_locked(Fn &&fn, DereferenceScope &scope,
                       LockedScanStats *stats = nullptr) {
    ON_MISS_BEGIN
    ON_MISS_END
    for_each_locked(std::forward<Fn>(fn), __on_miss__, scope, stats);
  }
  template <typename Fn>
  void for_each_snapshot(Fn &&fn, DereferenceScope &scope) {
    ON_MISS_BEGIN
    ON_MISS_END
    for_each_snapshot(std::forward<Fn>(fn), __on_miss__, scope);
  }

  template <class Context>
    requires requires(Context context, const Val *value) {
      { context.get_key() } -> std::convertible_to<const Key *>;
      {
        context.get_hash_map()
      } -> std::convertible_to<ConcurrentHashMap<Key, Val, Hash> *>;
      context.make_result(value);
    }
  struct GetFrame : Context {
    // local vars
    BucketEntry *bucket;
    uint32_t bitmap;
    uint64_t timestamp;
    uint32_t retry_counter;
    uint32_t bucket_idx;
    LiteAccessor<KVData> data;
    enum { INIT, FETCH, FETCH_LOCK } status;

    size_t conflict_id() const { return bucket_idx; }
    bool fetched() { return cache::at_local(data); }
    void pin() { data.pin(); }
    void unpin() { data.unpin(); }
    void init() {
      std::construct_at(&data);
      status = INIT;
      retry_counter = 0;
      auto hash_map = Context::get_hash_map();
      uint32_t hash = hash_map->get_hash(*Context::get_key());
      bucket_idx = hash & hash_map->kHashMask_;
      bucket = &(hash_map->buckets_[bucket_idx]);
    }
    bool run(DereferenceScope &scope) {
      switch (status) {
        case FETCH:
          goto FETCH;
        case FETCH_LOCK:
          goto FETCH_LOCK;
      }
      // fast path
      do {
        timestamp = bucket->get_timestamp();
        bitmap = bucket->load_bitmap();
        while (bitmap) {
          {
            auto offset = __builtin_ctz(bitmap);
            BucketEntry *entry = &bucket[offset];
            bitmap ^= (1 << offset);
            if (entry->ptr.is_null()) [[unlikely]]
              continue;
            bool at_local = data.async_fetch(entry->ptr, scope);
            if (!at_local) {
              status = FETCH;
              return false;
            }
          }
        FETCH:
          if (!data.is_null() && data->key == *Context::get_key()) {
            Context::make_result(&(data->val));
            return true;
          }
        }
      } while (timestamp != bucket->get_timestamp() &&
               retry_counter++ < kMaxRetries);
      if (timestamp == bucket->get_timestamp()) {
        // not found
        data = {};
        Context::make_result(nullptr);
        return true;
      }
      // slow path
      bucket->spin.lock(scope);
      bitmap = bucket->load_bitmap();
      while (bitmap) {
        {
          auto offset = __builtin_ctz(bitmap);
          BucketEntry *entry = &bucket[offset];
          bitmap ^= (1 << offset);
          if (entry->ptr.is_null()) [[unlikely]]
            continue;
          bool at_local = data.async_fetch(entry->ptr, scope);
          if (!at_local) {
            status = FETCH_LOCK;
            return false;
          }
        }
      FETCH_LOCK:
        if (data->key == *Context::get_key()) {
          Context::make_result(&(data->val));
          bucket->spin.unlock();
          return true;
        }
      }
      bucket->spin.unlock();
      // not found
      data = {};
      Context::make_result(nullptr);
      return true;
    }
  };

  template <class Context>
    requires requires(Context context, bool result) {
      { context.get_key() } -> std::convertible_to<const Key *>;
      {
        context.get_hash_map()
      } -> std::convertible_to<ConcurrentHashMap<Key, Val, Hash> *>;
      context.make_result(result);
    }
  struct RemoveFrame : Context {
    // local vars
    BucketEntry *bucket;
    uint32_t bucket_idx;
    uint32_t bitmap;
    uint64_t timestamp;
    BucketEntry *entry;
    LiteAccessor<KVData> data;
    enum { INIT, FETCH } status;

    bool fetched() { return cache::at_local(data); }
    void pin() { data.pin(); }
    void unpin() { data.unpin(); }
    void init() {
      status = INIT;
      std::construct_at(&data);
      auto hash_map = Context::get_hash_map();
      uint32_t hash = hash_map->get_hash(*Context::get_key());
      bucket_idx = hash & hash_map->kHashMask_;
      bucket = &(hash_map->buckets_[bucket_idx]);
    }
    size_t conflict_id() const { return bucket_idx; }
    bool run(DereferenceScope &scope) {
      switch (status) {
        case FETCH:
          goto FETCH;
      }
      bucket->spin.lock(scope);
      bitmap = bucket->load_bitmap();
      while (bitmap) {
        {
          auto offset = __builtin_ctz(bitmap);
          entry = &bucket[offset];
          bitmap ^= (1 << offset);
          bool at_local = data.async_fetch(entry->ptr, scope);
          if (!at_local) {
            status = FETCH;
            return false;
          }
        }
      FETCH:
        if (data->key == *Context::get_key()) {
          auto hash_map = Context::get_hash_map();
          hash_map->size--;
          hash_map->do_remove(bucket, entry);
          bucket->spin.unlock();
          Context::make_result(true);
          return true;
        }
      }
      bucket->spin.unlock();
      // not found
      data = {};
      Context::make_result(false);
      return true;
    }
  };

  template <class Context>
    requires requires(Context context, bool result) {
      { context.get_key() } -> std::convertible_to<const Key *>;
      { context.get_value() } -> std::convertible_to<Val>;
      {
        context.get_hash_map()
      } -> std::convertible_to<ConcurrentHashMap<Key, Val, Hash> *>;
      context.make_result(result);
    }
  struct PutFrame : Context {
    // local vars
    BucketEntry *bucket;
    uint32_t bucket_idx;
    uint32_t orig_bucket_idx;
    uint32_t bitmap;
    uint64_t timestamp;
    LiteAccessor<KVData> data;

    enum { INIT, FETCH_LOCK } status;

    bool fetched() { return cache::at_local(data); }
    void pin() { data.pin(); }
    void unpin() { data.unpin(); }
    size_t conflict_id() const { return orig_bucket_idx; }
    void init() {
      status = INIT;
      std::construct_at(&data);
      auto hash_map = Context::get_hash_map();
      uint32_t hash = hash_map->get_hash(*Context::get_key());
      bucket_idx = hash & hash_map->kHashMask_;
      orig_bucket_idx = bucket_idx;
      bucket = &(hash_map->buckets_[bucket_idx]);
    }
    bool run(DereferenceScope &scope) {
      switch (status) {
        case FETCH_LOCK:
          goto FETCH_LOCK;
      }

      //! 1. key exists
      bucket->spin.lock(scope);
      bitmap = bucket->load_bitmap();
      while (bitmap) {
        {
          auto offset = __builtin_ctz(bitmap);
          BucketEntry *entry = &bucket[offset];
          bitmap ^= (1 << offset);
          bool at_local = data.async_fetch(entry->ptr, scope);
          if (!at_local) {
            status = FETCH_LOCK;
            return false;
          }
        }
      FETCH_LOCK:
        if (data->key == *Context::get_key()) {
          data.as_mut()->val = Context::get_value();
          Context::make_result(true);
          bucket->spin.unlock();
          return true;
        }
      }

      //! key not exists
      auto hash_map = Context::get_hash_map();
      while (bucket_idx < hash_map->kNumEntries_) {
        if (hash_map->buckets_[bucket_idx].cas_busy()) break;
        bucket_idx++;
      }
      if (bucket_idx == hash_map->kNumEntries_) {
        bucket->spin.unlock();
        Context::make_result(false);
        return true;
      }

      uint32_t distance_to_orig_bucket;
      while ((distance_to_orig_bucket = bucket_idx - orig_bucket_idx) >=
             hash_map->kNeighborhood) {
        // Try to see if we can move things backward.
        uint32_t distance;
        for (distance = kNeighborhood - 1; distance > 0; distance--) {
          uint32_t idx = bucket_idx - distance;
          BucketEntry *anchor_entry = &(hash_map->buckets_[idx]);
          if (!anchor_entry->load_bitmap()) {
            continue;
          }

          // Lock and recheck bitmap.
          anchor_entry->spin.lock(scope);
          auto bitmap = anchor_entry->load_bitmap();
          if (!bitmap) {
            anchor_entry->spin.unlock();
            continue;
          }

          // Get the offset of the first entry within the bucket.
          auto offset = __builtin_ctz(bitmap);
          if (idx + offset >= bucket_idx) {
            anchor_entry->spin.unlock();
            continue;
          }

          // Swap entry [closest_bucket + offset] and [bucket_idx]
          auto *from_entry = &(hash_map->buckets_[idx + offset]);
          auto *to_entry = &(hash_map->buckets_[bucket_idx]);

          from_entry->ptr.atomic_move_to_and_set_busy(to_entry->ptr);
          assert(!anchor_entry->has_bitmap(1u << distance));
          anchor_entry->add_bitmap(1u << distance);
          anchor_entry->set_timestamp(anchor_entry->get_timestamp() + 1);

          // from_entry->set_busy();
          assert(anchor_entry->has_bitmap(1u << offset));
          anchor_entry->remove_bitmap(1u << offset);

          // Jump backward.
          bucket_idx = idx + offset;
          anchor_entry->spin.unlock();
          break;
        }

        if (!distance) {
          bucket->spin.unlock();
          Context::make_result(false);
          return true;
        }
      }

      // Allocate memory.
      BucketEntry *final_entry = &(hash_map->buckets_[bucket_idx]);
      LiteAccessor<KVData, true> data =
          final_entry->ptr.allocate_lite_from_busy(scope);
      hash_map->size++;

      // Write object.
      data->key = *Context::get_key();
      data->val = Context::get_value();
      hash_map->invoke_allocation_hook(final_entry->ptr.obj());

      // Update the bitmap of the final bucket.
      assert(!bucket->has_bitmap(1u << distance_to_orig_bucket));
      bucket->add_bitmap(1u << distance_to_orig_bucket);
      bucket->bump_timestamp();

      bucket->spin.unlock();
      Context::make_result(true);
      return true;
    }
  };

  std::atomic<size_t> size;

  template <bool Mut>
  struct DefaultGetCont {
    void operator()(LiteAccessor<Val, Mut> result) {}
  };

  template <bool Mut = false, typename Cont = DefaultGetCont<Mut>>
  struct GetContext : public async::GenericOrderedContext {
    using Map = ConcurrentHashMap<Key, Val, Hash>;
    using Result = LiteAccessor<Val, Mut>;
    const Key *key;
    BucketEntry *bucket;
    uint32_t bitmap;
    uint64_t timestamp;
    uint32_t retry_counter;
    LiteAccessor<KVData, Mut> data;
    Cont continuation;
    enum { INIT, FETCH, FETCH_LOCK } status;

    GetContext(Map *map, const Key *key, Cont &&cont = {})
        : key(key), data(), continuation(cont) {
      status = INIT;
      retry_counter = 0;
      uint32_t hash = map->get_hash(*key);
      uint32_t bucket_idx = hash & map->kHashMask_;
      set_conflict_id(bucket_idx);
      bucket = &(map->buckets_[bucket_idx]);
    }

    virtual bool fetched() const override { return cache::at_local(data); }
    virtual void pin() const override { data.pin(); }
    virtual void unpin() const override { data.unpin(); }
    virtual void destruct() override { std::destroy_at(&data); }
    void set_result() {
      if (!data.is_null()) {
        continuation(Result(data, &(data->val)));
      } else {
        continuation(Result{});
      }
    }

    virtual bool run(DereferenceScope &scope) override {
      switch (status) {
        case FETCH:
          goto FETCH;
        case FETCH_LOCK:
          goto FETCH_LOCK;
      }
      // fast path
      do {
        timestamp = bucket->get_timestamp();
        bitmap = bucket->load_bitmap();
        while (bitmap) {
          {
            auto offset = __builtin_ctz(bitmap);
            BucketEntry *entry = &bucket[offset];
            bitmap ^= (1 << offset);
            if (entry->ptr.is_null()) [[unlikely]]
              continue;
            bool at_local = data.async_fetch(entry->ptr, scope);
            if (!at_local) {
              status = FETCH;
              return false;
            }
          }
        FETCH:
          if (!data.is_null() && data->key == *key) {
            set_result();
            return true;
          }
        }
      } while (timestamp != bucket->get_timestamp() &&
               retry_counter++ < kMaxRetries);
      if (timestamp == bucket->get_timestamp()) {
        // not found
        data = {};
        set_result();
        return true;
      }
      // slow path
      bucket->spin.lock(scope);
      bitmap = bucket->load_bitmap();
      while (bitmap) {
        {
          auto offset = __builtin_ctz(bitmap);
          BucketEntry *entry = &bucket[offset];
          bitmap ^= (1 << offset);
          if (entry->ptr.is_null()) [[unlikely]]
            continue;
          bool at_local = data.async_fetch(entry->ptr, scope);
          if (!at_local) {
            status = FETCH_LOCK;
            return false;
          }
        }
      FETCH_LOCK:
        if (data->key == *key) {
          set_result();
          bucket->spin.unlock();
          return true;
        }
      }
      bucket->spin.unlock();
      // not found
      data = {};
      set_result();
      return true;
    }
  };

  struct DefaultDelCont {
    void operator()(bool result) {}
  };

  template <typename Cont = DefaultDelCont>
  struct RemoveContext : public async::GenericOrderedContext {
    using Map = ConcurrentHashMap<Key, Val, Hash>;
    using Result = bool;
    Map *map;
    const Key *key;
    BucketEntry *bucket;
    uint32_t bucket_idx;
    uint32_t bitmap;
    uint64_t timestamp;
    BucketEntry *entry;
    LiteAccessor<KVData> data;
    Cont cont;
    enum { INIT, FETCH } status;

    RemoveContext(Map *map, const Key *key, Cont &&cont = {})
        : map(map), key(key), data(), cont(cont) {
      status = INIT;
      uint32_t hash = map->get_hash(*key);
      uint32_t bucket_idx = hash & map->kHashMask_;
      set_conflict_id(bucket_idx);
      bucket = &(map->buckets_[bucket_idx]);
    }

    virtual bool fetched() const override { return cache::at_local(data); }
    virtual void pin() const override { data.pin(); }
    virtual void unpin() const override { data.unpin(); }
    virtual void destruct() override { std::destroy_at(&data); }
    virtual bool run(DereferenceScope &scope) override {
      switch (status) {
        case FETCH:
          goto FETCH;
      }
      bucket->spin.lock(scope);
      bitmap = bucket->load_bitmap();
      while (bitmap) {
        {
          auto offset = __builtin_ctz(bitmap);
          entry = &bucket[offset];
          bitmap ^= (1 << offset);
          bool at_local = data.async_fetch(entry->ptr, scope);
          if (!at_local) {
            status = FETCH;
            return false;
          }
        }
      FETCH:
        if (data->key == *key) {
          map->size--;
          map->do_remove(bucket, entry);
          bucket->spin.unlock();
          cont(true);
          return true;
        }
      }
      bucket->spin.unlock();
      // not found
      data = {};
      cont(false);
      return true;
    }
  };

  struct DefaultPutCont {
    void operator()(bool result) {}
  };

  template <typename Cont = DefaultPutCont>
  struct PutContext : public async::GenericOrderedContext {
    using Map = ConcurrentHashMap<Key, Val, Hash>;
    using Result = bool;
    Map *map;
    Key key;
    Val val;
    BucketEntry *bucket;
    uint32_t bucket_idx;
    uint32_t orig_bucket_idx;
    uint32_t bitmap;
    uint64_t timestamp;
    LiteAccessor<KVData> data;
    Cont cont;
    enum { INIT, FETCH_LOCK } status;

    virtual bool fetched() const override { return cache::at_local(data); }
    virtual void pin() const override { data.pin(); }
    virtual void unpin() const override { data.unpin(); }
    virtual void destruct() override {
      std::destroy_at(&key);
      std::destroy_at(&val);
      std::destroy_at(&data);
    }
    PutContext(Map *map, const Key &key, const Val &val, Cont &&cont = {})
        : map(map), key(key), val(val), data(), cont(cont) {
      status = INIT;
      uint32_t hash = map->get_hash(key);
      bucket_idx = hash & map->kHashMask_;
      orig_bucket_idx = bucket_idx;
      bucket = &(map->buckets_[bucket_idx]);
      set_conflict_id(orig_bucket_idx);
    }
    virtual bool run(DereferenceScope &scope) override {
      switch (status) {
        case FETCH_LOCK:
          goto FETCH_LOCK;
      }

      //! 1. key exists
      bucket->spin.lock(scope);
      bitmap = bucket->load_bitmap();
      while (bitmap) {
        {
          auto offset = __builtin_ctz(bitmap);
          BucketEntry *entry = &bucket[offset];
          bitmap ^= (1 << offset);
          bool at_local = data.async_fetch(entry->ptr, scope);
          if (!at_local) {
            status = FETCH_LOCK;
            return false;
          }
        }
      FETCH_LOCK:
        if (data->key == key) {
          data.as_mut()->val = std::move(val);
          bucket->spin.unlock();
          cont(true);
          return true;
        }
      }

      //! key not exists
      // find a new bucket that not used
      while (bucket_idx < map->kNumEntries_) {
        if (map->buckets_[bucket_idx].cas_busy()) break;
        bucket_idx++;
      }
      if (bucket_idx == map->kNumEntries_) {
        bucket->spin.unlock();
        ERROR("map is full!");
        cont(false);
        return true;
      }

      uint32_t distance_to_orig_bucket;
      while ((distance_to_orig_bucket = bucket_idx - orig_bucket_idx) >=
             map->kNeighborhood) {
        // Try to see if we can move things backward.
        uint32_t distance;
        for (distance = kNeighborhood - 1; distance > 0; distance--) {
          uint32_t idx = bucket_idx - distance;
          BucketEntry *anchor_entry = &(map->buckets_[idx]);
          if (!anchor_entry->load_bitmap()) {
            continue;
          }

          // Lock and recheck bitmap.
          anchor_entry->spin.lock(scope);
          auto bitmap = anchor_entry->load_bitmap();
          if (!bitmap) {
            anchor_entry->spin.unlock();
            continue;
          }

          // Get the offset of the first entry within the bucket.
          auto offset = __builtin_ctz(bitmap);
          if (idx + offset >= bucket_idx) {
            anchor_entry->spin.unlock();
            continue;
          }

          // Swap entry [closest_bucket + offset] and [bucket_idx]
          auto *from_entry = &(map->buckets_[idx + offset]);
          auto *to_entry = &(map->buckets_[bucket_idx]);

          from_entry->ptr.atomic_move_to_and_set_busy(to_entry->ptr);
          assert(!anchor_entry->has_bitmap(1u << distance));
          anchor_entry->add_bitmap(1u << distance);
          anchor_entry->set_timestamp(anchor_entry->get_timestamp() + 1);

          // from_entry->set_busy();
          assert(anchor_entry->has_bitmap(1u << offset));
          anchor_entry->remove_bitmap(1u << offset);

          // Jump backward.
          bucket_idx = idx + offset;
          anchor_entry->spin.unlock();
          break;
        }

        if (!distance) {
          bucket->spin.unlock();
          ERROR("bucket cant move!");
          cont(false);
          return true;
        }
      }

      // Allocate memory.
      BucketEntry *final_entry = &(map->buckets_[bucket_idx]);
      LiteAccessor<KVData, true> data =
          final_entry->ptr.allocate_lite_from_busy(scope);
      map->size++;

      // Write object.
      data->key = std::move(key);
      data->val = std::move(val);
      map->invoke_allocation_hook(final_entry->ptr.obj());

      // Update the bitmap of the final bucket.
      assert(!bucket->has_bitmap(1u << distance_to_orig_bucket));
      bucket->add_bitmap(1u << distance_to_orig_bucket);
      bucket->bump_timestamp();

      bucket->spin.unlock();
      cont(true);
      return true;
    }
  };
};

template <typename Key, typename Val, typename Hash>
inline ConcurrentHashMap<Key, Val, Hash>::ConcurrentHashMap(
    uint32_t num_entries_shift, object_allocated_hook_t object_allocated_hook)
    : kHashMask_((1 << num_entries_shift) - 1),
      kNumEntries_((1 << num_entries_shift) + kNeighborhood),
      object_allocated_hook_(object_allocated_hook),
      size(0) {
  assert(((kHashMask_ + 1) >> num_entries_shift) == 1);
  buckets_.reset(new BucketEntry[kNumEntries_]);
}

template <typename Key, typename Val, typename Hash>
inline void ConcurrentHashMap<Key, Val, Hash>::do_remove(BucketEntry *bucket,
                                                         BucketEntry *entry) {
  entry->ptr.reset();
  auto offset = entry - bucket;
  assert(bucket->has_bitmap(1u << offset));
  bucket->remove_bitmap(1u << offset);
  bucket->bump_timestamp();
}

template <typename Key, typename Val, typename Hash>
inline bool ConcurrentHashMap<Key, Val, Hash>::get(const Key &key, Val *val,
                                                   __DMH__,
                                                   DereferenceScope &scope,
                                                   bool debug_locked) {
  return get_impl<false>(key, val, __on_miss__, scope, debug_locked, nullptr);
}

template <typename Key, typename Val, typename Hash>
template <bool ObserveRemote>
inline bool ConcurrentHashMap<Key, Val, Hash>::get_impl(
    const Key &key, Val *val, __DMH__, DereferenceScope &scope,
    bool debug_locked, bool *was_remote) {
  uint32_t hash = get_hash(key);
  uint32_t bucket_idx = hash & kHashMask_;
  BucketEntry *bucket = &(buckets_[bucket_idx]);

  BucketEntry *entry;
  uint64_t timestamp;
  uint32_t retry_counter = 0;

  auto get_once = [&]<bool Lock>() -> bool {
    if constexpr (Lock) {
      bucket->spin.lock(scope);
    }

    timestamp = bucket->get_timestamp();
    uint32_t bitmap = bucket->load_bitmap();
    while (bitmap) {
      auto offset = __builtin_ctz(bitmap);
      entry = &buckets_[bucket_idx + offset];
      if (!entry->ptr.is_null()) [[likely]] {
        bool remote = false;
        if constexpr (ObserveRemote) {
          remote = entry->ptr.get_entry().load_state().state == cache::REMOTE;
        }
        LiteAccessor<KVData> data = access_entry(entry, __on_miss__, scope);
        if (!data.is_null() && data->key == key) {
          if constexpr (ObserveRemote) *was_remote = remote;
          *val = data->val;
          if constexpr (Lock) {
            bucket->spin.unlock();
          }
          return true;
        }
      }

      bitmap ^= (1 << offset);
    }

    if constexpr (Lock) {
      bucket->spin.unlock();
    }
    return false;
  };

  // Debug-only control: synchronize the snapshot with existing PUT locking.
  if (debug_locked) return get_once.template operator()<true>();

  // fast path
  do {
    if (get_once.template operator()<false>()) {
      return true;
    }
  } while (timestamp != bucket->get_timestamp() &&
           retry_counter++ < kMaxRetries);

  // slow path
  if (timestamp != bucket->get_timestamp()) {
    if (get_once.template operator()<true>()) {
      return true;
    }
  }

  return false;
}

template <typename Key, typename Val, typename Hash>
inline bool ConcurrentHashMap<Key, Val, Hash>::put(const Key &key, Val val,
                                                   __DMH__,
                                                   DereferenceScope &scope) {
  return put_impl(key, std::move(val), __on_miss__, scope, nullptr, 0);
}

template <typename Key, typename Val, typename Hash>
inline bool ConcurrentHashMap<Key, Val, Hash>::put_recomputable(
    const Key &key, Val val, const recompute::Inputs &inputs,
    uint64_t locator, __DMH__, DereferenceScope &scope) {
  return put_impl(key, std::move(val), __on_miss__, scope, &inputs, locator);
}

template <typename Key, typename Val, typename Hash>
template <typename Combine>
inline bool ConcurrentHashMap<Key, Val, Hash>::put_impl(
    const Key &key, Val val, __DMH__, DereferenceScope &scope,
    const recompute::Inputs *recipe_inputs, uint64_t recipe_arg,
    Combine combine) {
  constexpr bool merging = !std::is_same_v<Combine, std::nullptr_t>;
  // 1. get bucket index
  uint32_t hash = get_hash(key);
  uint32_t bucket_idx = hash & kHashMask_;
  BucketEntry *bucket = &(buckets_[bucket_idx]);
  uint32_t orig_bucket_idx = bucket_idx;

  bucket->spin.lock(scope, merging);

  uint32_t bitmap = bucket->load_bitmap();
  while (bitmap) {
    auto offset = __builtin_ctz(bitmap);
    BucketEntry *entry = bucket + offset;
    assert(!entry->ptr.is_null());
    LiteAccessor<KVData> data = access_entry(entry, __on_miss__, scope);

    // 2.1 key exists, update
    if (data->key == key) {
      // Re-enter through the runtime's mutable dereference path instead
      // of upgrading a read accessor in place.  Selective-backup mode
      // must invalidate a retained remote copy before this write; the
      // mutable path owns that state transition and its move-lock.
      if (deref_stats_enabled()) {
        bool at_local = cache::at_local(entry->ptr.obj());
        record_deref(at_local);
      }
      auto mutable_data = entry->ptr.template access<true>(__on_miss__, scope);
      if constexpr (merging) combine(val, std::as_const(mutable_data->val));
      mutable_data->val = std::move(val);
      bucket->spin.unlock();
      return true;
    }
    bitmap ^= (1 << offset);
  }

  // 2.2 not exists, find empty slot to insert
  while (bucket_idx < kNumEntries_) {
    if (buckets_[bucket_idx].cas_busy()) break;
    bucket_idx++;
  }

  // 2.3 buckets full, can not insert
  if (bucket_idx == kNumEntries_) {
    bucket->spin.unlock();
    ERROR("bucket full!");
    return false;
  }

  // 2.4 buckets not full, move this bucket to the neighborhood
  uint32_t distance_to_orig_bucket;
  while ((distance_to_orig_bucket = bucket_idx - orig_bucket_idx) >=
         kNeighborhood) {
    // Try to see if we can move things backward.
    uint32_t distance;
    for (distance = kNeighborhood - 1; distance > 0; distance--) {
      uint32_t idx = bucket_idx - distance;
      BucketEntry *anchor_entry = &(buckets_[idx]);
      if (!anchor_entry->load_bitmap()) {
        continue;
      }

      // Lock and recheck bitmap.
      anchor_entry->spin.lock(scope, merging);
      auto bitmap = anchor_entry->load_bitmap();
      if (!bitmap) {
        anchor_entry->spin.unlock();
        continue;
      }

      // Get the offset of the first entry within the bucket.
      auto offset = __builtin_ctz(bitmap);
      if (idx + offset >= bucket_idx) {
        anchor_entry->spin.unlock();
        continue;
      }

      // Swap entry [closest_bucket + offset] and [bucket_idx]
      auto *from_entry = &buckets_[idx + offset];
      auto *to_entry = &buckets_[bucket_idx];

      // now, to is busy, from is valid
      from_entry->ptr.atomic_move_to_and_set_busy(to_entry->ptr);
      // now, from is busy, to is valid
      assert(!anchor_entry->has_bitmap(1u << distance));
      anchor_entry->add_bitmap(1u << distance);
      anchor_entry->set_timestamp(anchor_entry->get_timestamp() + 1);

      assert(anchor_entry->has_bitmap(1u << offset));
      anchor_entry->remove_bitmap(1u << offset);

      // Jump backward.
      bucket_idx = idx + offset;
      anchor_entry->spin.unlock();
      break;
    }

    if (!distance) {
      bucket->spin.unlock();
      ERROR("bucket cant move!");
      return false;
    }
  }
  // now, buckets_[bucket_idx] is busy

  // Allocate memory.
  BucketEntry *final_entry = &buckets_[bucket_idx];
  LiteAccessor<KVData, true> data =
      final_entry->ptr.allocate_lite_from_busy(scope);
  size++;

  // Write object.
  data->key = key;
  data->val = std::move(val);
  invoke_allocation_hook(final_entry->ptr.obj());
  if (recipe_inputs != nullptr) {
    scope.mark_recomputable(final_entry->ptr.obj(), *recipe_inputs,
                            &recompute::PartitionRecipes::replay,
                            recipe_arg);
  }

  // Update the bitmap of the final bucket.
  assert(!bucket->has_bitmap(1u << distance_to_orig_bucket));
  bucket->add_bitmap(1u << distance_to_orig_bucket);
  bucket->bump_timestamp();

  bucket->spin.unlock();

  return true;
}

template <typename Key, typename Val, typename Hash>
inline bool ConcurrentHashMap<Key, Val, Hash>::remove(const Key &key, __DMH__,
                                                      DereferenceScope &scope) {
  uint32_t hash = get_hash(key);
  uint32_t bucket_idx = hash & kHashMask_;
  auto *bucket = &(buckets_[bucket_idx]);

  bucket->spin.lock(scope);

  uint32_t bitmap = bucket->load_bitmap();
  while (bitmap) {
    auto offset = __builtin_ctz(bitmap);
    BucketEntry *entry = &buckets_[bucket_idx + offset];
    assert(!entry->ptr.is_null());
    LiteAccessor<KVData> data = access_entry(entry, __on_miss__, scope);

    if (data->key == key) {
      size--;
      do_remove(bucket, entry);
      bucket->spin.unlock();
      return true;
    }
    bitmap ^= (1 << offset);
  }

  bucket->spin.unlock();
  return false;
}

template <typename Key, typename Val, typename Hash>
template <typename Fn>
inline void ConcurrentHashMap<Key, Val, Hash>::for_each_locked(
    Fn &&fn, __DMH__, DereferenceScope &scope, LockedScanStats *stats) {
  const bool timed = stats != nullptr;
  const auto wall_begin = std::chrono::steady_clock::now();
  const uint64_t ticks_begin = timed ? get_cycles() : 0;
  uint64_t access_ticks = 0, callback_ticks = 0, visited = 0;
  for (uint32_t bucket_idx = 0; bucket_idx <= kHashMask_; ++bucket_idx) {
    BucketEntry *bucket = &(buckets_[bucket_idx]);
    bucket->spin.lock(scope);
    uint32_t bitmap = bucket->load_bitmap();
    while (bitmap) {
      auto offset = __builtin_ctz(bitmap);
      BucketEntry *entry = &buckets_[bucket_idx + offset];
      if (!entry->ptr.is_null()) [[likely]] {
        const uint64_t access_begin = timed ? get_cycles() : 0;
        LiteAccessor<KVData> data = access_entry(entry, __on_miss__, scope);
        if (timed) access_ticks += get_cycles() - access_begin;
        if (!data.is_null()) {
          const uint64_t callback_begin = timed ? get_cycles() : 0;
          fn(data->key, data->val, scope);
          if (timed) {
            callback_ticks += get_cycles() - callback_begin;
            ++visited;
          }
        }
      }
      bitmap ^= (1 << offset);
    }
    bucket->spin.unlock();
  }
  if (timed) {
    stats->items_visited = visited;
    stats->total_cycles = get_cycles() - ticks_begin;
    stats->elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      wall_begin)
            .count();
    stats->access_cycles = access_ticks;
    stats->callback_cycles = callback_ticks;
  }
}

template <typename Key, typename Val, typename Hash>
template <typename Fn>
inline ParallelScanStats
ConcurrentHashMap<Key, Val, Hash>::for_each_readonly_parallel(
    Fn &&fn, size_t readers, size_t read_window) {
  assert(readers > 1);
  read_window = std::clamp<size_t>(read_window, 1, kReadWindowLimit);
  constexpr size_t batch_limit = 65536;
  using Item = std::pair<Key, Val>;
  std::vector<BucketEntry *> entries;
  entries.reserve(batch_limit);
  std::vector<Item> items(batch_limit);
  uint32_t next_bucket = 0;
  size_t visited = 0, batches = 0, peak_items = 0;
  double gather_s = 0, fetch_s = 0, callback_s = 0;
  int64_t fetch_reads = 0, fetch_read_bytes = 0;
  int64_t fetch_writes = 0, fetch_write_bytes = 0;
  const auto start = std::chrono::steady_clock::now();
  while (next_bucket <= kHashMask_) {
    entries.clear();
    auto part_start = std::chrono::steady_clock::now();
    {
      // Do not keep this scope alive while joining reader fibres: the
      // parent would otherwise prevent old epochs from draining.
      RootDereferenceScope scope;
      while (next_bucket <= kHashMask_ &&
             entries.size() + kNeighborhood <= batch_limit) {
        BucketEntry *bucket = &buckets_[next_bucket];
        bucket->spin.lock(scope);
        uint32_t bitmap = bucket->load_bitmap();
        while (bitmap) {
          const auto offset = __builtin_ctz(bitmap);
          BucketEntry *entry = &buckets_[next_bucket + offset];
          if (!entry->ptr.is_null()) entries.push_back(entry);
          bitmap ^= (1u << offset);
        }
        bucket->spin.unlock();
        ++next_bucket;
      }
    }
    gather_s += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              part_start)
                    .count();
    if (entries.empty()) break;
    const auto r0 = profile::collect_rdma_read_post_count();
    const auto rb0 = profile::collect_rdma_read_post_bytes();
    const auto w0 = profile::collect_rdma_write_post_count();
    const auto wb0 = profile::collect_rdma_write_post_bytes();
    part_start = std::chrono::steady_clock::now();
    const size_t windows = (entries.size() + read_window - 1) / read_window;
    uthread::parallel_for_with_scope<1>(
        readers, windows, [&](size_t window, auto &scope) {
          const size_t first = window * read_window;
          const size_t end = std::min(first + read_window, entries.size());
          copy_read_window(entries.data() + first, end - first,
                           items.data() + first, scope);
        });
    const auto fetch_stop = std::chrono::steady_clock::now();
    fetch_s += std::chrono::duration<double>(fetch_stop - part_start).count();
    fetch_reads += profile::collect_rdma_read_post_count() - r0;
    fetch_read_bytes += profile::collect_rdma_read_post_bytes() - rb0;
    fetch_writes += profile::collect_rdma_write_post_count() - w0;
    fetch_write_bytes += profile::collect_rdma_write_post_bytes() - wb0;
    part_start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < entries.size(); ++i) {
      fn(items[i].first, items[i].second);
    }
    callback_s += std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - part_start)
                      .count();
    visited += entries.size();
    peak_items = std::max(peak_items, entries.size());
    ++batches;
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  ParallelScanStats stats;
  stats.readers = readers;
  stats.items_visited = visited;
  stats.batches = batches;
  stats.batch_limit = batch_limit;
  stats.peak_items = peak_items;
  stats.staging_capacity_bytes =
      items.capacity() * sizeof(Item) +
      entries.capacity() * sizeof(BucketEntry *);
  stats.elapsed_seconds = seconds;
  stats.gather_seconds = gather_s;
  stats.fetch_seconds = fetch_s;
  stats.callback_seconds = callback_s;
  stats.rdma_read_posts = fetch_reads;
  stats.rdma_read_bytes = fetch_read_bytes;
  stats.rdma_write_posts = fetch_writes;
  stats.rdma_write_bytes = fetch_write_bytes;
  return stats;
}

template <typename Key, typename Val, typename Hash>
template <typename Fn>
inline void ConcurrentHashMap<Key, Val, Hash>::for_each_snapshot(
    Fn &&fn, __DMH__, DereferenceScope &scope) {
  static std::atomic_uint64_t diag_next_call{0};
  const bool diag_enabled =
      std::getenv("FARLIB_HASHMAP_SNAPSHOT_DIAG") != nullptr;
  const bool progress_enabled =
      std::getenv("FARLIB_HASHMAP_PROGRESS_DIAG") != nullptr;
  const bool phase_enabled =
      std::getenv("FARLIB_HASHMAP_PHASE_DIAG") != nullptr;
  auto env_u64 = [](const char *name, uint64_t fallback) {
    const char *value = std::getenv(name);
    return value ? std::strtoull(value, nullptr, 0) : fallback;
  };
  const uint64_t slow_phase_cycles =
      env_u64("FARLIB_HASHMAP_PHASE_DIAG_SLOW_CYCLES", 1000000000ull);
  const uint64_t diag_call =
      (diag_enabled || progress_enabled || phase_enabled)
          ? diag_next_call.fetch_add(1, std::memory_order_relaxed)
          : 0;
  uint64_t visited = 0;
  uint64_t remote_seen = 0;
  uint64_t progress_start = progress_enabled ? __rdtsc() : 0;
  uint64_t progress_last = progress_start;
  auto log_phase = [&](const char *phase, uint32_t bucket, uint32_t offset,
                       uint64_t cycles, uint64_t extra0 = 0,
                       uint64_t extra1 = 0) {
    std::fprintf(
        stderr,
        "hashmap_phase call=%lu map=%p phase=%s bucket=%u "
        "offset=%u visited=%lu remote=%lu cycles=%lu extra0=%lu "
        "extra1=%lu\n",
        static_cast<unsigned long>(diag_call), static_cast<void *>(this), phase,
        bucket, static_cast<unsigned>(offset),
        static_cast<unsigned long>(visited),
        static_cast<unsigned long>(remote_seen),
        static_cast<unsigned long>(cycles), static_cast<unsigned long>(extra0),
        static_cast<unsigned long>(extra1));
  };
  if (diag_enabled || progress_enabled || phase_enabled) {
    std::fprintf(
        stderr,
        "hashmap_snapshot_diag begin call=%lu map=%p buckets=%u size=%zu\n",
        static_cast<unsigned long>(diag_call), static_cast<void *>(this),
        kNumEntries_, size.load(std::memory_order_relaxed));
  }
  using Item = std::pair<Key, Val>;
  std::vector<Item> batch;
  batch.reserve(kNeighborhood);
  for (uint32_t bucket_idx = 0; bucket_idx <= kHashMask_; ++bucket_idx) {
    if (diag_enabled && ((bucket_idx & ((1u << 15) - 1)) == 0)) {
      std::fprintf(stderr,
                   "hashmap_snapshot_diag bucket call=%lu map=%p bucket=%u\n",
                   static_cast<unsigned long>(diag_call),
                   static_cast<void *>(this), bucket_idx);
    }
    if (progress_enabled && ((bucket_idx & ((1u << 15) - 1)) == 0)) {
      uint64_t now = __rdtsc();
      std::fprintf(
          stderr,
          "hashmap_progress call=%lu map=%p bucket=%u visited=%lu remote=%lu delta_cycles=%lu total_cycles=%lu\n",
          static_cast<unsigned long>(diag_call), static_cast<void *>(this),
          bucket_idx, static_cast<unsigned long>(visited),
          static_cast<unsigned long>(remote_seen),
          static_cast<unsigned long>(now - progress_last),
          static_cast<unsigned long>(now - progress_start));
      progress_last = now;
    }
    BucketEntry *bucket = &(buckets_[bucket_idx]);
    uint64_t lock_start = phase_enabled ? __rdtsc() : 0;
    {
      SpinlockDiagScope lock_diag("hashmap_snapshot_bucket",
                                  reinterpret_cast<uintptr_t>(this),
                                  bucket_idx);
      bucket->spin.lock(scope);
    }
    if (phase_enabled) {
      uint64_t cycles = __rdtsc() - lock_start;
      if (cycles >= slow_phase_cycles) {
        log_phase("bucket_lock", bucket_idx, 0, cycles,
                  reinterpret_cast<uintptr_t>(&bucket->spin));
      }
    }
    batch.clear();
    uint32_t bitmap = bucket->load_bitmap();
    while (bitmap) {
      auto offset = __builtin_ctz(bitmap);
      BucketEntry *entry = &buckets_[bucket_idx + offset];
      if (!entry->ptr.is_null()) [[likely]] {
        ++visited;
        bool entry_at_local = cache::at_local(entry->ptr.obj());
        if (!entry_at_local) {
          ++remote_seen;
        }
        if (diag_enabled && !entry_at_local) {
          std::fprintf(
              stderr,
              "hashmap_snapshot_diag remote_before call=%lu map=%p bucket=%u offset=%u obj=%lu\n",
              static_cast<unsigned long>(diag_call), static_cast<void *>(this),
              bucket_idx, static_cast<unsigned>(offset),
              static_cast<unsigned long>(entry->ptr.obj().to_uint64_t()));
        }
        uint64_t access_start =
            (progress_enabled || phase_enabled) ? __rdtsc() : 0;
        LiteAccessor<KVData> data;
        {
          SpinlockDiagScope access_diag(
              "hashmap_snapshot_access", reinterpret_cast<uintptr_t>(this),
              (static_cast<uint64_t>(bucket_idx) << 32) | offset);
          data = access_entry(entry, __on_miss__, scope);
        }
        if (progress_enabled || phase_enabled) {
          uint64_t access_cycles = __rdtsc() - access_start;
          if (access_cycles >= slow_phase_cycles) {
            if (progress_enabled) {
              std::fprintf(
                  stderr,
                  "hashmap_slow_access call=%lu map=%p bucket=%u offset=%u obj=%lu was_local=%d cycles=%lu\n",
                  static_cast<unsigned long>(diag_call),
                  static_cast<void *>(this), bucket_idx,
                  static_cast<unsigned>(offset),
                  static_cast<unsigned long>(entry->ptr.obj().to_uint64_t()),
                  entry_at_local ? 1 : 0,
                  static_cast<unsigned long>(access_cycles));
            }
            if (phase_enabled) {
              log_phase("entry_access", bucket_idx, offset, access_cycles,
                        entry->ptr.obj().to_uint64_t(), entry_at_local ? 1 : 0);
            }
          }
        }
        if (diag_enabled && !cache::at_local(entry->ptr.obj())) {
          std::fprintf(
              stderr,
              "hashmap_snapshot_diag remote_after call=%lu map=%p bucket=%u offset=%u obj=%lu null=%d\n",
              static_cast<unsigned long>(diag_call), static_cast<void *>(this),
              bucket_idx, static_cast<unsigned>(offset),
              static_cast<unsigned long>(entry->ptr.obj().to_uint64_t()),
              data.is_null() ? 1 : 0);
        }
        if (!data.is_null()) {
          batch.emplace_back(data->key, data->val);
        }
      }
      bitmap ^= (1 << offset);
    }
    bucket->spin.unlock();
    for (auto &item : batch) {
      uint64_t callback_start = phase_enabled ? __rdtsc() : 0;
      {
        SpinlockDiagScope callback_diag("hashmap_snapshot_callback",
                                        reinterpret_cast<uintptr_t>(this),
                                        bucket_idx);
        fn(item.first, item.second, scope);
      }
      if (phase_enabled) {
        uint64_t cycles = __rdtsc() - callback_start;
        if (cycles >= slow_phase_cycles) {
          log_phase("callback", bucket_idx, 0, cycles, batch.size());
        }
      }
    }
  }
  if (diag_enabled || progress_enabled || phase_enabled) {
    std::fprintf(
        stderr,
        "hashmap_snapshot_diag end call=%lu map=%p visited=%lu remote=%lu\n",
        static_cast<unsigned long>(diag_call), static_cast<void *>(this),
        static_cast<unsigned long>(visited),
        static_cast<unsigned long>(remote_seen));
  }
}

}  // namespace starfish
