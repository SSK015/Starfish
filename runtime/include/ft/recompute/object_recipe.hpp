#pragma once

// Typed remote objects for paper-style, single-output recomputation. Replay
// fetches protected inputs from their far objects under the active scope and
// publishes a private result only when the original computation succeeds.
#include "lib/debug.hpp"
#include "mm/cache/accessor.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <chrono>
#include <functional>
#include <iostream>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace starfish::recompute {

class RecipeDependent {
 public:
  virtual ~RecipeDependent() = default;
  virtual bool protect_for_input_mutation(cache::DereferenceScope &) = 0;
};

template <typename T>
struct RemoteObjectState {
  static constexpr uint32_t kWriter = uint32_t{1} << 31;
  static constexpr uint32_t kReaders = kWriter - 1;

  cache::UniqueFarPtr<T> object;
  // One atomic arbitrates input-read leases against mutable accessors.
  std::atomic<uint32_t> recipe_access{0};
  // Typed mutation is rare and serialized per handle; this also prevents an
  // output writer racing the input-mutation protection barrier.
  static constexpr uint32_t kMutationWriter = uint32_t{1} << 31;
  static constexpr uint32_t kMutationReaders = kMutationWriter - 1;
  std::atomic<uint32_t> mutation_access{0};
  std::mutex dependents_mutex;
  struct DependentLink {
    RecipeDependent *identity;
    std::weak_ptr<RecipeDependent> recipe;
  };
  std::vector<DependentLink> dependents;

  bool try_lock_mutation() noexcept {
    uint32_t expected = 0;
    return mutation_access.compare_exchange_strong(
        expected, kMutationWriter, std::memory_order_acq_rel,
        std::memory_order_acquire);
  }
  bool try_lock_read() noexcept {
    auto state = mutation_access.load(std::memory_order_acquire);
    while ((state & kMutationWriter) == 0) {
      if ((state & kMutationReaders) == kMutationReaders) return false;
      if (mutation_access.compare_exchange_weak(
              state, state + 1, std::memory_order_acq_rel,
              std::memory_order_acquire))
        return true;
    }
    return false;
  }
  void unlock_mutation() noexcept {
    const auto previous =
        mutation_access.exchange(0, std::memory_order_release);
    ASSERT(previous == kMutationWriter);
  }
  void unlock_read() noexcept {
    const auto previous =
        mutation_access.fetch_sub(1, std::memory_order_release);
    ASSERT((previous & kMutationReaders) != 0);
    ASSERT((previous & kMutationWriter) == 0);
  }

  bool acquire_recipe_reader() noexcept {
    auto state = recipe_access.load(std::memory_order_acquire);
    while ((state & kWriter) == 0) {
      if ((state & kReaders) == kReaders) return false;
      if (recipe_access.compare_exchange_weak(
              state, state + 1, std::memory_order_acq_rel,
              std::memory_order_acquire))
        return true;
    }
    return false;
  }
  void release_recipe_reader() noexcept {
    const auto previous =
        recipe_access.fetch_sub(1, std::memory_order_release);
    ASSERT((previous & kReaders) != 0);
  }
  bool register_recipe_dependent(
      const std::shared_ptr<RecipeDependent> &dependent) {
    std::lock_guard<std::mutex> guard(dependents_mutex);
    if (!acquire_recipe_reader()) return false;
    try {
      dependents.push_back({dependent.get(), dependent});
    } catch (...) {
      release_recipe_reader();
      throw;
    }
    return true;
  }
  void unregister_recipe_dependent(RecipeDependent *dependent) noexcept {
    std::lock_guard<std::mutex> guard(dependents_mutex);
    dependents.erase(
        std::remove_if(dependents.begin(), dependents.end(),
                       [dependent](const DependentLink &link) {
                         return link.identity == dependent;
                       }),
        dependents.end());
  }
  // Close registration before taking the reverse-dependency snapshot. The
  // writer bit coexists with the current reader count until protection drops
  // every dependent recipe's input lease.
  bool begin_writer_gate(
      std::vector<std::shared_ptr<RecipeDependent>> &snapshot) {
    std::lock_guard<std::mutex> guard(dependents_mutex);
    auto state = recipe_access.load(std::memory_order_acquire);
    if ((state & kWriter) != 0) return false;
    for (;;) {
      if (recipe_access.compare_exchange_weak(
              state, state | kWriter, std::memory_order_acq_rel,
              std::memory_order_acquire))
        break;
      if ((state & kWriter) != 0) return false;
    }
    try {
      for (const auto &link : dependents) {
        if (auto dependent = link.recipe.lock())
          snapshot.emplace_back(std::move(dependent));
      }
      dependents.erase(
          std::remove_if(dependents.begin(), dependents.end(),
                         [](const DependentLink &link) {
                           return link.recipe.expired();
                         }),
          dependents.end());
    } catch (...) {
      release_writer();
      throw;
    }
    return true;
  }
  uint32_t recipe_reader_count() const noexcept {
    return recipe_access.load(std::memory_order_acquire) & kReaders;
  }
  bool acquire_writer() noexcept {
    uint32_t expected = 0;
    return recipe_access.compare_exchange_strong(
        expected, kWriter, std::memory_order_acq_rel,
        std::memory_order_acquire);
  }
  void release_writer() noexcept {
    auto state = recipe_access.load(std::memory_order_acquire);
    while ((state & kWriter) != 0) {
      if (recipe_access.compare_exchange_weak(
              state, state & kReaders, std::memory_order_acq_rel,
              std::memory_order_acquire))
        return;
    }
    ASSERT(false);
  }
};

template <typename T>
struct RemoteObjectWriteLease {
  std::shared_ptr<RemoteObjectState<T>> state;
  bool mutation_lock_owned{false};
  explicit RemoteObjectWriteLease(
      std::shared_ptr<RemoteObjectState<T>> value,
      bool owns_mutation_lock = false) noexcept
      : state(std::move(value)), mutation_lock_owned(owns_mutation_lock) {}
  ~RemoteObjectWriteLease() {
    if (state) {
      state->release_writer();
      if (mutation_lock_owned) state->unlock_mutation();
    }
  }
};

template <typename T>
struct RemoteObjectMutationAttempt {
  std::shared_ptr<RemoteObjectState<T>> state;
  bool mutation_lock_owned{false};
  bool writer_owned{false};

  explicit RemoteObjectMutationAttempt(
      std::shared_ptr<RemoteObjectState<T>> value) noexcept
      : state(std::move(value)),
        mutation_lock_owned(state && state->try_lock_mutation()) {}
  ~RemoteObjectMutationAttempt() {
    if (!state) return;
    if (writer_owned) state->release_writer();
    if (mutation_lock_owned) state->unlock_mutation();
  }
  explicit operator bool() const noexcept { return mutation_lock_owned; }
  bool acquire_writer() noexcept {
    writer_owned = state->acquire_writer();
    return writer_owned;
  }
  bool begin_writer_gate(
      std::vector<std::shared_ptr<RecipeDependent>> &snapshot) {
    writer_owned = state->begin_writer_gate(snapshot);
    return writer_owned;
  }
  std::shared_ptr<RemoteObjectWriteLease<T>> commit() {
    auto lease =
        std::make_shared<RemoteObjectWriteLease<T>>(state, true);
    writer_owned = false;
    mutation_lock_owned = false;
    return lease;
  }
};

template <typename T>
struct RemoteObjectReadLease {
  std::shared_ptr<RemoteObjectState<T>> state;
  explicit RemoteObjectReadLease(
      std::shared_ptr<RemoteObjectState<T>> value) noexcept
      : state(std::move(value)) {}
  ~RemoteObjectReadLease() {
    if (state) state->unlock_read();
  }
};

template <typename T, bool Mut>
class ObjectAccessor {
  using Pointer = std::conditional_t<Mut, T *, const T *>;
  using Reference = std::conditional_t<Mut, T &, const T &>;
  std::shared_ptr<RemoteObjectState<T>> owner_;
  cache::LiteAccessor<T, Mut> accessor_;
  std::shared_ptr<RemoteObjectWriteLease<T>> writer_;
  std::shared_ptr<RemoteObjectReadLease<T>> reader_;
  bool valid_ = false;

  template <typename U> friend class RemoteObject;
  ObjectAccessor(std::shared_ptr<RemoteObjectState<T>> owner,
                 cache::LiteAccessor<T, Mut> accessor,
                 std::shared_ptr<RemoteObjectWriteLease<T>> writer = {},
                 std::shared_ptr<RemoteObjectReadLease<T>> reader = {})
      : owner_(std::move(owner)),
        accessor_(std::move(accessor)),
        writer_(std::move(writer)),
        reader_(std::move(reader)),
        valid_(owner_ != nullptr) {}

 public:
  ObjectAccessor() = default;
  ObjectAccessor(const ObjectAccessor &) = default;
  ObjectAccessor &operator=(const ObjectAccessor &) = default;
  ObjectAccessor(ObjectAccessor &&other) noexcept
      : owner_(std::move(other.owner_)),
        accessor_(std::move(other.accessor_)),
        writer_(std::move(other.writer_)),
        reader_(std::move(other.reader_)),
        valid_(std::exchange(other.valid_, false)) {}
  ObjectAccessor &operator=(ObjectAccessor &&other) noexcept {
    if (this == &other) return *this;
    owner_ = std::move(other.owner_);
    accessor_ = std::move(other.accessor_);
    writer_ = std::move(other.writer_);
    reader_ = std::move(other.reader_);
    valid_ = std::exchange(other.valid_, false);
    return *this;
  }
  bool valid() const noexcept { return valid_; }
  explicit operator bool() const noexcept { return valid(); }
  Reference operator*() const {
    ASSERT(valid_);
    return *accessor_;
  }
  Pointer operator->() const {
    ASSERT(valid_);
    return accessor_.operator->();
  }
};

template <typename T>
class RemoteObject {
  std::shared_ptr<RemoteObjectState<T>> state_ =
      std::make_shared<RemoteObjectState<T>>();

  template <typename U, typename Fn>
  friend bool cache::DereferenceScope::mark_recomputable(
      RemoteObject<U> &, std::initializer_list<RemoteObject<U>>, Fn,
      std::initializer_list<RemoteObject<U>>);

  // Keep the low-level entry identity private; callers use the typed handle.
  cache::far_obj_t obj() const noexcept {
    return state_ ? state_->object.obj() : cache::far_obj_t::null();
  }

 public:
  RemoteObject() = default;
  RemoteObject(const RemoteObject &) = default;
  RemoteObject(RemoteObject &&) noexcept = default;
  RemoteObject &operator=(const RemoteObject &) = default;
  RemoteObject &operator=(RemoteObject &&) noexcept = default;

  bool is_null() const noexcept {
    return !state_ || state_->object.is_null();
  }
  explicit operator bool() const noexcept { return !is_null(); }
  uint64_t object_id() const noexcept { return obj().obj_id; }
  size_t size() const noexcept { return state_ ? state_->object.size() : 0; }
  uint64_t remote_addr() const noexcept {
    return state_ ? state_->object.get_entry().remote_addr()
                  : cache::FarObjectEntry::RemoteAddrInvalid48;
  }
  bool is_remote() const noexcept {
    return state_ &&
           state_->object.get_entry().load_state().state == cache::REMOTE;
  }
  bool remote_invalid() const noexcept {
    return !state_ || state_->object.get_entry().remote_invalid();
  }
  bool has_recompute_recipe() const noexcept {
    return state_ && state_->object.get_entry().has_recompute_recipe();
  }
  bool has_ec_backing() const noexcept {
    return state_ && ::starfish::Cache::get_default()
                         ->has_ec_recompute_recipe_backing(obj());
  }

  template <typename... Args>
  ObjectAccessor<T, true> allocate_lite(cache::DereferenceScope &scope,
                                         Args &&...args) {
    if (!state_) state_ = std::make_shared<RemoteObjectState<T>>();
    RemoteObjectMutationAttempt<T> mutation(state_);
    if (!mutation || !state_->object.is_null() || !mutation.acquire_writer())
      return {};
    auto writer = mutation.commit();
    auto accessor =
        state_->object.allocate_lite(scope, std::forward<Args>(args)...);
    return ObjectAccessor<T, true>(state_, std::move(accessor),
                                   std::move(writer));
  }

  template <bool Mut = false>
  ObjectAccessor<T, Mut> access(cache::DereferenceScope &scope) const {
    if (!state_ || state_->object.is_null()) return {};
    if constexpr (Mut) {
      recompute::RemoteObjectMutationAttempt<T> mutation(state_);
      if (!mutation) return {};
      if (!mutation.acquire_writer()) {
        std::vector<std::shared_ptr<recompute::RecipeDependent>> dependents;
        if (!mutation.begin_writer_gate(dependents)) return {};
        for (const auto &dependent : dependents) {
          if (dependent && !dependent->protect_for_input_mutation(scope)) {
            std::cerr << "recompute.input_mutation_protection_failed object="
                      << obj().obj_id << std::endl;
            return {};
          }
        }
        dependents.clear();
        while (state_->recipe_reader_count() != 0) ::starfish::uthread::yield();
      }
      auto writer = mutation.commit();
      auto accessor = state_->object.template access<true>(scope);
      return ObjectAccessor<T, true>(state_, std::move(accessor),
                                     std::move(writer));
    } else {
      if (!state_->try_lock_read()) return {};
      std::shared_ptr<recompute::RemoteObjectReadLease<T>> reader;
      try {
        reader =
            std::make_shared<recompute::RemoteObjectReadLease<T>>(state_);
      } catch (...) {
        state_->unlock_read();
        throw;
      }
      auto accessor = state_->object.template access<false>(scope);
      return ObjectAccessor<T, false>(state_, std::move(accessor), {},
                                      std::move(reader));
    }
  }
};

template <typename Fn> struct ObjectRecipeFunction;
template <typename Ret, typename... Args>
struct ObjectRecipeFunction<Ret (*)(Args...)> {
  using Return = Ret;
  using Arguments = std::tuple<Args...>;
  static constexpr size_t arity = sizeof...(Args);
};
template <typename Ret, typename... Args>
struct ObjectRecipeFunction<Ret (*)(Args...) noexcept>
    : ObjectRecipeFunction<Ret (*)(Args...)> {};

template <typename T, typename Fn, size_t N>
struct SingleOutputRecipeContext : RecipeDependent {
  Fn callback;
  std::vector<std::shared_ptr<RemoteObjectState<T>>> inputs;
  std::weak_ptr<RemoteObjectState<T>> output;
  std::atomic<bool> protection_replayed{false};
  mutable std::atomic<uint64_t> replay_invocations{0};

  bool protect_for_input_mutation(cache::DereferenceScope &scope) override {
    auto output_state = output.lock();
    if (!output_state || output_state->object.is_null()) return true;
    if (!output_state->try_lock_mutation()) return false;
    struct MutationUnlock {
      std::shared_ptr<RemoteObjectState<T>> state;
      ~MutationUnlock() { state->unlock_mutation(); }
    } mutation_unlock{output_state};
    const auto object = output_state->object.obj();
    auto &entry = output_state->object.get_entry();
    if (!entry.has_recompute_recipe()) return true;

    struct ScopeSuspension {
      cache::DereferenceScope &scope;
      explicit ScopeSuspension(cache::DereferenceScope &value) : scope(value) {
        scope.begin_eviction();
      }
      ~ScopeSuspension() { scope.end_eviction(); }
    } suspended(scope);

    const bool protection_pending =
        entry.has_recompute_recipe() && !entry.is_recomputable();
    auto *cache_instance = ::starfish::Cache::get_default();
    if (!cache_instance->begin_recompute_recipe_protection(object))
      return !entry.has_recompute_recipe();

    const auto before_read = entry.load_state(std::memory_order_acquire);
    if (before_read.state == cache::REMOTE &&
        cache_instance->has_ec_recompute_recipe_backing(object))
      return cache_instance->detach_recompute_recipe_after_protection(object);

    if (before_read.state != cache::REMOTE && !protection_pending) {
      // A pristine resident output is safe in local memory. Drop only its old
      // recipe through the normal mutable path; its next eviction writes EC.
      ::starfish::cache::RootDereferenceScope output_scope;
      ::starfish::cache::LiteAccessor<T, true> writable(
          output_state->object, output_scope, ::starfish::cache::kNoProfile);
      return !writable.is_null() && !entry.has_recompute_recipe();
    }

    const auto replay_count_before_read =
        replay_invocations.load(std::memory_order_acquire);
    {
      ::starfish::cache::RootDereferenceScope replay_scope;
      ::starfish::cache::LiteAccessor<T, false> replayed(
          output_state->object, replay_scope, ::starfish::cache::kNoProfile);
      if (replayed.is_null()) return false;
    }
    const bool recovery_replayed_during_read =
        replay_invocations.load(std::memory_order_acquire) >
        replay_count_before_read;
    if (!protection_replayed.load(std::memory_order_acquire)) {
      if (recovery_replayed_during_read) {
        protection_replayed.store(true, std::memory_order_release);
      } else if (before_read.state == cache::REMOTE || protection_pending) {
        ::starfish::cache::RootDereferenceScope replay_scope;
        if (!cache_instance->replay_recipe_output_for_input_mutation(
                object, replay_scope))
          return false;
        protection_replayed.store(true, std::memory_order_release);
      }
    }

    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline) {
      if (!entry.has_recompute_recipe()) return true;
      if (cache_instance->has_ec_recompute_recipe_backing(object)) {
        if (cache_instance->detach_recompute_recipe_after_protection(object))
          return true;
        ::starfish::uthread::yield();
        continue;
      }
      if (cache_instance->force_recompute_recipe_ec(object) &&
          cache_instance->detach_recompute_recipe_after_protection(object))
        return true;
      ::starfish::uthread::yield();
    }
    std::cerr << "recompute.input_mutation_ec_timeout output="
              << object.obj_id << std::endl;
    return false;
  }

  ~SingleOutputRecipeContext() override {
    for (const auto &input : inputs) {
      input->unregister_recipe_dependent(this);
      input->release_recipe_reader();
    }
  }
};

template <typename T, typename Fn, size_t N, size_t... I>
bool run_single_output_recipe(
    const SingleOutputRecipeContext<T, Fn, N> &context, void *destination,
    size_t bytes, cache::DereferenceScope &scope, std::index_sequence<I...>) {
  if (!destination || bytes != sizeof(T) || context.inputs.size() != N - 1)
    return false;

  T replayed_output{};
  // Copy each input before another fetch can advance this active scope.
  std::array<T, N - 1> input_values{};
  for (size_t i = 0; i < N - 1; ++i) {
    cache::LiteAccessor<T, false> input(
        context.inputs[i]->object, scope, cache::kNoProfile);
    input_values[i] = *input;
  }
  context.replay_invocations.fetch_add(1, std::memory_order_relaxed);
  using Return = typename ObjectRecipeFunction<Fn>::Return;
  if constexpr (std::is_same_v<Return, bool>) {
    if (!context.callback(replayed_output, input_values[I]...)) return false;
  } else {
    static_assert(std::is_same_v<Return, void>,
                  "object callback must return void or bool");
    context.callback(replayed_output, input_values[I]...);
  }
  std::memcpy(destination, &replayed_output, sizeof(T));
  return true;
}

template <typename T, typename Fn, size_t N>
bool replay_single_output(void *destination, size_t bytes, const void *opaque,
                          uint64_t, cache::DereferenceScope *scope) {
  if (!opaque || !scope) return false;
  const auto &context =
      *static_cast<const SingleOutputRecipeContext<T, Fn, N> *>(opaque);
  return run_single_output_recipe(context, destination, bytes, *scope,
                                  std::make_index_sequence<N - 1>{});
}

}  // namespace starfish::recompute

namespace starfish::cache {

template <typename T, typename Fn>
bool DereferenceScope::mark_recomputable(
    recompute::RemoteObject<T> &output,
    std::initializer_list<recompute::RemoteObject<T>> protected_inputs,
    Fn callback,
    std::initializer_list<recompute::RemoteObject<T>> all_objects) {
  using Function = recompute::ObjectRecipeFunction<Fn>;
  constexpr size_t N = Function::arity;
  static_assert(N >= 2, "recipe callback requires output plus input");
  static_assert(std::is_trivially_copyable_v<T> &&
                    std::is_default_constructible_v<T>,
                "recipe objects must be default-constructible and trivially copyable");
  static_assert(std::is_same_v<
                    std::tuple_element_t<0, typename Function::Arguments>, T &>,
                "callback first argument must be mutable output T&");
  static_assert(
      []<size_t... I>(std::index_sequence<I...>) {
        return (std::is_same_v<
                    std::tuple_element_t<I + 1,
                                         typename Function::Arguments>,
                    const T &> && ...);
      }(std::make_index_sequence<N - 1>{}),
      "callback inputs must be const T&");

  if (!callback || output.is_null() || !output.state_) return false;
  recompute::RemoteObjectMutationAttempt<T> output_mutation(output.state_);
  if (!output_mutation || !output_mutation.acquire_writer()) return false;
  auto output_guard = output_mutation.commit();

  const auto &config = ::starfish::get_config();
  if (!config.exclusive_cache || !config.is_ec_batch_mode() ||
      all_objects.size() != N || protected_inputs.size() != N - 1)
    return false;

  std::vector<recompute::RemoteObject<T>> objects(all_objects);
  std::vector<recompute::RemoteObject<T>> dependencies(protected_inputs);
  if (objects.empty() || objects.front().obj() != output.obj() ||
      output.size() != sizeof(T))
    return false;

  for (size_t i = 0; i < objects.size(); ++i) {
    if (objects[i].is_null() || objects[i].size() != sizeof(T)) return false;
    for (size_t j = 0; j < i; ++j)
      if (objects[i].obj().obj_id == objects[j].obj().obj_id) return false;
  }

  auto context =
      std::make_shared<recompute::SingleOutputRecipeContext<T, Fn, N>>();
  context->callback = callback;
  context->output = output.state_;
  context->inputs.reserve(N - 1);
  for (size_t i = 0; i < dependencies.size(); ++i) {
    const auto &dependency = dependencies[i];
    const auto &declared = objects[i + 1];
    if (dependency.is_null() || dependency.obj() != declared.obj() ||
        dependency.obj().obj_id == output.obj().obj_id || !dependency.state_ ||
        dependency.state_->object.is_null())
      return false;

    if (!dependency.state_->register_recipe_dependent(context)) return false;
    context->inputs.push_back(dependency.state_);
  }

  // All mutable writers are excluded while we verify EC-backed inputs.
  for (const auto &input : context->inputs) {
    const auto &entry = input->object.get_entry();
    const auto state = entry.load_state(std::memory_order_acquire);
    if (state.state == cache::FREE || state.state == cache::BUSY ||
        entry.is_recomputable() || entry.has_recompute_recipe())
      return false;
  }

  // Hold every input's registration lock through entry binding. A writer that
  // starts before this point makes registration fail; one that starts after
  // it sees the fully bound recipe in its reverse-dependency snapshot.
  std::vector<recompute::RemoteObjectState<T> *> ordered_inputs;
  ordered_inputs.reserve(context->inputs.size());
  for (const auto &input : context->inputs)
    ordered_inputs.push_back(input.get());
  std::sort(ordered_inputs.begin(), ordered_inputs.end(),
            std::less<recompute::RemoteObjectState<T> *>{});
  ordered_inputs.erase(
      std::unique(ordered_inputs.begin(), ordered_inputs.end()),
      ordered_inputs.end());

  // Allocate the immutable plan before holding registry locks. On every early
  // return, those locks must be destroyed before Inputs can destroy the
  // context and unregister its reverse links.
  auto immutable_context =
      std::shared_ptr<const recompute::SingleOutputRecipeContext<T, Fn, N>>(
          std::move(context));
  auto inputs =
      recompute::Inputs::immutable_compute_owned(std::move(immutable_context));

  std::vector<std::unique_lock<std::mutex>> dependency_locks;
  dependency_locks.reserve(ordered_inputs.size());
  for (auto *input : ordered_inputs)
    dependency_locks.emplace_back(input->dependents_mutex);
  for (const auto *input : ordered_inputs) {
    if ((input->recipe_access.load(std::memory_order_acquire) &
         recompute::RemoteObjectState<T>::kWriter) != 0)
      return false;
  }

  bool bound = false;
  try {
    bound = inputs.valid() &&
            Cache::get_default()->register_recompute_recipe(
                output.obj(), inputs,
                &recompute::replay_single_output<T, Fn, N>, 0);
  } catch (...) {
    dependency_locks.clear();
    throw;
  }
  // On failure, destroying the local Inputs may destroy its context and
  // unregister reverse links, so release the registry locks first.
  dependency_locks.clear();
  return bound;
}

}  // namespace starfish::cache
