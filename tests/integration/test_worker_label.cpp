#include "transport/rdma/worker_label.hpp"

#include <atomic>
#include <cassert>
#include <cstring>
#include <limits>
#include <thread>

using starfish::rdma::WorkerLabel;

int main() {
  WorkerLabel app(14, 15), bg(15, 15), last(19, 15);
  assert(app.application && app.index == 14);
  assert(!bg.application && bg.index == 0);
  assert(!last.application && last.index == 4);
  assert(std::strcmp(app.name, "sf-app-14") == 0);
  assert(std::strcmp(bg.name, "sf-bg-15") == 0);
  assert(std::strcmp(last.name, "sf-bg-19") == 0);

  // A generator may never create an RDMA connection or issue a request.
  // The actual pthread must still see its registration label.
  std::atomic<bool> labeled{false};
  auto observe = [&](const char* expected) {
    while (!labeled.load(std::memory_order_acquire)) std::this_thread::yield();
    char name[16]{};
    assert(pthread_getname_np(pthread_self(), name, sizeof(name)) == 0);
    assert(std::strcmp(name, expected) == 0);
  };
  std::thread generator(observe, "sf-app-14");
  std::thread evacuator(observe, "sf-bg-15");
  assert(app.apply(generator.native_handle()));
  assert(bg.apply(evacuator.native_handle()));
  if constexpr (sizeof(std::size_t) >= 8) {
    const WorkerLabel overflow(std::numeric_limits<std::size_t>::max(), 15);
    assert(!overflow.apply(generator.native_handle()));
  }
  labeled.store(true, std::memory_order_release);
  generator.join();
  evacuator.join();
}
