#pragma once

#include <cstddef>
#include <cstdio>
#include <pthread.h>

namespace starfish::rdma {

// Linux comm includes a trailing NUL in its 16-byte limit. A label identifies
// a registered OS worker, not a fibre that can move between workers.
struct WorkerLabel {
  char name[16]{};
  bool application;
  std::size_t index;

  WorkerLabel(std::size_t client, std::size_t app_count)
      : application(client < app_count),
        index(application ? client : client - app_count) {
    const int n = std::snprintf(name, sizeof(name), "sf-%s-%zu",
                                application ? "app" : "bg", client);
    if (n < 0 || static_cast<std::size_t>(n) >= sizeof(name)) name[0] = '\0';
  }

  bool apply(pthread_t thread) const {
    return name[0] && pthread_setname_np(thread, name) == 0;
  }
};

}  // namespace starfish::rdma
