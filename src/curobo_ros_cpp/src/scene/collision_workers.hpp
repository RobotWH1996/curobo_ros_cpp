// SPDX-License-Identifier: Apache-2.0
// 批量 FCL 轨迹检查使用的常驻工作线程池。
#pragma once
#include "curobo_ros_cpp/robot_model.hpp"
#include <condition_variable>
#include <functional>
#include <thread>

namespace curobo_ros_cpp {

struct RobotModel::BatchPool {
  explicit BatchPool(unsigned max_workers) {
    threads.reserve(max_workers > 1 ? max_workers - 1 : 0);
    for (unsigned id = 1; id < max_workers; ++id) {
      threads.emplace_back([this, id] {
        uint64_t seen = 0;
        while (true) {
          std::function<void(unsigned)> fn;
          {
            std::unique_lock<std::mutex> lock(mutex);
            start_cv.wait(lock, [&] { return stop || epoch != seen; });
            if (stop) return;
            seen = epoch;
            if (id < active_workers) fn = task;
          }
          if (fn) {
            fn(id);
            std::lock_guard<std::mutex> lock(mutex);
            if (--remaining == 0) done_cv.notify_one();
          }
        }
      });
    }
  }

  ~BatchPool() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      stop = true;
    }
    start_cv.notify_all();
    for (auto &thread : threads)
      if (thread.joinable()) thread.join();
  }

  void run(unsigned num_workers, const std::function<void(unsigned)> &fn) {
    if (num_workers <= 1) {
      fn(0);
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex);
      task = fn;
      active_workers = num_workers;
      remaining = num_workers - 1;
      ++epoch;
    }
    start_cv.notify_all();
    fn(0);
    std::unique_lock<std::mutex> lock(mutex);
    done_cv.wait(lock, [&] { return remaining == 0; });
    task = nullptr;
  }

  std::mutex mutex;
  std::condition_variable start_cv;
  std::condition_variable done_cv;
  std::function<void(unsigned)> task;
  uint64_t epoch = 0;
  unsigned active_workers = 0;
  unsigned remaining = 0;
  bool stop = false;
  std::vector<std::thread> threads;
};

}  // namespace curobo_ros_cpp
