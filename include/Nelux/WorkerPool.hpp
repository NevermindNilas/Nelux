#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

namespace nelux {
// run() calls body(i) for i in [0, n) on up to `width` threads, the caller
// included. The threads start with the first call that needs more than one.
// The workers are leaked on purpose: joining threads from a static destructor
// deadlocks under the Windows loader lock at process exit.
class WorkerPool {
public:
    static void run(int n, int width, const std::function<void(int)>& body)
    {
        width = std::min(width, n);
        if (width <= 1) {
            for (int i = 0; i < n; ++i)
                body(i);
            return;
        }
        static WorkerPool* pool = new WorkerPool();
        pool->runShared(n, std::min(width, pool->workers_ + 1), body);
    }

private:
    void runShared(int n, int width, const std::function<void(int)>& body)
    {
        auto job = std::make_shared<Job>(&body, n);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (int i = 1; i < width; ++i)
                queue_.push_back(job);
        }
        if (width == 2)
            ready_.notify_one();
        else
            ready_.notify_all();
        drain(*job);
        std::unique_lock<std::mutex> lock(job->mutex);
        job->done.wait(lock, [&] { return job->left.load() == 0; });
        if (job->error)
            std::rethrow_exception(job->error);
    }

    struct Job {
        Job(const std::function<void(int)>* body, int n) : body(body), n(n), left(n) {}
        const std::function<void(int)>* body;
        const int n;
        std::atomic<int> next{0};
        std::atomic<int> left;
        std::mutex mutex;
        std::condition_variable done;
        std::exception_ptr error;
    };

    WorkerPool()
    {
        const unsigned cores = std::thread::hardware_concurrency();
        workers_ = static_cast<int>(std::clamp(cores, 2u, 64u)) - 1;
        for (int i = 0; i < workers_; ++i)
            std::thread([this] { work(); }).detach();
    }

    // Claims indices until none are left. A helper that dequeues a finished
    // job claims nothing and never touches body, which the caller owns.
    static void drain(Job& job)
    {
        for (int i; (i = job.next.fetch_add(1)) < job.n;) {
            try {
                (*job.body)(i);
            } catch (...) {
                std::lock_guard<std::mutex> lock(job.mutex);
                if (!job.error)
                    job.error = std::current_exception();
            }
            if (job.left.fetch_sub(1) == 1) {
                std::lock_guard<std::mutex> lock(job.mutex);
                job.done.notify_all();
            }
        }
    }

    void work()
    {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [&] { return !queue_.empty(); });
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            drain(*job);
        }
    }

    int workers_ = 0;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::shared_ptr<Job>> queue_;
};
} // namespace nelux
