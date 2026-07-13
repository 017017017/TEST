#pragma once
// =============================================================
// pure_vo::Queue —— 线程安全的阻塞队列
// 替代 ROS topic：std::mutex + std::condition_variable 实现。
// =============================================================
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>

namespace pure_vo {

template <typename T>
class Queue {
public:
    Queue() = default;
    Queue(const Queue&) = delete;
    Queue& operator=(const Queue&) = delete;

    // 推入一个元素，唤醒一个等待者
    void push(const T& value) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back(value);
        }
        cv_.notify_one();
    }

    void push(T&& value) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back(std::move(value));
        }
        cv_.notify_one();
    }

    // 阻塞式弹出；若队列关闭（close 被调用）且队列为空则返回 nullopt
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return !q_.empty() || closed_; });
        if (q_.empty()) return std::nullopt;  // 关闭 + 空
        T value = std::move(q_.front());
        q_.pop_front();
        return value;
    }

    // 非阻塞尝试弹出
    std::optional<T> tryPop() {
        std::lock_guard<std::mutex> lk(mu_);
        if (q_.empty()) return std::nullopt;
        T value = std::move(q_.front());
        q_.pop_front();
        return value;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return q_.size();
    }

    bool empty() const {
        std::lock_guard<std::mutex> lk(mu_);
        return q_.empty();
    }

    // 关闭队列：唤醒所有等待者，pop() 在队列空时返回 nullopt
    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    void reopen() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = false;
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<T> q_;
    bool closed_{false};
};

}  // namespace pure_vo
