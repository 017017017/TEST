#pragma once
// =============================================================
// pure_vo::TicToc —— 简易 RAII 计时器（毫秒）
// =============================================================
#include <chrono>

namespace pure_vo {

class TicToc {
public:
    TicToc() { tic(); }

    void tic() {
        start_ = std::chrono::steady_clock::now();
    }

    double toc() const {
        auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(end - start_).count();
    }

private:
    std::chrono::steady_clock::time_point start_;
};

}  // namespace pure_vo
