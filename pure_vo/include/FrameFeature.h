#pragma once
// =============================================================
// pure_vo::FrameFeature —— 前端单帧产出（替代 ROS topic 消息）
//
// 由 FrontendTracker::readImage 产出，
// push 到 BackendEstimator 的输入队列。
// =============================================================
#include <vector>

#include <opencv2/core.hpp>

namespace pure_vo {

struct FrameFeature {
    double timestamp{0.0};                            // 秒
    int window_index{-1};                             // 进入 BackendEstimator 滑窗时的索引 0..N-1（由 BackendEstimator 赋值）

    // 三组并行数组，长度一致
    std::vector<int> ids;                             // 全局唯一特征 ID（FrontendTracker 分配）
    std::vector<cv::Point2f> pts_normalized;          // 2D 归一化相机坐标（liftProjective 后 /z）
    std::vector<cv::Point2f> pts_distorted;           // 原像素坐标（仅用于可视化）
};

}  // namespace pure_vo
