#pragma once
// =============================================================
// pure_vo::FeaturePoint —— 三维绝对坐标 (XYZ) MapPoint
//
// 与 VINS-Mono 原始的"1 维逆深度"参数化不同：
//   本结构直接存储世界系下 (X, Y, Z) 三维绝对坐标。
//   Ceres 优化变量为 3 维，与每帧的 7 维 pose (T, Q) 一起参与 BA。
// =============================================================
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace pure_vo {

struct FeaturePoint {
    int id{-1};                                     // 全局唯一 ID（由 FrontendTracker 分配）
    int start_frame_index{-1};                      // 该点首次被观测到的滑窗帧索引（0..WINDOW_SIZE）

    Eigen::Vector3d world_pos{Eigen::Vector3d::Constant(-1.0)};   // 三维世界坐标；
                                                                   // 初始 (-1,-1,-1) 表示尚未三角化

    // 长度 == WINDOW_SIZE + 1；
    // observations[k] = 该点在窗口第 k 帧的 2D 归一化坐标（liftProjective 后 /z）；
    // 若该帧未观测，则 push_back(cv::Point2f(-1, -1))。
    std::vector<cv::Point2f> observations;

    // 是否已被三角化
    bool is_triangulated() const {
//   std::fprintf(stderr, "world_pos %f %f %f\n",
//              world_pos.x(),
//              world_pos.y(),
//              world_pos.z());
        return world_pos.x() > -0.5 && world_pos.x() > -0.5 && world_pos.x() > -0.5;
    }

    // 重置三维坐标为"未三角化"状态
    void reset_triangulation() {
        world_pos = Eigen::Vector3d::Constant(-1.0);
    }
};

}  // namespace pure_vo
