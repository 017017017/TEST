#pragma once
// =============================================================
// pure_vo::ReprojectionFactor —— Ceres 三维重投影误差因子
//
// 与 VINS-Mono 原始 InverseDepthFactor 的关键区别：
//   - 抛弃 1 维逆深度（参数块 = 1）
//   - 改用世界系下三维绝对坐标 (X, Y, Z)（参数块 = 3）
//
// 参数块布局：
//   pose_i  : [tx, ty, tz, qx, qy, qz, qw]   长度 7
//   pose_j  : [tx, ty, tz, qx, qy, qz, qw]   长度 7  （占位：本因子仅使用 pose_i 的位姿）
//   point   : [x, y, z]                       长度 3
//
// 残差维度 = 2（归一化像素 (u, v)）
//
// 注意：此因子只使用 pose_i（即观测到该点的"参考帧"）的位姿。
// 严格来说，VINS-Mono 的 InverseDepthFactor 也只在一帧建立逆深度参考。
// 这里为保持简洁，pose_j 作为占位；后端 buildOptimizationProblem 中
// 也可选择传同一 pose（self-edge）。
// =============================================================
#include <ceres/ceres.h>
#include <Eigen/Core>
#include <Eigen/Geometry>

namespace pure_vo {

struct ReprojectionFactor {
    ReprojectionFactor(double observed_u, double observed_v)
        : obs_u(observed_u), obs_v(observed_v) {}

    // Ceres 自动求导签名
    //   参数：pose_i (7), pose_j (7), point (3)
    //   残差：2
    template <typename T>
    bool operator()(const T* const pose_i,
                    const T* const pose_j,
                    const T* const point,
                    T* residuals) const {
        // pose_j 在本因子中不使用（仅作参数块占位）
        (void)pose_j;

        // 1. 解析 pose_i：[tx, ty, tz, qx, qy, qz, qw]
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> ti(pose_i);
        Eigen::Quaternion<T> qi(pose_i[6], pose_i[3], pose_i[4], pose_i[5]);
        qi.normalize();

        // 2. 把世界坐标转到相机 i 坐标系
        //    X_c = q_i^{-1} * (X_w - t_i)
        Eigen::Matrix<T, 3, 1> Xc = qi.conjugate() *
                                     (Eigen::Map<const Eigen::Matrix<T, 3, 1>>(point) - ti);

        // 3. 投影到归一化平面（K = I，因为输入已是归一化坐标）
        T inv_z = T(1) / Xc.z();
        T u = Xc.x() * inv_z;
        T v = Xc.y() * inv_z;

        // 4. 残差 = 观测 - 预测
        residuals[0] = T(obs_u) - u;
        residuals[1] = T(obs_v) - v;
        return true;
    }

    static ceres::CostFunction* Create(double observed_u, double observed_v) {
        // 残差 2, 参数块 (7, 7, 3)
        return new ceres::AutoDiffCostFunction<ReprojectionFactor, 2, 7, 7, 3>(
            new ReprojectionFactor(observed_u, observed_v));
    }

    double obs_u{0.0};
    double obs_v{0.0};
};

}  // namespace pure_vo
