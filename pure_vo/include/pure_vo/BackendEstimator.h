#pragma once
// =============================================================
// pure_vo::BackendEstimator —— 滑窗后端
//
// 职责：
//   1) 消费 FrontendTracker 产出的 FrameFeature
//   2) 维护固定大小为 N = WINDOW_SIZE + 1 = 11 的位姿数组
//   3) PnP 当前帧（基于已三角化的 MapPoint）
//   4) 显式三角化新点（视差与基线门控）
//   5) Ceres BA 优化（xyz 参数化）
//   6) 滑窗滚动（MARGIN_OLD / MARGIN_SECOND_NEW）
//
// 线程模型：
//   - 主循环运行在独立 std::thread
//   - 通过 Queue<FrameFeature> 与前端通信
//   - 通过内部 mutex 保护 Ps_/Qs_/feature_pool_
//
// 与 VINS-Mono estimator.cpp 的关键区别：
//   - 完全删除 IMU 预积分、bias、velocity、td
//   - 完全删除舒尔补边缘化先验（保留视觉残差即可）
//   - 三角化从 1 维逆深度改为世界系 3 维 XYZ
// =============================================================
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <ceres/ceres.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include "pure_vo/FeaturePoint.h"
#include "pure_vo/FrameFeature.h"
#include "pure_vo/Queue.h"
#include "pure_vo/ReprojectionFactor.h"

namespace pure_vo {

class FrontendTracker;  // 前向声明

// =============================================================
// PoseLocalParameterization —— Ceres 局部参数化（6 维更新）
// =============================================================
class PoseLocalParameterization : public ceres::LocalParameterization {
public:
    static constexpr int GLOBAL_SIZE = 7;   // [tx, ty, tz, qx, qy, qz, qw]
    static constexpr int LOCAL_SIZE  = 6;   // [dx, dy, dz, dqx, dqy, dqz]

    bool Plus(const double* x, const double* delta, double* x_plus_delta) const override;
    bool ComputeJacobian(const double* x, double* jacobian) const override;
    int GlobalSize() const override { return GLOBAL_SIZE; }
    int LocalSize() const override { return LOCAL_SIZE; }
};

// =============================================================
// BackendEstimator
// =============================================================
class BackendEstimator {
public:
    static constexpr int WINDOW_SIZE = 10;
    static constexpr int N = WINDOW_SIZE + 1;

    enum SlideType { MARGIN_OLD, MARGIN_SECOND_NEW };

    // Bootstrap 状态机：视差驱动初始化（VINS-Mono 风格）
    enum class BootstrapState {
        WAITING_PARALLAX,    // 攒帧 + 等视察达标
        INITIALIZING,        // 视察达标，正在做 R,t 估计 + 三角化
        DONE                 // 初始化完成，进入稳态滑窗
    };

    // Bootstrap 缓存帧（轻量拷贝，不带像素图）
    struct BootstrapFrame {
        double timestamp{0.0};
        std::vector<int> ids;
        std::vector<cv::Point2f> pts_norm;
        int slot{-1};           // 进入稳态时写到 Ps_[slot], Qs_[slot]
        bool is_keyframe{false}; // 标记：bootstrap 完成后是否作为关键帧
    };

    struct Params {
        int max_iterations{8};
        double huber_loss_delta{1.0};

        int pnp_min_inliers{10};
        double pnp_reproj_err{3.0};
        int pnp_iterations{100};

        double min_parallax_pixel{20.0};           // 三角化单点视察（兼容旧名，实际语义已切换；详见下方注释）
        double min_normalized_parallax{0.005};    // ★ 归一化坐标下的最小视察阈值（用于三角化、bootstrap、关键帧判据 A）
        double min_baseline{0.05};

        double reproj_err_thresh{5.0};

        // ====== Bootstrap（视差驱动初始化）======
        int    bootstrap_buffer_size{10};          // bootstrap buffer 容量上限
        double bootstrap_min_parallax{0.005};      // 触发初始化的最小归一化视差
        int    bootstrap_min_matches{8};           // 最小共同观测点数（用于 5 点法）

        // ====== 关键帧判据（VINS-Mono 风格 A/B/C 加权）======
        // 判据 A：与最近关键帧的平均视察 ≥ 此值（权重 70%）
        double keyframe_min_parallax{0.005};
        // 判据 B：当前帧追踪到的 MapPoint 数 / 当前帧特征数 < 此比例 → 关键帧（权重 20%）
        double keyframe_min_tracked_ratio{0.8};
        // 判据 B 的绝对下界（光流大面积失败时强制关键帧）
        int    keyframe_min_tracked_abs{40};
        // 判据 C：超过此时间间隔仍未触发关键帧（权重 10%，兜底）
        double keyframe_max_time_gap{0.5};

        // ====== 全局开关 ======
        bool use_bootstrap{true};                  // 是否启用视差驱动初始化（false 则退回旧的首帧固定流程）
        bool use_keyframe_check{true};             // 是否启用关键帧判据（false 则每帧都进 BA）
    };

    explicit BackendEstimator(const Params& p);
    ~BackendEstimator();

    BackendEstimator(const BackendEstimator&) = delete;
    BackendEstimator& operator=(const BackendEstimator&) = delete;

    void start();
    void stop();
    void join();

    void pushFrame(const FrameFeature& f);
    bool getCurrentPose(Eigen::Vector3d& P, Eigen::Quaterniond& Q);

    long processedFrameCount() const { return processed_count_.load(); }
    int  windowFill() const;

    void setFrontend(FrontendTracker* ft) { frontend_ = ft; }
    Queue<FrameFeature>& inputQueue() { return input_queue_; }

private:
    void run();
    void processFrame(const FrameFeature& frame);
    void initFirstFrame(const FrameFeature& frame);
    bool initNewFrameRelative(const FrameFeature& frame);
    bool solvePnPNewFrame(const FrameFeature& frame);
    void addObservationsToFeaturePool(const FrameFeature& frame, int slot);
    void triangulateNewPoints();
    void buildOptimizationProblem();
    bool solveOptimization();
    double computeParallax(int i, int j) const;
    void slideWindow();
    void poseToParams();
    void paramsToPose();

    // ===== Bootstrap / 关键帧相关 =====
    void handleBootstrap(const FrameFeature& frame);
    bool tryFindInitPair(int& ref_idx_out, double& max_parallax_out) const;
    bool initializeFromPair(int ref_idx_in_buf, int cur_idx_in_buf);
    void commitBootstrap();
    bool solvePnPForBootstrap(const BootstrapFrame& frame, int slot,
                              cv::Mat& rvec, cv::Mat& tvec, cv::Mat& inliers) const;
    static double computeFramePairParallax(const BootstrapFrame& a, const BootstrapFrame& b);
    double computeSlotParallaxAvg(int slot_a, int slot_b) const;

    // 关键帧判据（A/B/C 三条件加权 + 归一化坐标视察）
    struct KeyFrameDecision {
        bool is_kf{false};
        bool trigger_a{false};   // 视察达标
        bool trigger_b{false};   // 追踪特征点骤降
        bool trigger_c{false};   // 最大时间间隔
        double parallax_avg{0.0};
        int    tracked_count{0};
        int    total_count{0};
    };
    KeyFrameDecision evaluateKeyFrame(const FrameFeature& frame, int slot) const;

    Params params_;
    FrontendTracker* frontend_{nullptr};

    // Bootstrap 状态机
    BootstrapState boot_state_{BootstrapState::WAITING_PARALLAX};
    std::deque<BootstrapFrame> bootstrap_buffer_;
    int bootstrap_ref_buf_idx_{-1};   // 视察达标的参考帧在 bootstrap_buffer_ 内的索引
    int bootstrap_cur_buf_idx_{-1};   // 当前帧（即 buffer.back()）的索引
    std::deque<int> keyframe_slots_;  // 已确认的关键帧在窗口中的 slot 列表

    // 滑窗状态（受 state_mu_ 保护）
    Eigen::Vector3d Ps_[N];
    Eigen::Quaterniond Qs_[N];
    double timestamps_[N];
    int window_fill_{0};

    std::vector<FeaturePoint> feature_pool_;

    // Ceres 参数块（连续内存）
    std::vector<std::array<double, PoseLocalParameterization::GLOBAL_SIZE>> pose_params_;
    std::vector<std::array<double, 3>> point_params_;

    std::unique_ptr<ceres::Problem> problem_;
    std::unique_ptr<ceres::LossFunction> loss_function_;
    std::unique_ptr<PoseLocalParameterization> pose_local_parameterization_;

    // 线程 / 队列
    std::thread thread_;
    Queue<FrameFeature> input_queue_;
    std::atomic<bool> running_{false};
    std::atomic<long> processed_count_{0};

    // 最新位姿（线程安全读）
    mutable std::mutex pose_mu_;
    Eigen::Vector3d latest_P_{Eigen::Vector3d::Zero()};
    Eigen::Quaterniond latest_Q_{Eigen::Quaterniond::Identity()};
    bool has_pose_{false};

    // 保护滑窗状态与特征池
    mutable std::mutex state_mu_;
};

}  // namespace pure_vo
