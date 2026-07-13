#pragma once
// =============================================================
// pure_vo::FrontendTracker —— 纯视觉特征追踪器
//
// 职责：
//   1) LK 光流追踪
//   2) F 检验外点剔除（依赖 camodocal 相机模型）
//   3) Mask 抑制 + goodFeaturesToTrack 补点
//   4) 全局唯一 ID 分配
//   5) 通过 camodocal::Camera::liftProjective 输出归一化坐标
//
// 不持有任何 3D 坐标 —— 三维信息全部由 BackendEstimator 管理。
//
// 与原 VINS-Mono feature_tracker.cpp 的差异：
//   - 去除 ROS DEBUG/INFO 宏，改为 std::cerr / printf
//   - 去除 ROS topic publish，改为直接返回结构化向量
//   - 去除 cv_bridge
// =============================================================
#include <map>
#include <vector>

#include <opencv2/core.hpp>
#include <Eigen/Core>

// camodocal
#include <camodocal/camera_models/CameraFactory.h>

namespace pure_vo {

class FrontendTracker {
public:
    struct Params {
        int max_cnt{150};            // 单帧最大特征数
        int min_dist{30};            // Mask 抑制半径（像素）
        bool equalize{true};         // 是否 CLAHE
        double f_threshold{1.0};     // F 检验 RANSAC 阈值
        int rows{1024};               // 图像高（去畸变前）
        int cols{1280};               // 图像宽（去畸变前）
        double focal_length{40};  // rejectWithF 使用的近似焦距
        bool fisheye{false};         // 是否鱼眼
        std::string fisheye_mask;    // 鱼眼 mask 路径（可选）
    };

    explicit FrontendTracker(const Params& p);
    ~FrontendTracker() = default;

    FrontendTracker(const FrontendTracker&) = delete;
    FrontendTracker& operator=(const FrontendTracker&) = delete;

    // 绑定相机模型（camodocal）
    void setCamera(camodocal::CameraPtr cam) { m_camera = std::move(cam); }

    // 主入口：处理一帧图像
    // 输入：
    //   img        - 输入灰度图（CV_8UC1）
    //   cur_time   - 时间戳（秒）
    // 输出（按 ids 索引对齐）：
    //   out_ids           - 全局唯一 ID
    //   out_pts_norm      - 归一化相机坐标 (x/z, y/z)
    //   out_pts_dist      - 原像素坐标
    void readImage(const cv::Mat& img,
                   double cur_time,
                   std::vector<int>& out_ids,
                   std::vector<cv::Point2f>& out_pts_norm,
                   std::vector<cv::Point2f>& out_pts_dist);

    // 调试：返回当前帧可视化图（带追踪点叠加）
    cv::Mat drawTrack() const;

    // 全局 ID 计数（暴露给外部以便诊断）
    int nextId() { return nid_++; }

private:
    void setMask();
    void addPoints();
    void rejectWithF();
    void undistortedPoints();

    Params params_;
    camodocal::CameraPtr m_camera;

    cv::Mat mask_;
    cv::Mat fisheye_mask_;
    cv::Mat prev_img_, cur_img_, forw_img_;
    std::vector<cv::Point2f> n_pts_;
    std::vector<cv::Point2f> prev_pts_, cur_pts_, forw_pts_;
    std::vector<cv::Point2f> prev_un_pts_, cur_un_pts_;
    std::vector<cv::Point2f> pts_velocity_;
    std::vector<int> ids_;
    std::vector<int> track_cnt_;
    std::map<int, cv::Point2f> cur_un_pts_map_;
    std::map<int, cv::Point2f> prev_un_pts_map_;
    double cur_time_{0.0};
    double prev_time_{0.0};
    int nid_{0};
};

}  // namespace pure_vo
