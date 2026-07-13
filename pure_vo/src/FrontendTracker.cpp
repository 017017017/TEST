// =============================================================
// pure_vo::FrontendTracker 实现
//
// 算法逻辑移植自 VINS-Mono feature_tracker.cpp：
//   1) CLAHE（若启用）
//   2) prev / cur / forw 三帧滚动
//   3) LK 光流
//   4) inBorder 检查 + reduceVector
//   5) F 检验外点剔除
//   6) setMask：按 track_cnt 降序 + 圆形 MIN_DIST 抑制
//   7) goodFeaturesToTrack 补点
//   8) updateID：分配全局 ID
//   9) undistortedPoints：归一化坐标 + 光流像素速度
//
// 与原版差异：
//   - 去除 ROS_* 宏 → std::cerr
//   - 去除 TicToc 中的 ROS_INFO 打印
//   - 去除 cv_bridge
//   - 输出由 publish ROS msg 改为填充 out_* 向量
// =============================================================
#include "pure_vo/FrontendTracker.h"
#include "pure_vo/TicToc.h"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <utility>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>      // cv::imread
#include <opencv2/video/tracking.hpp>  // cv::calcOpticalFlowPyrLK

namespace pure_vo {

namespace {

bool inBorder(const cv::Point2f& pt, int COL, int ROW) {
    constexpr int BORDER_SIZE = 1;
    int img_x = cvRound(pt.x);
    int img_y = cvRound(pt.y);
    return BORDER_SIZE <= img_x && img_x < COL - BORDER_SIZE &&
           BORDER_SIZE <= img_y && img_y < ROW - BORDER_SIZE;
}

template <typename T>
void reduceVector(std::vector<T>& v, const std::vector<uchar>& status) {
    int j = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (status[i]) v[j++] = v[i];
    }
    v.resize(j);
}

}  // namespace

FrontendTracker::FrontendTracker(const Params& p) : params_(p) {
    if (params_.fisheye && !params_.fisheye_mask.empty()) {
        fisheye_mask_ = cv::imread(params_.fisheye_mask, 0);
        if (!fisheye_mask_.data) {
            std::cerr << "[FrontendTracker] WARN: load fisheye mask fail: "
                      << params_.fisheye_mask << "\n";
        }
    }
}

void FrontendTracker::setMask() {
    //初始化mask
    //鱼眼数据直接clone，普通相机所有像素值可补
    if (params_.fisheye && !fisheye_mask_.empty()) {
        mask_ = fisheye_mask_.clone();
    } else {
        mask_ = cv::Mat(params_.rows, params_.cols, CV_8UC1, cv::Scalar(255));
    }

    // 按 track_cnt(被持续跟踪的帧数) 降序排序
    std::vector<std::pair<int, std::pair<cv::Point2f, int>>> cnt_pts_id;
    cnt_pts_id.reserve(forw_pts_.size());
    size_t m=forw_pts_.size();
    for (size_t i = 0; i < m/*forw_pts_.size()*/; ++i) {
        cnt_pts_id.emplace_back(track_cnt_[i],
                                std::make_pair(forw_pts_[i], ids_[i]));
    }
    std::sort(cnt_pts_id.begin(), cnt_pts_id.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    forw_pts_.clear();
    ids_.clear();
    track_cnt_.clear();

    for (auto& it : cnt_pts_id) {
        if (mask_.at<uchar>(it.second.first) == 255) {
            forw_pts_.push_back(it.second.first);
            ids_.push_back(it.second.second);
            track_cnt_.push_back(it.first);
            cv::circle(mask_, it.second.first, params_.min_dist, cv::Scalar(0), -1);
        }
    }
}

void FrontendTracker::addPoints() {
    for (auto& p : n_pts_) {
        forw_pts_.push_back(p);
        ids_.push_back(-1);   // 待 updateID 分配
        track_cnt_.push_back(1);
    }
}

void FrontendTracker::rejectWithF() {
    if (forw_pts_.size() < 8) return;

    TicToc t_f;
    std::vector<cv::Point2f> un_cur_pts(cur_pts_.size());
    std::vector<cv::Point2f> un_forw_pts(forw_pts_.size());

    for (size_t i = 0; i < cur_pts_.size(); ++i) {
        Eigen::Vector3d tmp_p;
        m_camera->liftProjective(Eigen::Vector2d(cur_pts_[i].x, cur_pts_[i].y), tmp_p);
        tmp_p.x() = params_.focal_length * tmp_p.x() / tmp_p.z() + params_.cols / 2.0;
        tmp_p.y() = params_.focal_length * tmp_p.y() / tmp_p.z() + params_.rows / 2.0;
        un_cur_pts[i] = cv::Point2f(static_cast<float>(tmp_p.x()),
                                    static_cast<float>(tmp_p.y()));

        m_camera->liftProjective(Eigen::Vector2d(forw_pts_[i].x, forw_pts_[i].y), tmp_p);
        tmp_p.x() = params_.focal_length * tmp_p.x() / tmp_p.z() + params_.cols / 2.0;
        tmp_p.y() = params_.focal_length * tmp_p.y() / tmp_p.z() + params_.rows / 2.0;
        un_forw_pts[i] = cv::Point2f(static_cast<float>(tmp_p.x()),
                                     static_cast<float>(tmp_p.y()));
    }

    std::vector<uchar> status;
    cv::findFundamentalMat(un_cur_pts, un_forw_pts,
                           cv::FM_RANSAC,
                           params_.f_threshold, 0.99, status);

    const size_t size_a = cur_pts_.size();
    reduceVector(prev_pts_, status);
    reduceVector(cur_pts_, status);
    reduceVector(forw_pts_, status);
    reduceVector(cur_un_pts_, status);
    reduceVector(ids_, status);
    reduceVector(track_cnt_, status);
    std::fprintf(stderr, "[FrontendTracker] F-RANSAC: %zu -> %zu (%.3f) in %.3f ms\n",
                 size_a, forw_pts_.size(),
                 size_a > 0 ? 1.0 * forw_pts_.size() / size_a : 0.0,
                 t_f.toc());
}

void FrontendTracker::undistortedPoints() {
    cur_un_pts_.clear();
    cur_un_pts_map_.clear();

    for (size_t i = 0; i < cur_pts_.size(); ++i) {
        Eigen::Vector2d a(cur_pts_[i].x, cur_pts_[i].y);
        Eigen::Vector3d b;
        m_camera->liftProjective(a, b);
        cv::Point2f p(static_cast<float>(b.x() / b.z()),
                      static_cast<float>(b.y() / b.z()));
        cur_un_pts_.push_back(p);
        cur_un_pts_map_.insert({ids_[i], p});
    }

    // 光流像素速度（基于归一化坐标差分）
    pts_velocity_.clear();
    if (!prev_un_pts_map_.empty()) {
        double dt = cur_time_ - prev_time_;
        if (dt <= 0) dt = 1e-3;
        for (size_t i = 0; i < cur_un_pts_.size(); ++i) {
            if (ids_[i] != -1) {
                auto it = prev_un_pts_map_.find(ids_[i]);
                if (it != prev_un_pts_map_.end()) {
                    double vx = (cur_un_pts_[i].x - it->second.x) / dt;
                    double vy = (cur_un_pts_[i].y - it->second.y) / dt;
                    pts_velocity_.emplace_back(static_cast<float>(vx),
                                               static_cast<float>(vy));
                } else {
                    pts_velocity_.emplace_back(0.f, 0.f);
                }
            } else {
                pts_velocity_.emplace_back(0.f, 0.f);
            }
        }
    } else {
        pts_velocity_.assign(cur_pts_.size(), cv::Point2f(0.f, 0.f));
    }

    prev_un_pts_map_ = cur_un_pts_map_;
}

void FrontendTracker::readImage(const cv::Mat& _img,
                                double _cur_time,
                                std::vector<int>& out_ids,
                                std::vector<cv::Point2f>& out_pts_norm,
                                std::vector<cv::Point2f>& out_pts_dist) {
    TicToc t_r;
    cur_time_ = _cur_time;

    cv::Mat img;
    if (params_.equalize) {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
        TicToc t_c;
        clahe->apply(_img, img);
        std::fprintf(stderr, "[FrontendTracker] CLAHE costs: %f ms\n", t_c.toc());
    } else {
        img = _img;
    }

    if (forw_img_.empty()) {
        prev_img_ = cur_img_ = forw_img_ = img;
    } else {
        forw_img_ = img;
    }

    forw_pts_.clear();

    if (!cur_pts_.empty()) {
        TicToc t_o;
        std::vector<uchar> status;
        std::vector<float> err;
        cv::calcOpticalFlowPyrLK(cur_img_, forw_img_,
                                 cur_pts_, forw_pts_,
                                 status, err,
                                 cv::Size(21, 21), 3);

        for (size_t i = 0; i < forw_pts_.size(); ++i) {
            if (status[i] && !inBorder(forw_pts_[i], params_.cols, params_.rows))
                status[i] = 0;
        }
        reduceVector(prev_pts_, status);
        reduceVector(cur_pts_, status);
        reduceVector(forw_pts_, status);
        reduceVector(ids_, status);
        reduceVector(cur_un_pts_, status);
        reduceVector(track_cnt_, status);
        std::fprintf(stderr, "[FrontendTracker] LK optical flow costs: %f ms\n", t_o.toc());
    }

    for (auto& n : track_cnt_) ++n;

    // 检测 + 补点
    rejectWithF();
    TicToc t_m;
    setMask();
    std::fprintf(stderr, "[FrontendTracker] setMask costs: %f ms\n", t_m.toc());

    TicToc t_t;
    int n_max_cnt = params_.max_cnt - static_cast<int>(forw_pts_.size());
    if (n_max_cnt > 0) {
        if (mask_.empty()) std::cerr << "[FrontendTracker] mask is empty\n";
        if (mask_.type() != CV_8UC1) std::cerr << "[FrontendTracker] mask type wrong\n";
        if (mask_.size() != forw_img_.size()) std::cerr << "[FrontendTracker] wrong size\n";
        cv::goodFeaturesToTrack(forw_img_, n_pts_,
                                n_max_cnt,
                                0.01, params_.min_dist,
                                mask_);
    } else {
        n_pts_.clear();
    }
    std::fprintf(stderr, "[FrontendTracker] detect feature costs: %f ms\n", t_t.toc());

    TicToc t_a;
    addPoints();
    std::fprintf(stderr, "[FrontendTracker] addPoints costs: %f ms\n", t_a.toc());

    // 给 ids[j] == -1 的新点分配全局 ID
    for (size_t i = 0; i < ids_.size(); ++i) {
        if (ids_[i] == -1) ids_[i] = nid_++;
    }

    // 滚动帧缓存
    prev_img_ = cur_img_;
    prev_pts_ = cur_pts_;
    prev_un_pts_ = cur_un_pts_;
    cur_img_ = forw_img_;
    cur_pts_ = forw_pts_;
    undistortedPoints();
    prev_time_ = cur_time_;

    // 输出
    out_ids = ids_;
    out_pts_norm = cur_un_pts_;
    out_pts_dist = cur_pts_;

    std::fprintf(stderr, "[FrontendTracker] whole costs: %f ms (n=%zu)\n",
                 t_r.toc(), ids_.size());
}

cv::Mat FrontendTracker::drawTrack() const {
    cv::Mat out;
    if (cur_img_.channels() == 1)
        cv::cvtColor(cur_img_, out, cv::COLOR_GRAY2BGR);
    else
        out = cur_img_.clone();

    for (size_t j = 0; j < cur_pts_.size(); ++j) {
        double len = std::min(1.0, 1.0 * track_cnt_[j] /
                                    static_cast<double>(params_.max_cnt));
        cv::circle(out, cur_pts_[j], 2,
                   cv::Scalar(255 * (1 - len), 0, 255 * len), 2);
    }
    return out;
}

}  // namespace pure_vo
