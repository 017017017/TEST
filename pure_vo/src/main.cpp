// =============================================================
// pure_vo 主程序
// 数据流：数据源 (video / image_dir) → FrontendTracker → BackendEstimator
//
// 线程模型：
//   - 主线程：从数据源读图、调 FrontendTracker::readImage、pushFrame
//   - Backend 线程：在 BackendEstimator::run 中做 PnP/三角化/BA/slideWindow
//
// ROS 已被完全拔除；所有 topic 通信改用 Queue<FrameFeature>。
// =============================================================
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/highgui.hpp>

#include <yaml-cpp/yaml.h>

// camodocal
#include <camodocal/camera_models/CameraFactory.h>

#include "pure_vo/BackendEstimator.h"
#include "pure_vo/FeaturePoint.h"
#include "pure_vo/FrameFeature.h"
#include "pure_vo/FrontendTracker.h"
#include "pure_vo/TicToc.h"
using namespace std;

namespace {

// 数据源抽象
class DataSource {
public:
    virtual ~DataSource() = default;
    virtual bool next(cv::Mat& img, double& timestamp) = 0;
    virtual bool isLoop() const = 0;
};

class VideoSource : public DataSource {
public:
    explicit VideoSource(const std::string& path, bool loop)
        : cap_(path), loop_(loop) {
        if (!cap_.isOpened()) {
            std::cerr << "ERROR: failed to open video " << path << "\n";
            std::exit(1);
        }
        fps_ = cap_.get(cv::CAP_PROP_FPS);
        if (fps_ <= 0) fps_ = 30.0;
    }
    bool next(cv::Mat& img, double& timestamp) override {
        if (!cap_.read(img)) {
            if (loop_) { cap_.set(cv::CAP_PROP_POS_FRAMES, 0); return cap_.read(img); }
            return false;
        }
        timestamp = cap_.get(cv::CAP_PROP_POS_MSEC) / 1000.0;
        if (timestamp <= 0) timestamp = ++frame_idx_ / fps_;
        return true;
    }
    bool isLoop() const override { return loop_; }
private:
    cv::VideoCapture cap_;
    bool loop_{false};
    double fps_{30.0};
    int frame_idx_{0};
};

class ImageDirSource : public DataSource {
public:
    ImageDirSource(const std::string& dir, const std::string& ext, double fps, bool loop)
        : dir_(dir), ext_(ext), fps_(fps), loop_(loop) {
        cv::glob(dir_ + "/*" + ext_, files_, false);
        std::sort(files_.begin(), files_.end());
        if (files_.empty()) {
            std::cerr << "ERROR: no images in " << dir_ << " with ext " << ext_ << "\n";
            std::exit(1);
        }
        idx_ = 0;
    }
    bool next(cv::Mat& img, double& timestamp) override {
        if (idx_ >= static_cast<int>(files_.size())) {
            if (loop_) idx_ = 0; else return false;
        }
        img = cv::imread(files_[idx_], cv::IMREAD_GRAYSCALE);
        timestamp = idx_ / fps_;
        ++idx_;
        return !img.empty();
    }
    bool isLoop() const override { return loop_; }
private:
    std::string dir_;
    std::string ext_;
    double fps_{20.0};
    bool loop_{false};
    std::vector<cv::String> files_; 
    int idx_{0};
};

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = (argc > 1) ? argv[1] : "pure_vo/config/default.yaml";
    YAML::Node cfg;
    try {
        cfg = YAML::LoadFile(config_path);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: load config " << config_path << ": " << e.what() << "\n";
        return 1;
    }

    // ---------- 数据源 ----------
    //const std::string source = cfg["dataset.source"].as<std::string>("video");
    std::string config_path1 = argv[2];
   cv::VideoCapture cap(config_path1);
    if(!cap.isOpened())
    {
        cerr << endl << "Failed to open video file: " << argv[3] << endl;
        return 1;
    }
    // if (source == "video") {
    //     ds.reset(new VideoSource(argv[3],
    //                              cfg["dataset.loop"].as<bool>(false)));
    // } else if (source == "image_dir") {
    //     ds.reset(new ImageDirSource(
    //         cfg["dataset.image_dir"].as<std::string>(""),
    //         cfg["dataset.image_ext"].as<std::string>(".png"),
    //         cfg["dataset.fps"].as<double>(20.0),
    //         cfg["dataset.loop"].as<bool>(false)));
    // } 
    // else {
    //     std::cerr << "ERROR: unknown dataset.source: " << source << "\n";
    //     return 1;
    // }

    // ---------- 相机 ----------
    const std::string cam_yaml = cfg["camera"]["yaml"].as<std::string>("./camera.yaml");
    auto camera = camodocal::CameraFactory::instance()->generateCameraFromYamlFile(cam_yaml);
    if (!camera) {
        std::cerr << "ERROR: failed to load camera from " << cam_yaml << "\n";
        return 1;
    }

    // ---------- 前端 ----------
    pure_vo::FrontendTracker::Params fp_params;
    fp_params.max_cnt       = cfg["frontend.max_cnt"].as<int>(150);
    fp_params.min_dist      = cfg["frontend.min_dist"].as<int>(30);
    fp_params.equalize      = cfg["frontend.equalize"].as<bool>(true);
    fp_params.f_threshold   = cfg["frontend.f_threshold"].as<double>(1.0);
    fp_params.rows          = cfg["frontend.rows"].as<int>(1024);
    fp_params.cols          = cfg["frontend.cols"].as<int>(1280);
    fp_params.focal_length  = cfg["frontend.focal_length"].as<double>(40.0);
    pure_vo::FrontendTracker tracker(fp_params);
    tracker.setCamera(camera);

    // ---------- 后端 ----------
    pure_vo::BackendEstimator::Params bp_params;
    bp_params.max_iterations      = cfg["backend.max_iterations"].as<int>(8);
    bp_params.huber_loss_delta    = cfg["backend.huber_loss_delta"].as<double>(1.0);
    bp_params.pnp_min_inliers     = cfg["backend.pnp_min_inliers"].as<int>(10);
    bp_params.min_parallax_pixel  = cfg["backend.min_parallax_pixel"].as<double>(20.0);
    bp_params.min_baseline        = cfg["backend.min_baseline"].as<double>(0.05);

    // Bootstrap 视差驱动初始化
    bp_params.use_bootstrap          = cfg["backend.use_bootstrap"].as<bool>(true);
    bp_params.bootstrap_buffer_size  = cfg["backend.bootstrap_buffer_size"].as<int>(10);
    bp_params.bootstrap_min_parallax = cfg["backend.bootstrap_min_parallax"].as<double>(0.005);
    bp_params.bootstrap_min_matches  = cfg["backend.bootstrap_min_matches"].as<int>(8);

    // 关键帧判据（A/B/C 加权）
    bp_params.use_keyframe_check         = cfg["backend.use_keyframe_check"].as<bool>(true);
    bp_params.keyframe_min_parallax      = cfg["backend.keyframe_min_parallax"].as<double>(0.005);
    bp_params.keyframe_min_tracked_ratio = cfg["backend.keyframe_min_tracked_ratio"].as<double>(0.8);
    bp_params.keyframe_min_tracked_abs   = cfg["backend.keyframe_min_tracked_abs"].as<int>(40);
    bp_params.keyframe_max_time_gap      = cfg["backend.keyframe_max_time_gap"].as<double>(0.5);

    pure_vo::BackendEstimator backend(bp_params);
    backend.setFrontend(&tracker);
    backend.start();

    // ---------- 主循环 ----------
    const bool show_track       = cfg["output.show_track"].as<bool>(true);
    const int print_pose_every  = cfg["output.print_pose_every"].as<int>(10);

    double timestamp = 0.0;
    int frame_idx = 0;
    pure_vo::TicToc global_t;

    //main loop
    cv::Mat frame;

    cout << "Start processing video ..." << endl;

    while(true)
    {
        // Read a new frame from video
        cap >> frame;
        if(frame.empty())
        {
            cout << endl << "End of video file reached." << endl;
            break;
        }
        // 确保灰度图
        cv::Mat gray;
        if (frame.channels() == 3) {
            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        } else if (frame.channels() == 1) {
            gray = frame;
        } else {
            std::cerr << "WARN: unsupported channel count " << frame.channels() << "\n";
            ++frame_idx;
            continue;
        }

        // 前端处理
        std::vector<int> ids;
        std::vector<cv::Point2f> pts_norm, pts_dist;
        tracker.readImage(gray, timestamp, ids, pts_norm, pts_dist);

        // 推送到后端
        pure_vo::FrameFeature ff;
        ff.timestamp = timestamp;
        ff.ids = ids;
        ff.pts_normalized = pts_norm;
        ff.pts_distorted = pts_dist;
        backend.pushFrame(ff);

        // 打印当前位姿
        if (frame_idx % print_pose_every == 0) {
            Eigen::Vector3d P;
            Eigen::Quaterniond Q;
            if (backend.getCurrentPose(P, Q)) {
                std::printf("[frame=%d t=%.3f] P=[%.3f %.3f %.3f]  Q=[%.3f %.3f %.3f %.3f]\n",
                            frame_idx, timestamp,
                            P.x(), P.y(), P.z(),
                            Q.x(), Q.y(), Q.z(), Q.w());
            } else {
                std::printf("[frame=%d t=%.3f] (no pose yet)\n", frame_idx, timestamp);
            }
        }

        // 可视化
        if (show_track) {
            cv::Mat viz = tracker.drawTrack();
            cv::imshow("pure_vo track", viz);
            char c = static_cast<char>(cv::waitKey(1));
            if (c == 27 /* ESC */) break;
        }

        ++frame_idx;
    }

    std::printf("[main] done. %d frames processed in %.2f s.\n",
                frame_idx, global_t.toc() / 1000.0);

    backend.stop();
    backend.join();
    return 0;
}
