/**
 * @file flow_demo.cc
 * @brief 光流前端验证 demo：读取视频 / 图片序列，运行 OpticalFlowTracker
 *
 * 编译后使用：
 *   ./flow_demo path_to_settings.yaml path_to_video_or_image_dir
 *
 * 与 ORB-SLAM2 完全独立，仅链接 OpenCV。后续 Phase 2 才会把结果接入 System。
 */
#include <iostream>
#include <chrono>
#include <string>
#include <cstdio>
#include <cstdlib>      // realpath
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "frontend/OpticalFlowTracker.h"

using namespace std;

// 把任意路径解析成绝对路径（仅用于错误提示）。失败时返回原路径 + "(unresolvable)" 前缀。
static std::string fs_to_abs(const std::string& p) {
    char* abs = realpath(p.c_str(), nullptr);
    if (!abs) return std::string("(unresolvable) ") + p;
    std::string s = abs;
    free(abs);
    return s;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        cerr << "!Usage: ./flow_demo path_to_settings.yaml path_to_video_or_dir\n";
        cerr << "settings 必须包含 Camera.fx/fy/cx/cy；输入是视频文件或图像目录。\n";
        return 1;
    }

    // 1. 读取 settings（仅取 Camera.*）
    // 先把 yaml 路径转成绝对路径，方便错误排查
    std::string yaml_path = argv[1];
    // 用文件系统接口确认文件存在
    {
        namespace fs = std;
        // 简单的 stdio 检查
        FILE* fp = fopen(yaml_path.c_str(), "rb");
        if (!fp) {
            std::cerr << "[ERROR] Cannot open settings file: '" << yaml_path
                      << "'\n         absolute path: "
                      << fs_to_abs(yaml_path)
                      << "\n         current cwd : "
                      << fs_to_abs(".")
                      << "\n         usage: ./flow_demo path/to/settings.yaml path/to/video.mp4\n";
            return 1;
        }
        fseek(fp, 0, SEEK_END);
        long sz = ftell(fp);
        fclose(fp);
        if (sz <= 0) {
            std::cerr << "[ERROR] settings file is EMPTY (size=" << sz
                      << "): '" << yaml_path << "'\n"
                      << "         请填入 Camera.fx/fy/cx/cy 等字段。\n";
            return 1;
        }
    }

    cv::FileStorage fs;
    try {
        fs.open(yaml_path, cv::FileStorage::READ);
    } catch (const cv::Exception& e) {
        std::cerr << "[ERROR] OpenCV failed to parse settings: " << e.what() << "\n";
        return 1;
    }
    if (!fs.isOpened()) {
        std::cerr << "[ERROR] FileStorage::open() failed: '" << yaml_path << "'\n";
        return 1;
    }
    double fx = fs["Camera.fx"], fy = fs["Camera.fy"];
    double cx = fs["Camera.cx"], cy = fs["Camera.cy"];
    if (fx == 0 || fy == 0) {
        std::cerr << "[ERROR] Camera.fx/fy == 0 in '" << yaml_path
                  << "'. 请检查 yaml 内容。\n";
        return 1;
    }
    std::cout << "Intrinsics: fx=" << fx << " fy=" << fy
              << " cx=" << cx << " cy=" << cy << std::endl;

    // 2. 配置 tracker
    raft_lk::OpticalFlowTracker tracker;
    tracker.setCameraIntrinsics(fx, fy, cx, cy);
    raft_lk::OpticalFlowTracker::Params p;
    p.max_corners = 150;
    tracker.setParams(p);

    // 3. 打开输入
    cv::VideoCapture cap;
    cv::Mat first;
    string input = argv[2];
    bool is_video = (input.find(".mp4") != string::npos ||
                     input.find(".avi") != string::npos ||
                     input.find(".ts") != string::npos);
    if (is_video) {
        cap.open(input);
        if (!cap.isOpened()) { cerr << "Cannot open video: " << input << endl; return 1; }
    } else {
        // 当作图像目录（Phase 1 简化版只处理视频，目录暂不支持）
        cerr << "Directory mode not implemented in Phase 1 demo. Use video.\n";
        return 1;
    }

    cout << "Press ESC to quit, SPACE to pause.\n";

    cv::Mat frame, prev_gray, cur_gray;
    bool first_frame = true;
    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        double ts = (double)cv::getTickCount() / cv::getTickFrequency();
        raft_lk::FlowResult res = tracker.feed(frame, ts);

        // 可视化：在当前帧上画跟踪点 + 光流连线
        cv::Mat vis;
        if (frame.channels() == 3) vis = frame.clone();
        else cv::cvtColor(frame, vis, cv::COLOR_GRAY2BGR);

        // 第一层（底层）：半透明叠加上一帧灰度，便于看到 prev 位置
        if (!first_frame) {
            cv::Mat prev_gray = tracker.prevImage();
            if (!prev_gray.empty()) {
                cv::Mat prev_bgr, blend;
                cv::cvtColor(prev_gray, prev_bgr, cv::COLOR_GRAY2BGR);
                cv::addWeighted(prev_bgr, 0.35, vis, 0.65, 0, blend);
                vis = blend;
            }
        }

        // 第二层（中层）：画光流轨迹线（绿线 = prev->cur；橙色箭头头部）
        // res.prev_pts / res.cur_pts / res.status 一一对应
        // status==1：跟踪点，画线 + 箭头
        // status==0：新检测点，prev==cur，跳过（避免零长度线）
        for (size_t i = 0; i < res.cur_pts.size(); ++i) {
            if (i >= res.status.size()) break;
            if (res.status[i] == 0) continue;        // 新点不画线
            if (i >= res.prev_pts.size()) break;     // 防御

            cv::line(vis, res.prev_pts[i], res.cur_pts[i],
                      cv::Scalar(0, 255, 0), 1, cv::LINE_AA);

            // 箭头头部（从 prev 指向 cur）
            cv::Point2f dir = res.cur_pts[i] - res.prev_pts[i];
            float len = std::hypot(dir.x, dir.y);
            if (len > 3.0f) {  // 仅当位移 > 3 像素才画箭头
                dir /= len;
                cv::Point2f tip = res.cur_pts[i];
                cv::Point2f left  = tip - dir * 6.0f + cv::Point2f(-dir.y * 4.0f, dir.x * 4.0f);
                cv::Point2f right = tip - dir * 6.0f + cv::Point2f( dir.y * 4.0f, -dir.x * 4.0f);
                std::vector<cv::Point> poly = {
                    {(int)tip.x, (int)tip.y},
                    {(int)left.x, (int)left.y},
                    {(int)right.x, (int)right.y}
                };
                cv::fillPoly(vis, poly, cv::Scalar(0, 200, 255));
            }
        }

        // 第三层（顶层）：画当前帧的跟踪点 + ID 文字
        for (size_t i = 0; i < res.cur_pts.size(); ++i) {
            cv::circle(vis, res.cur_pts[i], 4, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
            cv::circle(vis, res.cur_pts[i], 1, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
            cv::putText(vis, std::to_string(res.ids[i]),
                         res.cur_pts[i] + cv::Point2f(4, -4),
                         cv::FONT_HERSHEY_PLAIN, 0.7, cv::Scalar(0, 0, 255), 1);
        }

        // HUD
        string txt = cv::format("#alive=%zu  new=%d  lost=%d",
                                  res.cur_pts.size(),
                                  res.num_new_added, res.num_lost);
        cv::putText(vis, txt, cv::Point(10, 25),
                     cv::FONT_HERSHEY_PLAIN, 1.2, cv::Scalar(255, 255, 0), 2);

        cv::imshow("flow_demo", vis);
        int key = cv::waitKey(30);
        if (key == 27) break;     // ESC
        if (key == 32) {           // SPACE
            while (cv::waitKey(50) != 32);
        }

        first_frame = false;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
