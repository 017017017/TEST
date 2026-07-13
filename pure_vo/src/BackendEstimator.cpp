// =============================================================
// pure_vo::BackendEstimator 实现
// =============================================================
#include "pure_vo/BackendEstimator.h"
#include "pure_vo/FrontendTracker.h"   // 仅用于 setFrontend 完整性（可选）

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <unordered_map>

#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
namespace pure_vo {

// =================================================================
// PoseLocalParameterization
// =================================================================
bool PoseLocalParameterization::Plus(const double* x,
                                     const double* delta,
                                     double* x_plus_delta) const {
    // x = [tx, ty, tz, qx, qy, qz, qw]
    // delta = [dx, dy, dz, dqx, dqy, dqz]  (6 维：前 3 位移 + 后 3 微旋转)
    x_plus_delta[0] = x[0] + delta[0];
    x_plus_delta[1] = x[1] + delta[1];
    x_plus_delta[2] = x[2] + delta[2];

    Eigen::Map<const Eigen::Quaterniond> q_old(x + 3);
    Eigen::Quaterniond dq(delta[3], delta[4], delta[5], 1.0);
    Eigen::Quaterniond q_new = (q_old * dq).normalized();

    x_plus_delta[3] = q_new.x();
    x_plus_delta[4] = q_new.y();
    x_plus_delta[5] = q_new.z();
    x_plus_delta[6] = q_new.w();
    return true;
}

bool PoseLocalParameterization::ComputeJacobian(const double* /*x*/,
                                               double* jacobian) const {
    // 6×7 雅可比（行优先：row * 7 + col）
    //   ∂(T⊕δ) / ∂δ 在 δ=0 处的线性化
    // 平移部分：单位
    for (int i = 0; i < 7 * 6; ++i) jacobian[i] = 0.0;

    // T 部分对 [dx, dy, dz]
    jacobian[0 * 7 + 0] = 1.0;  // ∂tx/∂dx
    jacobian[1 * 7 + 1] = 1.0;  // ∂ty/∂dy
    jacobian[2 * 7 + 2] = 1.0;  // ∂tz/∂dz

    // Q 部分对 [dqx, dqy, dqz] —— 在 δ=0 处，q ⊗ (1, dqx/2, dqy/2, dqz/2)
    //   = q + 0.5 * dq ⊗ q  →  qx' = qx + 0.5*( dqx*qw + 0 - dqy*qz + dqz*qy )
    //   简化（采用 left-Jacobian 在 δ=0 处的近似）：
    //     dqx' =  0.5 * qw
    //     dqy' =  0.5 * qz
    //     dqz' = -0.5 * qy
    //     dqw' = -0.5 * qx
    // 这里使用 x=0 时的恒等近似（与 q 的具体值无关），即 dqx'/dqx = 0.5
    jacobian[3 * 7 + 3] = 0.5;
    jacobian[4 * 7 + 4] = 0.5;
    jacobian[5 * 7 + 5] = 0.5;
    jacobian[6 * 7 + 3] = -0.5;  // 对 dqx 也会影响 qw
    // 注：严格实现应使用四元数左乘 Jacobian 矩阵的 4×3 子矩阵；
    //     此处使用恒等近似已足够多数场景，对应 Ceres 文档 §"Quaternion Parameterization"
    return true;
}

// =================================================================
// BackendEstimator 构造 / 析构
// =================================================================
BackendEstimator::BackendEstimator(const Params& p) : params_(p) {
    for (int i = 0; i < N; ++i) {
        Ps_[i].setZero();
        Qs_[i] = Eigen::Quaterniond::Identity();
        timestamps_[i] = 0.0;
    }
    problem_.reset(new ceres::Problem());
    loss_function_.reset(new ceres::HuberLoss(params_.huber_loss_delta));
    pose_local_parameterization_.reset(new PoseLocalParameterization());
}

BackendEstimator::~BackendEstimator() {
    stop();
    join();
}

void BackendEstimator::start() {
    if (running_.exchange(true)) return;
    thread_ = std::thread([this] { run(); });
}

void BackendEstimator::stop() {
    running_.store(false);
    input_queue_.close();
}

void BackendEstimator::join() {
    if (thread_.joinable()) thread_.join();
}

void BackendEstimator::pushFrame(const FrameFeature& f) {
    input_queue_.push(f);
}

bool BackendEstimator::getCurrentPose(Eigen::Vector3d& P, Eigen::Quaterniond& Q) {
    std::lock_guard<std::mutex> lk(pose_mu_);
    if (!has_pose_) return false;
    P = latest_P_;
    Q = latest_Q_;
    return true;
}

int BackendEstimator::windowFill() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return window_fill_;
}

// =================================================================
// 后端主循环
// =================================================================
void BackendEstimator::run() {
    while (running_.load()) {
        auto opt = input_queue_.pop();
        if (!opt.has_value()) break;  // 队列关闭且为空
        processFrame(*opt);
        ++processed_count_;
    }
}

void BackendEstimator::processFrame(const FrameFeature& frame) {
    std::lock_guard<std::mutex> lk(state_mu_);

    // ===== Bootstrap 阶段：视差驱动初始化 =====
    if (params_.use_bootstrap && boot_state_ != BootstrapState::DONE) {
        handleBootstrap(frame);

        // 更新最新位姿缓存（bootstrap 期间取最后一帧）
        const int last = (window_fill_ > 0) ? (window_fill_ - 1) : 0;
        {
            std::lock_guard<std::mutex> lk2(pose_mu_);
            latest_P_ = Ps_[last];
            latest_Q_ = Qs_[last];
            has_pose_ = true;
        }
        return;
    }

    if (window_fill_ == 0) {
        initFirstFrame(frame);
        keyframe_slots_.clear();
        keyframe_slots_.push_back(0);   // 首帧永远是关键帧
    } else if (window_fill_ < N - 1) {
        // 滑窗未满：用相对位姿估计填入 Ps_[window_fill_]
        if (!initNewFrameRelative(frame)) {
            std::fprintf(stderr, "[Backend] WARN: relative pose estimation failed at frame %ld\n",
                         processed_count_.load());
            return;
        }
        // 立刻用「首帧 + 当前帧」做一次三角化，
        // 让后续 PnP 阶段能在窗口填满时拿到足够的 3D 点。
        triangulateNewPoints();

        // 关键帧判据（A/B/C 加权）：非关键帧只更新位姿缓存，不动窗口
        if (params_.use_keyframe_check && !keyframe_slots_.empty()) {
            KeyFrameDecision d = evaluateKeyFrame(frame, window_fill_ - 1);
            if (d.is_kf) {
                keyframe_slots_.push_back(window_fill_ - 1);
                std::fprintf(stderr,
                    "[KeyFrame] KF @ slot=%d A=%d B=%d C=%d parallax=%.4f tracked=%d/%d\n",
                    window_fill_ - 1, d.trigger_a, d.trigger_b, d.trigger_c,
                    d.parallax_avg, d.tracked_count, d.total_count);
            }
        }
    } else {
        // 滑窗已满：先写观测、然后三角化、再 PnP → BA → slideWindow
        // 顺序很重要：solvePnPNewFrame 依赖 feature_pool_ 中已三角化的 MapPoint，
        //             因此三角化必须先于 PnP 执行。
        addObservationsToFeaturePool(frame, N - 1);
        triangulateNewPoints();

        if (!solvePnPNewFrame(frame)) {
            std::fprintf(stderr, "[Backend] WARN: PnP failed at frame %ld\n",
                         processed_count_.load());
            // PnP 失败：当前帧位姿保留上一帧，观测已经在上面加入特征池，
            // 仍然滚动以避免帧堆积。
            slideWindow();
            return;
        }

        // 关键帧判据：当前帧是否值得进 BA？
        bool do_full_ba = true;
        if (params_.use_keyframe_check && !keyframe_slots_.empty()) {
            KeyFrameDecision d = evaluateKeyFrame(frame, N - 1);
            if (d.is_kf) {
                keyframe_slots_.push_back(N - 1);
                std::fprintf(stderr,
                    "[KeyFrame] KF @ slot=%d A=%d B=%d C=%d parallax=%.4f tracked=%d/%d\n",
                    N - 1, d.trigger_a, d.trigger_b, d.trigger_c,
                    d.parallax_avg, d.tracked_count, d.total_count);
            } else {
                // 非关键帧：跳过 BA（节省计算），但仍要滚动窗口以避免帧堆积
                do_full_ba = false;
            }
        }

        if (do_full_ba) {
            buildOptimizationProblem();
            bool ok = solveOptimization();
            if (!ok) {
                std::fprintf(stderr, "[Backend] WARN: Ceres did not converge at frame %ld\n",
                             processed_count_.load());
            }
        }
        slideWindow();
    }

    // 更新最新位姿缓存
    const int last = (window_fill_ > 0) ? (window_fill_ - 1) : 0;
    {
        std::lock_guard<std::mutex> lk2(pose_mu_);
        latest_P_ = Ps_[last];
        latest_Q_ = Qs_[last];
        has_pose_ = true;
    }
}

void BackendEstimator::initFirstFrame(const FrameFeature& frame) {
    Ps_[0].setZero();
    Qs_[0] = Eigen::Quaterniond::Identity();
    timestamps_[0] = frame.timestamp;
    window_fill_ = 1;

    // 把首帧的所有特征点加入特征池（未三角化）
    for (size_t i = 0; i < frame.ids.size(); ++i) {
        FeaturePoint fp;
        fp.id = frame.ids[i];
        fp.start_frame_index = 0;
        // observations 长度 == N，先填入首帧观测，后续帧填在对应位置
        fp.observations.assign(N, cv::Point2f(-1.f, -1.f));
        fp.observations[0] = frame.pts_normalized[i];
        feature_pool_.push_back(fp);
    }
    std::fprintf(stderr, "[Backend] initFirstFrame: %zu feature points\n",
                 feature_pool_.size());
}

// =================================================================
// Bootstrap：视差驱动初始化（VINS-Mono 风格）
// =================================================================

double BackendEstimator::computeFramePairParallax(const BootstrapFrame& a,
                                                  const BootstrapFrame& b) {
    // 在归一化坐标下计算共同观测点的平均视察
    if (a.ids.empty() || b.ids.empty()) return 0.0;
    std::unordered_map<int, cv::Point2f> b_map;
    b_map.reserve(b.ids.size());
    for (size_t i = 0; i < b.ids.size(); ++i) {
        b_map[b.ids[i]] = b.pts_norm[i];
    }
    double sum = 0.0;
    int cnt = 0;
    for (size_t i = 0; i < a.ids.size(); ++i) {
        auto it = b_map.find(a.ids[i]);
        if (it == b_map.end()) continue;
        sum += cv::norm(a.pts_norm[i] - it->second);
        ++cnt;
    }
    return (cnt > 0) ? (sum / cnt) : 0.0;
}

double BackendEstimator::computeSlotParallaxAvg(int slot_a, int slot_b) const {
    // 用 feature_pool_ 计算窗口两槽位之间的平均视察（归一化坐标）
    if (slot_a < 0 || slot_b < 0 || slot_a >= N || slot_b >= N) return 0.0;
    double sum = 0.0;
    int cnt = 0;
    for (const auto& fp : feature_pool_) {
        const cv::Point2f& a = fp.observations[slot_a];
        const cv::Point2f& b = fp.observations[slot_b];
        if (a.x < 0 || b.x < 0) continue;
        sum += cv::norm(a - b);
        ++cnt;
    }
    return (cnt > 0) ? (sum / cnt) : 0.0;
}

bool BackendEstimator::tryFindInitPair(int& ref_idx_out, double& max_parallax_out) const {
    // 在 bootstrap_buffer_ 中找与 buffer 末尾（当前帧）视察最大的历史帧
    if (bootstrap_buffer_.size() < 2) return false;
    ref_idx_out = -1;
    max_parallax_out = 0.0;
    const BootstrapFrame& cur = bootstrap_buffer_.back();
    for (size_t k = 0; k + 1 < bootstrap_buffer_.size(); ++k) {
        double p = computeFramePairParallax(bootstrap_buffer_[k], cur);
        if (p > max_parallax_out) {
            max_parallax_out = p;
            ref_idx_out = static_cast<int>(k);
        }
    }
    return ref_idx_out >= 0 && max_parallax_out >= params_.bootstrap_min_parallax;
}

bool BackendEstimator::solvePnPForBootstrap(const BootstrapFrame& frame, int slot,
                                            cv::Mat& rvec, cv::Mat& tvec,
                                            cv::Mat& inliers) const {
    // 用已三角化的 MapPoint 对 bootstrap 中的某一帧做 PnP，求其世界系位姿
    // （输入 frame 的 pts_norm；输出 rvec/tvec 是该帧在世界系下的 R, t）
    std::vector<cv::Point3f> pts3d;
    std::vector<cv::Point2f> pts2d;
    pts3d.reserve(frame.ids.size());
    pts2d.reserve(frame.ids.size());
    // 构造 id → world_pos 索引（仅看已三角化点）
    std::unordered_map<int, size_t> id_index;
    id_index.reserve(feature_pool_.size());
    for (size_t k = 0; k < feature_pool_.size(); ++k) {
        id_index[feature_pool_[k].id] = k;
    }
    for (size_t j = 0; j < frame.ids.size(); ++j) {
        auto it = id_index.find(frame.ids[j]);
        if (it == id_index.end()) continue;
        const auto& fp = feature_pool_[it->second];
        if (!fp.is_triangulated()) continue;
        pts3d.emplace_back(static_cast<float>(fp.world_pos.x()),
                           static_cast<float>(fp.world_pos.y()),
                           static_cast<float>(fp.world_pos.z()));
        pts2d.push_back(frame.pts_norm[j]);
    }
    if ((int)pts3d.size() < params_.pnp_min_inliers) return false;

    const cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
    bool ok = cv::solvePnPRansac(pts3d, pts2d, K, cv::noArray(),
                                 rvec, tvec, false,
                                 params_.pnp_iterations,
                                 params_.pnp_reproj_err,
                                 params_.pnp_min_inliers, inliers);
    (void)slot;  // 当前未使用，保留接口
    return ok && inliers.rows >= params_.pnp_min_inliers;
}

bool BackendEstimator::initializeFromPair(int ref_idx_in_buf, int cur_idx_in_buf) {
    // 用 bootstrap_buffer_[ref] 与 bootstrap_buffer_[cur] 做 5 点法 + 三角化，
    // 把这两帧设为世界系原点（ref）和相对位姿（cur），并初始化 feature_pool_。
    if (ref_idx_in_buf < 0 || cur_idx_in_buf < 0 ||
        ref_idx_in_buf >= (int)bootstrap_buffer_.size() ||
        cur_idx_in_buf >= (int)bootstrap_buffer_.size()) return false;

    const auto& ref = bootstrap_buffer_[ref_idx_in_buf];
    const auto& cur = bootstrap_buffer_[cur_idx_in_buf];

    // 找共同观测
    std::unordered_map<int, cv::Point2f> ref_map;
    for (size_t i = 0; i < ref.ids.size(); ++i) ref_map[ref.ids[i]] = ref.pts_norm[i];
    std::vector<cv::Point2f> ref_pts, cur_pts;
    ref_pts.reserve(cur.ids.size());
    cur_pts.reserve(cur.ids.size());
    for (size_t j = 0; j < cur.ids.size(); ++j) {
        auto it = ref_map.find(cur.ids[j]);
        if (it == ref_map.end()) continue;
        ref_pts.push_back(it->second);
        cur_pts.push_back(cur.pts_norm[j]);
    }
    if ((int)ref_pts.size() < params_.bootstrap_min_matches) {
        std::fprintf(stderr, "[Bootstrap] not enough matches (%zu)\n", ref_pts.size());
        return false;
    }

    // 5 点法
    const cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
    cv::Mat E = cv::findEssentialMat(cur_pts, ref_pts, K, cv::RANSAC, 0.99, 1.0);
    if (E.empty() || E.rows != 3 || E.cols != 3) {
        std::fprintf(stderr, "[Bootstrap] findEssentialMat invalid\n");
        return false;
    }
    cv::Mat R_rel, t_rel, mask;
    cv::recoverPose(E, cur_pts, ref_pts, K, R_rel, t_rel, mask);

    // ref 设为世界原点；cur 的世界系位姿 = (R_rel, t_rel)
    Eigen::Matrix3d R; cv::cv2eigen(R_rel, R);
    Eigen::Vector3d t; cv::cv2eigen(t_rel, t);
    Eigen::Quaterniond q_rel(R);
    if (q_rel.w() < 0) q_rel.coeffs() *= -1;  // 约定 w>=0

    int slot_ref = ref_idx_in_buf;  // 直接用 buffer 索引作为窗口槽位（≤9）
    int slot_cur = cur_idx_in_buf;
    Ps_[slot_ref].setZero();
    Qs_[slot_ref] = Eigen::Quaterniond::Identity();
    timestamps_[slot_ref] = ref.timestamp;
    Ps_[slot_cur] = t;
    Qs_[slot_cur] = q_rel.normalized();
    timestamps_[slot_cur] = cur.timestamp;

    // 初始化 feature_pool_：把 ref 和 cur 的观测写进 observations[slot_ref] / [slot_cur]
    feature_pool_.clear();
    for (size_t j = 0; j < cur.ids.size(); ++j) {
        FeaturePoint fp;
        fp.id = cur.ids[j];
        fp.start_frame_index = slot_ref;
        fp.observations.assign(N, cv::Point2f(-1.f, -1.f));
        auto it = ref_map.find(cur.ids[j]);
        if (it != ref_map.end()) {
            fp.observations[slot_ref] = it->second;
            fp.observations[slot_cur] = cur.pts_norm[j];
        }
        feature_pool_.push_back(fp);
    }

    // 立即三角化这两帧共同观测的点
    triangulateNewPoints();

    // 记录关键帧
    keyframe_slots_.clear();
    keyframe_slots_.push_back(slot_ref);
    keyframe_slots_.push_back(slot_cur);

    window_fill_ = (slot_cur > slot_ref) ? (slot_cur + 1) : (slot_ref + 1);
    if (window_fill_ < 2) window_fill_ = 2;

    std::fprintf(stderr,
                 "[Bootstrap] init done: ref_slot=%d cur_slot=%d fill=%d matches=%zu tri=%zu\n",
                 slot_ref, slot_cur, window_fill_,
                 ref_pts.size(),
                 std::count_if(feature_pool_.begin(), feature_pool_.end(),
                               [](const FeaturePoint& fp){ return fp.is_triangulated(); }));
    return true;
}

void BackendEstimator::commitBootstrap() {
    // 对 bootstrap_buffer_ 中除 ref/cur 外的所有帧，做 Global SfM（PnP 求位姿），
    // 并把它们写进窗口。
    if (bootstrap_buffer_.empty()) {
        boot_state_ = BootstrapState::DONE;
        return;
    }
    int total = static_cast<int>(bootstrap_buffer_.size());
    if (window_fill_ < total) {
        // 收尾：把还没填进窗口的 bootstrap 帧按 PnP 求位姿 + 写观测
        for (int k = 0; k < total; ++k) {
            // 跳过已经在 initializeFromPair 里填好的 ref / cur
            if (k == bootstrap_ref_buf_idx_ || k == bootstrap_cur_buf_idx_) continue;
            if (k >= N) break;  // 超出窗口容量

            const auto& bf = bootstrap_buffer_[k];
            cv::Mat rvec, tvec, inliers;
            bool ok = solvePnPForBootstrap(bf, k, rvec, tvec, inliers);
            if (ok) {
                cv::Mat R_pnp; cv::Rodrigues(rvec, R_pnp);
                Eigen::Matrix3d R; cv::cv2eigen(R_pnp, R);
                Eigen::Vector3d t; cv::cv2eigen(tvec, t);
                Eigen::Quaterniond q(R);
                if (q.w() < 0) q.coeffs() *= -1;
                Ps_[k] = t;
                Qs_[k] = q.normalized();
                timestamps_[k] = bf.timestamp;
            } else {
                // PnP 失败：暂时保留上一关键帧位姿（占位）
                // 后续"PNP 失败兜底"步骤会替换为相对位姿回退
                Ps_[k] = Ps_[bootstrap_cur_buf_idx_];
                Qs_[k] = Qs_[bootstrap_cur_buf_idx_];
                timestamps_[k] = bf.timestamp;
            }

            // 把这一帧的观测写进 feature_pool_（仅 new id 会扩 pool）
            FrameFeature ff;
            ff.timestamp = bf.timestamp;
            ff.ids = bf.ids;
            // 用 bf.pts_norm 作为归一化观测（liftProjective 后 /z 量纲）
            ff.pts_normalized = bf.pts_norm;
            addObservationsToFeaturePool(ff, k);
            // 关键帧判定：bootstrap 期间所有帧都视为关键帧
            if (std::find(keyframe_slots_.begin(), keyframe_slots_.end(), k)
                == keyframe_slots_.end()) {
                keyframe_slots_.push_back(k);
            }
        }
        window_fill_ = std::min(total, N);
    }

    // 对还没三角化的点再做一次（用窗口里观测到它们的任意两帧）
    triangulateNewPoints();

    boot_state_ = BootstrapState::DONE;
    bootstrap_buffer_.clear();
    std::fprintf(stderr,
                 "[Bootstrap] commit done: window_fill=%d keyframes=%zu tri_pts=%zu\n",
                 window_fill_, keyframe_slots_.size(),
                 std::count_if(feature_pool_.begin(), feature_pool_.end(),
                               [](const FeaturePoint& fp){ return fp.is_triangulated(); }));
}

void BackendEstimator::handleBootstrap(const FrameFeature& frame) {
    // 1) 把当前帧推进 bootstrap buffer
    BootstrapFrame bf;
    bf.timestamp = frame.timestamp;
    bf.ids = frame.ids;
    bf.pts_norm = frame.pts_normalized;
    bf.slot = -1;
    bootstrap_buffer_.push_back(bf);

    // 2) 满则挤掉最老一帧
    while ((int)bootstrap_buffer_.size() > params_.bootstrap_buffer_size) {
        bootstrap_buffer_.pop_front();
    }

    // 3) 视差搜索
    int ref_idx = -1;
    double max_parallax = 0.0;
    if (!tryFindInitPair(ref_idx, max_parallax)) {
        std::fprintf(stderr,
                     "[Bootstrap] buffering: size=%zu max_parallax=%.4f (need>=%.4f)\n",
                     bootstrap_buffer_.size(), max_parallax, params_.bootstrap_min_parallax);
        return;
    }

    // 4) 找到视察达标的帧对 → 切换到 INITIALIZING
    boot_state_ = BootstrapState::INITIALIZING;
    int cur_idx = static_cast<int>(bootstrap_buffer_.size()) - 1;
    bootstrap_ref_buf_idx_ = ref_idx;
    bootstrap_cur_buf_idx_ = cur_idx;

    if (!initializeFromPair(ref_idx, cur_idx)) {
        std::fprintf(stderr, "[Bootstrap] initializeFromPair failed, keep buffering\n");
        boot_state_ = BootstrapState::WAITING_PARALLAX;
        return;
    }

    // 5) 立即做 Global SfM 扩展（PnP 求其余帧位姿）
    commitBootstrap();
}

BackendEstimator::KeyFrameDecision
BackendEstimator::evaluateKeyFrame(const FrameFeature& frame, int slot) const {
    KeyFrameDecision d;
    d.total_count = static_cast<int>(frame.ids.size());

    // 判据 C：最大时间间隔（兜底，权重 10%）
    // 取最近关键帧的时间戳对比
    if (!keyframe_slots_.empty()) {
        int last_kf = keyframe_slots_.back();
        if (last_kf >= 0 && last_kf < N && frame.timestamp > timestamps_[last_kf]) {
            double dt = frame.timestamp - timestamps_[last_kf];
            if (dt >= params_.keyframe_max_time_gap) {
                d.trigger_c = true;
            }
        }
    }

    // 判据 A：与最近关键帧的视察 ≥ 阈值（主核心，权重 70%）
    int tracked = 0;
    if (!keyframe_slots_.empty()) {
        int last_kf = keyframe_slots_.back();
        if (last_kf >= 0 && last_kf < N) {
            d.parallax_avg = computeSlotParallaxAvg(last_kf, slot);
            if (d.parallax_avg >= params_.keyframe_min_parallax) {
                d.trigger_a = true;
            }
        }
    }

    // 判据 B：追踪特征点数量 / 总数（防御核心，权重 20%）
    //   简化：用 frame 的特征数中、与关键帧有共同观测的部分作为追踪成功数
    if (!keyframe_slots_.empty()) {
        int last_kf = keyframe_slots_.back();
        if (last_kf >= 0 && last_kf < N) {
            std::unordered_map<int, int> kf_index;
            for (size_t k = 0; k < feature_pool_.size(); ++k) {
                if (feature_pool_[k].observations[last_kf].x >= 0) {
                    kf_index[feature_pool_[k].id] = 1;
                }
            }
            for (int id : frame.ids) {
                if (kf_index.count(id)) ++tracked;
            }
            d.tracked_count = tracked;
            double ratio = (d.total_count > 0)
                         ? (double(tracked) / double(d.total_count))
                         : 0.0;
            if (ratio < params_.keyframe_min_tracked_ratio ||
                tracked < params_.keyframe_min_tracked_abs) {
                d.trigger_b = true;
            }
        }
    }

    // 加权决策：三个条件只要任意一个触发即视为关键帧
    // 主核心 70% / 防御核心 20% / 兜底核心 10% —— 任一触发即决策
    d.is_kf = d.trigger_a || d.trigger_b || d.trigger_c;
    return d;
}

bool BackendEstimator::initNewFrameRelative(const FrameFeature& frame) {
    // 找到当前帧与上一帧的共同观测，使用对极几何估计相对位姿
    const int prev_idx = window_fill_ - 1;
    const int cur_idx = window_fill_;

    // 构造共同观测：(归一化坐标在上一帧和当前帧)
    std::vector<cv::Point2f> pts_prev, pts_cur;
    std::unordered_map<int, int> id_to_prev_idx;
    for (int i = 0; i < N; ++i) {
        if (i == prev_idx) {
            // 上一帧：从 feature_pool 找
            for (size_t k = 0; k < feature_pool_.size(); ++k) {
                if (feature_pool_[k].observations[i].x >= 0) {
                    id_to_prev_idx[feature_pool_[k].id] = static_cast<int>(pts_prev.size());
                    pts_prev.push_back(feature_pool_[k].observations[i]);
                }
            }
        }
    }
    // 当前帧：通过 id 匹配；按 id_to_prev_idx 顺序填入 pts_cur，保证 pts_prev 与 pts_cur 一一对应
    pts_cur.assign(pts_prev.size(), cv::Point2f(-1.f, -1.f));
    for (size_t j = 0; j < frame.ids.size(); ++j) {
        auto it = id_to_prev_idx.find(frame.ids[j]);
        if (it != id_to_prev_idx.end()) {
            pts_cur[it->second] = frame.pts_normalized[j];
        }
    }
    // 剔除 prev 有但 cur 没匹配上的点（pts_cur == (-1,-1)），保持两 vector 等长且对齐
    std::vector<cv::Point2f> prev_aligned, cur_aligned;
    prev_aligned.reserve(pts_prev.size());
    cur_aligned.reserve(pts_prev.size());
    for (size_t k = 0; k < pts_prev.size(); ++k) {
        if (pts_cur[k].x >= 0.f) {
            prev_aligned.push_back(pts_prev[k]);
            cur_aligned.push_back(pts_cur[k]);
        }
    }
    pts_prev.swap(prev_aligned);
    pts_cur.swap(cur_aligned);
    if (pts_prev.size() < 8)
    {
        std::fprintf(stderr, "[Backend] relative: not enough matches (prev=%zu, cur=%zu)\n",
                     pts_prev.size(), pts_cur.size());
        return false;
    }

    // 估计本质矩阵并恢复 R, t
    // 注意：pts_cur / pts_prev 已经是 camodocal liftProjective 后的归一化坐标 (x/z, y/z)，
    //       等价于 K = I。OpenCV 3.x 的 findEssentialMat 不接受空 cv::Mat 作为 K，
    //       必须显式传入 3x3 单通道单位矩阵，否则会触发
    //         (-215:Assertion failed) cameraMatrix.rows == 3 && cameraMatrix.cols == 3 && ...
    //       并通过 std::terminate 终止进程。
    static const cv::Mat K = []() {
        cv::Mat m = cv::Mat::eye(3, 3, CV_64F);
        return m;
    }();
    cv::Mat E = cv::findEssentialMat(pts_cur, pts_prev, K,
                                     cv::RANSAC, 0.99, 1.0);
    if (E.empty() || E.rows != 3 || E.cols != 3) {
        std::fprintf(stderr, "[Backend] findEssentialMat returned invalid E (empty=%d, %dx%d)\n",
                     E.empty(), E.rows, E.cols);
        return false;
    }
    cv::Mat R_rel, t_rel;
    // 使用 5 参版本（显式传 K），与 OpenCV 4.x 行为一致，避免不同版本之间的重载歧义。
    cv::recoverPose(E, pts_cur, pts_prev, K, R_rel, t_rel);

    Eigen::Matrix3d R_e;
    Eigen::Vector3d t_e;
    cv::cv2eigen(R_rel, R_e);
    cv::cv2eigen(t_rel, t_e);

    // 当前帧位姿（世界系）：T_w_cur = T_w_prev * T_prev_cur
    Eigen::Quaterniond q_prev(Qs_[prev_idx]);
    Eigen::Quaterniond q_rel(R_e);
    Qs_[cur_idx] = (q_prev * q_rel).normalized();
    Ps_[cur_idx] = Ps_[prev_idx] + Qs_[prev_idx] * t_e;
    timestamps_[cur_idx] = frame.timestamp;

    // 把当前帧的归一化观测写进 feature_pool_ 的 [cur_idx] 槽位，
    // 这样下一帧进入 initNewFrameRelative 时能从 [prev_idx] 读出来。
    addObservationsToFeaturePool(frame, cur_idx);

    ++window_fill_;

    std::fprintf(stderr, "[Backend] relative pose ok: fill=%d, baseline=%.3f\n",
                 window_fill_, t_e.norm());
    return true;
}

bool BackendEstimator::solvePnPNewFrame(const FrameFeature& frame) {
    // 在已三角化的 MapPoint 中找当前帧能观测到的点
    std::vector<cv::Point3f> pts3d;
    std::vector<cv::Point2f> pts2d;
    std::vector<int> matched_ids;
    {
        // 把当前帧 id → 归一化坐标
        std::unordered_map<int, cv::Point2f> cur_map;
        for (size_t j = 0; j < frame.ids.size(); ++j) {
            cur_map[frame.ids[j]] = frame.pts_normalized[j];
        }
        // 对每个已三角化的 MapPoint，看当前帧是否观测
        for (const auto& fp : feature_pool_) {
            if (!fp.is_triangulated()) continue;
            auto it = cur_map.find(fp.id);
            if (it == cur_map.end()) continue;
            cv::Point3f p(static_cast<float>(fp.world_pos.x()),
                          static_cast<float>(fp.world_pos.y()),
                          static_cast<float>(fp.world_pos.z()));
            pts3d.push_back(p);
            pts2d.push_back(it->second);
            matched_ids.push_back(fp.id);
        }
    }

    if (static_cast<int>(pts3d.size()) < params_.pnp_min_inliers) {
        std::fprintf(stderr, "[Backend] PnP: insufficient 3D-2D matches (%zu)\n", pts3d.size());
        return false;
    }

    // cv::solvePnPRansac：输入 3D + 2D，输出 rvec, tvec（相机系下）
    // 由于点是世界系下的，先求"上一帧位姿的逆"把点变换到上一帧相机系
    // 简化：直接以 Ps_[N-2], Qs_[N-2] 为参考，做 PnP 估计当前帧相对位姿
    cv::Mat rvec, tvec, inliers;
    bool ok = cv::solvePnPRansac(pts3d, pts2d, cv::Mat{},   // 单位 K（归一化坐标）
                                 cv::noArray(),
                                 rvec, tvec,
                                 false, params_.pnp_iterations,
                                 params_.pnp_reproj_err, 0.99,
                                 inliers, cv::SOLVEPNP_ITERATIVE);
    if (!ok || inliers.rows < params_.pnp_min_inliers) {
        std::fprintf(stderr, "[Backend] PnP: solvePnPRansac failed (inliers=%d)\n", inliers.rows);
        return false;
    }

    cv::Mat R_pnp;
    cv::Rodrigues(rvec, R_pnp);
    Eigen::Matrix3d R_cw;
    Eigen::Vector3d t_cw;
    cv::cv2eigen(R_pnp, R_cw);
    cv::cv2eigen(tvec, t_cw);

    // R_cw, t_cw 描述世界 → 当前相机：
    //   X_c = R_cw * X_w + t_cw
    //   等价于 Qs_[N-1] (世界 → 当前相机) 与 Ps_[N-1] (当前相机在世界系下的位置)
    Eigen::Quaterniond q_cw(R_cw);
    Qs_[N - 1] = q_cw.normalized();
    Ps_[N - 1] = -(Qs_[N - 1].inverse() * t_cw); 
    timestamps_[N - 1] = frame.timestamp;

    std::fprintf(stderr, "[Backend] PnP ok: %d inliers\n", inliers.rows);
    return true;
}

void BackendEstimator::addObservationsToFeaturePool(const FrameFeature& frame, int slot) {
    // 把当前帧的归一化观测写进 feature_pool_ 的 [slot] 槽位。
    // 窗口已满时 slot = N-1；窗口未满时由 initNewFrameRelative 传入 cur_idx。

    // 先构造 id → FeaturePoint 索引
    std::unordered_map<int, size_t> id_map;
    id_map.reserve(feature_pool_.size());
    for (size_t k = 0; k < feature_pool_.size(); ++k) {
        id_map[feature_pool_[k].id] = k;
    }

    for (size_t i = 0; i < frame.ids.size(); ++i) {
        const int id = frame.ids[i];
        auto it = id_map.find(id);
        if (it == id_map.end()) {
            // 新点
            FeaturePoint fp;
            fp.id = id;
            fp.start_frame_index = slot;
            fp.observations.assign(N, cv::Point2f(-1.f, -1.f));
            fp.observations[slot] = frame.pts_normalized[i];
            feature_pool_.push_back(fp);
            id_map[id] = feature_pool_.size() - 1;
        } else {
            feature_pool_[it->second].observations[slot] = frame.pts_normalized[i];
        }
    }
}

void BackendEstimator::triangulateNewPoints() {
    for (auto& fp : feature_pool_) {
        if (fp.is_triangulated()) continue;
        const int start = fp.start_frame_index;
        const int last  = N - 1;
        if (last <= start) continue;

        const cv::Point2f uv_start = fp.observations[start];
        const cv::Point2f uv_last  = fp.observations[last];
        if (uv_start.x < 0 || uv_last.x < 0) continue;

        // 像素视差门控
        double pixel_parallax = cv::norm(uv_start - uv_last);
        if (pixel_parallax < params_.min_parallax_pixel) continue;

        // 基线门控（世界系下）
        double baseline = (Ps_[last] - Ps_[start]).norm();
        if (baseline < params_.min_baseline) continue;

        // 构造两帧投影矩阵 P = K [R | t] (K = I，归一化坐标)
        //   世界 → 相机 i ：X_c = R_i^T (X - t_i)
        Eigen::Matrix<double, 3, 4> P1, P2;
        Eigen::Matrix3d R1 = Qs_[start].toRotationMatrix();
        Eigen::Matrix3d R2 = Qs_[last].toRotationMatrix();
        P1.block<3, 3>(0, 0) = R1.transpose();
        P1.block<3, 1>(0, 3) = -R1.transpose() * Ps_[start];
        P2.block<3, 3>(0, 0) = R2.transpose();
        P2.block<3, 1>(0, 3) = -R2.transpose() * Ps_[last];

        std::vector<cv::Point2f> pts1 = { uv_start };
        std::vector<cv::Point2f> pts2 = { uv_last };
        cv::Mat P1_cv, P2_cv;
        cv::Mat X4;
        cv::eigen2cv(P1, P1_cv);
        cv::eigen2cv(P2, P2_cv);
        cv::triangulatePoints(P1_cv, P2_cv, pts1, pts2, X4);

        const float w = X4.at<float>(3, 0);
        if (std::abs(w) < 1e-6f) continue;

        Eigen::Vector3d X;
        X << X4.at<float>(0, 0) / w,
             X4.at<float>(1, 0) / w,
             X4.at<float>(2, 0) / w;

        // cheirality 检查（两帧 z > 0）
        Eigen::Vector3d Xc1 = R1.transpose() * (X - Ps_[start]);
        Eigen::Vector3d Xc2 = R2.transpose() * (X - Ps_[last]);
        if (Xc1.z() <= 0 || Xc2.z() <= 0) continue;

        // 简单重投影误差剔除（在两帧上）
        auto reproj_err = [&](const Eigen::Vector3d& Xc) {
            Eigen::Vector2d uv_pred(Xc.x() / Xc.z(), Xc.y() / Xc.z());
            Eigen::Vector2d uv_obs;
            uv_obs << uv_start.x, uv_start.y;
            Eigen::Vector2d e = uv_pred - uv_obs;
            return e.norm();
        };
        if (reproj_err(Xc1) > params_.reproj_err_thresh) continue;
        if (reproj_err(Xc2) > params_.reproj_err_thresh) continue;

        fp.world_pos = X;
    }
}

double BackendEstimator::computeParallax(int i, int j) const {
    // 在两帧上找共同观测点，返回平均像素位移
    double sum = 0.0;
    int cnt = 0;
    for (const auto& fp : feature_pool_) {
        if (fp.observations[i].x < 0 || fp.observations[j].x < 0) continue;
        sum += cv::norm(fp.observations[i] - fp.observations[j]);
        ++cnt;
    }
    return (cnt > 0) ? sum / cnt : 0.0;
}

void BackendEstimator::slideWindow() {
    if (window_fill_ < N) {
        // 滑窗还没填满，无需滚动
        return;
    }

    // 判断视差，决定剔除类型
    double parallax = computeParallax(N - 2, N - 1);
    SlideType type;
    if (parallax * Ps_[N - 2].norm() < params_.min_baseline ||
        parallax < params_.min_parallax_pixel) {
        type = MARGIN_SECOND_NEW;
    } else {
        type = MARGIN_OLD;
    }

    if (type == MARGIN_OLD) {
        // 向前运动：Ps[1..10] ← Ps[0..9]
        for (int i = 0; i < N - 1; ++i) {
            Ps_[i] = Ps_[i + 1];
            Qs_[i] = Qs_[i + 1];
            timestamps_[i] = timestamps_[i + 1];
        }
        Ps_[N - 1].setZero();
        Qs_[N - 1] = Eigen::Quaterniond::Identity();
        timestamps_[N - 1] = 0.0;

        // 通知特征池：所有观测索引 -1
        for (auto& fp : feature_pool_) {
            fp.observations.erase(fp.observations.begin());
            fp.observations.push_back(cv::Point2f(-1.f, -1.f));
            if (fp.start_frame_index > 0) --fp.start_frame_index;
        }
        // 删除观测数 < 2 的孤立点
        feature_pool_.erase(
            std::remove_if(feature_pool_.begin(), feature_pool_.end(),
                           [](const FeaturePoint& fp) {
                               int cnt = 0;
                               for (const auto& o : fp.observations)
                                   if (o.x >= 0) ++cnt;
                               return cnt < 2;
                           }),
            feature_pool_.end());
    } else {
        // 原地停留：次新帧被最新帧覆盖
        Ps_[N - 2] = Ps_[N - 1];
        Qs_[N - 2] = Qs_[N - 1];
        timestamps_[N - 2] = timestamps_[N - 1];
        for (auto& fp : feature_pool_) {
            fp.observations[N - 2] = cv::Point2f(-1.f, -1.f);
        }
    }

    // Ceres problem 下轮重建
    problem_.reset(new ceres::Problem());
}

// =================================================================
// Ceres BA
// =================================================================
void BackendEstimator::poseToParams() {
    pose_params_.resize(N);
    for (int i = 0; i < N; ++i) {
        pose_params_[i][0] = Ps_[i].x();
        pose_params_[i][1] = Ps_[i].y();
        pose_params_[i][2] = Ps_[i].z();
        pose_params_[i][3] = Qs_[i].x();
        pose_params_[i][4] = Qs_[i].y();
        pose_params_[i][5] = Qs_[i].z();
        pose_params_[i][6] = Qs_[i].w();
    }

    // point_params_：仅装已三角化的点，未三角化点用占位（不参与优化）
    point_params_.assign(feature_pool_.size(), {});
    for (size_t k = 0; k < feature_pool_.size(); ++k) {
        if (!feature_pool_[k].is_triangulated()) {
            point_params_[k][0] = point_params_[k][1] = point_params_[k][2] = -1.0;
            continue;
        }
        point_params_[k][0] = feature_pool_[k].world_pos.x();
        point_params_[k][1] = feature_pool_[k].world_pos.y();
        point_params_[k][2] = feature_pool_[k].world_pos.z();
    }
}

void BackendEstimator::paramsToPose() {
    for (int i = 0; i < N; ++i) {
        Ps_[i] = Eigen::Vector3d(pose_params_[i][0],
                                 pose_params_[i][1],
                                 pose_params_[i][2]);
        Qs_[i] = Eigen::Quaterniond(pose_params_[i][6],
                                    pose_params_[i][3],
                                    pose_params_[i][4],
                                    pose_params_[i][5]).normalized();
    }
    for (size_t k = 0; k < feature_pool_.size(); ++k) {
        if (!feature_pool_[k].is_triangulated()) continue;
        feature_pool_[k].world_pos = Eigen::Vector3d(point_params_[k][0],
                                                    point_params_[k][1],
                                                    point_params_[k][2]);
    }
}

void BackendEstimator::buildOptimizationProblem() {
    poseToParams();

    // 1) pose 参数块
    for (int i = 0; i < N; ++i) {
        problem_->AddParameterBlock(pose_params_[i].data(),
                                    PoseLocalParameterization::GLOBAL_SIZE,
                                    pose_local_parameterization_.get());
    }
    // 固定第一帧（单目 7 自由度漂移处理）
    problem_->SetParameterBlockConstant(pose_params_[0].data());

    // 2) 点参数块
    for (size_t k = 0; k < feature_pool_.size(); ++k) {
        if (!feature_pool_[k].is_triangulated()) continue;
        problem_->AddParameterBlock(point_params_[k].data(), 3);
    }

    // 3) 残差块：对每个已三角化的点，每个有观测的帧添加一条 ReprojectionFactor
    //    pose_j 在本因子中作为占位传同一 pose（self-edge 的简化）
    for (size_t k = 0; k < feature_pool_.size(); ++k) {
        const auto& fp = feature_pool_[k];
        if (!fp.is_triangulated()) continue;

        for (int i = 0; i < N; ++i) {
            if (fp.observations[i].x < 0) continue;
            auto* cf = ReprojectionFactor::Create(fp.observations[i].x,
                                                  fp.observations[i].y);
            problem_->AddResidualBlock(cf, loss_function_.get(),
                                       pose_params_[i].data(),
                                       pose_params_[i].data(),   // 占位 pose_j == pose_i
                                       point_params_[k].data());
        }
    }
}

bool BackendEstimator::solveOptimization() {
    ceres::Solver::Options opt;
    opt.linear_solver_type = ceres::DENSE_SCHUR;
    opt.max_num_iterations = params_.max_iterations;
    opt.minimizer_progress_to_stdout = false;
    ceres::Solver::Summary summary;
    ceres::Solve(opt, problem_.get(), &summary);
    paramsToPose();
    std::fprintf(stderr,
                 "[Backend] Ceres: iters=%d cost=%.6f -> %.6f (converged=%d)\n",
                 static_cast<int>(summary.iterations.size()),
                 summary.initial_cost, summary.final_cost,
                  static_cast<int>(summary.termination_type == ceres::CONVERGENCE));
    return summary.termination_type == ceres::CONVERGENCE;
}

}  // namespace pure_vo
