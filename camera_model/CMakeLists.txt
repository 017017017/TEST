cmake_minimum_required(VERSION 3.10)
project(camera_model VERSION 1.0.0 LANGUAGES CXX)

# ==============================================================
# camera_model —— camodocal 标准相机模型库（已剥离 ROS 依赖）
#
# 本 CMakeLists 是新增的"非 ROS 构建文件"，用于替代原本的 catkin
# 构建文件（已被删除）。源码（*.cc / *.h）保持原样，仅以独立
# 静态库形式提供给上层 pure_vo 项目使用。
#
# 仅依赖：
#   OpenCV / Eigen3 / Ceres / Boost (filesystem, program_options, system)
# ==============================================================

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-O3 -fPIC)
endif()

# ---- 依赖 ----
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)
find_package(Boost REQUIRED COMPONENTS filesystem program_options system)

# ---- 头文件路径 ----
set(CAMERA_MODEL_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")

# ---- 库源码 ----
set(CAMERA_MODEL_SOURCES
    src/chessboard/Chessboard.cc
    src/calib/CameraCalibration.cc
    src/camera_models/Camera.cc
    src/camera_models/CameraFactory.cc
    src/camera_models/CostFunctionFactory.cc
    src/camera_models/PinholeCamera.cc
    src/camera_models/CataCamera.cc
    src/camera_models/EquidistantCamera.cc
    src/camera_models/ScaramuzzaCamera.cc
    src/sparse_graph/Transform.cc
    src/gpl/gpl.cc
    src/gpl/EigenQuaternionParameterization.cc
)

add_library(camera_model STATIC ${CAMERA_MODEL_SOURCES})

target_include_directories(camera_model
    PUBLIC
        ${CAMERA_MODEL_INCLUDE_DIR}
        ${OpenCV_INCLUDE_DIRS}
        ${EIGEN3_INCLUDE_DIR}
        ${CERES_INCLUDE_DIRS}
        ${Boost_INCLUDE_DIRS}
)

target_link_libraries(camera_model
    PUBLIC
        ${OpenCV_LIBS}
        Eigen3::Eigen
        ${CERES_LIBRARIES}
        ${Boost_LIBRARIES}
)

# 别名：camera_model::camera_model
add_library(camera_model::camera_model ALIAS camera_model)
