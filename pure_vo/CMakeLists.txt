cmake_minimum_required(VERSION 3.10)
project(pure_vo VERSION 1.0.0 LANGUAGES CXX)

# ==============================================================
# pure_vo —— 纯视觉、无 ROS 的局部滑窗 VO
#
# 依赖：
#   - OpenCV        (>= 3.0)
#   - Eigen3        (>= 3.3)
#   - Ceres Solver  (>= 1.14)
#   - yaml-cpp      (>= 0.5)
#   - camera_model  (camodocal，本仓库 ../camera_model)
#   - pthread       (C++ std::thread)
# ==============================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

#if(NOT CMAKE_BUILD_TYPE)
    #set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
#endif()
IF(NOT CMAKE_BUILD_TYPE)
  SET(CMAKE_BUILD_TYPE Debug)
ENDIF()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        add_compile_options(-Wall -Wextra -Wno-unused-parameter)
    else()
        add_compile_options(-Wall -Wextra -Wno-unused-parameter -O3)
    endif()
endif()

#set(EIGEN3_INCLUDE_DIR "/home/user/Downloads/eigen-3.4.0")
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Threads REQUIRED)

# ---- 引入 camodocal（camera_model 子目录）----
set(CAMODOCAL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../camera_model"
    CACHE PATH "Path to camera_model (camodocal) directory")
if(NOT EXISTS "${CAMODOCAL_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "camera_model not found at ${CAMODOCAL_DIR}")
endif()
add_subdirectory(${CAMODOCAL_DIR} ${CMAKE_BINARY_DIR}/camera_model_build)

# ---- pure_vo 库 ----
set(PURE_VO_SOURCES
    src/FrontendTracker.cpp
    src/BackendEstimator.cpp
    src/ReprojectionFactor.cpp
)

add_library(pure_vo_lib STATIC ${PURE_VO_SOURCES})

target_include_directories(pure_vo_lib
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
        ${EIGEN3_INCLUDE_DIR}
        ${CERES_INCLUDE_DIRS}
        ${YAML_CPP_INCLUDE_DIR}
)

target_link_libraries(pure_vo_lib
    PUBLIC
        ${OpenCV_LIBS}
        Eigen3::Eigen
        ${CERES_LIBRARIES}
        yaml-cpp
        camera_model::camera_model
        Threads::Threads
)

# ---- pure_vo 可执行 ----
add_executable(pure_vo src/main.cpp)
target_link_libraries(pure_vo PRIVATE pure_vo_lib)

# ---- 安装（可选）----
install(TARGETS pure_vo pure_vo_lib
        RUNTIME DESTINATION bin
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
