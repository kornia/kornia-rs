// KISS-ICP 1.3.0's C++ core (the KISS-ICP pipeline without its Python
// wrapper) on xyzt scans: the 3D reference for docs/benchmark-lidar.md.
//
// usage: kiss_icp_odometry <scans dir> <out dir> [frames] [threads, 0 = all]
// Reads NNNNNN.bin files of f64 [x, y, z, t] rows (as made for
// examples/lidar_odometry) and writes poses.txt (3x4 row-major per scan) and
// stages_ms.csv, with the same stages as examples/lidar_odometry.
// Build: see CMakeLists.txt.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <Eigen/Core>
#include <sophus/se3.hpp>
#include "kiss_icp/core/Preprocessing.hpp"
#include "kiss_icp/core/Registration.hpp"
#include "kiss_icp/core/Threshold.hpp"
#include "kiss_icp/core/VoxelHashMap.hpp"
#include "kiss_icp/core/VoxelUtils.hpp"
using namespace kiss_icp;
int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <scans dir> <out dir> [frames] [threads]\n", argv[0]);
    return 1;
  }
  std::string dir = argv[1], out = argv[2];
  int n = argc > 3 ? std::stoi(argv[3]) : 1101;
  // 0 = all cores (KISS default).
  int threads = argc > 4 ? std::stoi(argv[4]) : 0;
  const double vs = 1.0, max_range = 100.0;
  Preprocessor pre(max_range, 0.0, true, threads);
  Registration reg(500, 1e-4, threads);
  VoxelHashMap map(vs, max_range, 20);
  AdaptiveThreshold th(2.0, 0.1, max_range);
  Sophus::SE3d last_pose, last_delta;
  std::FILE* pf = std::fopen((out + "/poses.txt").c_str(), "w");
  std::FILE* sf = std::fopen((out + "/stages_ms.csv").c_str(), "w");
  if (!pf || !sf) {
    std::fprintf(stderr, "cannot write to %s: create it first\n", out.c_str());
    return 1;
  }
  std::fprintf(sf, "deskew,voxelize,align,map_update,n_source\n");
  using clk = std::chrono::steady_clock;
  auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  for (int i = 0; i < n; ++i) {
    char name[64]; std::snprintf(name, sizeof name, "/%06d.bin", i);
    std::ifstream f(dir + name, std::ios::binary | std::ios::ate);
    if (!f) break;
    size_t bytes = f.tellg(); f.seekg(0);
    if (bytes % 32 != 0) { std::fprintf(stderr, "%s%s: %zu bytes, not x,y,z,t f64 rows\n", dir.c_str(), name, bytes); return 1; }
    std::vector<double> buf(bytes / 8); f.read(reinterpret_cast<char*>(buf.data()), bytes);
    if (static_cast<size_t>(f.gcount()) != bytes) { std::fprintf(stderr, "%s%s: short read\n", dir.c_str(), name); return 1; }
    std::vector<Eigen::Vector3d> pts(buf.size() / 4); std::vector<double> ts(buf.size() / 4);
    for (size_t k = 0; k < pts.size(); ++k) { pts[k] = {buf[4*k], buf[4*k+1], buf[4*k+2]}; ts[k] = buf[4*k+3]; }
    auto t0 = clk::now();
    auto frame = pre.Preprocess(pts, ts, last_delta);
    auto t1 = clk::now();
    auto down = VoxelDownsample(frame, vs * 0.5);
    auto source = VoxelDownsample(down, vs * 1.5);
    auto t2 = clk::now();
    double sigma = th.ComputeThreshold();
    auto guess = last_pose * last_delta;
    auto pose = reg.AlignPointsToMap(source, map, guess, 3.0 * sigma, sigma);
    auto t3 = clk::now();
    th.UpdateModelDeviation(guess.inverse() * pose);
    map.Update(down, pose);
    auto t4 = clk::now();
    last_delta = last_pose.inverse() * pose; last_pose = pose;
    Eigen::Matrix4d m = pose.matrix();
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 4; ++c) std::fprintf(pf, "%.12e%c", m(r, c), (r == 2 && c == 3) ? '\n' : ' ');
    std::fprintf(sf, "%f,%f,%f,%f,%zu\n", ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), source.size());
  }
  std::fclose(pf); std::fclose(sf);
  return 0;
}
