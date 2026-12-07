// open_karto scan-matching odometry on a CARMEN log, loop closing off: the
// reference for docs/benchmark-lidar.md.
//
// usage: karto_odometry <log.clf> <poses.txt> [min_travel_m] [min_heading_rad]
// Writes "timestamp x y yaw" for every FLASER line; a scan the travel gate
// skips gets the last corrected pose composed with the odometry since it.
// Prints the time spent in Mapper::Process per processed scan.
//
// Build with open_karto 1.2.3's sources (https://github.com/ros-perception/open_karto):
//   g++ -O2 -std=c++14 -DNDEBUG -I<open_karto>/include <open_karto>/src/Karto.cpp \
//     <open_karto>/src/Mapper.cpp karto_odometry.cpp -lboost_thread -lboost_system \
//     -lpthread -o karto_odometry
#include <open_karto/Mapper.h>
#include <algorithm>
#include <sys/stat.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static karto::Pose2 compose(const karto::Pose2& a, const karto::Pose2& d) {
  double c = std::cos(a.GetHeading()), s = std::sin(a.GetHeading());
  return karto::Pose2(a.GetX() + c * d.GetX() - s * d.GetY(),
                      a.GetY() + s * d.GetX() + c * d.GetY(),
                      a.GetHeading() + d.GetHeading());
}
static karto::Pose2 between(const karto::Pose2& a, const karto::Pose2& b) {
  double dx = b.GetX() - a.GetX(), dy = b.GetY() - a.GetY();
  double c = std::cos(a.GetHeading()), s = std::sin(a.GetHeading());
  return karto::Pose2(c * dx + s * dy, -s * dx + c * dy, b.GetHeading() - a.GetHeading());
}

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: %s log.clf poses.txt [min_travel] [min_heading]\n", argv[0]); return 1; }
  double min_dist = argc > 3 ? std::atof(argv[3]) : 0.2;
  double min_head = argc > 4 ? std::atof(argv[4]) : 0.175;
  karto::Mapper mapper;
  mapper.setParamUseScanMatching(true);
  mapper.setParamDoLoopClosing(false);
  mapper.setParamMinimumTravelDistance(min_dist);
  mapper.setParamMinimumTravelHeading(min_head);
  karto::Name name("laser0");
  karto::LaserRangeFinder* laser =
      karto::LaserRangeFinder::CreateLaserRangeFinder(karto::LaserRangeFinder_Custom, name);
  laser->SetOffsetPose(karto::Pose2(0, 0, 0));
  laser->SetMinimumRange(0.0);
  laser->SetMaximumRange(81.9);
  laser->SetMinimumAngle(-M_PI / 2);
  laser->SetMaximumAngle(M_PI / 2);
  int beams = 180;  // from the first FLASER line, FOV fixed at 180 deg
  {
    std::ifstream pre(argv[1]);
    std::string l;
    while (std::getline(pre, l)) {
      if (l.rfind("FLASER", 0) == 0) { std::istringstream s(l); std::string t; s >> t >> beams; break; }
    }
  }
  laser->SetAngularResolution(M_PI / (beams - 1));
  laser->SetRangeThreshold(40.0);
  karto::Dataset ds;
  ds.Add(laser);

  struct stat si, so;
  if (stat(argv[1], &si) == 0 && stat(argv[2], &so) == 0 && si.st_dev == so.st_dev &&
      si.st_ino == so.st_ino) {
    std::fprintf(stderr, "output %s is the input log\n", argv[2]);
    return 1;
  }
  std::ifstream in(argv[1]);
  std::FILE* out = std::fopen(argv[2], "w");
  if (!in || !out) {
    std::fprintf(stderr, "cannot read %s or write %s\n", argv[1], argv[2]);
    return 1;
  }
  std::string line;
  bool have = false;
  karto::Pose2 last_odom, last_corr;
  double total_ms = 0; long n = 0, processed = 0;
  while (std::getline(in, line)) {
    if (line.rfind("FLASER", 0) != 0) continue;
    std::istringstream ss(line);
    std::string tag; int nr; ss >> tag >> nr;
    std::vector<kt_double> r(nr);
    for (auto& v : r) ss >> v;
    double x, y, th, ox, oy, oth, ts; std::string host;
    ss >> x >> y >> th >> ox >> oy >> oth >> ts;
    karto::Pose2 odom(ox, oy, oth);
    auto* scan = new karto::LocalizedRangeScan(name, r);
    scan->SetOdometricPose(odom);
    karto::Pose2 guess = have ? compose(last_corr, between(last_odom, odom)) : odom;
    scan->SetCorrectedPose(guess);
    auto t0 = std::chrono::steady_clock::now();
    bool ok = mapper.Process(scan);
    total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    karto::Pose2 pose = ok ? scan->GetCorrectedPose() : guess;
    if (ok) { ds.Add(scan); processed++; last_odom = odom; last_corr = pose; have = true; }
    else { delete scan; if (!have) { last_odom = odom; last_corr = odom; have = true; } }
    std::fprintf(out, "%.6f %.9f %.9f %.9f\n", ts, pose.GetX(), pose.GetY(), pose.GetHeading());
    n++;
  }
  std::fclose(out);
  std::fprintf(stderr, "scans %ld processed %ld total %.1f ms (%.3f ms/scan, %.3f ms/processed)\n",
               n, processed, total_ms, total_ms / std::max(1L, n), total_ms / std::max(1L, processed));
}
