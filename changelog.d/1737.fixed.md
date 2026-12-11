`LaserScan::to_scan` now returns a typed error for a non-finite `angle_min` or `angle_increment`, preventing NaN coordinates in the resulting scan.
