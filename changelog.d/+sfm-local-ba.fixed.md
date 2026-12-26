In `kornia-calib` SfM, the first local bundle adjustment after camera registration skips sightings that fail the new pose’s reprojection check. Later solves can still use them.
