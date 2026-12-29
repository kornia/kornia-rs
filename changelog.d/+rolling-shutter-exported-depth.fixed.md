`kornia_3d::rolling_shutter::refine_pose_velocity` checks point depths at the `f32` pose it
returns. Far from the map origin, rounding the translation could put every point on the camera
plane and the fit still returned `Ok`. It now returns `InsufficientCorrespondences`.
