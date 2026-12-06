AprilTag homography estimation now rejects degenerate quads that could
previously produce unusable matrices. It shares the four-point solver used by
`kornia-3d`.
