"""Measure map construction and remapping of a 752 x 480 grayscale pair."""

import numpy as np
from _bench import bench, print_table

from kornia_rs import k3d


def main():
    camera = k3d.PinholeCamera(458, 457, 367, 248, -0.28, 0.07, 0.001, 0.0)
    rotation = np.eye(3)
    translation = np.array([-0.11, 0.0, 0.0])
    image = np.random.default_rng(42).integers(256, size=(480, 752), dtype=np.uint8)

    def build():
        return k3d.StereoRectifier(camera, camera, (752, 480), rotation, translation)

    rig = build()

    def rectify():
        return rig.rectify_left(image), rig.rectify_right(image)

    print_table("Stereo rectification", [
        bench(build, name="build maps", min_iters=5),
        bench(rectify, name="rectify pair", min_iters=5),
    ], fastest_marker=False)


if __name__ == "__main__":
    main()
