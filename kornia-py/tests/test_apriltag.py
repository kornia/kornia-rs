import functools
from pathlib import Path

import kornia_rs as K
import numpy as np
import pytest

TAG36H11_TAG = (
    Path(__file__).parents[2]
    / "tests"
    / "data"
    / "apriltag-imgs"
    / "tag36h11"
    / "tag36_11_00005.png"
)

TagFamilyKind = K.apriltag.family.TagFamilyKind


def test_all_tag_family_kind():
    all = TagFamilyKind.all()
    all_expected = [
        TagFamilyKind("tag16_h5"),
        TagFamilyKind("tag36_h11"),
        TagFamilyKind("tag36_h10"),
        TagFamilyKind("tag25_h9"),
        TagFamilyKind("tagcircle21_h7"),
        TagFamilyKind("tagcircle49_h12"),
        TagFamilyKind("tagcustom48_h12"),
        TagFamilyKind("tagstandard41_h12"),
        TagFamilyKind("tagstandard52_h13"),
    ]

    assert all == all_expected


def test_quick_decode_max_hamming():
    # Test custom max_hamming in constructor
    qd = K.apriltag.family.QuickDecode(4, [1, 2, 3, 4], max_hamming=1)
    assert qd.max_hamming == 1

    # Test setter
    qd.max_hamming = 3
    assert qd.max_hamming == 3

    # Test invalid value (>3) raises error
    with pytest.raises(Exception):
        qd.max_hamming = 4


def test_tag_family_kind_min_hamming():
    # tag16_h5 has min_hamming=5, so max_safe_hamming=(5-1)/2=2
    tag16h5 = TagFamilyKind("tag16_h5")
    assert tag16h5.min_hamming == 5
    assert tag16h5.max_safe_hamming == 2

    # Setting max_hamming=2 should work (at the limit)
    tag16h5.with_max_hamming(2)

    # Setting max_hamming=3 should fail (exceeds max_safe_hamming for this family)
    with pytest.raises(Exception):
        tag16h5.with_max_hamming(3)

    # tag36_h11 has min_hamming=11, so max_safe_hamming=(11-1)/2=5
    tag36h11 = TagFamilyKind("tag36_h11")
    assert tag36h11.min_hamming == 11
    assert tag36h11.max_safe_hamming == 5


def test_tag_family_into_family_kind():
    qd = K.apriltag.family.QuickDecode(4, [1, 2, 3, 4])
    sb = K.apriltag.family.SharpeningBuffer(10)
    tf = K.apriltag.family.TagFamily(
        name="custom",
        width_at_border=2,
        reversed_border=False,
        total_width=10,
        nbits=4,
        bit_x=[0, 1, 2, 3],
        bit_y=[0, 1, 2, 3],
        code_data=[1, 2, 3, 4],
        min_hamming=5,
        quick_decode=qd,
        sharpening_buffer=sb,
    )
    kind = tf.into_tag_family_kind()
    assert kind.name == "custom"


def test_decode_tags_config_requires_tag_families():
    with pytest.raises(Exception):
        K.apriltag.DecodeTagsConfig([])


@pytest.mark.skipif(
    not TAG36H11_TAG.exists(),
    reason="apriltag-imgs tag36h11 fixture not vendored in this checkout",
)
def test_apriltag_decoder():
    kinds = [TagFamilyKind("tag36_h11")]
    config = K.apriltag.DecodeTagsConfig(kinds)
    decoder = K.apriltag.AprilTagDecoder(config, K.image.ImageSize(60, 60))

    expected_quad = [(50.0, 10.0), (50.0, 50.0), (10.0, 50.0), (10.0, 10.0)]

    with open(TAG36H11_TAG, "rb") as f:
        img_data = f.read()
    img: np.ndarray = K.io.decode_image_png_u8(bytes(img_data), (60, 60), "mono")
    assert img.shape == (60, 60, 1)
    assert img.dtype == np.uint8

    detection = decoder.decode(img)
    assert len(detection) == 1
    assert detection[0].id == 5

    # Tolerance of 0.5px: the C-equivalent decimation/refine-edges corner scaling
    # ((c - 0.5) * factor + 0.5) shifts corners by a fraction of a pixel from the
    # ideal integer positions (matching the Rust `test_tags` 0.3px tolerance and the
    # AprilRobotics C reference the Rust C-parity suite validates against).
    for (ax, ay), (ex, ey) in zip(detection[0].quad.corners, expected_quad):
        assert ax == pytest.approx(ex, abs=0.5)
        assert ay == pytest.approx(ey, abs=0.5)


def test_kalibr_april_grid():
    # Tag 0 in the code table of Kalibr's target generator, first bit at the top left; a zero
    # bit is black. Around it: the two-bit border and the board's corner squares.
    code = 0xD5D628584
    bits = [(code >> (35 - i)) & 1 for i in range(36)]
    cells = np.ones((20, 20), dtype=np.uint8)
    cells[5:15, 5:15] = 0
    cells[7:13, 7:13] = np.reshape(bits, (6, 6))
    for y in (2, 15):
        for x in (2, 15):
            cells[y : y + 3, x : x + 3] = 0
    img = (30 + 190 * np.kron(cells, np.ones((8, 8), dtype=np.uint8)))[..., None]
    size = K.image.ImageSize(160, 160)

    config = K.apriltag.DecodeTagsConfig.kalibr_april_grid()
    detection = K.apriltag.AprilTagDecoder(config, size).decode(img)
    assert [d.id for d in detection] == [0]
    expected_quad = [(120.0, 40.0), (120.0, 120.0), (40.0, 120.0), (40.0, 40.0)]
    for corner, expected in zip(detection[0].quad.corners, expected_quad):
        assert corner == pytest.approx(expected, abs=0.5)


def test_decode_tags_config_tag_families_getter():
    kinds = [TagFamilyKind("tag36_h11"), TagFamilyKind("tag16_h5")]
    config = K.apriltag.DecodeTagsConfig(kinds)
    families = config.tag_families
    assert len(families) == 2
    for f in families:
        assert isinstance(f.name, str)
        assert len(f.name) > 0


def test_estimate_pose():
    # Test 1: Verify TagPose is a class
    assert isinstance(K.apriltag.TagPose, type)

    # Test 2: Construct TagPose directly and check attributes
    pose = K.apriltag.TagPose(rotation=[1.0] * 9, translation=[0.0] * 3, error=0.5)
    assert pose.rotation == [1.0] * 9
    assert pose.translation == [0.0] * 3
    assert pose.error == pytest.approx(0.5, abs=1e-6)

    # Test 3: Detect tags and call estimate_pose on detection
    kinds = [TagFamilyKind("tag36_h11")]
    config = K.apriltag.DecodeTagsConfig(kinds)
    decoder = K.apriltag.AprilTagDecoder(config, K.image.ImageSize(60, 60))

    with open(TAG36H11_TAG, "rb") as f:
        img_data = f.read()
    img = K.io.decode_image_png_u8(bytes(img_data), (60, 60), "mono")

    detections = decoder.decode(img)
    assert len(detections) > 0

    detection = detections[0]
    result = detection.estimate_pose(fx=800, fy=800, cx=400, cy=267, tag_size=0.162)

    # Result is (best, second). `second` is None unless the runner-up solution is
    # physically possible — the whole tag in front of the camera — which is rare.
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[0], K.apriltag.TagPose)
    assert result[1] is None or isinstance(result[1], K.apriltag.TagPose)

    # The first pose should have a valid (non-negative, finite) error
    assert result[0].error >= 0


@functools.lru_cache(maxsize=None)
def _draw_turned_tag(turn, tilt):
    """Draw the tag as a camera sees it; return the image and the tag's rotation.

    The tag is turned clockwise in the image by `turn` degrees and then tilted by
    `tilt` degrees about the camera's x axis. It is 0.1 m wide, 0.45 m away and on the
    axis of a camera with a focal length of 500 px and its centre at (100, 100).
    """
    # 60x60 px, white outside the black border, which covers pixels 10 to 50.
    tag = K.io.decode_image_png_u8(TAG36H11_TAG.read_bytes(), (60, 60), "mono")[..., 0]
    a, b = np.radians([turn, tilt])
    turned = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    tilted = [[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]
    rotation = np.array(tilted) @ np.array(turned)

    # Follow the ray of 4x4 samples in each pixel to the plane of the tag.
    ray = ((np.arange(800) + 0.5) / 4 - 100) / 500
    rays = np.stack(np.broadcast_arrays(ray, ray[:, None], 1.0))
    camera_from_tag = np.column_stack([rotation[:, :2], [0, 0, 0.45]])
    x, y, w = np.tensordot(np.linalg.inv(camera_from_tag), rays, axes=1)
    col, row = (np.floor(p / w / 0.1 * 40 + 30).clip(0, 59).astype(int) for p in (x, y))
    img = tag[row, col].reshape(200, 4, 200, 4).mean(axis=(1, 3))
    return np.round(img).astype(np.uint8)[..., None], rotation


@pytest.mark.skipif(
    not TAG36H11_TAG.exists(),
    reason="apriltag-imgs tag36h11 fixture not vendored in this checkout",
)
@pytest.mark.parametrize("tilt", [0, 40])
@pytest.mark.parametrize("turn", [0, 60, 90, 180, 270])
def test_estimate_pose_follows_a_turned_tag(turn, tilt):
    img, rotation = _draw_turned_tag(turn, tilt)
    config = K.apriltag.DecodeTagsConfig([TagFamilyKind("tag36_h11")])
    decoder = K.apriltag.AprilTagDecoder(config, K.image.ImageSize(200, 200))
    (detection,) = decoder.decode(img)
    assert detection.id == 5

    pose, _ = detection.estimate_pose(fx=500, fy=500, cx=100, cy=100, tag_size=0.1)
    difference = np.reshape(pose.rotation, (3, 3)).T @ rotation
    angle = np.degrees(np.arccos(np.clip((np.trace(difference) - 1) / 2, -1, 1)))
    assert angle < 0.5
    np.testing.assert_allclose(pose.translation, [0, 0, 0.45], atol=5e-4)
