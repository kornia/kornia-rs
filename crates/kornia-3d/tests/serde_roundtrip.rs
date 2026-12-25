#![cfg(feature = "serde")]

use kornia_3d::camera::{Camera, Fisheye624Camera, FisheyeCamera, PinholeCamera};
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, QuatF64, Vec3F64};

fn cameras() -> [Camera; 3] {
    [
        Camera::Pinhole(PinholeCamera {
            fx: 500.0,
            fy: 501.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.1,
            k2: -0.05,
            p1: 0.001,
            p2: -0.002,
        }),
        Camera::Fisheye(FisheyeCamera {
            fx: 300.0,
            fy: 301.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.1,
            k2: -0.05,
            k3: 0.01,
            k4: -0.001,
        }),
        Camera::Fisheye624(Fisheye624Camera {
            f: 610.0,
            cx: 704.0,
            cy: 704.0,
            k: [0.1, -0.2, 0.3, -0.4, 0.5, -0.6],
            p: [0.001, -0.002],
            s: [0.01, 0.02, 0.03, 0.04],
        }),
    ]
}

#[test]
fn camera_roundtrip() {
    for camera in cameras() {
        let json: Camera = serde_json::from_str(&serde_json::to_string(&camera).unwrap()).unwrap();
        let ron: Camera = ron::from_str(&ron::to_string(&camera).unwrap()).unwrap();
        assert_eq!(format!("{camera:?}"), format!("{json:?}"));
        assert_eq!(format!("{camera:?}"), format!("{ron:?}"));
    }
}

fn assert_close(a: &Pose3d, b: &Pose3d) {
    assert!((a.translation - b.translation).length() < 1e-12);
    for v in [Vec3F64::new(1.0, 0.0, 0.0), Vec3F64::new(0.0, 1.0, 0.0)] {
        assert!((a.rotation * v - b.rotation * v).length() < 1e-12);
    }
}

#[test]
fn pose_roundtrip() {
    let rotation = Mat3F64::from_quat(QuatF64::from_xyzw(0.5, 0.5, 0.5, 0.5));
    let pose = Pose3d::new(rotation, Vec3F64::new(1.0, -2.0, 3.0));
    let json: Pose3d = serde_json::from_str(&serde_json::to_string(&pose).unwrap()).unwrap();
    let ron: Pose3d = ron::from_str(&ron::to_string(&pose).unwrap()).unwrap();
    assert_close(&pose, &json);
    assert_close(&pose, &ron);
}

#[test]
fn pose_rejects_bad_quaternion() {
    for quat in ["[0,0,0,0]", "[0,0,0,2]"] {
        let text = format!(r#"{{"translation":[0,0,0],"rotation":{quat}}}"#);
        assert!(serde_json::from_str::<Pose3d>(&text).is_err());
    }
}
