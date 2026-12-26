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

#[test]
fn pose_quaternion_order_is_xyzw() {
    // 90 degrees about z maps the x axis onto the y axis.
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let text = format!(r#"{{"translation":[0,0,0],"rotation":[0,0,{h},{h}]}}"#);
    let pose: Pose3d = serde_json::from_str(&text).unwrap();
    let rotated = pose.rotation * Vec3F64::new(1.0, 0.0, 0.0);
    assert!((rotated - Vec3F64::new(0.0, 1.0, 0.0)).length() < 1e-12);

    // Unequal components, so saving in a different order would be caught.
    let w = 0.86_f64.sqrt();
    let rotation = Mat3F64::from_quat(QuatF64::from_xyzw(0.1, 0.2, 0.3, w));
    let pose = Pose3d::new(rotation, Vec3F64::ZERO);
    let back: Pose3d = serde_json::from_str(&serde_json::to_string(&pose).unwrap()).unwrap();
    assert_close(&pose, &back);
}

#[test]
fn pose_rejects_invalid_values_on_save() {
    let nan = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(f64::NAN, 0.0, 0.0));
    assert!(serde_json::to_string(&nan).is_err());
    let mut scaled = Pose3d::IDENTITY;
    scaled.rotation = Mat3F64::from_cols(
        Vec3F64::new(2.0, 0.0, 0.0),
        Vec3F64::new(0.0, 2.0, 0.0),
        Vec3F64::new(0.0, 0.0, 2.0),
    );
    assert!(serde_json::to_string(&scaled).is_err());
}

#[test]
fn pose_rejects_non_finite_values_on_load() {
    let load =
        |t: &str, q: &str| ron::from_str::<Pose3d>(&format!("(translation:{t},rotation:{q})"));
    assert!(load("(0,0,0)", "(0,0,0,1)").is_ok());
    assert!(load("(0,0,0)", "(NaN,0,0,1)").is_err());
    assert!(load("(NaN,0,0)", "(0,0,0,1)").is_err());
    assert!(load("(inf,0,0)", "(0,0,0,1)").is_err());
}

#[test]
fn pose_quaternion_tolerance_and_reflection() {
    let load = |w: f64| {
        let text = format!(r#"{{"translation":[0,0,0],"rotation":[0,0,0,{w}]}}"#);
        serde_json::from_str::<Pose3d>(&text)
    };
    assert!(load(0.9995).is_ok());
    assert!(load(1.0005).is_ok());
    assert!(load(1.002).is_err());

    let mut reflection = Pose3d::IDENTITY;
    reflection.rotation = Mat3F64::from_cols(
        Vec3F64::new(-1.0, 0.0, 0.0),
        Vec3F64::new(0.0, 1.0, 0.0),
        Vec3F64::new(0.0, 0.0, 1.0),
    );
    assert!(serde_json::to_string(&reflection).is_err());
}
