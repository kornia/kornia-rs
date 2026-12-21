//! Write a small colored, normal-estimated cloud to binary PLY and read it back.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p kornia-3d --example ply_roundtrip -- /tmp/cloud.ply
//! ```

use kornia_3d::io::ply::{read_ply, write_ply_binary};
use kornia_3d::pointcloud::PointCloud;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "pointcloud.ply".to_owned());

    let cloud = PointCloud::new(
        vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
        Some(vec![[255, 0, 0], [0, 255, 0]]),
        Some(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
    );

    write_ply_binary(&path, &cloud)?;
    let read_back = read_ply(&path)?;
    assert_eq!(read_back.len(), cloud.len());
    assert_eq!(read_back.colors(), cloud.colors());

    println!("wrote {} vertices to {path}", read_back.len());
    Ok(())
}
