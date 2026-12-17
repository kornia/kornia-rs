#![no_std]
//! Dedicated `#![no_std]` test crate for `kornia-algebra` with `default-features = false`.
//!
//! Because `crates/kornia-algebra` has dev-dependencies (`criterion`, `faer`) that pull
//! in `num-traits/std` during `cargo test -p kornia-algebra`, Cargo feature unification
//! prevents `cargo test` inside `kornia-algebra` from testing the `libm` float backend.
//! This crate depends solely on `kornia-algebra` with `default-features = false`, so its
//! integration tests execute `kornia-algebra`'s real `libm` code paths.

pub use kornia_algebra;
