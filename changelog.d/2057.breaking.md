`kornia_3d::pnp::PnPError` is now `#[non_exhaustive]` and includes `RefinementFailed(String)`.
Add a wildcard arm to downstream matches and handle `RefinementFailed` for pose refinement errors previously reported as `SvdFailed`.
