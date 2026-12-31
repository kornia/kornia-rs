Two `kornia-imgproc` APIs change so that they can report an image that the CPU cannot use:

- `kornia_imgproc::contours::ContoursError` is now `#[non_exhaustive]` and has a new `Image(ImageError)` variant. `find_contours` returns this variant for an image in device memory; before, it caused a panic. To migrate, add a `_` arm to each `match` on `ContoursError`.
- `draw_line`, `draw_polygon` and `draw_filled_polygon` in `kornia_imgproc::draw` now return `Result<(), ImageError>`. Before, they returned nothing and caused a panic for a read-only image or an image in device memory. To migrate, add `?` to each call or handle the error.
