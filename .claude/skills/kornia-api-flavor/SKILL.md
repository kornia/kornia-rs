---
name: kornia-api-flavor
description: Use before designing a new public function, trait, config struct or binding in kornia-rs — shapes of signatures (pre-allocated &mut dst, generic Image<T, C>, sealed-trait dtype dispatch, fallible constructors, shared layout structs). Read before sketching any new public API.
---

# kornia-rs API flavor

- Image operations usually accept `&Image<T, C>` and `&mut Image<T, D>` and
  return `Result<(), E>`. Validate compatible sizes before writing `dst`.
- Name conversions `<output>_from_<input>`, such as `gray_from_rgb`.
- Make image APIs generic over pixel type and channel count when their
  algorithm supports them. Allocation and memory domain are runtime state, not
  an image type parameter; use `_in` constructors taking `AllocHandle` when
  callers select allocation.
- Use a sealed trait when compile-time dispatch is required. Implement only
  the dtypes the operation supports. Avoid blanket floating-point impls that
  need specialization.
- Keep new public surface small. A mode or option (interpolation, border,
  normalization) is an argument, using an existing enum such as
  `InterpolationMode`, not a second function with a `_<mode>` suffix. Dtype
  fast paths (`warp_affine_u8`) and `_in` allocation constructors are not
  modes. A generic, branch or helper that nothing outside its crate needs is
  `pub(crate)`. This governs new API; renaming existing API is its own PR.
- Reuse each crate's `thiserror` error enum and return contextual failures.
  Fallible constructors return `Result`.
- Configuration documents units and coordinate frames. Return domain types
  instead of loosely related tuples.
- Keep the same names and semantics as the Rust API in Python and C++
  bindings. Test each exposed function in its binding.
- Put hardware-specific functionality behind its feature and keep the default
  build available without that feature.
- Document public behavior, non-obvious arguments and return values, errors,
  and panics where applicable. Add an example for a non-trivial API. Add
  module-level or crate documentation for a new feature and a changelog
  fragment when it is user-visible.
