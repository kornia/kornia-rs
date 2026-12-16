//! Arrow C Data Interface (`Image.from_arrow`) zero-copy bridge for `PyImageApi`.

#[cfg(not(feature = "arrow"))]
pub(crate) fn image_from_arrow(
    _py: pyo3::Python<'_>,
    _obj: &pyo3::Bound<'_, pyo3::PyAny>,
) -> pyo3::PyResult<crate::image::PyImageApi> {
    Err(pyo3::exceptions::PyRuntimeError::new_err(
        "Arrow support is not compiled in (build kornia-rs with the 'arrow' feature)",
    ))
}

#[cfg(feature = "arrow")]
mod imp {
    use crate::backing;
    use crate::image::{default_color_space, mode_for_dtype, PyImageApi};
    use crate::pyutils::value_err;
    use arrow::array::{make_array, Array, ArrayRef, StructArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Fields};
    use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
    use kornia_image::arrow::TryFromArrow;
    use pyo3::exceptions::PyTypeError;
    use pyo3::prelude::*;
    use pyo3::sync::critical_section::with_critical_section2;
    use pyo3::types::{PyCapsule, PyCapsuleMethods};
    use std::ffi::{c_char, c_void, CStr};
    use std::ptr::{eq as ptr_eq, NonNull};

    #[repr(C)]
    struct RawArrowSchema {
        format: *const c_char,
        name: *const c_char,
        metadata: *const c_char,
        flags: i64,
        n_children: i64,
        children: *mut *mut RawArrowSchema,
        dictionary: *mut RawArrowSchema,
        release: Option<unsafe extern "C" fn(*mut c_void)>,
        private_data: *mut c_void,
    }

    #[repr(C)]
    struct RawArrowArray {
        length: i64,
        null_count: i64,
        offset: i64,
        n_buffers: i64,
        n_children: i64,
        buffers: *mut *const c_void,
        children: *mut *mut RawArrowArray,
        dictionary: *mut RawArrowArray,
        release: Option<unsafe extern "C" fn(*mut c_void)>,
        private_data: *mut c_void,
    }

    const _: () = {
        assert!(size_of::<RawArrowSchema>() == size_of::<FFI_ArrowSchema>());
        assert!(align_of::<RawArrowSchema>() == align_of::<FFI_ArrowSchema>());
        assert!(size_of::<RawArrowArray>() == size_of::<FFI_ArrowArray>());
        assert!(align_of::<RawArrowArray>() == align_of::<FFI_ArrowArray>());
    };
    const ARROW_FLAG_NULLABLE: i64 = 0b10;
    const MAX_END: usize = (isize::MAX as usize) / 32;

    fn ferr(msg: impl std::fmt::Display) -> PyErr {
        value_err(format!("from_arrow: {msg}"))
    }

    fn chk(ok: bool, msg: &str) -> PyResult<()> {
        ok.then_some(()).ok_or_else(|| ferr(msg))
    }

    fn kids_ok(n: i64, ptr_null: bool, kids: i64) -> PyResult<()> {
        chk(
            n == kids && (kids == 0 || !ptr_null),
            if kids == 4 {
                "expected 4 Struct fields"
            } else {
                "expected 0 child fields"
            },
        )
    }

    /// Validate schema format, optional UTF-8 name, dictionary, and child count (ignoring `metadata`).
    unsafe fn check_schema<'a>(
        s: &'a RawArrowSchema,
        fmt: &str,
        kids: i64,
        what: &str,
    ) -> PyResult<Option<&'a str>> {
        let utf8 = |ptr: *const c_char, label: &str| -> PyResult<&'a str> {
            chk(!ptr.is_null(), &format!("null {label} in ArrowSchema"))?;
            // SAFETY: caller guarantees `ptr` is a NUL-terminated C string valid for `'a`.
            unsafe { CStr::from_ptr(ptr) }
                .to_str()
                .map_err(|_| ferr(format!("non-UTF-8 {label} in ArrowSchema")))
        };
        if utf8(s.format, what)? != fmt {
            return Err(ferr(if fmt == "+s" {
                "expected StructArray".into()
            } else {
                format!("expected {what} {fmt:?}")
            }));
        }
        let name = (!s.name.is_null())
            .then(|| utf8(s.name, "name"))
            .transpose()?;
        chk(s.dictionary.is_null(), "dictionary arrays unsupported")?;
        kids_ok(s.n_children, s.children.is_null(), kids)?;
        Ok(name)
    }

    /// Validate a producer-initialized `ArrowArray` (`a.buffers` must hold `n_buffers` pointers).
    unsafe fn check_array(
        a: &RawArrowArray,
        min_end: usize,
        kids: i64,
        n_bufs: Option<i64>,
    ) -> PyResult<usize> {
        let msg = if n_bufs.is_some() {
            "invalid child buffers or missing null bitmap"
        } else {
            "invalid root buffers or missing null bitmap"
        };
        chk(a.dictionary.is_null(), "dictionary arrays unsupported")?;
        kids_ok(a.n_children, a.children.is_null(), kids)?;
        let end = (a.length >= 0 && a.offset >= 0)
            .then(|| a.length.checked_add(a.offset))
            .flatten()
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&e| e <= MAX_END)
            .ok_or_else(|| ferr("bounds overflow"))?;
        let bufs_ok = match n_bufs {
            Some(n) => !a.buffers.is_null() && a.n_buffers == n,
            None => a.n_buffers == 0 || (a.n_buffers == 1 && !a.buffers.is_null()),
        };
        chk(bufs_ok && end >= min_end && a.null_count >= -1, msg)?;
        // SAFETY: caller guarantees `a.buffers` holds `n_buffers` readable pointers; `bufs_ok`
        // verified `!a.buffers.is_null()` whenever `a.n_buffers >= 1`.
        let null_ok = a.null_count <= 0
            || (a.n_buffers >= 1 && unsafe { !a.buffers.read_unaligned().is_null() });
        chk(null_ok, msg)?;
        Ok(end)
    }

    /// Pre-validate raw Arrow C ABI structs and build positional `DataType::Struct` from validated
    /// child formats and nullability (ignoring binary `metadata`).
    unsafe fn validate_and_build_dtype(
        s: &RawArrowSchema,
        a: &RawArrowArray,
    ) -> PyResult<DataType> {
        // SAFETY: `s` and `a` are aligned, producer-initialized C Data Interface structs.
        unsafe { check_schema(s, "+s", 4, "format")? };
        chk(a.length > 0, "empty StructArray")?;
        let root_end = unsafe { check_array(a, 1, 4, None)? };
        let mut fields = Vec::with_capacity(4);
        for (i, def_name) in ["width", "height", "channels", "data"]
            .into_iter()
            .enumerate()
        {
            let (fmt, dtype, n_bufs) = if i == 3 {
                ("z", DataType::Binary, 3)
            } else {
                ("I", DataType::UInt32, 2)
            };
            // SAFETY: `children` has 4 entries checked above; child pointers verified before deref.
            let (cs, ca) = unsafe {
                let csp = s.children.add(i).read_unaligned();
                let cap = a.children.add(i).read_unaligned();
                chk(
                    !csp.is_null() && csp.is_aligned() && !cap.is_null() && cap.is_aligned(),
                    "bad child ptr",
                )?;
                (&*csp, &*cap)
            };
            // SAFETY: `cs` and `ca` are valid aligned child C Data Interface structs verified above.
            let name = unsafe { check_schema(cs, fmt, 0, "child format")? }.unwrap_or(def_name);
            let end = unsafe { check_array(ca, root_end, 0, Some(n_bufs))? };
            if i == 3 && end > 0 {
                // SAFETY: `ca.buffers` has 3 slots; non-null `offsets` covers `0..=end`.
                let last_off = unsafe {
                    let offsets = ca.buffers.add(1).read_unaligned();
                    chk(!offsets.is_null(), "null offsets buffer on Binary column")?;
                    offsets.cast::<i32>().add(end).read_unaligned()
                };
                chk(last_off >= 0, "negative Binary offset buffer end")?;
            }
            fields.push(Field::new(
                name,
                dtype,
                (cs.flags & ARROW_FLAG_NULLABLE) != 0,
            ));
        }
        Ok(DataType::Struct(Fields::from(fields)))
    }

    fn import_channel_image<const C: usize>(array_ref: ArrayRef) -> PyResult<PyImageApi> {
        let boxed =
            Box::new(kornia_image::Image::<u8, C>::try_from_arrow(array_ref).map_err(ferr)?);
        let shape = [boxed.height(), boxed.width(), C];
        let ptr = NonNull::from(boxed.as_slice()).cast::<u8>();
        Ok(PyImageApi {
            backing: backing::Backing::Borrowed {
                ptr,
                keep: backing::BorrowGuard::Arrow { _keep: boxed },
                readonly: true,
                device: (dlpack_rs::ffi::K_DL_CPU as i32, 0),
            },
            dtype: backing::Dtype::U8,
            shape,
            color_space: default_color_space(C),
            mode: mode_for_dtype(backing::Dtype::U8, C),
            format: None,
        })
    }

    pub(crate) fn image_from_arrow(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<PyImageApi> {
        let pair = if obj.hasattr("__arrow_c_array__")? {
            obj.call_method0("__arrow_c_array__")?
        } else {
            obj.clone()
        };
        let (schema_cap, array_cap): (Bound<'_, PyCapsule>, Bound<'_, PyCapsule>) =
            pair.extract().map_err(|_| {
                PyTypeError::new_err("from_arrow: expected __arrow_c_array__() or capsule tuple")
            })?;
        chk(!schema_cap.is(&array_cap), "PyCapsules cannot alias")?;

        // Lock both capsules so free-threaded callers cannot race on check-and-consume.
        let (ffi_schema, ffi_array) = with_critical_section2(
            schema_cap.as_any(),
            array_cap.as_any(),
            || -> PyResult<_> {
                let sp = schema_cap.pointer_checked(Some(c"arrow_schema"))?.as_ptr()
                    as *mut FFI_ArrowSchema;
                let ap = array_cap.pointer_checked(Some(c"arrow_array"))?.as_ptr()
                    as *mut FFI_ArrowArray;
                chk(
                    !ptr_eq(sp.cast::<c_void>(), ap.cast::<c_void>())
                        && sp.is_aligned()
                        && ap.is_aligned(),
                    "bad FFI ptr",
                )?;
                // SAFETY: pointers are non-null, aligned, distinct, and locked above.
                unsafe {
                    chk(
                        (&*sp).release().is_some() && (&*ap).release().is_some(),
                        "PyCapsule already consumed",
                    )?;
                    Ok((FFI_ArrowSchema::from_raw(sp), FFI_ArrowArray::from_raw(ap)))
                }
            },
        )?;

        // SAFETY: `ffi_schema` and `ffi_array` are locally owned `#[repr(C)]` Arrow C ABI structs.
        let data_type = unsafe {
            validate_and_build_dtype(
                &*(&raw const ffi_schema).cast::<RawArrowSchema>(),
                &*(&raw const ffi_array).cast::<RawArrowArray>(),
            )?
        };
        drop(ffi_schema);

        // SAFETY: C ABI fields, child schemas/counts, null bitmaps, and bounds were validated above.
        let array_data =
            unsafe { arrow::ffi::from_ffi_and_data_type(ffi_array, data_type) }.map_err(ferr)?;
        // Release the GIL while Arrow scans all Binary offsets and buffers in the batch.
        py.detach(|| array_data.validate_full())
            .map_err(|e| ferr(format!("invalid Arrow array data: {e}")))?;

        let array_ref = make_array(array_data);
        let sa = array_ref
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| ferr("expected StructArray"))?;
        let ch_col = sa
            .columns()
            .get(2)
            .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
            .ok_or_else(|| ferr("expected UInt32 channels column"))?;
        chk(!sa.is_null(0) && !ch_col.is_null(0), "empty/null column")?;
        match ch_col.value(0) as usize {
            1 => import_channel_image::<1>(array_ref),
            3 => import_channel_image::<3>(array_ref),
            4 => import_channel_image::<4>(array_ref),
            c => Err(ferr(format!("channel count must be 1, 3, or 4; got {c}"))),
        }
    }
}

#[cfg(feature = "arrow")]
pub(crate) use imp::image_from_arrow;
