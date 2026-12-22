"""Tests for Arrow C Data Interface zero-copy import on ``kornia_rs.Image``."""

from __future__ import annotations

import ctypes
import gc
import struct
import threading
import weakref

import numpy as np
import pytest

from kornia_rs.image import Image

_NUMPY_VERSION = tuple(int(p) for p in np.__version__.split(".")[:2])


def _arrow_enabled() -> bool:
    try:
        Image.from_arrow(123)
    except RuntimeError as exc:
        if "Arrow support is not compiled in" in str(exc):
            return False
        raise
    except TypeError:
        return True
    raise AssertionError("expected TypeError or RuntimeError from Image.from_arrow(123)")


_ARROW_ENABLED = _arrow_enabled()


class _ArrowSchema(ctypes.Structure):
    _fields_ = [
        ("format", ctypes.c_char_p),
        ("name", ctypes.c_char_p),
        ("metadata", ctypes.c_void_p),
        ("flags", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


class _ArrowArray(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_int64),
        ("null_count", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("n_buffers", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("buffers", ctypes.c_void_p),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

_SCHEMA_RELEASE = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowSchema))
_ARRAY_RELEASE = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowArray))


def _nop_schema_release(ptr: ctypes.POINTER(_ArrowSchema)) -> None:
    if ptr:
        ptr.contents.release = None


def _nop_array_release(ptr: ctypes.POINTER(_ArrowArray)) -> None:
    if ptr:
        ptr.contents.release = None


_NOP_SCHEMA_CB = _SCHEMA_RELEASE(_nop_schema_release)
_NOP_ARRAY_CB = _ARRAY_RELEASE(_nop_array_release)
_NOP_SCHEMA_PTR = ctypes.cast(_NOP_SCHEMA_CB, ctypes.c_void_p).value
_NOP_ARRAY_PTR = ctypes.cast(_NOP_ARRAY_CB, ctypes.c_void_p).value


def _encode_arrow_metadata(pairs: list[tuple[bytes, bytes]]) -> ctypes.Array[ctypes.c_ubyte]:
    """Encode Arrow C Data Interface binary key/value metadata buffer."""
    out = bytearray(struct.pack("<i", len(pairs)))
    for k, v in pairs:
        out.extend(struct.pack("<i", len(k)))
        out.extend(k)
        out.extend(struct.pack("<i", len(v)))
        out.extend(v)
    return (ctypes.c_ubyte * len(out)).from_buffer(out)


def _build_struct_capsules(
    *,
    width: int,
    height: int,
    channels: int,
    payload: bytes,
    offsets: tuple[int, int] | None = None,
    child_flags: int = 0,
    child_metadata: bytes | None = None,
    child_names: tuple[bytes | None, bytes | None, bytes | None, bytes | None] = (
        b"width",
        b"height",
        b"channels",
        b"data",
    ),
    on_array_release=None,
):
    """Build Arrow C Data Interface capsules for ``Struct<width, height, channels, data>``."""
    keepalive: list[object] = []
    if offsets is None:
        offsets = (0, len(payload))

    meta_ptr = None
    if child_metadata is not None:
        meta_buf = _encode_arrow_metadata([(b"bin", child_metadata)])
        keepalive.append(meta_buf)
        meta_ptr = ctypes.addressof(meta_buf)

    def make_u32_child(name: bytes | None, val: int) -> tuple[_ArrowSchema, _ArrowArray]:
        arr_buf = (ctypes.c_uint32 * 1)(val)
        buf_ptrs = (ctypes.c_void_p * 2)(None, ctypes.cast(arr_buf, ctypes.c_void_p))
        schema = _ArrowSchema(
            b"I", name, meta_ptr, child_flags, 0, None, None, _NOP_SCHEMA_PTR, None
        )
        array = _ArrowArray(
            1, 0, 0, 2, 0, ctypes.cast(buf_ptrs, ctypes.c_void_p), None, None, _NOP_ARRAY_PTR, None
        )
        keepalive.extend([arr_buf, buf_ptrs, schema, array])
        return schema, array

    w_s, w_a = make_u32_child(child_names[0], width)
    h_s, h_a = make_u32_child(child_names[1], height)
    c_s, c_a = make_u32_child(child_names[2], channels)

    off_buf = (ctypes.c_int32 * 2)(offsets[0], offsets[1])
    val_buf = (ctypes.c_ubyte * max(len(payload), 1)).from_buffer_copy(
        payload if payload else b"\x00"
    )
    bin_buf_ptrs = (ctypes.c_void_p * 3)(
        None, ctypes.cast(off_buf, ctypes.c_void_p), ctypes.cast(val_buf, ctypes.c_void_p)
    )
    d_s = _ArrowSchema(
        b"z", child_names[3], meta_ptr, child_flags, 0, None, None, _NOP_SCHEMA_PTR, None
    )
    d_a = _ArrowArray(
        1, 0, 0, 3, 0, ctypes.cast(bin_buf_ptrs, ctypes.c_void_p), None, None, _NOP_ARRAY_PTR, None
    )

    child_schemas = (ctypes.POINTER(_ArrowSchema) * 4)(
        ctypes.pointer(w_s), ctypes.pointer(h_s), ctypes.pointer(c_s), ctypes.pointer(d_s)
    )
    child_arrays = (ctypes.POINTER(_ArrowArray) * 4)(
        ctypes.pointer(w_a), ctypes.pointer(h_a), ctypes.pointer(c_a), ctypes.pointer(d_a)
    )

    if on_array_release is None:
        root_array_cb = _NOP_ARRAY_CB
    else:

        def _custom_release(ptr: ctypes.POINTER(_ArrowArray)) -> None:
            on_array_release()
            if ptr:
                ptr.contents.release = None

        root_array_cb = _ARRAY_RELEASE(_custom_release)

    root_array_release_ptr = ctypes.cast(root_array_cb, ctypes.c_void_p).value
    root_bufs = (ctypes.c_void_p * 1)(None)
    root_schema = _ArrowSchema(
        b"+s",
        b"",
        meta_ptr,
        0,
        4,
        ctypes.cast(child_schemas, ctypes.c_void_p),
        None,
        _NOP_SCHEMA_PTR,
        None,
    )
    root_array = _ArrowArray(
        1,
        0,
        0,
        1,
        4,
        ctypes.cast(root_bufs, ctypes.c_void_p),
        ctypes.cast(child_arrays, ctypes.c_void_p),
        None,
        root_array_release_ptr,
        None,
    )
    keepalive.extend(
        [
            off_buf,
            val_buf,
            bin_buf_ptrs,
            d_s,
            d_a,
            child_schemas,
            child_arrays,
            root_array_cb,
            root_bufs,
            root_schema,
            root_array,
        ]
    )
    schema_cap = _PyCapsule_New(ctypes.addressof(root_schema), b"arrow_schema", None)
    array_cap = _PyCapsule_New(ctypes.addressof(root_array), b"arrow_array", None)
    return (schema_cap, array_cap), ctypes.addressof(val_buf), keepalive


class _CapsuleProducer:
    def __init__(self, caps):
        self._caps = caps

    def __arrow_c_array__(self, requested_schema=None):
        assert requested_schema is None
        return self._caps


@pytest.mark.skipif(
    _ARROW_ENABLED, reason="compiled with --features arrow; verifies disabled error path"
)
def test_arrow_disabled_raises_runtime_error():
    with pytest.raises(RuntimeError, match="Arrow support is not compiled in"):
        Image.from_arrow((None, None))


@pytest.mark.skipif(not _ARROW_ENABLED, reason="requires kornia_rs built with --features arrow")
@pytest.mark.parametrize("channels", [1, 3, 4])
def test_arrow_capsule_roundtrip_and_readonly_views(channels: int):
    rng = np.random.default_rng(channels)
    arr = np.ascontiguousarray(rng.integers(0, 256, (12, 16, channels), dtype=np.uint8))

    # 1. Protocol producer import via __arrow_c_array__().
    caps1, _, _k1 = _build_struct_capsules(
        width=16, height=12, channels=channels, payload=arr.tobytes()
    )
    imported = Image.from_arrow(_CapsuleProducer(caps1))
    assert imported.shape == (12, 16, channels)
    assert imported.width == 16
    assert imported.height == 12
    assert imported.channels == channels
    assert imported.dtype == np.dtype(np.uint8)
    np.testing.assert_array_equal(imported.numpy(), arr)

    # 2. Raw (schema_capsule, array_capsule) tuple import.
    caps2, _, _k2 = _build_struct_capsules(
        width=16, height=12, channels=channels, payload=arr.tobytes()
    )
    imported2 = Image.from_arrow(caps2)
    np.testing.assert_array_equal(imported2.data, arr)

    # 3. Every NumPy / buffer view must be non-writeable and zero-copy over imported2's buffer.
    for view in (
        imported2.numpy(),
        imported2.data,
        np.asarray(imported2),
        imported2.to_numpy(copy=False),
    ):
        assert not view.flags.writeable
        assert view.ctypes.data == imported2.data_ptr
        with pytest.raises(ValueError, match="read-only"):
            view[0, 0, 0] = 7

    assert np.shares_memory(imported2.numpy(), imported2.data)

    # memoryview & legacy DLPack must honor the same immutability contract on all Python versions.
    mv = memoryview(imported2)
    assert mv.readonly is True
    with pytest.raises(BufferError):
        imported2.__dlpack__()
    # NumPy >= 2.1 negotiates versioned DLPack (supporting read-only buffers); Python 3.9 caps NumPy at 2.0.
    if _NUMPY_VERSION >= (2, 1):
        dl_view = np.from_dlpack(imported2)
        assert np.shares_memory(dl_view, imported2.numpy())
        assert not dl_view.flags.writeable

    # Explicit copy yields an independent, writable buffer (runs on every supported Python/NumPy).
    owned_copy = imported2.to_numpy(copy=True)
    assert owned_copy.flags.writeable
    assert not np.shares_memory(owned_copy, imported2.numpy())
    owned_copy[0, 0, 0] ^= 0xFF
    assert imported2.numpy()[0, 0, 0] == arr[0, 0, 0]


@pytest.mark.skipif(not _ARROW_ENABLED, reason="requires kornia_rs built with --features arrow")
def test_arrow_binary_metadata_and_nullability():
    arr = np.ascontiguousarray(np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3))

    # Non-UTF-8 binary field metadata and nullable/unnamed positional fields are legal in C Data Interface.
    caps_meta, addr, _k_meta = _build_struct_capsules(
        width=4,
        height=3,
        channels=3,
        payload=arr.tobytes(),
        child_flags=0b10,
        child_metadata=b"\x80\xfe\xff\x00raw-binary",
        child_names=(None, None, None, None),
    )
    imported = Image.from_arrow(caps_meta)
    assert imported.data_ptr == addr
    np.testing.assert_array_equal(imported.numpy(), arr)

    # Non-nullable field (flags=0) carrying a null bitmap with a null value must fail validation.
    caps_non_null, _, k_non_null = _build_struct_capsules(
        width=4, height=3, channels=3, payload=arr.tobytes(), child_flags=0
    )
    bitmap = (ctypes.c_ubyte * 1)(0)
    w_ptrs = next(
        x
        for x in k_non_null
        if isinstance(x, ctypes.Array) and x._type_ is ctypes.c_void_p and len(x) == 2
    )
    w_ptrs[0] = ctypes.addressof(bitmap)
    w_arr = next(x for x in k_non_null if isinstance(x, _ArrowArray))
    w_arr.null_count = 1
    with pytest.raises(ValueError, match="non-nullable child"):
        Image.from_arrow(caps_non_null)


@pytest.mark.skipif(not _ARROW_ENABLED, reason="requires kornia_rs built with --features arrow")
@pytest.mark.iterations(1)
def test_arrow_zero_copy_pointer_and_release_lifecycle():
    arr = np.ascontiguousarray(np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3))
    expected = arr.copy()
    released = [0]

    def on_release() -> None:
        released[0] += 1

    caps, payload_addr, keepalive = _build_struct_capsules(
        width=7, height=5, channels=3, payload=arr.tobytes(), on_array_release=on_release
    )
    imported = Image.from_arrow(caps)

    # Exact payload address shared zero-copy with Image and its read-only NumPy view.
    assert imported.data_ptr == payload_addr
    np_view = imported.numpy()
    assert np_view.ctypes.data == payload_addr
    assert not np_view.flags.writeable
    assert released[0] == 0

    # Drop capsule tuple and Python Image; NumPy view `.base` keeps Image & Arrow buffer alive.
    img_ref = weakref.ref(imported)
    del caps, imported
    gc.collect()
    assert released[0] == 0
    assert img_ref() is not None
    assert np_view.base is not None
    np.testing.assert_array_equal(np_view, expected)

    # Dropping the final NumPy view releases the Image and invokes Arrow release once.
    del np_view
    gc.collect()
    assert img_ref() is None
    assert released[0] == 1
    del keepalive


@pytest.mark.skipif(not _ARROW_ENABLED, reason="requires kornia_rs built with --features arrow")
@pytest.mark.iterations(1)
def test_arrow_lifetime_survives_python_producer_drop():
    arr = np.ascontiguousarray(np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3))
    expected = arr.copy()

    caps, _, keepalive = _build_struct_capsules(
        width=6, height=4, channels=3, payload=arr.tobytes()
    )
    holder = _CapsuleProducer(caps)
    imported = Image.from_arrow(holder)

    del holder, caps, arr
    gc.collect()
    np.testing.assert_array_equal(imported.numpy(), expected)
    del keepalive


@pytest.mark.skipif(not _ARROW_ENABLED, reason="requires kornia_rs built with --features arrow")
@pytest.mark.iterations(1)
def test_arrow_concurrent_capsule_consume_race():
    payload = np.arange(4 * 4 * 3, dtype=np.uint8).tobytes()
    released = [0]
    lock = threading.Lock()

    def on_release() -> None:
        with lock:
            released[0] += 1

    caps, _, keepalive = _build_struct_capsules(
        width=4, height=4, channels=3, payload=payload, on_array_release=on_release
    )
    n_threads = 8
    barrier = threading.Barrier(n_threads)
    results: list[object] = [None] * n_threads

    def worker(idx: int) -> None:
        barrier.wait()
        try:
            results[idx] = Image.from_arrow(caps)
        except ValueError as exc:
            results[idx] = exc

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    winners = [r for r in results if isinstance(r, Image)]
    errors = [r for r in results if isinstance(r, ValueError)]
    assert len(winners) == 1
    assert len(errors) == n_threads - 1
    assert all("consumed" in str(e) for e in errors)
    assert released[0] == 0
    results.clear()
    winners.clear()
    gc.collect()
    assert released[0] == 1
    del keepalive


@pytest.mark.skipif(not _ARROW_ENABLED, reason="requires kornia_rs built with --features arrow")
def test_arrow_error_and_security_guards():
    with pytest.raises(TypeError):
        Image.from_arrow(123)
    with pytest.raises(TypeError):
        Image.from_arrow((object(), object()))

    valid_payload = b"\x01\x02\x03\x04"

    # Swapped or aliased capsules must fail cleanly.
    caps_swap, _, _k_swap = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    with pytest.raises(ValueError):
        Image.from_arrow((caps_swap[1], caps_swap[0]))
    with pytest.raises(ValueError, match="alias"):
        Image.from_arrow((caps_swap[0], caps_swap[0]))

    # Consumed capsules cannot be imported a second time.
    caps_once, _, _k_once = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    _ = Image.from_arrow(caps_once)
    with pytest.raises(ValueError, match="already consumed"):
        Image.from_arrow(caps_once)

    # Failed validation still consumes both capsules; retrying raises already consumed.
    caps_ch2, _, _k_ch2 = _build_struct_capsules(
        width=2, height=2, channels=2, payload=bytes(8)
    )
    with pytest.raises(ValueError, match="channel count"):
        Image.from_arrow(caps_ch2)
    with pytest.raises(ValueError, match="already consumed"):
        Image.from_arrow(caps_ch2)

    # Size mismatch (soundly allocated payload) and adversarial C Data Interface inputs.
    caps_len, _, _k_len = _build_struct_capsules(
        width=2, height=2, channels=1, payload=bytes(16), offsets=(0, 16)
    )
    with pytest.raises(ValueError, match="does not match the image size"):
        Image.from_arrow(caps_len)

    caps_bad_child_fmt, _, k_bad_child_fmt = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    next(x for x in k_bad_child_fmt if isinstance(x, _ArrowSchema)).format = b"i"
    with pytest.raises(ValueError, match='expected child format "I"'):
        Image.from_arrow(caps_bad_child_fmt)

    caps_mono, _, _k_mono = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload, offsets=(4, 0)
    )
    with pytest.raises(ValueError, match="invalid Arrow array data"):
        Image.from_arrow(caps_mono)

    caps_neg_off, _, _k_neg = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload, offsets=(0, -1)
    )
    with pytest.raises(ValueError, match="negative Binary offset"):
        Image.from_arrow(caps_neg_off)

    caps_child, _, k_child = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    k_child[-1].n_children = 0
    with pytest.raises(ValueError, match="4 Struct fields"):
        Image.from_arrow(caps_child)

    caps_null_fmt, _, k_null_fmt = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    k_null_fmt[-2].format = None
    with pytest.raises(ValueError, match="null format"):
        Image.from_arrow(caps_null_fmt)

    caps_bad_utf8, _, k_bad_utf8 = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    k_bad_utf8[-2].format = b"\xff"
    with pytest.raises(ValueError, match="non-UTF-8 format"):
        Image.from_arrow(caps_bad_utf8)

    caps_non_struct, _, k_non_struct = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    k_non_struct[-2].format = b"i"
    with pytest.raises(ValueError, match="StructArray"):
        Image.from_arrow(caps_non_struct)

    caps_dict, _, k_dict = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    k_dict[-1].dictionary = ctypes.addressof(k_dict[-1])
    with pytest.raises(ValueError, match="dictionary"):
        Image.from_arrow(caps_dict)

    caps_null_off, _, k_null_off = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    bin_ptrs = next(
        x
        for x in k_null_off
        if isinstance(x, ctypes.Array) and x._type_ is ctypes.c_void_p and len(x) == 3
    )
    bin_ptrs[1] = None
    with pytest.raises(ValueError, match="null offsets buffer"):
        Image.from_arrow(caps_null_off)

    # null_count > 0 with no validity bitmap (or n_buffers == 0 / null_count < -1) must fail.
    for n_bufs in (1, 0):
        caps_root_null, _, k_root_null = _build_struct_capsules(
            width=2, height=2, channels=1, payload=valid_payload
        )
        k_root_null[-1].null_count = 1
        k_root_null[-1].n_buffers = n_bufs
        with pytest.raises(ValueError, match="null bitmap"):
            Image.from_arrow(caps_root_null)

    caps_child_null, _, k_child_null = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    next(x for x in k_child_null if isinstance(x, _ArrowArray)).null_count = 1
    with pytest.raises(ValueError, match="null bitmap"):
        Image.from_arrow(caps_child_null)

    caps_neg_nulls, _, k_neg_nulls = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    next(x for x in k_neg_nulls if isinstance(x, _ArrowArray)).null_count = -2
    with pytest.raises(ValueError, match="invalid child buffers"):
        Image.from_arrow(caps_neg_nulls)

    # Child shorter than parent bounds or overflowing buffer_len must fail before arrow::ffi.
    caps_short, _, k_short = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    next(x for x in k_short if isinstance(x, _ArrowArray)).length = 0
    with pytest.raises(ValueError, match="invalid child buffers"):
        Image.from_arrow(caps_short)

    caps_huge, _, k_huge = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    next(x for x in k_huge if isinstance(x, _ArrowArray)).length = 1 << 60
    with pytest.raises(ValueError, match="bounds overflow"):
        Image.from_arrow(caps_huge)

    # Non-UTF-8 schema name must return ValueError instead of panicking.
    caps_bad_name, _, k_bad_name = _build_struct_capsules(
        width=2, height=2, channels=1, payload=valid_payload
    )
    k_bad_name[-2].name = b"\xff"
    with pytest.raises(ValueError, match="non-UTF-8 name"):
        Image.from_arrow(caps_bad_name)


@pytest.mark.skipif(not _ARROW_ENABLED, reason="requires kornia_rs built with --features arrow")
@pytest.mark.iterations(1)
def test_arrow_capsule_producer_roundtrip_and_slice_lifetime():
    pa = pytest.importorskip("pyarrow")
    arr = np.ascontiguousarray(np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3))

    def build_struct(widths, heights, channels, payloads):
        return pa.StructArray.from_arrays(
            [
                pa.array(widths, type=pa.uint32()),
                pa.array(heights, type=pa.uint32()),
                pa.array(channels, type=pa.uint32()),
                pa.array(payloads, type=pa.binary()),
            ],
            names=["width", "height", "channels", "data"],
        )

    pa_arr = build_struct([10], [8], [3], [arr.tobytes()])
    pa_payload_addr = pa_arr.field("data").buffers()[2].address

    imported = Image.from_arrow(pa_arr)
    assert imported.data_ptr == pa_payload_addr
    np_view = imported.numpy()
    assert np_view.ctypes.data == pa_payload_addr
    assert not np_view.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        np_view[0, 0, 0] = 1

    del pa_arr
    gc.collect()
    np.testing.assert_array_equal(np_view, arr)

    # RecordBatch __arrow_c_array__ export preserves exact zero-copy payload pointer.
    batch = pa.RecordBatch.from_struct_array(build_struct([10], [8], [3], [arr.tobytes()]))
    batch_img = Image.from_arrow(batch)
    assert batch_img.data_ptr == batch.column("data").buffers()[2].address
    np.testing.assert_array_equal(batch_img.numpy(), arr)

    # Sliced multi-row StructArray must read its own first visible row zero-copy.
    row0 = np.full((2, 2, 1), 11, dtype=np.uint8)
    row1 = np.arange(4, dtype=np.uint8).reshape(2, 2, 1) + 50
    pa_multi = build_struct([2, 2], [2, 2], [1, 1], [row0.tobytes(), row1.tobytes()])
    pa_slice = pa_multi.slice(1, 1)
    sliced_img = Image.from_arrow(pa_slice)
    assert sliced_img.data_ptr == pa_multi.field("data").buffers()[2].address + row0.nbytes
    np.testing.assert_array_equal(sliced_img.numpy(), row1)
