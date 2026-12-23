from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
from numpydantic import NDArray as _NDArray
from pydantic import (
    BeforeValidator,
    PlainSerializer,
    ValidationInfo,
    WithJsonSchema,
)

__all__ = ["NDArray", "numpy_validator"]
_ENCODING = "latin1"
# Self-describing header prefix for lossless, endian-safe JSON round-trips:
#   "\x00GAND1\x00<le-dtype-str>\x00<shape-csv>\x00<raw-little-endian-bytes>"
_HEADER_PREFIX = "\x00GAND1\x00"


def _normalize_signed_zero(arr: np.ndarray) -> np.ndarray:
    """Canonicalize -0.0 -> +0.0 so equal floating arrays hash identically."""
    if (
        np.issubdtype(arr.dtype, np.floating)
        and arr.size
        and bool(np.any((arr == 0.0) & np.signbit(arr)))
    ):
        out = np.array(arr, copy=True)
        out[out == 0.0] = 0.0
        return out
    return arr


def _to_little_endian(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous little-endian view/copy for portable wire bytes."""
    dt = arr.dtype
    if dt.byteorder == ">":
        return np.ascontiguousarray(arr.astype(dt.newbyteorder("<")))
    return np.ascontiguousarray(arr)


def _decode_gand_str(x: str) -> np.ndarray | None:
    """Decode a self-describing ``_HEADER_PREFIX`` string back to ndarray."""
    if not x.startswith(_HEADER_PREFIX):
        return None
    rest = x[len(_HEADER_PREFIX) :]
    sep1 = rest.find("\x00")
    if sep1 < 0:
        raise ValueError("Corrupted GAND1 ndarray header (missing dtype).")
    dtype_str = rest[:sep1]
    rest2 = rest[sep1 + 1 :]
    sep2 = rest2.find("\x00")
    if sep2 < 0:
        raise ValueError("Corrupted GAND1 ndarray header (missing shape).")
    shape_str = rest2[:sep2]
    payload = rest2[sep2 + 1 :]
    dt = np.dtype(dtype_str)
    shape = tuple(int(s) for s in shape_str.split(",")) if shape_str else ()
    raw = payload.encode(_ENCODING)
    expected = int(np.prod(shape)) * dt.itemsize if shape else dt.itemsize
    if len(raw) != expected:
        raise ValueError(
            f"Corrupted GAND1 ndarray payload: expected {expected} bytes for "
            f"dtype={dtype_str!r}, shape={shape}, got {len(raw)}."
        )
    arr = np.frombuffer(raw, dtype=dt).reshape(shape).copy()
    arr.setflags(write=False)
    return arr


def __convert2str(x: Any) -> str:
    if isinstance(x, np.ndarray):
        arr = _to_little_endian(_normalize_signed_zero(x))
        dt_str = (
            arr.dtype.newbyteorder("<").str
            if arr.dtype.itemsize > 1
            else arr.dtype.str
        )
        shape_str = ",".join(str(d) for d in arr.shape)
        header = f"{_HEADER_PREFIX}{dt_str}\x00{shape_str}\x00"
        return header + arr.tobytes().decode(_ENCODING)
    return str(x)


def _decode_bare_ndarray(x: Any) -> Any:
    """Decode self-describing wire strings on bare ``NDArray`` fields."""
    if isinstance(x, str) and x.startswith(_HEADER_PREFIX):
        decoded = _decode_gand_str(x)
        if decoded is not None:
            return decoded
    return x


NDArray = Annotated[
    _NDArray,
    BeforeValidator(_decode_bare_ndarray),
    PlainSerializer(__convert2str, return_type=str, when_used="json"),
    # Valid JSON Schema string type; arrow_schema maps serialization "string"
    # directly to pa.string().
    WithJsonSchema({"type": "string"}, mode="serialization"),
]
if TYPE_CHECKING:
    from numpy.typing import NDArray


def __convert2numpy(
    x: Any,
    info: ValidationInfo,
    dtype: Any = "float",
    shape: Sequence[int] = (-1,),
) -> _NDArray:
    """Convert a wire string, bytes, or array-like to a read-only ndarray.

    Raises:
        ValueError: If the input value is a scalar number, a plain Python
            string (outside JSON deserialization), or cannot be reshaped
            cleanly.
    """
    if isinstance(x, str):
        decoded = _decode_gand_str(x)
        if decoded is not None:
            arr = np.array(decoded, dtype=dtype, copy=True).reshape(shape)
        elif info.mode == "json":
            # Legacy headerless latin1 buffer compatibility for older JSON.
            raw = x.encode(_ENCODING)
            arr = np.frombuffer(raw, np.dtype(dtype)).reshape(shape).copy()
        else:
            raise ValueError(
                f"Invalid input value: {x!r} (str). Plain strings are not "
                "supported for array fields."
            )
    elif isinstance(x, bytes):
        arr = np.frombuffer(x, np.dtype(dtype)).reshape(shape).copy()
    elif np.isscalar(x):
        raise ValueError(
            f"Invalid input value: {x}({type(x)})."
            " Scalar values are not supported for array fields."
        )
    else:
        # Always copy: the models are frozen, so they must not share memory
        # with (and be silently changed through) the caller's array.
        arr = np.array(x, dtype=dtype, copy=True).reshape(shape)
    arr = _normalize_signed_zero(arr)
    arr.setflags(write=False)
    return arr


def numpy_validator(
    dtype: Any = "float",
    shape: Sequence[int] = (-1,),
) -> BeforeValidator:
    """Create pydantic validator in `before` mode for numpy array."""
    return BeforeValidator(
        partial(
            __convert2numpy,
            shape=shape,
            dtype=dtype,
        )
    )
