from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
from numpydantic import NDArray as _NDArray
from pydantic import (
    BeforeValidator,
    PlainSerializer,
    WithJsonSchema,
    validate_call,
)

__all__ = ["NDArray", "numpy_validator"]
_ENCODING = "latin1"


@validate_call
def __convert2str(x: Any) -> str:
    if isinstance(x, np.ndarray):
        return x.tobytes().decode(_ENCODING)
    else:
        return str(x)


NDArray = Annotated[
    _NDArray,
    PlainSerializer(__convert2str, return_type=str, when_used="json"),
    # # for pyarrow compatibility, we need to convert bytes to str
    # #                   for numpy.ndarray before serialization.
    WithJsonSchema({"type": str}, mode="serialization"),
]
if TYPE_CHECKING:
    from numpy.typing import NDArray


@validate_call
def __convert2numpy(
    x: Any,
    dtype: Any = "float",
    shape: Sequence[int] = (-1,),
) -> _NDArray:
    """Convert a string or bytes or array-like object to a numpy array.

    Raises:
        KeyError: If the input value is a scalar number.
    """
    if isinstance(x, bytes | str):
        x = x.encode(_ENCODING) if isinstance(x, str) else x
        arr = np.frombuffer(x, np.dtype(dtype)).reshape(shape).copy()
    elif np.isscalar(x):
        raise KeyError(
            f"Invalid input value: {x}({type(x)})."
            " The scalar value is not supported."
        )
    else:
        # Always copy: the models are frozen, so they must not share memory
        # with (and be silently changed through) the caller's array.
        arr = np.array(x, dtype=dtype, copy=True).reshape(shape)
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
