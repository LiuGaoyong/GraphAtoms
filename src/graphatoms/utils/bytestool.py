"""The module of utils for bytes."""

import bz2
import contextlib
import gzip
import hashlib
import lzma
import os
import secrets
import string
import uuid
import zlib
from collections.abc import Callable
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

try:
    import snappy
except ImportError:
    snappy = None

_COMPRESS_FORMATS: list[str] = ["z", "gz", "bz2", "lzma", "xz"]
if snappy is not None:
    _COMPRESS_FORMATS.append("snappy")
SUPPORTED_COMPRESS_FORMATS: tuple[str, ...] = tuple(_COMPRESS_FORMATS)

# Variable-output XOF algorithms (shake_128, shake_256) require a digest length
# argument to hexdigest()/digest(); exclude them from fixed-length hash list.
_XOF_ALGORITHMS = frozenset({"shake_128", "shake_256"})
SUPPORTED_HASHLIB_FORMATS: tuple[str, ...] = tuple(
    sorted(a for a in hashlib.algorithms_available if a not in _XOF_ALGORITHMS)
)

__all__ = [
    "SUPPORTED_COMPRESS_FORMATS",
    "SUPPORTED_HASHLIB_FORMATS",
    "atomic_write",
    "atomic_write_text",
    "compress",
    "decompress",
    "hash",
    "hash_string",
    "random_string",
]

_RANDOM_POOL = string.ascii_letters + string.digits
_SYSTEM_RANDOM = secrets.SystemRandom()


@lru_cache(maxsize=64)
def _compressor(
    format: str,
    compresslevel: int = 0,
) -> Callable[[bytes], bytes]:
    if compresslevel < 0 or compresslevel > 9:
        raise ValueError(
            f"compresslevel must be between 0 and 9, got {compresslevel}."
        )
    if format == "z":
        return partial(
            zlib.compress,
            level=compresslevel if compresslevel != 0 else -1,
        )
    if format == "gz":
        return partial(
            gzip.compress,
            compresslevel=compresslevel if compresslevel != 0 else 9,
        )
    if format == "bz2":
        return partial(
            bz2.compress,
            compresslevel=compresslevel if compresslevel != 0 else 9,
        )
    if format == "snappy":
        if snappy is None:
            raise ImportError(
                "snappy compression needs python-snappy: "
                "pip install graphatoms[snappy]"
            )
        return snappy.compress
    if format == "lzma":
        return partial(lzma.compress, format=lzma.FORMAT_ALONE)
    if format == "xz":
        return partial(lzma.compress, format=lzma.FORMAT_XZ)
    raise ValueError(
        f"Invalid format: {format}. Only "
        f"{SUPPORTED_COMPRESS_FORMATS} are available."
    )


def _decompressor(format: str) -> Callable[[bytes], bytes]:
    if format == "z":
        return zlib.decompress
    if format == "gz":
        return gzip.decompress
    if format == "bz2":
        return bz2.decompress
    if format == "snappy":
        if snappy is None:
            raise ImportError(
                "snappy compression needs python-snappy: "
                "pip install graphatoms[snappy]"
            )

        def _snappy_decompress(value: bytes) -> bytes:
            return snappy.uncompress(value, decoding=None)  # type: ignore

        return _snappy_decompress
    if format in ("lzma", "xz"):
        return lzma.decompress
    raise ValueError(
        f"Invalid format: {format}. Only "
        f"{SUPPORTED_COMPRESS_FORMATS} are available."
    )


def compress(
    value: bytes | str,
    format: str = "gz",
    encoding: str = "utf-8",
    compresslevel: int = 0,
) -> bytes:
    """Return the compressed bytes of the given bytes.

    Parameters
    ----------
    value: bytes | str
        The bytes or string to be compressed.
    encoding: str, optional
        The encoding of the string. Defaults to "utf-8".
        It only takes effect when the value's type is str.
    compresslevel: int, optional
        The compression level. Defaults to 0.
        It only takes effect when the format is "z/gz/bz2".
    format: str, optional
        The compression format. Defaults to "gz".
    """
    if not isinstance(format, str):
        raise TypeError(f"format must be str, got {type(format).__name__}.")
    if isinstance(value, str):
        value = value.encode(encoding)
    elif not isinstance(value, bytes | bytearray | memoryview):
        raise TypeError(
            f"value must be bytes or str, got {type(value).__name__}."
        )
    elif not isinstance(value, bytes):
        value = bytes(value)
    return _compressor(format, int(compresslevel))(value)


def decompress(value: bytes, format: str = "gz") -> bytes:
    """Return the decompressed bytes of the given bytes."""
    if not isinstance(format, str):
        raise TypeError(f"format must be str, got {type(format).__name__}.")
    if not isinstance(value, bytes | bytearray | memoryview):
        raise TypeError(f"value must be bytes, got {type(value).__name__}.")
    if not isinstance(value, bytes):
        value = bytes(value)
    return _decompressor(format)(value)


def hash(
    value: bytes | str,
    return_string: bool = True,
    algo: str = "blake2b",
) -> bytes | str:
    """Return the hashing digest of the given value.

    Args:
        value (bytes | str): The input value
        return_string (bool, optional): Defaults to True.
        algo (str, optional): The hash algorithms. Defaults to "blake2b".

    Returns:
        bytes | str: The output value
    """
    if algo not in SUPPORTED_HASHLIB_FORMATS:
        raise ValueError(
            f"Invalid algorithm: {algo}. Only "
            f"{SUPPORTED_HASHLIB_FORMATS} are available."
        )
    if isinstance(value, str):
        value = value.encode("utf-8")
    elif not isinstance(value, bytes | bytearray | memoryview):
        raise TypeError(
            f"value must be bytes or str, got {type(value).__name__}."
        )
    h = hashlib.new(algo)
    h.update(value)
    return h.hexdigest() if return_string else h.digest()


def hash_string(value: bytes | str, algo: str = "blake2b") -> str:
    """Return the hashing string of the given value.

    Args:
        value (bytes | str): The input value
        algo (str, optional): The hash algorithms. Defaults to "blake2b".
            For ``"blake2b"`` the historical 128-bit ``person=b"GraphAtoms"``
            digest is kept byte-identical; other algorithms use
            ``hashlib.new(algo)``.

    Returns:
        str: The output hex digest (32 characters for ``blake2b``).
    """
    if isinstance(value, str):
        value = value.encode("utf-8")
    elif not isinstance(value, bytes | bytearray | memoryview):
        raise TypeError(
            f"value must be bytes or str, got {type(value).__name__}."
        )
    if algo == "blake2b":
        return hashlib.blake2b(
            value,
            digest_size=16,
            person=b"GraphAtoms",
        ).hexdigest()
    if algo not in SUPPORTED_HASHLIB_FORMATS:
        raise ValueError(
            f"Invalid algorithm: {algo}. Only "
            f"{SUPPORTED_HASHLIB_FORMATS} are available."
        )
    return hashlib.new(algo, value).hexdigest()


def random_string(n: int) -> str:
    """Return a random alphanumeric string of length ``n``."""
    return "".join(_SYSTEM_RANDOM.choices(_RANDOM_POOL, k=int(n)))


def _fsync_dir(path: Path) -> None:
    """Best-effort fsync of a directory so a rename is durable (POSIX)."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write(target: Path, writer: Callable[[Path], Any]) -> None:
    """Write ``target`` atomically.

    The ``writer`` callback receives a hidden temporary path in the same
    directory and must create/write the file there. The temp file is fsynced
    and atomically moved onto ``target`` via :func:`os.replace`. On any
    failure (including :exc:`KeyboardInterrupt`), the temporary file is
    unlinked before re-raising.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    file_stem = f".{target.stem}.tmp.{os.getpid()}{uuid.uuid4().hex}"
    tmp = target.parent / f"{file_stem}{target.suffix}"
    try:
        writer(tmp)
        with contextlib.suppress(OSError), open(tmp, "r+b") as f:
            os.fsync(f.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise


def atomic_write_text(target: Path, text: str, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text to ``target``."""
    atomic_write(target, lambda p: p.write_text(text, encoding=encoding))
