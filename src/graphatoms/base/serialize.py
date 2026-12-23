# ruff: noqa: E501
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Self

import numpy as np
import pydantic

from graphatoms.utils import bytestool as bytesutils

__all__ = ["PydanticConvertFactoryMixin", "PydanticIoFactoryMixin"]


def _convert_ndarrays_to_lists(obj: Any) -> Any:
    """Recursively convert any nested ``np.ndarray`` instances to lists."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _convert_ndarrays_to_lists(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_ndarrays_to_lists(v) for v in obj]
    if isinstance(obj, tuple):
        return [_convert_ndarrays_to_lists(v) for v in obj]
    return obj


def _to_pyarrow_value(
    obj: Any, *, field_name: str | None, stringify_list_fields: frozenset[str]
) -> Any:
    """Recursively convert Python values for PyArrow while preserving NaN/Inf."""
    from graphatoms.base.arrays import __convert2str

    if obj is None or isinstance(obj, bool | int | float | str | bytes):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return __convert2str(obj)
    if isinstance(obj, pydantic.BaseModel):
        return {
            k: _to_pyarrow_value(
                v,
                field_name=k,
                stringify_list_fields=stringify_list_fields,
            )
            for k, v in obj.model_dump(mode="python").items()
        }
    if isinstance(obj, dict):
        return {
            k: _to_pyarrow_value(
                v,
                field_name=None,
                stringify_list_fields=stringify_list_fields,
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list | tuple):
        if field_name is not None and field_name in stringify_list_fields:
            return str(list(obj))
        return [
            _to_pyarrow_value(
                v,
                field_name=None,
                stringify_list_fields=stringify_list_fields,
            )
            for v in obj
        ]
    return obj


class PydanticConvertFactoryMixin(pydantic.BaseModel):
    """Mixin for serializing Pydantic models to various formats.

    Supports: dict, str, bytes (with optional compression), json, yaml, toml, npz, pickle.
    """

    _PYARROW_STRINGIFY_LIST_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"hashes"}
    )

    def to_dict(
        self,
        *,
        exclude_none: bool = True,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
        exclude_computed_fields: bool = True,
        numpy_ndarray_compatible: bool = True,
        numpy_convert_to_list: bool = False,
        pyarrow_compatible: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Convert model to dictionary."""
        kwargs.update(
            dict(
                mode="python",
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
                exclude_computed_fields=exclude_computed_fields,
            )
        )
        if not pyarrow_compatible:
            result = self.model_dump(**kwargs)
            if numpy_ndarray_compatible:
                for k, v0 in result.items():
                    v1 = getattr(self, k, None)
                    if type(v0) is not type(v1) and isinstance(v1, np.ndarray):
                        result[k] = v1
            if numpy_convert_to_list:
                result = _convert_ndarrays_to_lists(result)
        else:
            raw = self.model_dump(**kwargs)
            if not isinstance(raw, dict):
                raise TypeError("Only dict is supported.")
            result = {}
            for k, v in raw.items():
                attr = getattr(self, k, v)
                if isinstance(attr, np.ndarray):
                    v = attr
                result[k] = _to_pyarrow_value(
                    v,
                    field_name=k,
                    stringify_list_fields=self._PYARROW_STRINGIFY_LIST_FIELDS,
                )

        return result

    def to_str(
        self,
        *,
        indent: int | None = None,
        ensure_ascii: bool = True,
        exclude_none: bool = True,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
        exclude_computed_fields: bool = True,
        **kwargs: Any,
    ) -> str:
        """Convert model to JSON string."""
        kwargs.update(
            dict(
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
                exclude_computed_fields=exclude_computed_fields,
                # ensure_ascii=True will be bigger (~2-3x) than
                # ensure_ascii=False for non-ascii characters.
                ensure_ascii=ensure_ascii,
                indent=indent,
            )
        )
        kwargs.pop("mode", None)
        return self.model_dump_json(**kwargs)

    def to_bytes(
        self,
        compressformat: str | None = None,
        compresslevel: int = 0,
        exclude_none: bool = True,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
        exclude_computed_fields: bool = True,
        **kwargs: Any,
    ) -> bytes:
        kwargs.update(
            dict(
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
                exclude_computed_fields=exclude_computed_fields,
                # ensure_ascii=True will be bigger (~2-3x) than
                # ensure_ascii=False for non-ascii characters.
                ensure_ascii=True,
                indent=None,
            )
        )
        obj: str = self.to_str(**kwargs)
        if compressformat is None:
            return obj.encode("utf-8")
        return bytesutils.compress(
            obj,
            encoding="utf-8",
            format=compressformat,
            compresslevel=compresslevel,
        )

    @classmethod
    def SUPPORTED_CONVERT_FORMATS(cls) -> Sequence[str]:
        fmts = bytesutils.SUPPORTED_COMPRESS_FORMATS
        result = tuple(f"bytes-{i}" for i in fmts)
        return (*result, "bytes", "str", "dict")

    def convert_to(self, format: str = "bytes", **kw: Any) -> Any:
        if format not in self.SUPPORTED_CONVERT_FORMATS():
            raise ValueError(
                f"Invalid format: {format}. Only "
                f"{self.SUPPORTED_CONVERT_FORMATS()} are available."
            )
        if format.startswith("bytes"):
            if format == "bytes":
                kw["compressformat"] = None
            else:
                format, kw["compressformat"] = format.split("-")
        return getattr(self, f"to_{format}")(**kw)

    @classmethod
    def convert_from(cls, data: Any, format: str = "bytes", **kw: Any) -> Self:
        if format not in cls.SUPPORTED_CONVERT_FORMATS():
            raise ValueError(
                f"Invalid format: {format}. Only "
                f"{cls.SUPPORTED_CONVERT_FORMATS()} are available."
            )
        if format.startswith("bytes"):
            if format == "bytes":
                kw["compressformat"] = None
            else:
                format, kw["compressformat"] = format.split("-")
        return getattr(cls, f"from_{format}")(data, **kw)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        compressformat: str | None = None,
        **kwargs: Any,
    ) -> Self:
        if not isinstance(data, bytes):
            raise TypeError(f"Expected bytes, got {type(data).__name__}.")
        if compressformat is not None:
            data = bytesutils.decompress(value=data, format=compressformat)
        return cls.from_str(data=data.decode("utf-8"), **kwargs)

    @classmethod
    def from_str(cls, data: str, **kw: Any) -> Self:
        if not isinstance(data, str):
            raise TypeError(f"Expected str, got {type(data).__name__}.")
        if not kw:
            return cls.model_validate_json(data)
        base_obj = cls.model_validate_json(data)
        return cls.from_dict(base_obj.to_dict(), **kw)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], **kw: Any) -> Self:
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping, got {type(data).__name__}.")
        merged = {**data, **kw}
        return cls.model_validate(merged)


class __Json(PydanticConvertFactoryMixin):
    @pydantic.validate_call
    def write_json(
        self,
        filename: pydantic.FilePath | pydantic.NewPath,
        indent: int | None = 4,
        exclude_none: bool = True,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
        exclude_computed_fields: bool = True,
        **kwargs: Any,
    ) -> pydantic.FilePath:
        kwargs.update(
            dict(
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
                exclude_computed_fields=exclude_computed_fields,
                ensure_ascii=True,
                indent=indent,
            )
        )
        bytesutils.atomic_write_text(
            target=filename,
            text=self.to_str(**kwargs),
            encoding="utf-8",
        )
        return filename

    @classmethod
    @pydantic.validate_call
    def read_json(cls, filename: pydantic.FilePath, **kwargs: Any) -> Self:
        return cls.from_str(filename.read_text(encoding="utf-8"), **kwargs)


class __Toml(PydanticConvertFactoryMixin):
    @pydantic.validate_call
    def write_toml(
        self,
        filename: pydantic.FilePath | pydantic.NewPath,
        exclude_computed_fields: bool = True,
        exclude_defaults: bool = False,
        exclude_unset: bool = False,
        exclude_none: bool = True,
        indent: int = 4,
        **kwargs: Any,
    ) -> pydantic.FilePath:
        import tomli_w as toml_w

        kwargs.update(
            dict(
                exclude_computed_fields=exclude_computed_fields,
                exclude_defaults=exclude_defaults,
                exclude_unset=exclude_unset,
                exclude_none=exclude_none,
                numpy_convert_to_list=True,
                numpy_ndarray_compatible=True,
            )
        )
        bytesutils.atomic_write_text(
            target=filename,
            text=toml_w.dumps(
                self.to_dict(**kwargs),
                indent=indent,
                multiline_strings=True,
            ),
            encoding="utf-8",
        )
        return filename

    @classmethod
    @pydantic.validate_call
    def read_toml(cls, filename: pydantic.FilePath, **kwargs: Any) -> Self:
        import tomllib

        with filename.open("rb") as f:
            return cls.from_dict(
                tomllib.load(f),
                **kwargs,
            )


class __Yaml(PydanticConvertFactoryMixin):
    @pydantic.validate_call
    def write_yaml(
        self,
        filename: pydantic.FilePath | pydantic.NewPath,
        exclude_computed_fields: bool = True,
        exclude_defaults: bool = False,
        exclude_unset: bool = False,
        exclude_none: bool = True,
        indent: int | None = 2,
        **kwargs: Any,
    ) -> pydantic.FilePath:
        import yaml

        kwargs.update(
            dict(
                exclude_computed_fields=exclude_computed_fields,
                exclude_defaults=exclude_defaults,
                exclude_unset=exclude_unset,
                exclude_none=exclude_none,
                numpy_convert_to_list=True,
                numpy_ndarray_compatible=True,
            )
        )
        dct = self.to_dict(**kwargs)
        text = yaml.safe_dump(
            dct,
            indent=2 if indent is None else indent,
            sort_keys=False,
        )
        bytesutils.atomic_write_text(
            target=filename,
            text=text,
            encoding="utf-8",
        )
        return filename

    @classmethod
    @pydantic.validate_call
    def read_yaml(cls, filename: pydantic.FilePath, **kwargs: Any) -> Self:
        import yaml

        with filename.open(encoding="utf-8") as f:
            return cls.from_dict(
                yaml.safe_load(f),
                **kwargs,
            )


class __Npz(PydanticConvertFactoryMixin):
    @pydantic.validate_call
    def write_npz(
        self,
        filename: pydantic.FilePath | pydantic.NewPath,
        exclude_computed_fields: bool = True,
        exclude_defaults: bool = False,
        exclude_unset: bool = False,
        exclude_none: bool = True,
        compress: bool = True,
        **kwargs: Any,
    ) -> pydantic.FilePath:
        kwargs.update(
            dict(
                exclude_computed_fields=exclude_computed_fields,
                exclude_defaults=exclude_defaults,
                exclude_unset=exclude_unset,
                exclude_none=exclude_none,
                numpy_convert_to_list=False,
                numpy_ndarray_compatible=True,
            )
        )
        func = np.savez_compressed if compress else np.savez
        payload = self.to_dict(**kwargs)

        def _write_handle(path: Any) -> None:
            # Passing a binary file handle prevents np.savez from appending an
            # extra ".npz" suffix when the target filename has a custom suffix.
            with open(path, "wb") as fh:
                func(fh, allow_pickle=False, **payload)

        bytesutils.atomic_write(target=filename, writer=_write_handle)
        return filename

    @classmethod
    @pydantic.validate_call
    def read_npz(cls, filename: pydantic.FilePath, **kwargs: Any) -> Self:
        with np.load(filename) as data:
            unpacked = {
                k: data[k].item() if data[k].ndim == 0 else data[k]
                for k in data.files
            }
            return cls.from_dict(unpacked, **kwargs)


class __Pickle(PydanticConvertFactoryMixin):
    @pydantic.validate_call
    def write_pickle(
        self,
        filename: pydantic.FilePath | pydantic.NewPath,
        compress: bool | int | tuple[str, int] = 3,
        exclude_computed_fields: bool = True,
        exclude_defaults: bool = False,
        exclude_unset: bool = False,
        exclude_none: bool = True,
        **kwargs: Any,
    ) -> pydantic.FilePath:
        """Persist the dictionary of this object into one file.

        Read more in the reference:
          https://joblib.readthedocs.io/en/latest/generated/joblib.dump.html

        Args:
            filename (str | Path | TextIOWrapper): The file object or path
                of the file in which it is to be stored. The compression
                method corresponding to one of the supported filename
                extensions ('.z', '.gz', '.bz2', '.xz' or '.lzma')
                will be used automatically.
            compress (bool | int | tuple[str, int], optional):
                Optional compression level for the data.
                    0 or False is no compression.
                    Higher value means more compression, but also
                        slower read and write times.
                    Using a value of 3 is often a good compromise.
                Defaults to 3.
            exclude_computed_fields: bool = True,
            exclude_defaults (bool): ...
            exclude_unset: bool = False,
            exclude_none (bool): ...
            **kwargs: ...

        Note:
            If compress is True, the compression level used is 3.
            If compress is a 2-tuple, the first element must correspond to
                a string between supported compressors (e.g 'zlib', 'gzip',
                'bz2', 'lzma' 'xz'), the second element must be an integer
                from 0 to 9, corresponding to the compression level.
        """
        from joblib import dump

        kwargs.update(
            dict(
                exclude_computed_fields=exclude_computed_fields,
                exclude_defaults=exclude_defaults,
                exclude_unset=exclude_unset,
                exclude_none=exclude_none,
                numpy_convert_to_list=False,
                numpy_ndarray_compatible=True,
            )
        )
        bytesutils.atomic_write(
            target=filename,
            writer=lambda p: dump(
                value=self.to_dict(**kwargs),
                filename=p,
                compress=compress,  # type: ignore
            ),
        )
        return filename

    @classmethod
    @pydantic.validate_call
    def read_pickle(cls, filename: pydantic.FilePath, **kwargs: Any) -> Self:
        """Read a pickle written by :meth:`write_pickle`.

        Warning: loading a pickle can execute arbitrary code. Never call this
        on files from an untrusted source.
        """
        from joblib import load

        return cls.from_dict(load(filename), **kwargs)


class PydanticIoFactoryMixin(__Json, __Toml, __Yaml, __Npz, __Pickle):
    """Read and write models as json, toml, yaml, npz or pickle files."""

    @classmethod
    def SUPPORTED_IO_FORMATS(cls) -> Sequence[str]:
        return ("json", "toml", "yaml", "yml", "npz", "pickle", "pkl")

    @classmethod
    @pydantic.validate_call
    def __get_format(cls, fname: pydantic.FilePath | pydantic.NewPath) -> str:
        fmt: str = fname.suffix.lstrip(".").lower()
        if fmt not in cls.SUPPORTED_IO_FORMATS():
            raise ValueError(
                f"Invalid format: {fmt!r}. Only "
                f"{cls.SUPPORTED_IO_FORMATS()} are available."
            )
        if fmt in ("yml", "yaml"):
            fmt = "yaml"
        elif fmt in ("pkl", "pickle"):
            fmt = "pickle"
        return fmt

    @pydantic.validate_call
    def write(
        self,
        fname: pydantic.FilePath | pydantic.NewPath,
        **kwargs: Any,
    ) -> pydantic.FilePath:
        """The factory method for writing file of this object.

        Support: json, yml/yaml, toml, npz, pkl(pickle).
        """
        f = getattr(self, f"write_{self.__get_format(fname)}")
        return f(fname, **kwargs)

    @classmethod
    @pydantic.validate_call
    def read(
        cls,
        fname: pydantic.FilePath,
        *,
        allow_pickle: bool = False,
        **kwargs: Any,
    ) -> Self:
        """The factory classmethod for reading file.

        Support: json, yml/yaml, toml, npz, pkl(pickle).

        Args:
            fname: The file; its extension selects the format.
            allow_pickle: Pickle files can run arbitrary code when loaded, so
                ``.pkl``/``.pickle`` files are refused unless this is True.
                Only enable it for files you created or trust.
            **kwargs: Passed to the format-specific ``read_<format>``.
        """
        fmt = cls.__get_format(fname)
        if fmt == "pickle" and not allow_pickle:
            raise ValueError(
                f"Refusing to load the pickle file {fname}: loading pickles "
                "can execute arbitrary code. Pass allow_pickle=True if you "
                "trust it."
            )
        f = getattr(cls, f"read_{fmt}")
        return f(fname, **kwargs)
