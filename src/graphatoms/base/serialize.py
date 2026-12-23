# ruff: noqa: E501
import json
from collections.abc import Mapping, Sequence
from typing import Any, Self

import numpy as np
import pydantic

from graphatoms.utils import bytestool as bytesutils


class PydanticConvertFactoryMixin(pydantic.BaseModel):
    """Mixin for serializing Pydantic models to various formats.

    Supports: dict, str, bytes (with optional compression), json, yaml, toml, npz, pickle.
    """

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
        **kwargs,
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
                    if np.isscalar(v1):
                        pass
                    elif isinstance(v1, list | tuple) and len(v1) > 0:
                        elem = np.asarray(list(v1)).ravel()
                        if elem.size and not isinstance(elem[0], np.str_):
                            raise TypeError("Only list[str] is supported.")
            if numpy_convert_to_list:
                for k, v in result.items():
                    if isinstance(v, np.ndarray):
                        result[k] = v.tolist()
        else:
            jsonstr: str = self.to_str(**kwargs)
            result: dict[str, Any] = json.loads(jsonstr)
            if not isinstance(result, dict):
                raise TypeError("Only dict is supported.")
            for k, v in result.items():
                if isinstance(v, str | float | int | bool):
                    pass
                elif isinstance(v, list | tuple):
                    if k != "hashes":
                        raise TypeError(f"Only hashes is supported, got {k}.")
                    result[k] = str(v)
                else:
                    raise ValueError(
                        f"But got unsupported type: `{type(v)}` for {k}."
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
        **kwargs,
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
        **kwargs,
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
        else:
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

    def convert_to(self, format: str = "bytes", **kw) -> Any:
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
    def convert_from(cls, data: Any, format: str = "bytes", **kw) -> Self:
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
        **kwargs,
    ) -> Self:
        if not isinstance(data, bytes):
            raise TypeError(f"Expected bytes, got {type(data).__name__}.")
        if compressformat is not None:
            data = bytesutils.decompress(value=data, format=compressformat)
        return cls.from_str(data=data.decode("utf-8"), **kwargs)

    @classmethod
    def from_str(cls, data: str, **kw) -> Self:
        if not isinstance(data, str):
            raise TypeError(f"Expected str, got {type(data).__name__}.")
        if not kw:
            return cls.model_validate_json(data)
        dct = cls.model_validate_json(data).to_dict()
        return cls.from_dict(dct, **kw)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], **kw) -> Self:
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping, got {type(data).__name__}.")
        kw.update(data)  # Update kwargs with data.
        return cls.model_validate(kw)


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
        **kwargs,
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
    def read_json(cls, filename: pydantic.FilePath, **kwargs) -> Self:
        return cls.model_validate_json(filename.read_bytes(), **kwargs)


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
        **kwargs,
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
    def read_toml(cls, filename: pydantic.FilePath, **kwargs) -> Self:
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
        **kwargs,
    ) -> pydantic.FilePath:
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
        if indent is None or indent == 2:
            from omegaconf import OmegaConf

            text = OmegaConf.to_yaml(dct)
        else:
            import yaml

            text = yaml.safe_dump(dct, indent=indent, sort_keys=False)
        bytesutils.atomic_write_text(
            target=filename,
            text=text,
            encoding="utf-8",
        )
        return filename

    @classmethod
    @pydantic.validate_call
    def read_yaml(cls, filename: pydantic.FilePath, **kwargs) -> Self:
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
        **kwargs,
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
        bytesutils.atomic_write(
            target=filename,
            writer=lambda p: func(
                p,
                allow_pickle=False,
                **self.to_dict(**kwargs),
            ),
        )
        return filename

    @classmethod
    @pydantic.validate_call
    def read_npz(cls, filename: pydantic.FilePath, **kwargs) -> Self:
        with np.load(filename) as data:
            return cls.from_dict(dict(data), **kwargs)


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
        **kwargs,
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
    def read_pickle(cls, filename: pydantic.FilePath, **kwargs) -> Self:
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
        format: str = fname.name.split(".")[-1].lower()
        if format not in cls.SUPPORTED_IO_FORMATS():
            raise ValueError(
                f"Invalid format: {format}. Only "
                f"{cls.SUPPORTED_IO_FORMATS()} are available."
            )
        if format in ("yml", "yaml"):
            format = "yaml"
        elif format in ("pkl", "pickle"):
            format = "pickle"
        return format

    @pydantic.validate_call
    def write(
        self,
        fname: pydantic.FilePath | pydantic.NewPath,
        **kwargs,
    ) -> pydantic.FilePath:
        """The factory method for writing file of this object.

        Support: json, yml/yaml, toml, pkl(pickle).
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
        format = cls.__get_format(fname)
        if format == "pickle" and not allow_pickle:
            raise ValueError(
                f"Refusing to load the pickle file {fname}: loading pickles "
                "can execute arbitrary code. Pass allow_pickle=True if you "
                "trust it."
            )
        f = getattr(cls, f"read_{format}")
        return f(fname, **kwargs)
