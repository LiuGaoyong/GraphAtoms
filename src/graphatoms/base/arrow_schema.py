# ruff: noqa: E501
import datetime
import types
import uuid
from decimal import Decimal
from enum import EnumMeta
from typing import (
    Annotated,
    Any,
    Literal,
    NamedTuple,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
)

import pyarrow as pa  # type: ignore
from annotated_types import Ge, Gt
from pyarrow import Schema, field, schema
from pydantic import AwareDatetime, BaseModel, NaiveDatetime, WithJsonSchema
from pydantic.fields import FieldInfo

BaseModelType = TypeVar("BaseModelType", bound=BaseModel)
EnumType = TypeVar("EnumType", bound=EnumMeta)
__all__ = ["SchemaCreationError", "Settings", "get_pyarrow_schema"]


class SchemaCreationError(Exception):
    """Error when creating pyarrow schema."""


class Settings(NamedTuple):
    """Options controlling Pydantic-to-PyArrow schema conversion."""

    allow_losing_tz: bool
    by_alias: bool
    exclude_fields: bool


FIELD_MAP = {
    str: pa.string(),
    bytes: pa.binary(),
    bool: pa.bool_(),
    float: pa.float64(),
    datetime.date: pa.date32(),
    NaiveDatetime: pa.timestamp("ms", tz=None),
    datetime.time: pa.time64("us"),
}

_JSON_SCHEMA_TYPE_MAP: dict[str, pa.DataType] = {
    "string": pa.string(),
    "boolean": pa.bool_(),
    "integer": pa.int64(),
    "number": pa.float64(),
}

# Timezone aware datetimes will lose their timezone information
# (but be correctly converted to UTC) when converted to pyarrow.
# Pyarrow does support having an entire column in a single timezone,
# but these bare types cannot guarantee that.
LOSING_TZ_TYPES = {
    datetime.datetime: pa.timestamp("ms", tz=None),
    AwareDatetime: pa.timestamp("ms", tz=None),
}


def _get_int_type(metadata: list[Any]) -> pa.DataType:
    min_value: int | None = None
    for el in metadata:
        if isinstance(el, Gt) and el.gt is not None:
            if not isinstance(el.gt, int) or isinstance(el.gt, bool):
                raise SchemaCreationError("Gt metadata must be int")
            min_value = el.gt if min_value is None else max(min_value, el.gt)
        elif isinstance(el, Ge) and el.ge is not None:
            if not isinstance(el.ge, int) or isinstance(el.ge, bool):
                raise SchemaCreationError("Ge metadata must be int")
            min_value = el.ge if min_value is None else max(min_value, el.ge)

    if min_value is not None and min_value >= 0:
        return pa.uint64()
    return pa.int64()


def _get_decimal_type(metadata: list[Any]) -> pa.DataType:
    general_metadata = None
    for el in metadata:
        if hasattr(el, "max_digits") and hasattr(el, "decimal_places"):
            general_metadata = el
    if general_metadata is None:
        raise SchemaCreationError(
            "Decimal type needs annotation setting max_digits and decimal_places"
        )

    return pa.decimal128(
        general_metadata.max_digits, general_metadata.decimal_places
    )


TYPES_WITH_METADATA = {
    Decimal: _get_decimal_type,
    int: _get_int_type,
}


def _get_literal_type(
    field_type: type[Any],
    _metadata: list[Any],
    _settings: Settings,
) -> pa.DataType:
    values = get_args(field_type)
    if not values:
        raise SchemaCreationError("Literal type must have at least one value.")
    if all(isinstance(value, bool) for value in values):
        return pa.bool_()
    if all(isinstance(value, str) for value in values):
        return pa.dictionary(pa.int32(), pa.string())
    if all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in values
    ):
        # Dictionary of (int, int) is converted to just int when
        # written into parquet.
        return pa.int64()
    msg = "Literal type is only supported with all bool, int, or string values."
    raise SchemaCreationError(msg)


def _get_list_type(
    field_type: type[Any],
    metadata: list[Any],
    settings: Settings,
) -> pa.DataType:
    args = get_args(field_type)
    if len(args) != 1:
        raise SchemaCreationError(
            f"List type must be parameterized: {field_type}"
        )
    sub_type = args[0]
    if _is_optional(sub_type):
        # pyarrow lists can have null elements in them
        non_none = [t for t in get_args(sub_type) if t is not type(None)]
        if len(non_none) != 1:
            raise SchemaCreationError(
                f"Multi-type Union inside list is not supported: {sub_type}"
            )
        sub_type = non_none[0]
    return pa.list_(_get_pyarrow_type(sub_type, [], settings))


def _get_annotated_type(
    field_type: type[Any],
    metadata: list[Any],
    settings: Settings,
) -> pa.DataType:
    args = get_args(field_type)[1:]
    metadatas = [
        item.metadata if hasattr(item, "metadata") else [item] for item in args
    ]
    flat_meta = [
        *metadata,
        *[item for sublist in metadatas for item in sublist],
    ]
    schema_override = _resolve_serialization_json_schema(flat_meta, settings)
    if schema_override is not None:
        return schema_override
    inner_type = cast(type[Any], get_args(field_type)[0])
    return _get_pyarrow_type(inner_type, flat_meta, settings)


def _get_dict_type(
    field_type: type[Any],
    metadata: list[Any],
    settings: Settings,
) -> pa.DataType:
    args = get_args(field_type)
    if len(args) != 2:
        raise SchemaCreationError(
            f"Dict type must be parameterized: {field_type}"
        )
    key_type, value_type = args
    val_unwrapped, val_meta, _ = _unwrap_optional_field(value_type, [])
    return pa.map_(
        _get_pyarrow_type(key_type, [], settings),
        _get_pyarrow_type(val_unwrapped, val_meta, settings),
    )


FIELD_TYPES = {
    Literal: _get_literal_type,
    list: _get_list_type,
    Annotated: _get_annotated_type,
    dict: _get_dict_type,
}


def _get_enum_type(field_type: type[Any]) -> pa.DataType:
    values = [enum_value.value for enum_value in field_type]  # type: ignore
    if not values:
        raise SchemaCreationError("Empty Enum is not supported.")
    if all(isinstance(v, bool) for v in values):
        return pa.bool_()
    if all(isinstance(v, str) for v in values):
        return pa.dictionary(pa.int32(), pa.string())
    if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return pa.int64()

    msg = "Enums only allowed if all bool, all str, or all int"
    raise SchemaCreationError(msg)


def _get_uuid_type() -> pa.DataType:
    if hasattr(pa, "uuid"):  # pragma: no cover
        return pa.uuid()
    msg = f"pyarrow version {pa.__version__} does not support pa.uuid() type, "
    msg += "needs version 18.0 or higher"
    raise SchemaCreationError(msg)


def _is_optional(field_type: type[Any]) -> bool:
    origin = get_origin(field_type)
    is_python_39_union = origin is Union
    is_python_310_union = (
        hasattr(types, "UnionType") and origin is types.UnionType
    )

    if not is_python_39_union and not is_python_310_union:
        return False

    return type(None) in get_args(field_type)


def _resolve_serialization_json_schema(
    metadata: list[Any],
    settings: Settings,
) -> pa.DataType | None:
    """Resolve explicit serialization ``WithJsonSchema`` overrides."""
    for metadata_item in metadata:
        if (
            isinstance(metadata_item, WithJsonSchema)
            and metadata_item.mode in ("serialization", None)
            and metadata_item.json_schema is not None
        ):
            fdtp = metadata_item.json_schema.get("type", None)
            if isinstance(fdtp, str) and fdtp in _JSON_SCHEMA_TYPE_MAP:
                return _JSON_SCHEMA_TYPE_MAP[fdtp]
            if fdtp is not None and type(fdtp) is type:
                try:
                    return _get_pyarrow_type(fdtp, [], settings)
                except Exception:  # noqa: BLE001 - fall back to generic path
                    pass
    return None


def _get_pyarrow_type(
    field_type: type[Any],
    metadata: list[Any],
    settings: Settings,
) -> pa.DataType:
    override = _resolve_serialization_json_schema(metadata, settings)
    if override is not None:
        return override

    if field_type in FIELD_MAP:
        return FIELD_MAP[field_type]

    if field_type is uuid.UUID:
        return _get_uuid_type()

    if settings.allow_losing_tz and field_type in LOSING_TZ_TYPES:
        return LOSING_TZ_TYPES[field_type]

    if not settings.allow_losing_tz and field_type in LOSING_TZ_TYPES:
        raise SchemaCreationError(
            f"{field_type} only allowed if ok losing timezone information"
        )

    if isinstance(field_type, EnumMeta):
        return _get_enum_type(field_type)

    if field_type in TYPES_WITH_METADATA:
        return TYPES_WITH_METADATA[field_type](metadata)

    if get_origin(field_type) in FIELD_TYPES:
        return FIELD_TYPES[get_origin(field_type)](  # type: ignore
            field_type,
            metadata,
            settings,
        )

    if isinstance(field_type, type) and issubclass(field_type, BaseModel):
        return _get_pyarrow_schema(field_type, settings, as_schema=False)

    raise SchemaCreationError(f"Unknown type: {field_type}")


def _unwrap_optional_field(
    field_type: Any,
    metadata: list[Any],
) -> tuple[Any, list[Any], bool]:
    """Unwrap ``T | None`` (including ``Annotated``) and reject multi-unions."""
    nullable = False
    if _is_optional(field_type):
        nullable = True
        non_none = [t for t in get_args(field_type) if t is not type(None)]
        if len(non_none) != 1:
            raise SchemaCreationError(
                f"Multi-type Union is not supported in PyArrow schema: {field_type}"
            )
        field_type = non_none[0]
        if get_origin(field_type) is Annotated:
            f = FieldInfo.from_annotation(field_type)
            field_type, metadata = f.annotation, [*metadata, *list(f.metadata)]
    return field_type, list(metadata), nullable


def _get_pyarrow_schema[BaseModelType: BaseModel](
    pydantic_class: type[BaseModelType],
    settings: Settings,
    as_schema: bool = True,
) -> Any:
    fields = []
    for name, field_info in pydantic_class.model_fields.items():
        if field_info.exclude and settings.exclude_fields:
            continue
        field_type = field_info.annotation
        metadata = list(field_info.metadata)

        if field_type is None:
            raise SchemaCreationError(
                f"Missing type for field {name}"
            )  # pragma: no cover

        serialized_name = name
        if settings.by_alias and field_info.serialization_alias is not None:
            serialized_name = field_info.serialization_alias

        try:
            unwrapped_type, unwrapped_meta, nullable = _unwrap_optional_field(
                field_type, metadata
            )
            pa_field = _get_pyarrow_type(
                unwrapped_type, unwrapped_meta, settings
            )
        except Exception as err:
            raise SchemaCreationError(
                f"Error processing field {name}: {field_type}, {err}"
            ) from err

        fields.append(field(serialized_name, pa_field, nullable=nullable))

    if as_schema:
        return schema(fields)
    return pa.struct(fields)


def get_pyarrow_schema(
    pydantic_class: type[BaseModel],
    allow_losing_tz: bool = False,
    exclude_fields: bool = False,
    by_alias: bool = False,
) -> Schema:
    """Convert a Pydantic model to a PyArrow schema.

    Args:
        pydantic_class: Pydantic model class to convert.
        allow_losing_tz: Allow losing timezone info in datetime fields.
        exclude_fields: Exclude fields with Field(exclude=True).
        by_alias: Use serialization alias for field names.

    Returns:
        PyArrow schema representing the Pydantic model.
    """
    settings = Settings(
        allow_losing_tz=allow_losing_tz,
        by_alias=by_alias,
        exclude_fields=exclude_fields,
    )
    return cast(Schema, _get_pyarrow_schema(pydantic_class, settings, True))
