from __future__ import annotations

import inspect
import logging
import threading
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

_WARNINGS_LOCK = threading.RLock()
_LOGGER = logging.getLogger(__name__)

# Modules that must never be invoked via Hydra ``_target_`` (top-level or
# nested), preventing arbitrary code execution before post-instantiation type
# checks run.
_BLOCKED_TARGET_MODULES: frozenset[str] = frozenset(
    {
        "code",
        "codeop",
        "ctypes",
        "http",
        "importlib",
        "marshal",
        "nt",
        "operator",
        "os",
        "pdb",
        "pickle",
        "posix",
        "pty",
        "runpy",
        "shelve",
        "shutil",
        "signal",
        "socket",
        "subprocess",
        "sys",
        "urllib",
        "webbrowser",
    }
)

_BLOCKED_BUILTINS: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

__all__ = ["hydra_parse"]

if TYPE_CHECKING:
    from omegaconf import DictConfig


def _check_safe_target(raw_target: str, target_obj: Any) -> None:
    """Reject non-callables and dangerous stdlib/builtin execution targets."""
    if not callable(target_obj):
        raise TypeError(
            f"Refusing to instantiate non-callable target {raw_target!r}."
        )
    raw_root = raw_target.split(".", 1)[0]
    mod_name = getattr(target_obj, "__module__", "") or ""
    mod_root = mod_name.split(".", 1)[0]
    if (
        raw_root in _BLOCKED_TARGET_MODULES
        or mod_root in _BLOCKED_TARGET_MODULES
    ):
        raise TypeError(
            f"Refusing to instantiate disallowed target {raw_target!r}."
        )
    obj_name = getattr(target_obj, "__name__", "")
    if (raw_root == "builtins" or mod_root == "builtins") and (
        obj_name in _BLOCKED_BUILTINS or not isinstance(target_obj, type)
    ):
        raise TypeError(
            f"Refusing to instantiate disallowed builtin target {raw_target!r}."
        )


def hydra_parse(
    cfg: DictConfig | Mapping[str, Any],
    cls: type,
    debug: bool = False,
    **kw: Any,
) -> Any:
    """Parse a Hydra DictConfig or mapping to instantiate an object.

    Args:
        cfg: Hydra ``DictConfig`` or plain mapping containing ``_target_``.
        cls: Expected target class type.
        debug: Whether to log the resolved YAML config at DEBUG level.
        **kw: Additional keyword arguments passed to
            ``hydra.utils.instantiate``.

    Returns:
        Instance of ``cls``.

    Raises:
        ImportError: If ``hydra-core`` is not installed.
        TypeError: If the target is disallowed, incompatible with ``cls``,
            or the resulting instance is not an instance of ``cls``.
    """
    from omegaconf import OmegaConf

    if not OmegaConf.is_config(cfg):
        if isinstance(cfg, Mapping):
            cfg = OmegaConf.create(dict(cfg))
        else:
            raise TypeError(
                f"Expected DictConfig or Mapping, got {type(cfg).__name__}."
            )
    if debug:
        _LOGGER.debug("CONFIG:\n%s", OmegaConf.to_yaml(cfg))
    try:
        from hydra._internal.utils import _locate
        from hydra.utils import instantiate
    except ImportError as err:
        raise ImportError(
            "Building objects from a config needs hydra-core: "
            "pip install graphatoms[hydra]"
        ) from err
    syscfg = OmegaConf.to_container(cfg, resolve=True)

    def _validate_targets(node: Any, *, expected_cls: type | None) -> None:
        if isinstance(node, Mapping):
            if "_target_" in node:
                raw_target = node["_target_"]
                if not isinstance(raw_target, str):
                    raise TypeError(
                        f"Invalid _target_ value {raw_target!r}; expected str."
                    )
                target_obj = _locate(raw_target)
                _check_safe_target(raw_target, target_obj)
                if expected_cls is not None:
                    if isinstance(target_obj, type):
                        if not issubclass(target_obj, expected_cls):
                            raise TypeError(
                                f"Refusing to instantiate "
                                f"{target_obj.__name__}: expected a subclass "
                                f"of {expected_cls.__name__}."
                            )
                    elif inspect.ismethod(target_obj) and isinstance(
                        target_obj.__self__, type
                    ):
                        owner = target_obj.__self__
                        if not issubclass(owner, expected_cls):
                            raise TypeError(
                                f"Refusing to instantiate {raw_target!r}: "
                                f"owner {owner.__name__} is not a subclass "
                                f"of {expected_cls.__name__}."
                            )
            for key, val in node.items():
                if key != "_target_":
                    _validate_targets(val, expected_cls=None)
        elif isinstance(node, list | tuple):
            for item in node:
                _validate_targets(item, expected_cls=None)

    _validate_targets(syscfg, expected_cls=cls)
    with _WARNINGS_LOCK, warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        datamodule = instantiate(syscfg, **kw)
    if not isinstance(datamodule, cls):
        raise TypeError(
            f"The config built a {type(datamodule).__name__}, "
            f"expected {cls.__name__}."
        )
    return datamodule
