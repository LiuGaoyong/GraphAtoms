from __future__ import annotations

import logging
import threading
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

_WARNINGS_LOCK = threading.RLock()
_LOGGER = logging.getLogger(__name__)

__all__ = ["hydra_parse"]

if TYPE_CHECKING:
    from omegaconf import DictConfig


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
        TypeError: If the target class or resulting instance is not ``cls``.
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
    if isinstance(syscfg, Mapping) and isinstance(syscfg.get("_target_"), str):
        target_obj = _locate(syscfg["_target_"])
        if isinstance(target_obj, type) and not issubclass(target_obj, cls):
            raise TypeError(
                f"Refusing to instantiate {target_obj.__name__}: "
                f"expected a subclass of {cls.__name__}."
            )
    with _WARNINGS_LOCK, warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        datamodule = instantiate(syscfg, **kw)
    if not isinstance(datamodule, cls):
        raise TypeError(
            f"The config built a {type(datamodule).__name__}, "
            f"expected {cls.__name__}."
        )
    return datamodule
