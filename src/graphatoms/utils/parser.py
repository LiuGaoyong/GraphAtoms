from __future__ import annotations

import threading
import warnings
from typing import TYPE_CHECKING, Any

_WARNINGS_LOCK = threading.Lock()

if TYPE_CHECKING:
    from omegaconf import DictConfig


def hydra_parse(
    cfg: DictConfig, cls: type, debug: bool = False, **kw: Any
) -> Any:
    """Parse Hydra DictConfig to instantiate an object.

    Args:
        cfg: Hydra DictConfig object.
        cls: Target class type.
        debug: Whether to print config for debugging.
        **kw: Additional arguments for instantiate.

    Returns:
        Instance of cls.
    """
    from omegaconf import OmegaConf

    if debug:
        print("=" * 64, "\nCONFIG:")
        print(OmegaConf.to_yaml(cfg))
    try:
        from hydra.utils import instantiate
    except ImportError as err:
        raise ImportError(
            "Building objects from a config needs hydra-core: "
            "pip install graphatoms[hydra]"
        ) from err
    syscfg = OmegaConf.to_container(cfg, resolve=True)
    with _WARNINGS_LOCK, warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        datamodule = instantiate(syscfg, **kw)
    if not isinstance(datamodule, cls):
        raise TypeError(
            f"The config built a {type(datamodule).__name__}, "
            f"expected {cls.__name__}."
        )
    return datamodule
