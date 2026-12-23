# Installation

GraphAtoms requires **Python >= 3.12** and runs completely standalone with no
mandatory dependency on `arrayff` or distributed frameworks.

## Standard Installation

=== "pip"

    ```bash
    pip install graphatoms
    ```

=== "conda-forge"

    ```bash
    conda install -c conda-forge graphatoms
    ```

=== "uv (development)"

    ```bash
    git clone https://github.com/LiuGaoyong/GraphAtoms.git
    cd GraphAtoms
    uv sync --all-groups
    ```

### Core Runtime Dependencies

The base wheel declares all imported runtime libraries explicitly:

- **Atomistic & chemistry**: `ase>=3.28`, `pymatgen>2023.6`, `rdkit>=2025`,
  `spglib>=2`, `igraph>=0.11`
- **Numerics & Array API**: `numpy>=2,<3`, `scipy>=1.10,<2`,
  `array-api-compat>=1.10`, `array-api-extra>=0.11`
- **Validation & serialization**: `pydantic>=2.10`, `numpydantic`,
  `annotated-types`, `pyarrow>=21`, `joblib`, `pyyaml>=6.0`, `omegaconf>=2.1`,
  `tomli-w`, `typing-extensions`

## Optional Extras

Install only the extensions your workflow needs:

| Extra | Install Command | Packages | Purpose |
| --- | --- | --- | --- |
| `arrayff` | `pip install "graphatoms[arrayff]"` | `arrayff>=0.4.0` | Preferred mixed-PBC MIC neighbors & distributed parallel backends (`ray`, `dask`, `dask-mpi`, `mpi`) |
| `hdf5` | `pip install "graphatoms[hdf5]"` | `h5py>=3.16` | `AseH5DB` / `get_db(format="hdf5")` |
| `hydra` | `pip install "graphatoms[hydra]"` | `hydra-core>=1.1` | `bond_list(..., method="pymatgen")` strategy instantiation |
| `rustworkx` | `pip install "graphatoms[rustworkx]"` | `rustworkx>=0.15` | Rust VF2 subgraph isomorphism backend |
| `networkx` | `pip install "graphatoms[networkx]"` | `networkx>=3` | Pure-Python VF2 reference backend |
| `nauty` | `pip install "graphatoms[nauty]"` | `pynauty>=2.8` | Exact canonical labelling via nauty/Traces (Linux x86_64 wheel on PyPI) |
| `acat` | `pip install "graphatoms[acat]"` | `acat>=2.0` | Legacy `find_sites_acat` wrapper (deprecated in favour of `adsorption.geometry`) |
| `snappy` | `pip install "graphatoms[snappy]"` | `python-snappy>=0.7.3` | Faster binary compression in `bytestool` |
| `all` | `pip install "graphatoms[all]"` | All scientific extras above | Full feature set (excludes `docs`) |
| `docs` | `pip install "graphatoms[docs]"` | `mkdocs`, `mkdocs-material`, `mkdocs-static-i18n`, `mkdocstrings[python]` | Bilingual documentation build toolchain |

!!! note "Clean error messages for missing extras"
    Importing `graphatoms` never requires optional extras. Calling an optional
    feature without its extra installed raises an `ImportError` naming the exact
    `pip install "graphatoms[<extra>]"` command.

## Controlling Optional `ArrayFF` Delegation

When `arrayff>=0.4.0` is present in the Python environment, `graphatoms`
automatically prefers `arrayff.neighbors` and `arrayff.parallel`. If `arrayff`
is absent or older than `0.4.0`, `graphatoms` silently uses its built-in
implementations with identical numerical and structural results.

You can inspect or override the active backend at runtime via
`GRAPHATOMS_USE_ARRAYFF`:

```bash
# Default ("auto"): prefer arrayff>=0.4.0 if installed, else built-in
export GRAPHATOMS_USE_ARRAYFF=auto

# Force built-in MIC & local parallel even when arrayff is installed
export GRAPHATOMS_USE_ARRAYFF=0

# Fail fast with ImportError if compatible arrayff>=0.4.0 is unavailable
export GRAPHATOMS_USE_ARRAYFF=require
```

```python
from graphatoms.utils._arrayff import (
    active_neighbors_backend,
    active_parallel_backend,
)

print(active_neighbors_backend(), active_parallel_backend())
```
