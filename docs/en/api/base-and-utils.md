# Base Models & Utilities (`base` / `arrayapi` / `utils`)

## Frozen Pydantic Models & Serialization

::: graphatoms.base.model
    options:
      members:
        - OurBaseModel
        - OurFrozenModel

::: graphatoms.base.arrays
    options:
      members:
        - numpy_validator

::: graphatoms.base.serialize
    options:
      members:
        - PydanticConvertFactoryMixin
        - PydanticIoFactoryMixin

::: graphatoms.base.arrow_schema
    options:
      members:
        - SchemaCreationError
        - get_pyarrow_schema

## Array API Namespace

::: graphatoms.arrayapi
    options:
      members:
        - get_namespace

## Utilities (`bytestool`, `parser`, `rdutils`, `subgraph`)

::: graphatoms.utils.bytestool
    options:
      members:
        - compress
        - decompress
        - hash
        - hash_string
        - random_string
        - atomic_write
        - atomic_write_text

::: graphatoms.utils.parser
    options:
      members:
        - hydra_parse

::: graphatoms.utils.rdutils
    options:
      members:
        - get_sdf_str
        - get_xyz_str
        - get_rdmol
        - rdmol2smiles
        - smiles2rdmol
        - get_smiles
        - rdmol2ase
        - get_adjacency_by_rdkit
        - get_sasa_radii
        - get_atomic_sasa

::: graphatoms.utils.subgraph
    options:
      members:
        - maybe_num_nodes
        - index_to_mask
        - map_index
        - subgraph
