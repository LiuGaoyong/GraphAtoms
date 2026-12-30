# Core System & Matching (`graphatoms.system`)

## Structure & Energetics Mixins

::: graphatoms.system.atoms
    options:
      members:
        - Box
        - Matter
        - Energetics
        - Structure

## Bond Graph & Canonical Keys

::: graphatoms.system.bonds
    options:
      members:
        - BondGraph
        - chordless_cycles
        - match
        - deduplicate_match_sites
        - match_rows_to_sparse
        - count_match_sites
        - matchmode2nmatch

## `SysGraph`, `System`, `Cluster`, and `Gas`

::: graphatoms.system.graph
    options:
      members:
        - GasMixin
        - AtomTag
        - SysGraph

::: graphatoms.system.system
    options:
      members:
        - System
        - analysis_site

::: graphatoms.system.cluster
    options:
      members:
        - Cluster

::: graphatoms.system.gas
    options:
      members:
        - Gas

## Local Adsorption Keys & Motifs

::: graphatoms.system.local_key
    options:
      members:
        - LocalAdsorptionMotif
        - SubstrateReference
        - SubstrateReconstructionReport
        - detect_substrate_reconstruction
        - local_adsorption_key
        - local_adsorption_keys
        - rigid_substrate_bliss_key
        - marked_core_key

## Subgraph Isomorphism & ITLEE Matching

::: graphatoms.system.subiso
    options:
      members:
        - MatchSignature
        - SubgraphMatcher
        - CatalogMatcher
        - select_subgraph_algorithm
        - node_colors
        - available_backends
        - subgraph_isomorphisms

::: graphatoms.system.itlee_match
    options:
      members:
        - match_itlee
        - match_local_itlee
