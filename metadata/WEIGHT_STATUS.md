# Weight status

For reviewer-side inference, use only
[`../configs/release/catalog.yaml`](../configs/release/catalog.yaml).  It is
the authoritative mapping from each of the three density suites and three
optional NCI suites to its checkpoint and SHA-256.  `python
benchmark/release_cli.py list` prints the same map.

The physical model directories retain their original names because Surface ESP
and frozen evidence files reference them.  They are not separate configuration
choices.  The complete integrity ledger, including protected Extended Data
Table 4 checkpoints and compatibility artifacts, remains in
`metadata/checkpoint_manifest.json`.

Optional NCI always selects a full, direct-load checkpoint:

- r2SCAN-3c: `models/r2scan3c_charge3net_paper_archive/checkpoint.pt`;
- wB97X-D4: `models/wb97xd4_painn_color_archive/checkpoint.pt`;
- TIP3P/r2SCAN-3c: `models/tip3p_painn_color_archive/checkpoint.pt`.

Head-only files are retained only as historical integrity artifacts and are
not exposed by the release catalog.  All three active NCI checkpoints strictly
load with the deployment listed in the catalog; the r2SCAN-3c entry uses
ChargeE3Net and the other two use PaiNN.

The method-matched wB97X-D4 proatom table is
`models/shared/wb97xd4_element_physics_proatoms.json` (SHA-256
`04021ea6c855feb6babfd3db9320e2d6cabd4a53754411860bc65dea02122e98`).  It
must not be substituted for the r2SCAN-3c table.  Element routing and
pointwise safety are instead selected through the two policy files under
`configs/release/policies/`.
