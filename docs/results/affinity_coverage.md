# Can a complete affinity panel be assembled from reachable sources?

8 catalog drugs x 19 receptors = **152 cells**.

| source | cells covered | share |
|---|---:|---:|
| ChEMBL, exact pKi | 39 | 26% |
| ChEMBL, only censored records (recoverable by changing the fetcher) | 1 | 1% |
| ChEMBL, no records at all | 83 | 55% |
| **this repository today** (ChEMBL + PDSP merged) | **72** | **47%** |

By receptor kind, cells with an exact ChEMBL pKi:

| kind | cells | with exact pKi |
|---|---:|---:|
| complex | 24 | 2 (8%) |
| simple | 120 | 37 (31%) |
| sparse | 8 | 0 (0%) |

## Reading

Recovering censored records would add **1 cell(s)**, so the fetcher's habit of dropping rows without a pchembl_value is not what makes the panel sparse. The binding constraint is that ChEMBL simply has no Ki/Kd/IC50 record for 55% of these drug-receptor pairs. Coverage is worst for multi-subunit targets, where the assay is filed against a complex rather than the configured accession, and for the vesicular transporter.

The merged ChEMBL + PDSP data this repository already uses beats ChEMBL alone, so the remaining gap cannot be closed by re-querying ChEMBL. Closing it needs a source that screened every drug against every receptor and reported non-binding explicitly — the PDSP Ki database proper, or a single-methodology panel such as the one Dukart et al. used. At the time of writing the PDSP server (kidbdev.med.unc.edu) does not respond from this environment.
