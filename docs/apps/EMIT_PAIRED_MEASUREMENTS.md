# Paired emittance measurements

The optional `paired_study` package imports no Qt, EPICS or optimizer. Run from the
repository root. Give the audit command one original file, not a directory of runs.

```sh
python scripts/audit_emit_paired.py /path/to/multipoint_experiment.json
python scripts/audit_emit_paired.py /path/to/optimization.json
python -m unittest tests.test_emit_paired_study
```

The audit is read-only. It reports initialization separately from adaptive search,
includes both in the search fraction, and omits baseline and verification windows
from that denominator. With no valid charge windows the fraction is null. The two
ICTs can be read at different times. Ordinal matching never establishes pulse identity.

A window contains three samples per monitor in nC and three horizontal widths in
mm. Each ICT mean must reach its own pC limit. Image validity is reported separately.
A complete scan has 21 distinct windows at a single tuning current, in the frozen
K1 order. Sort each set of 63 readings, discard six from each tail and compare the
51-sample mean with the same threshold. The kept indices are zero based, in the
flattened acquisition order. Each baseline and verification scan is scored independently.

The historical adapter supports fixed-grid horizontal Multipoint-BAX records and
full-scan consBO archives with ICT01 and ICT02 in that order. The latter group the
two charge streams into consecutive triples and reject ambiguous counts. A sibling
`multipoint_framework.json` supplies the transfer rows for independent per-frame and
mean-width fits. Without rows, `archive_only` identifies a stored fit, never an
independent reconstruction. Missing frame IDs and source clocks remain unknown.
Check timing flags separately from the original charge scores. Incomplete or
inconsistent scans raise an error instead of being silently padded.

New studies use one append-only event journal per attempt. The caller allocates a
fresh directory, records the request before calling the injected acquisition adapter,
and records either its returned window or the failure. The final checksum covers the
ordered events including references to frame bytes. Replay rejects mismatched IDs,
missing artifacts, unsealed runs and content changes. An interrupted journal remains
available for inspection and must never be resumed by invoking the audit command.
