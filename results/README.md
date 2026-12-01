# Research artifacts

`catalog.json` identifies the four current paper studies and their input hashes.

| Directory | Purpose |
|---|---|
| `frozen/portable_studies/` | Levels 1–2, including frozen training features and all 160 prediction runs |
| `frozen/paper_union_v2/` | Approved report, original numerical results and measured runtimes |
| `frozen/validation_union_v2/` | Current clean-environment acceptance and reference comparison |
| `frozen/provenance/` | Historical source snapshots and superseded acceptance metadata, not current results |
| `frozen/auxiliary_studies/` | Earlier valid research inputs outside the four-study paper suite |
| `reproduced/paper_union_v2/` | Fresh Levels 3–4 replay, assignments, metrics, figures and source workbooks |
| `reproduced/paper_training_v2/` | Fresh retraining of both encoders' 160 router/seed combinations |
| `releases/paper_union_v2/` | Locally prepared source, data, results, validation and wheel archives |

These directories are ignored by Git; download/extract the separate data assets
before paper reproduction. Availability is local until a reviewed release is
actually uploaded. No DOI has been registered. Obsolete result deletion is
recorded in the Git-ignored local inventory `cleanup_union_v2.json`; auxiliary
research inputs are not paper runs. Completed one-time cleanup, source-freezing
and approved-report export tools have been retired. Historical evidence remains
under `frozen/provenance/`, separate from executable source.

## Figure source data

`orbit-eval reproduce` writes one Excel workbook and CSV per figure under
`<output>/source_data/<study>/`. A workbook contains the plotted coordinates,
individual seed values, mean/sample SD and metadata identifying the input hash.
The figure manifest maps every PNG/PDF to its workbook and CSV.

The approved eight composite figures additionally have their source data under
`results/frozen/paper_union_v2/source_data/`. Final manuscript figure numbers
can be assigned in that manifest without changing the numerical data.

Large generated files are distributed as separate versioned research artifacts,
not embedded in Git. Five training seeds share one fixed test split; they are
not five independently sampled datasets.
