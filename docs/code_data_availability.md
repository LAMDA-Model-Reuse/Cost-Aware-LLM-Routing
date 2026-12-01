# Code, data and release preparation

This is a repository preparation record, not a statement that a paper archive has already been published.

The evaluation code is organized as the `orbit-routing-eval` package in [LAMDA-Model-Reuse/Cost-Aware-LLM-Routing](https://github.com/LAMDA-Model-Reuse/Cost-Aware-LLM-Routing), alongside the [interactive leaderboard](https://lamda-model-reuse.github.io/Cost-Aware-LLM-Routing/). Cite the exact reviewed commit or release and the software citation in `CITATION.cff`. No archival DOI is currently assigned in this repository.

Four current paper study archives cover all-MiniLM-L6-v2 and Qwen3-Embedding-0.6B and retain ordered train/validation/test identities, benchmark outcomes, physical cost provenance, and all eight predictors' raw quality/cost outputs for seeds 42–46. `results/catalog.json` lists the local artifacts. Reproduction reads these saved predictions and does not require model API calls, changing provider prices, encoder downloads, or retraining. Source-data exports retain individual seed values and mean/sample SD; each rendered figure has an accompanying CSV and Excel workbook.

The benchmark originates from [LLMRouterBench](https://huggingface.co/datasets/NPULH/LLMRouterBench). Its [license](https://huggingface.co/datasets/NPULH/LLMRouterBench/blob/main/LICENSE) covers original contributions and explicitly preserves the terms of incorporated third-party material. Code release, numerical prediction archives, raw prompt/response redistribution, and encoder/checkpoint redistribution should therefore be described separately in a manuscript data-availability statement.

Energy and electricity-carbon experiments use completion-token counts and the model mappings and coefficients in `configs/model_pools/llmrouterbench_energy/`. Model, workload, GPU configuration and source revisions are retained. A uniform carbon intensity rescales energy and does not represent region- or time-varying electricity emissions. Coefficient proxies and mixed measurement workloads remain documented limitations. The inspected ML.ENERGY v3 leaderboard snapshot did not establish a specific data license; the local [third-party inventory](third_party_provenance.json) records that unresolved public-redistribution detail without substituting the license of a different repository.

Before a manuscript is submitted, replace this draft with the actual reviewed code release and deposited data locations. Keep the hashes of the frozen predictions and source data in the deposit, identify any access restrictions precisely, and add a DOI only after it is issued. The current task prepares and verifies local artifacts; it does not publish data or contact upstream authors.

The source-data export convention follows the [NMI formatting guidance](https://www.nature.com/natmachintell/submission-guidelines/aip-and-formatting): a separate Excel workbook for each relevant figure, paired here with CSV and a figure manifest. [Artifact locations and workbook contents](../results/README.md#figure-source-data) are documented together. Assign final manuscript figure numbers when the paper layout is frozen. This repository does not claim that its development artifacts constitute a completed submission.

## Verification and packaging

The experiment scope is frozen to two encoders, two model pools and five seeds.
The [test map](../tests/README.md) describes algorithm and interface checks;
real-data evidence is retained in `results/frozen/validation_union_v2/`.
`experiments/verify_acceptance.py` checks saved artifacts and summaries,
`verify_retraining.py` compares retrained predictions, and
`verify_paper_reference.py` compares numerical results with the approved report.
`experiments/prepare_release.py` packages audited source, the wheel, data, results
and validation evidence after these checks pass. It does not publish them.

The final manuscript must supply its notation and figure numbering. Tests cannot
certify consistency with a manuscript that has not been supplied, or establish
universal superiority of a metric. Before deposition, supply the reviewed release
or commit, actual archive locations, final author metadata and assigned DOI.

Submission references recorded on 2026-11-30:

- [NMI submission guidelines](https://www.nature.com/natmachintell/submission-guidelines) distinguish initial submission from acceptance-stage formatting.
- [Nature Portfolio reporting standards](https://www.nature.com/nature-portfolio/editorial-policies/reporting-standards) cover data/code availability and reviewer access.
- [Machine Learning Checklist v1.1](https://www.nature.com/documents/machine-learning-checklist.pdf) covers data splits, preprocessing, training, evaluation and computational resources. Code Ocean is an availability option, not a prescribed repository layout.
