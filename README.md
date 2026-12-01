# Cost-Aware LLM Routing

The ORBIT routing leaderboard compares methods across **MCR**, **ICR** and **ACR**, with interactive **Cost** and **Energy / Carbon** targets.

**[Open the leaderboard](https://lamda-model-reuse.github.io/Cost-Aware-LLM-Routing/)**

The standalone English homepage lives in [`docs/`](docs/). It includes the olive-and-gold interface, orbital opening animation, sortable rankings, scenario-specific formulas, and continuously scrolling benchmark and method references. The scientific results are preserved from the existing Qwen3-Embedding-0.6B evaluation.

## Preview

```bash
python3 -m http.server 8000 --directory docs
```

Open `http://localhost:8000/`. No package installation or build is required.

## Publish and maintain

The [GitHub Pages workflow](.github/workflows/pages.yml) automatically publishes `docs/` when it changes on `main`. See [deployment instructions and data provenance](GITHUB_PAGES.md).

Benchmark and method cards link to their original papers or implementations. The evaluation code is maintained in [LAMDA-Model-Reuse/ORBIT](https://github.com/LAMDA-Model-Reuse/ORBIT).

To contribute a benchmark or router, contact [laign@lamda.nju.edu.cn](mailto:laign@lamda.nju.edu.cn) or [biangl@lamda.nju.edu.cn](mailto:biangl@lamda.nju.edu.cn).
