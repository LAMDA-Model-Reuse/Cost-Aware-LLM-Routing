# Routing leaderboard

The English ORBIT leaderboard is a standalone static website in `docs/`. It has no build step, backend, login, runtime package dependencies, or CDN assets. Its JavaScript, data, SVG animation, and licensed fonts are served together.

## Publish

1. Add `docs/` and `.github/workflows/pages.yml` to the default branch of `LAMDA-Model-Reuse/Cost-Aware-LLM-Routing`.
2. In the repository's **Settings → Pages → Build and deployment**, select **GitHub Actions** as the source.
3. Run **Actions → Deploy leaderboard to GitHub Pages → Run workflow** on `main`. Later changes to `docs/` on `main` deploy automatically.
4. After the deployment succeeds, use its reported `github-pages` environment URL. Without a custom domain, the expected address is `https://lamda-model-reuse.github.io/Cost-Aware-LLM-Routing/`.

Repository permissions and the organization’s GitHub plan must support Pages. A repository administrator must enable Pages; the workflow's standard `GITHUB_TOKEN` handles subsequent deployments. No personal access token or ChatGPT identity is embedded in the website. For deployment requirements, see [GitHub's Pages workflow documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).

## Preview and edit

From the repository root:

```bash
python3 -m http.server 8000 --directory docs
```

Open `http://localhost:8000/`. All asset and internal navigation paths are relative, so the same files work at the repository's GitHub Pages subpath. The homepage keeps a clean URL: scenario changes, sliders and sorting stay in page memory and do not add query parameters. Older parameterized links restore their selection once, then remove the query string while preserving any section anchor.

| File | Purpose |
| --- | --- |
| `docs/index.html` | Layout, resource links, community contacts and intro markup |
| `docs/styles.css` | Olive-and-gold theme and responsive layout |
| `docs/app.js` | Scenario/target controls, ranking, units and clean homepage URLs |
| `docs/data.js` | Exported results and study provenance |
| `docs/metrics.js` | Scenario-specific mathematical formulas |
| `docs/resources.js` | Automatic benchmark/method scrolling at 39 CSS pixels per second |
| `docs/entrance.js` | Orbit, convergence and header-logo opening animation |
| `docs/fonts/` | Local EB Garamond and Pagella Math fonts and their licenses |

The page preserves MCR, ICR and ACR (data keys P, B and G), Cost and Energy / Carbon targets, parameter sliders, sortable tables, mathematical formulas, continuous resource strips and the skippable opening animation. Reduced-motion preferences bypass the intro and automatic scrolling. The three scenario-specific explanatory sentences beneath the table have been removed; Energy / Carbon retains its energy-estimation and carbon-intensity attribution.

## Data provenance

The migration copies the existing `data.js` without regenerating or modifying the results. Both studies use Qwen3-Embedding-0.6B, eight routing methods and seeds 42–46. Values are equal-weight means and sample SD across those seeds. An undefined run keeps the aggregate undefined rather than silently dropping the run.

- Cost: 12 candidate models and 7,468 test requests; 150 preference points and 97 exactly shared budget points.
- Energy / Carbon: a separate 16-candidate, 1,759-request study; 150 preference points and 86 exactly shared budget points.
- Carbon: the same energy-routing decisions converted at 400 gCO₂e/kWh, equivalent to joules divided by 9,000.

The separate cost and energy studies are not combined as outcomes of the same routing decisions. Physical-unit conversions, full-range PIR, feasible-query metrics and undefined GOG values retain their original calculation rules. Study metadata and source hashes remain in `data.js`.

The original evaluation/export code belongs to [LAMDA-Model-Reuse/ORBIT](https://github.com/LAMDA-Model-Reuse/ORBIT). Resource cards retain the original papers and implementation links; only the page's main GitHub navigation link points to this new repository.
