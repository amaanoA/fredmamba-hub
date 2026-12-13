# FReD-Mamba2+ Thesis Command Hub & Sprint Findings

Permanent GitHub Pages tracking workspace and sprint findings ledger for **FReD-Mamba2+** (*Small-Organ Abdominal CT Segmentation*, Master's Thesis, Zhejiang Normal University).

- **Live Command Hub (v1.5 Git-Tracked Edition):** [https://amaanoa.github.io/fredmamba-hub/](https://amaanoa.github.io/fredmamba-hub/)
- **Live JSON State Payload:** [`docs/hub_state.json`](docs/hub_state.json)
- **Sprint Findings & Pre-Registration Record:** [`findings/15_FM2PLUS_SPRINT_FINDINGS.md`](findings/15_FM2PLUS_SPRINT_FINDINGS.md)
- **Experiment Code Repository (Private):** [`amaanoA/fredmamba-thesis`](https://github.com/amaanoA/fredmamba-thesis)

## Architecture & Workflow

1. **`docs/index.html`** automatically fetches `./hub_state.json` on every page load (cache-busted) so refreshing `https://amaanoa.github.io/fredmamba-hub/` immediately reflects the latest committed sprint state, diagnostic verdicts, paper corpus audit (43/43 verified PDFs), and experiment PRs.
2. **Non-Negotiable Scientific Rules:**
   - The 12 Synapse test volumes (`TEST_IDS`) are strictly **SEALED** until final thesis freeze.
   - Every diagnostic study, 2-fold screen, and 6-fold claim is pre-registered in `prereg/*.md` before execution.
   - Every code change on `amaanoA/fredmamba-thesis` runs on a `gemini/<feature>` branch via Pull Request and is never merged without approval.
