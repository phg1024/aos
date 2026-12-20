# Live check of the openai driver: GPT-6 Luna through OpenRouter

- Model: `openai/gpt-6-luna`, reached through OpenRouter's Responses endpoint, not OpenAI directly
  (profile `luna-openrouter` in `scripts/models.json`).
- Build: aos `ab9cdee` (each trial's `rev`).
- Run date: 2026-12-20.
- Workflow and rules: those of the Chapter 9 comparison (`bench/inference/compare/run.sh luna SET TRIAL`):
  `workflows/live-reviewed-merge.json`, a 250,000-token budget, a strict 15-minute time budget and
  review_partner's verdict required.
- Trials: 6 (the good and contradictory input sets, three each). 4 passed: good 1 of 3, contradictory 3 of 3.
- Spend: $0.0238 in all, $0.0234 for the trials and $0.0004 for a five-call smoke before them. These are
  OpenRouter's own charges, each response's `usage.cost`, which the call ledger records as `cost_usd`.

This is a separate check of the new driver on one build. It is not a third arm of the November
comparison in `../compare.html`, which ran on an earlier build.

`compare.html` and `compare.json` are the analyzer's output (`bench/inference/compare`) over the six
trials. The trial records themselves (state directories, call ledgers, replies) are not in this
repository, and neither are the smoke's raw responses.
