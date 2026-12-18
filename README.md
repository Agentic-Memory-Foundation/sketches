# Sketch Then Skill

Working paper from the [Agentic Memory Foundation](https://github.com/Agentic-Memory-Foundation).

**Paper:** [sketch-then-skill.pdf](sketch-then-skill.pdf) · [arxiv.zip](arxiv.zip) · ACM `sigconf` `nonacm` · December 2026

**Authors:** Parag Paul (RigAi / Agentic Memory Foundation), Saurabh Sarkar (Chicory AI / Agentic Memory Foundation)

## Claim in one line

Count-min frequency plus HyperLogLog context diversity, in a few hundred kilobytes, recovers the store-everything skill library from a million agent trajectories and rejects frequent-but-narrow traps that a count-only rule promotes in full; a vector FIFO of similar size never names a skill.

## Headline numbers

Planted stream of 1,000,000 trajectories: 20 transferable gold skills (28% of the stream, many contexts), 20 traps (36% of the stream, two contexts each), 1,500 noise motifs. Promote the top-20 motifs with at least 50 distinct contexts.

| Memory | MB | F1 vs oracle | Traps promoted | Gold-query hit |
| --- | ---: | ---: | ---: | ---: |
| Store-all (raw log) | 24.00 | 1.00 | 0% | 100% |
| Count-only (exact, no diversity) | 24.00 | 0.00 | 100% | 0% |
| Sketch (medium, HLL gate) | 0.32 | 1.00 | 0% | 100% |
| Sketch (tiny) | 0.03 | 0.95 | 0% | 95.3% |
| Window 80k (exact sets) | 2.75 | 1.00 | 0% | 100% |
| Vector FIFO 8,192 | 1.08 | — | — | 33.0% |
| Vector FIFO 32,768 | 4.33 | — | — | 38.8% |

The medium sketch is 75× smaller than the raw log. Removing the HyperLogLog gate from that sketch restores a 100% trap rate. Every number is a macro from `experiments/run_experiments.py`.

## Repo layout

| Path | Role |
| --- | --- |
| [`paper.tex`](paper.tex) | ACM `sigconf` source |
| [`sketch-then-skill.pdf`](sketch-then-skill.pdf) | Compiled PDF (after `make paper`) |
| [`arxiv.zip`](arxiv.zip) | arXiv source bundle (after `make arxiv`) |
| [`references.bib`](references.bib) | Bibliography |
| [`experiments/sketches.py`](experiments/sketches.py) | HyperLogLog, count-min, sketch stack |
| [`experiments/run_experiments.py`](experiments/run_experiments.py) | Planted stream, baselines, figures, macros |
| [`generated/`](generated/) | `stats.tex` and tables |
| [`figures/`](figures/) | PDF/PNG figures |

## Reproduce

```bash
python3 experiments/run_experiments.py
make paper    # PDF
make arxiv    # arxiv.zip (also rebuilds the PDF)
```

`numpy` and `matplotlib` only. No LLM calls, no paid APIs.

## arXiv

Primary category `cs.LG`, cross-list `cs.AI`, `cs.DS`.

Questions: [parag@rigai.co](mailto:parag@rigai.co), [sarkar@chicory.ai](mailto:sarkar@chicory.ai)
