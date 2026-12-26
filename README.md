# Adaptive Label Optimizer: an audit with negative results

Code, results, and report for *When Does Adaptive Aggregation Help Weak Supervision? An Audit with Negative Results* ([PDF](paper/empirical_report.pdf) | [LaTeX](paper/empirical_report.tex)).

**Author:** Ra Lan Do Tu Trinh, Faculty of Mathematics and Computer Science, University of Science, Vietnam National University, Ho Chi Minh City, Vietnam (`ralandotutrinh@gmail.com`).

## Main findings

- The reported SemEval gap between Snorkel LabelModel and Majority Vote mostly closes with 500 training epochs (`LM500`: `0.708 ± 0.002` vs. `MV`: `0.714`), although more epochs hurt on TREC (`0.461` to `0.357`).
- After implementation fixes (routing fitted on training matrices only), the adaptive router scores below the plain 500-epoch LabelModel in Macro-F1 on all six datasets. Without pruning, the results are mixed.
- When auto-accepting labels at 5% per-class risk, no rule wins everywhere. On AG News, requiring agreement between labeling functions and an independent sentence encoder certifies 21.8% of test rows against 6.1% for the best confidence-only rule. On four datasets, no rule certifies anything.

## Layout

| Path | Contents |
|---|---|
| `src/` | Profiler, router, calibrator, triage |
| `experiments/` | Run A (`run_a.py`, `run_wrench.py`) and Run B (`run_b.py`, `summarize_run_b.py`) |
| `results/` | Raw CSV/JSON outputs and summaries |
| `data/classification/` | Six [WRENCH](https://github.com/JieyuZ2/wrench) datasets (SemEval, TREC, AG News, YouTube, SMS, ChemProt) |
| `paper/` | Report source (`empirical_report.tex`) and compiled PDF (`empirical_report.pdf`) |

## Reproduce

```bash
pip install -r requirements.txt torch transformers tokenizers safetensors pytest
python -m pytest src/test_stage3.py

# Run A: seeds 0, 1, 2, 3, 42
python -m experiments.run_a

# Run B: fetch the sentence-encoder weights outside the repository
mkdir -p ../models && (cd ../models && npm pack @lat.md/embed-minilm-fp16@0.1.1 && tar xzf *.tgz)
rm results/run_b/*.json   # existing results are otherwise skipped
python -m experiments.run_b
python experiments/summarize_run_b.py
```

Both runs are CPU-only. They overwrite files in `results/`, and library versions can shift the numbers slightly.

## Limitations

The second labeling source is a sentence encoder (`all-MiniLM-L6-v2`), not a generative language model. The span-masking CausalScore gate and the multi-SLM generator were not implemented or evaluated.

## Citation

```bibtex
@misc{ralan2026adaptiveaudit,
  title={When Does Adaptive Aggregation Help Weak Supervision? An Audit with Negative Results},
  author={Ra Lan Do Tu Trinh},
  year={2026},
  note={Faculty of Mathematics and Computer Science, University of Science, Vietnam National University, Ho Chi Minh City}
}
```

## AI assistance

Anthropic's Claude audited and modified the code, ran experiments, and helped draft the report.
