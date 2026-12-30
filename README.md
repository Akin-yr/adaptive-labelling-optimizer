# Adaptive Label Optimizer: an audit with negative results

Code, results, and report for *When Does Adaptive Aggregation Help Weak Supervision? An Audit with Negative Results* ([PDF](paper/empirical_report.pdf) | [LaTeX](paper/empirical_report.tex)).

**Author:** Ra Lan Do Tu Trinh, Faculty of Mathematics and Computer Science, University of Science, Vietnam National University, Ho Chi Minh City, Vietnam (`ralandotutrinh@gmail.com`).

## Main findings

- The reported SemEval gap between Snorkel LabelModel and Majority Vote mostly closes with 500 training epochs (`LM500`: `0.708 ± 0.002` vs. `MV`: `0.714`), although more epochs hurt on TREC (`0.461` to `0.357`).
- After implementation fixes (routing fitted on training matrices only, corrected NMI for constant LF pairs), the adaptive router scores below the plain 500-epoch LabelModel in Macro-F1 on five of six datasets and above it on TREC, where it still trails Majority Vote. Without pruning, the results are mixed.
- When auto-accepting labels at 5% per-class risk, no rule wins everywhere. On AG News, requiring agreement between labeling functions and an independent sentence encoder certifies 21.8% of test rows against 6.1% for the best confidence-only rule **on the released split**. Over 100 random re-splits the medians are 9.3% and 5.8% (means 11.3% and 6.6%); only 10 of 100 splits reach 21.8%. On SMS, confidence alone does better than agreement. On the released split, four datasets certify nothing.
- The TREC test text in this repository starts with the gold fine-grained label. `experiments/common.py` strips it on load; the JSON files are left as released.

## Layout

| Path | Contents |
|---|---|
| `src/` | Profiler, router, calibrator, triage |
| `experiments/` | Run A (`run_a.py`), Run B (`run_b.py`, `summarize_run_b.py`), split sensitivity (`resplit.py`). `run_wrench.py`, `sim_baseline.py` and `stress_test.py` are earlier code not used for the report |
| `results/` | Raw CSV/JSON outputs and summaries, including `resplit/` and `resplit_summary.json` |
| `data/classification/` | Six [WRENCH](https://github.com/JieyuZ2/wrench) datasets (SemEval, TREC, AG News, YouTube, SMS, ChemProt) |
| `paper/` | Report source (`empirical_report.tex`) and compiled PDF (`empirical_report.pdf`) |

## Reproduce

```bash
pip install -r requirements.txt torch transformers tokenizers safetensors pytest
python -m pytest src/test_stage3.py

# Run A uses seeds 0, 1, 2, 3, 42
# Run B: fetch the sentence-encoder weights outside the repository
mkdir -p ../models && (cd ../models && npm pack @lat.md/embed-minilm-fp16@0.1.1 && tar xzf *.tgz)
rm -rf results/parts results/run_b/*.json results/resplit   # existing results are otherwise skipped
export MINILM_DIR=$PWD/../models/package/model
python -m experiments.run_a
python -m experiments.run_b
python experiments/summarize_run_b.py
python -m experiments.resplit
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

Anthropic's Claude audited and modified the code, wrote the class descriptions, ran experiments and drafted the report. In a later revision it also merged the TREC fix, reran Run A and Run B, checked the tables, ran a re-split check to confirm the reported figures, and updated the report and this README. The author takes full responsibility for verifying all code, results, citations, and final content.
