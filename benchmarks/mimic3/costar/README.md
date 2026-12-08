# COSTAR on MIMIC-III

This benchmark compares random encoder initialization with COSTAR pretraining on
the five published MIMIC-III synthetic cohorts for seeds 17, 43, 44, 91, and 95.
Both arms use all source-training labels and the same 10% target-training subset.

## Reported counterfactual RMSE

| Target-domain evaluation | Without SSL | With SSL pretraining | Relative RMSE change |
|---|---:|---:|---:|
| Zero-shot | 0.52925 ± 0.08948 | 0.52479 ± 0.09116 | −0.842% |
| After target fine-tuning | 0.52540 ± 0.09206 | 0.52423 ± 0.08975 | −0.223% |

Each cell reports the mean and sample standard deviation across the five seeds.
For each run, the metric averages the first six horizon RMSEs in standardized
outcome units. Each horizon uses
`sqrt((SSE_y1 + SSE_y2) / valid_origin_count)`. Horizon 1 uses the one-step
intervention cases, and horizons 2–11 use the sequential cases. Evaluation
saves the per-outcome squared-error totals and valid-origin counts for all
eleven horizons.

The populations were previously examined and can share underlying clinical
patients across simulation seeds. The table describes these five paired runs.

## Prepare, train, and evaluate

Install the repository with `python -m pip install -e .`. The preparation
command accepts the published archive or an extracted directory that preserves
its layout. Allow about 40 GB of temporary disk space to decode the largest
cohort, plus space for the exported arrays.
[Download the pre-generated cohorts](https://zenodo.org/record/8412226/files/all_needed_data.tar.gz).

```bash
python -m benchmarks.mimic3.costar.prepare \
  --archive /path/to/all_needed_data.tar.gz --output /path/to/prepared
python -m benchmarks.mimic3.costar.train \
  --data-catalog /path/to/prepared/catalog.json --run-dir /path/to/run --device cuda
python -m benchmarks.mimic3.costar.evaluate evaluate \
  --data-catalog /path/to/prepared/catalog.json --run-dir /path/to/run --device cuda
python -m benchmarks.mimic3.costar.evaluate summarize \
  --evaluation /path/to/run/evaluation/evaluation.json
```

The benchmark defaults to a single device and float32. The table gives the
batch and chunk sizes used for the reported runs.

| Stage | Batch or chunk size |
|---|---:|
| SSL training | 64 patients |
| Source and target supervised training | 32 patients |
| Validation and counterfactual history encoding | 128 patients |
| Counterfactual scoring | 1,024 intervention cases |

Training retains incomplete batches. All training stages used Adam with
learning rate 0.001, zero weight decay, and patience 20. SSL allowed 200 epochs
and transferred the LAST online encoder. Supervised source and target stages
allowed 100 epochs each and selected the complete encoder and prediction head
using factual validation. The target fine-tuning stage started from that
arm's selected source model.

The reported run reused completed SSL checkpoints for seeds 17, 43, and 44 and
trained SSL for seeds 91 and 95. The training command runs all five seeds and
can resume an interrupted run with the same output directory and arguments.
Evaluation scores the source and target checkpoints for each arm using the
same data catalog as training.

The training recipe uses cached clinical inputs at `X_(j+1)`, previous treatments `A_(j-1)`,
and observed outcomes `Y_j`. It pools the three feature groups equally,
scales InfoNCE by `2 * temperature`, and updates the EMA teacher during
training and validation forwards.
[COSTAR reference implementation](https://github.com/google-research/google-research/tree/master/COSTAR).
