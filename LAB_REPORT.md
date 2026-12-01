# Milestone 0 - Starter Audit

## Audit of the starter

| # | File or setting | Problem observed | Suggested fix |
|---:|---|---|---|
| 1 | `src/reproducibility.py` | Python, NumPy and PyTorch random seeds, worker seeds and the shuffle generator were not implemented; repeated runs could draw different values. | Implement seed setup for Python, NumPy, CPU/CUDA PyTorch and cuDNN, then use a seeded `torch.Generator` and worker seed function in `src/data.py`. |
| 2 | `src/validate_data.py` | The core data-quality gate was a `NotImplementedError`, so missing splits, extra/empty classes, wrong counts and unreadable images could reach preparation or training. | Check exact splits/classes/counts, fully call Pillow's `Image.load()`, reject empty classes and produce a deterministic JSON report. |
| 3 | `src/provenance.py` | Run provenance was not captured, so code revision, data identity, package versions, hardware and settings would not identify a training execution. | Capture Git and environment metadata, training-data identity, settings and the MLflow Run ID in `reports/run_manifest.json`. |
| 4 | `src/train.py` | Parameters, metrics, dataset input, artifacts and the final signed/logged model were TODOs; a local `models/model.pt` alone did not explain how or from which data it was produced. | Complete the MLflow logging in run order, including manifest creation before generated outputs, epoch metrics and a CPU model signature with metadata. |
| 5 | `params.yaml`, `selection.run_id` | The final selection authority is an external Run ID, but it starts empty and can point to a Run not matching the current data or image configuration unless validated. | Select and record a run only after validation comparison, and require the evaluator to check status, experiment, image size and data identity. |
| 6 | `src/evaluate.py` | Test evaluation must remain a separate, final branch and must not be used for model selection. The initial setup has no recorded selection; using test data during training or comparison would leak the test set. | Keep TRAIN validation-only, set `selection.run_id` only after validation selection, and evaluate once with `EVALUATE`. |
| 7 | `.gitignore` | Local environments, raw/processed data, MLflow state and model artifacts are ignored without necessarily recording their corresponding Git/DVC pointers or MLflow server state. | Keep `.venv/`, MLflow local state and raw images untracked, track `data/raw.dvc`, DVC outputs and small Git-tracked reports/configuration deliberately. |
| 8 | `pyproject.toml` / `uv.lock` | Dependency ranges alone do not freeze an environment; package resolution could change unless the project is synchronized through the lock. | Use `uv.lock` with `uv sync --locked` and `uv run --locked` for setup and every lab command. |
| 9 | `src/data.py` | Worker and shuffle reproducibility depend on implementations in `src/reproducibility.py`; augmentation and normalization are also run-time behavior that must be preserved exactly. | Verify seeded loader behavior and preserve the base RGB resize/normalization contract used by preparation and evaluation. |
| 10 | `data/processed/` and `reports/` pipeline boundaries | Generated images, manifests, checkpoints and reports need different storage rules; caching every report would make code-only changes less usable. | Track prepared data/checkpoints in DVC cache, and use `cache: false` for small Git-visible report files. |

## Engineering checkpoint 1

A working `models/model.pt` is insufficient evidence of reproducibility because a weight file does not record the source code revision, dependency versions, raw/prepared data identity, split boundaries, random seed, augmentation, hyperparameters, training order, hardware or MLflow Run. It can be loaded and produce outputs while remaining impossible to reconstruct or compare with the original experiment. Reproducible evidence requires those inputs and configuration to be reconstructible from Git, DVC and MLflow.

## Initial repository observations

```text
$ git branch --show-current
main

$ git remote -v
origin  https://github.com/amine-ba26/AI53_pahse1_Lab.git (fetch)
origin  https://github.com/amine-ba26/AI53_pahse1_Lab.git (push)

$ git status --short
?? LAB_REPORT.md
?? src/provenance.py
?? src/reproducibility.py
?? src/train.py
?? src/validate_data.py
```

# Milestone 1 - Make training repeatable

## Environment roles

- `pyproject.toml` declares the project's direct dependencies, supported Python range and dependency groups. It describes what the project needs, but it is not itself the exact resolved environment.
- `uv.lock` records the resolved package versions and sources so the same dependencies can be restored consistently. The lab uses `uv run --locked` and `uv sync --locked` to prevent lockfile drift and to use the CPU PyTorch sources.
- `.venv/` is the local project environment selected by Python and Pylance. It is ignored by Git because virtual-environment files are machine-specific and can be reconstructed from `uv.lock`.

## Reproducibility implementation

`src/reproducibility.py` now:

1. Seeds Python's `random` module.
2. Seeds NumPy with a value in NumPy's supported range.
3. Seeds PyTorch CPU generation.
4. Seeds all CUDA devices and enables cuDNN deterministic mode with benchmarking disabled when CUDA is available.
5. Seeds DataLoader workers from PyTorch's worker seed.
6. Creates a separately seeded `torch.Generator` for repeatable DataLoader shuffling.

`src/data.py` uses that generator for `train_loader` shuffling and passes `seed_worker` as the worker initialization function.

## Milestone 1 verification

```text
$ uv run --locked pytest -q tests/test_reproducibility.py
...                                                                      [100%]
3 passed
```

## Engineering checkpoint 2

`random_state=42` does not guarantee bit-for-bit identical results on every CPU, GPU or software stack. A seed makes random draws repeatable within a compatible environment, but different hardware libraries, GPU kernels, PyTorch/CUDA builds, floating-point behavior, thread scheduling and package versions can change numerical results. CUDA has additional nondeterministic kernels and therefore requires deterministic settings or, for strict guarantees, an explicitly controlled environment and hardware-compatible implementation. The seed should be treated as controlled experiment input, not proof of cross-platform bitwise identity.

# Milestone 2 - Extract and track the images

## Dataset verification

The included offline archives were extracted and verified without downloading:

```text
$ uv run --locked python scripts/download_dataset.py --archive-dir dataset-archives
train.zip: SHA-256 OK
validation.zip: SHA-256 OK
test.zip: SHA-256 OK
train     : 1034 images OK
validation:  133 images OK
test:       128 images OK
Dataset ready in data/raw/.

$ uv run --locked python scripts/check_dataset.py
[train]
  angular_leaf_spot     345
  bean_rust             348
  healthy               341
  TOTAL                1034 (expected 1034)

[validation]
  angular_leaf_spot      44
  bean_rust              45
  healthy                44
  TOTAL                 133 (expected 133)

[test]
  angular_leaf_spot      43
  bean_rust              43
  healthy                42
  TOTAL                 128 (expected 128)
```

The DVC pointer is `data/raw.dvc`. The raw image directory remains ignored by Git and is tracked by DVC.

## Engineering checkpoint 3

- The Git remote stores source code, configuration, the DVC pointer files and commit history; it does not store the DVC-managed image bytes.
- The DVC remote stores the content-addressed raw/processed/generated data objects that DVC manages.
- `git push` does not transfer DVC-managed raw images; `dvc push data/raw.dvc` transfers them to the configured DVC remote.

# Milestone 3 - Implement a Core data-quality gate

## Validator checks

`src/validate_data.py` validates that:

1. `train`, `validation` and `test` exist under `data/raw`.
2. Every split contains exactly `angular_leaf_spot`, `bean_rust` and `healthy`.
3. Split totals match 1,034 train, 133 validation and 128 test images.
4. Every supported image can be opened and fully decoded with Pillow's `load()`.
5. No class or split is empty.
6. The returned and written report is deterministic and contains no timestamps.

Structural and corrupt-image failures raise `RuntimeError`, `FileNotFoundError`, `OSError` or Pillow image exceptions, allowing DVC to stop before preparation.

## Milestone 3 verification

```text
$ uv run --locked pytest -q tests/test_data_validation.py tests/test_validation_contract.py
.......                                                                      [100%]
7 passed

$ uv run --locked python -m src.validate_data
status: PASS
total_images: 1295
train: 1034
validation: 133
test: 128
```

# Milestone 4 - Design the DVC pipeline

## Stage dependencies and outputs

The pipeline has four stages:

- `validate` reads `data/raw`, the validator and the Python environment, and writes `reports/data_quality.json`.
- `prepare` reads `data/raw`, the quality report and `data.image_size`. It writes prepared train, validation and test images, manifests and `reports/data_summary.json`.
- `train` reads prepared data and the training code, and uses individual training, augmentation, compute and tracking settings. It writes the local checkpoint, training reports and MLflow run artifacts/provenance.
- `evaluate` is independent of `train` in the DVC graph. It reads prepared test data, final-test code, and `selection.run_id` plus the image/evaluation settings. It loads the selected MLflow Run and writes test metrics and the confusion matrix.

Small report files use `cache: false` so they remain normal Git-visible files. Prepared images/manifests and `models/model.pt` use DVC cache. `reports/test_metrics.json` is a DVC metric and is uncached, while `reports/test_confusion_matrix.png` is an uncached report artifact.

# Milestone 5 - Record what each MLflow Run used

## Provenance manifest

`src/provenance.py` builds `reports/run_manifest.json` at the start of a training Run. It records:

- Git commit SHA and whether the working tree is dirty.
- The SHA-256 identity of the prepared train and validation manifests.
- Python, PyTorch, torchvision, DVC and MLflow versions.
- OS/platform and the CUDA runtime when available.
- Compute device, random seed, image size, training settings and augmentation settings.
- The MLflow Run ID.

The manifest is written before model, summary or chart outputs are created, and is both a local report and an MLflow artifact.

## MLflow Run logging

`src/train.py` logs the required Run parameters, registers `data/processed/manifests/train.csv` as the `bean-training` Dataset input with `label` as the target, logs four validation/training metrics at every epoch, logs `training_seconds`, and artifacts. The final model is moved to CPU in evaluation mode, exported with `serialization_format="pickle"` and `code_paths=["src"]`, and logged as `bean-cnn` with a signature, input example and `class_names`/`image_size` metadata.

## Milestone 5 verification

```text
$ uv run --locked pytest -q
...................                                                   [100%]
19 passed
```

## Engineering checkpoint 4

- Git records the saved source code, configuration and commit history, together with the `data/raw.dvc` pointer and DVC/pipeline configuration.
- DVC records data and pipeline file identities and versions, including raw/prepared data objects and DVC-managed generated outputs.
- MLflow records each training Run's parameters, training Dataset input, epoch metrics, training time, artifacts and logged model/signature/metadata.

# Milestone 6 - Predict which stages need to run again

## Predicted recomputation

| Change | VALIDATE | PREPARE | TRAIN | EVALUATE |
|---|---|---|---|---|
| Change `train.learning_rate` | REUSED | REUSED | RERUN | NEEDS UPDATE |
| Change `data.image_size` | REUSED | RERUN | RERUN | NEEDS UPDATE |
| Edit `src/validate_data.py`; quality report stays the same | RERUN | REUSED | REUSED | NEEDS UPDATE |
| Edit only `README.md` | REUSED | REUSED | REUSED | NEEDS UPDATE |

## Engineering checkpoint 5

Changing `train.learning_rate` affects a declared TRAIN parameter, so TRAIN reruns. VALIDATE and PREPARE do not use that setting, so they remain reused. EVALUATE is a separate branch and the current test evidence would no longer match the same candidate/model context, so it needs update.

A comment-only edit to `src/validate_data.py` changes a VALIDATE dependency, so VALIDATE reruns. The quality report content remains identical, so PREPARE's report dependency and TRAIN inputs stay unchanged and are reused. EVALUATE remains separate and needs update because it is not being run by `dvc repro train`.

## Run A baseline

- MLflow Run ID: `cad5583a0786478998192c36d2847e02`
- Default learning rate: `0.001`
- Final validation accuracy: `0.6391`
- Final validation macro-F1: `0.6254`
- Training time: `127.6592 seconds`

The primary validation metric selected for controlled comparison is macro-F1. Macro-F1 is appropriate for this balanced three-class problem because it evaluates each class equally and penalizes poor per-class recall/precision even if overall accuracy looks reasonable. The tie-break rule is higher validation accuracy, then lower training time, then Run ID for a documented deterministic selection.

The lower learning rate is expected to produce smaller parameter updates and may make convergence slower or more stable. Its final four-epoch validation score might improve or worsen; this run is too short to assume that the smaller learning rate is generally better.

## DVC recomputation checks

```text
$ uv run --locked dvc repro train
'data/raw.dvc' didn't change, skipping
Stage 'validate' didn't change, skipping
Stage 'prepare' didn't change, skipping
Stage 'train' didn't change, skipping
Data and pipelines are up to date.
```

The unchanged rerun reused all three stages.

```text
$ uv run --locked dvc repro train
'data/raw.dvc' didn't change, skipping
Running stage 'validate':
> uv run --locked python -m src.validate_data
Stage 'prepare' didn't change, skipping
Stage 'train' didn't change, skipping
```

A comment-only validator edit reran VALIDATE and reused PREPARE and TRAIN because the report content stayed unchanged.

## Run B recomputation check

| Check | VALIDATE | PREPARE | TRAIN | EVALUATE |
|---|---|---|---|---|
| Lower `train.learning_rate` from `0.001` to `0.0003` | REUSED | REUSED | RERUN | NOT RUN |

Relevant DVC output:

```text
$ uv run --locked dvc repro train
'data/raw.dvc' didn't change, skipping
Stage 'validate' didn't change, skipping
Stage 'prepare' didn't change, skipping
Running stage 'train':
> uv run --locked python -m src.train
```

## Run B record

- MLflow Run ID: `52148c1585344051a01080026d469955`
- Controlled change: `train.learning_rate=0.0003`
- Final validation accuracy: `0.6165`
- Final validation macro-F1: `0.6091`
- Training time: `54.4972 seconds`

Compared with Run A, the lower learning rate missed the prediction: Run B reached lower accuracy and macro-F1. It also completed more quickly, but its smaller parameter updates appear to have underfit or not converged sufficiently within four epochs. The loss and validation scores improve throughout Run B, so a difference in the stopping point or a longer training run could explain part of the gap. The result does not establish that `0.0003` is worse generally.

# Milestone 7 - Compare three controlled runs

## Run C setup

Run A is the baseline: learning rate `0.001`, dropout `0.30`, batch size `32`, four epochs, seed `42`, image size `96`, and augmentation disabled.

For Run C, restore Run A's learning rate to `0.001` and change only dropout from `0.30` to `0.50`. The expected effect is stronger regularization, which may reduce overfitting but can also slow learning or underfit in a short four-epoch run. Compare final-epoch validation macro-F1 as the primary metric, with accuracy, validation loss and training time as context.

The Run C settings were committed as `0b3c4d7` before the recorded training run. DVC verified the configuration and the final run was logged as `5a028c4833c841479b53ea7a91506f48`. An earlier exploratory run used the same Run C settings; the table below uses the post-setup run as the official Run C.

The existing DVC lock already described the exploratory Run C, so `dvc repro --force train` was used after committing the setup to create the official post-commit Run C. DVC consequently reran VALIDATE and PREPARE as well; the quality and preparation outputs remained unchanged. A subsequent ordinary `dvc repro train` skipped all three stages. The Run C provenance manifest records `git.dirty: true` because outputs from the earlier exploratory run and final evaluation were pending when this official run started.

## Final-epoch comparison

| Run | Run ID | Learning rate | Dropout | Augmentation | Batch size | Seed | Val. accuracy | Val. macro-F1 | Val. loss | Training time |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| A (baseline) | `cad5583a0786478998192c36d2847e02` | 0.001 | 0.30 | off | 32 | 42 | 0.6391 | **0.6254** | 0.8328 | 127.66 s |
| B (lower LR) | `52148c1585344051a01080026d469955` | 0.0003 | 0.30 | off | 32 | 42 | 0.6165 | 0.6091 | 0.8927 | 54.50 s |
| C (higher dropout) | `5a028c4833c841479b53ea7a91506f48` | 0.001 | 0.50 | off | 32 | 42 | 0.6165 | 0.6068 | 0.8395 | 115.85 s |

The logged Run parameters confirm the intended controlled comparisons: B differs from A only in learning rate; C differs from A only in dropout. All three use the same prepared train/validation identity, image size, batch size, epoch count, random seed and augmentation setting.

Macro-F1 is the primary metric because it gives each of the three classes equal weight. B and C have the same overall accuracy (0.6165), but validation confusion counts differ: B's per-class recalls are 0.4318, 0.7111 and 0.7045; C's are 0.4091, 0.6667 and 0.7727 for angular leaf spot, bean rust and healthy respectively. Equal accuracy therefore does not mean the models make the same class-specific errors. Macro-F1 captures the balance across classes better than accuracy alone.

The epoch charts add context to the final score. Training and validation losses decrease throughout all three runs. B's validation accuracy and macro-F1 improve each epoch, consistent with slower progress under the lower learning rate. C reaches its best validation accuracy (0.6541) and macro-F1 (0.6511) at epoch 3, then both fall at epoch 4 even as validation loss continues to decrease. The project logs the final epoch model, so this is a limitation of the current selection procedure. The choice below follows the predeclared rule and compares final-epoch macro-F1, rather than choosing a favorable epoch after inspecting results.

# Milestone 8 - Select and test one model

## Selected model

Select Run A, `cad5583a0786478998192c36d2847e02`. Its final-epoch validation macro-F1 is 0.6254, the highest of the three controlled runs; it also has the highest final-epoch validation accuracy at 0.6391. The tie-break rule was not needed. The limitation is that this comparison uses one seed, four epochs and a 133-image validation set, so it does not establish performance across seeds or datasets.

The selection is recorded in `params.yaml`. The previously generated final test outputs identify this same Run A and match the prepared train/validation data identity; they are retained as the final evaluation evidence rather than used to select the model.

## Final test evidence

- Selected Run ID: `cad5583a0786478998192c36d2847e02`
- Test accuracy: `0.6484`
- Test macro-F1: `0.6445`
- Training/validation data identity: `8fa943ff6c17a3c874d2b152e9d7980602a5cd50c0d8156625bd00590a3d8c6c`
- Test recalls: angular leaf spot `0.53`, bean rust `0.60`, healthy `0.81`.
- Confusion counts, rows = true class and columns = predicted class in the order angular leaf spot, bean rust, healthy: `[[23, 10, 10], [7, 26, 10], [2, 6, 34]]`.

After committing the selection, `dvc repro evaluate` reported that EVALUATE was unchanged and skipped. The existing outputs were already generated for Run A and their saved Run ID and data identity match the selection. They were kept as final test evidence; the test set was not used for model selection.

## Final checks

```text
$ uv run --locked pytest -q
19 passed

$ uv run --locked dvc status
Data and pipelines are up to date.

$ uv run --locked dvc metrics show
reports/test_metrics.json
  selected_run_id: cad5583a0786478998192c36d2847e02
  test_accuracy: 0.64844
  test_macro_f1: 0.64448
```
