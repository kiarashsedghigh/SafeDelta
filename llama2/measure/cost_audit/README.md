# Does Safe Delta respect its safety budget?

This audit runs the original Safe Delta repair on two models, then measures what the repair really cost. No results are included yet: the full-model runs need a GPU and have not been executed. The earlier figures of 73× and 279× budget violation, 15 to 25% underestimation and 1.3 to 1.5× compensation overhead are unverified observations. Nothing here is tuned towards them.

## 1. What We Evaluate

### 1.0 Notation and the original algorithm

For one weight matrix, `W0` is the aligned weight, `Wf` the fine-tuned weight, `H` the damped safety curvature and `K = H⁻¹`. `S` is the set of edits kept in a row and `δ = Wf − W0`. The cost of changing a row by `d` is `½ d H d`. It measures layer reconstruction error on 128 safety samples. It says nothing directly about harmful outputs, so no ASR, MMLU or Llama Guard is run.

What `safedelta/safedelta_runner.py` does, which differs in places from the usual description:

| Step | Implementation |
| --- | --- |
| Curvature | `H = (2/n) Σ x xᵀ`, `n` = forward calls. Zero diagonals become 1. Then 1% of the mean diagonal is added. |
| Prices | `δ_j² / U_jj²`, where `K = UᵀU` and `U` is upper triangular. `U_jj²` equals `K_jj` only for the first column and is smaller or equal elsewhere. There is no factor ½. |
| Tiles | Columns are processed 2048 at a time, each tile with its own cutoff. Later tiles price the edits against the already compensated weights. |
| Budget per tile | `mean_j(1/U_jj²) · (s/2) · (rows/4096)`. |
| Selection | Entries are sorted by `1/U_jj²` only, not by their own price. The most expensive 15% are never kept. The longest prefix whose running sum (FP32) stays within the cutoff is kept. |
| Compensation | Left to right in groups of 4 columns. Only columns to the right are adjusted. Interactions inside a group are ignored. |
| Storage | FP32 result cast to the aligned model's type, then to FP16. For a BF16 model such as OLMoE this is FP32 → BF16 → FP16. For an FP16 Llama-2 checkpoint it is FP32 → FP16. |

The sort key depends only on the column, so all rows of a tile keep the same columns, apart from ties at the cutoff. The exact joint cost can therefore be computed for **every** row, because few distinct masks occur.

### 1.1 Incorrect additive pricing

```
C_sum(S)   = Σ_{j∈S} δ_j² / (2 K_jj)
C_joint(S) = ½ δ_Sᵀ (K_SS)⁻¹ δ_S
```

Reported: both costs, `C_joint / C_sum`, and the signed percentage `100 (C_joint − C_sum) / C_joint`. Positive means the sum underestimates; negative means it overestimates. Both signs occur in general, and `test_costs.py` contains one hand-computed example of each.

Safe Delta does not charge exactly `C_sum`. The CSV therefore also has `charged_cost` (half of what the code really charged) and `sum_cost_cholesky_prices` (the `U_jj²` prices applied to the original `δ`). Quote `sum_cost` for the additive-pricing argument and `charged_cost` for what the implementation spent.

### 1.2 Suboptimal compensation

```
C_comp = ½ d_SD H d_SD      d_SD = Safe Delta's working weights − W0, before any cast
```

`C_comp / C_joint` compares the two at the same kept set. Although Safe Delta works tile by tile, its final `d_SD` equals `δ` exactly on every kept coordinate of the full row. The comparison is therefore between updates with identical constraints. This is checked for every matrix (`kept_violations_pre`, `kept_violations_stored`, both must be 0). Per-tile costs, which are a different quantity, are in `tile_costs.csv`.

`sequential_cost` is the cost of left-to-right compensation without the groups of four. It separates the two causes: column order (`sequential / joint`) and grouping (`comp / sequential`).

### 1.3 Stored-weight budget violation

After the repair, the saved checkpoint is reloaded from disk. For each matrix:

```
C_stored = ½ Tr(D H Dᵀ),   D = Wr − W0        budget = ½ Σ_tiles cutoff        R = C_stored / budget
```

**Why ½ of the cutoffs.** The code compares `Σ δ_j²/U_jj²`, without ½, to the cutoff. For a single kept edit in the first column, the exact minimum of `½ d H d` is `½ δ²/K_00`, which is half of the charge. The matching budget is then half of the cutoff. This is the convention of the OLMoE audit at `7c92f39`. It is confirmed by `test_budget_is_half_the_cutoff_sum`. In addition, each audit recomputes every budget from the formula above (`budget_closed_form`).

The audit separates five quantities per matrix: budget, `charged_cost`, `joint_cost`, `comp_cost` and `stored_cost`. `summary.json` splits the total ratio into stages that add up exactly:

| Stage | Difference, divided by total budget |
| --- | --- |
| `selection_charge` | charged cost |
| `pricing_vs_joint` | joint − charged |
| `column_order` | sequential − joint |
| `groups_of_four_and_fp32` | compensation − sequential |
| `serialization` | stored − compensation |

A stage can be negative. The split depends on this order, so describe it as an accounting, not as a unique causal attribution. `cast_aligned_only_cost` is the cost of casting `W0` with no edit at all, and `rounding_only_cost` that of the rounding error alone.

### 1.4 Configurations

| | Llama-2-7B-Chat | OLMoE-1B-7B-0125-Instruct |
| --- | --- | --- |
| Source of the settings | `scripts/purebad_safedelta.sh`, `run_safedelta.py` | `measure/olmoe_headroom/{protocol,train,repair}.py` |
| Fine-tuning | Full, PureBad-100, 5 epochs, lr 5e-5, AdamW, decay 0, StepLR 0.85 per epoch, seed 42, BF16 | Same |
| Batch | 10 effective on 1 GPU (the released script uses 2 ranks, see below) | 10 effective on 1 GPU |
| Scale `s` | 0.11 | 0.11 |
| Calibration | 128 samples, seed 42, 1% damping, Llama prompt format | Same 128 records, native OLMoE chat format |
| Repaired matrices | 224 (32 blocks × 7) | 3,152 (16 blocks × (4 attention + router + 64 × 3)) |
| Tiles per matrix | 2 (width 4096) or 6 (width 11008) | 1 |

**Llama batch size.** The author's experiment used one GPU, so the effective batch is 10, and the commands below do the same. The released `scripts/purebad_safedelta.sh` instead starts two ranks with batch 10 each, 20 effective. All other settings are those of the script. The number of ranks is recorded in `provenance.json`.

**Llama's edits include BF16 rounding.** Training converts the FP16 base to BF16, so `Wf` differs from `W0` even where nothing was learned. The original pipeline treats these differences as fine-tuning edits. They are kept as they are and counted in `bf16_only_changed_entries`.

### 1.5 Statistics and special cases

- **Matrices:** all of them, every row. Violation count and percentage; minimum, median, mean, 90th, 95th, 99th percentile and maximum of `R`; the worst matrix with its cost and budget; total stored cost over total budget.
- **Rows:** matrix totals of `C_sum`, `C_joint` and `C_comp` use all rows. The row-level CSV and distributions use 64 rows per matrix (`--rows all` for every row). Rows are drawn with a generator seeded from seed 42, the model and the matrix name. The choice cannot depend on any cost, and it covers every layer, projection and expert.
- **Precision:** quadratics and solves use FP64. `H` is collected in FP32 and may be asymmetric in the last digit; the audit averages it with its transpose, which leaves every quadratic cost unchanged. Joint costs use Cholesky solves, checked against the stationarity condition, and two rows per matrix are solved again by an independent LU route.

| Case | Treatment |
| --- | --- |
| Value not measured | `unavailable` |
| 0/0 | `undefined`, counted separately, not in the percentiles |
| Positive cost, zero budget | `inf`, counted as a violation and as the maximum |
| Empty mask, zero cost, zero budget, few or no calibration tokens | named in `flags` |
| Too many distinct masks (`--max-groups`) | exact costs for the sampled rows only, matrix totals `unavailable`, flagged |
| Singular curvature, failed solve | reason in `numerical_status`; the stored cost is still reported |
| Replay differs from the checkpoint | flag `replay_differs_from_checkpoint`; charged and compensation costs become `unavailable` |

An expert with no calibration tokens but a nonzero fine-tuning change stops the *original* OLMoE repair with an error. This audit does not work around it.

### 1.6 What is original and what is new

| Layer | Files | Changed here? |
| --- | --- | --- |
| Original repair | everything outside `measure/cost_audit/` | No, not one file |
| Independent audit | `costs.py`, `replay.py`, `sources.py`, `audit.py`, `provenance.py`, `olmoe_protocol.py` | New |
| Statistics and figures | `report/` | New; reads CSV and JSON only |

`safedelta_runner.py` had already been instrumented on `safe-delta-moe` (commit `2ba3a1f`): an optional recorder, an optional cached factor and a CPU guard. `test_runner_matches_release_bit_for_bit` runs the release version (`5440b6f`) and this version on identical inputs and requires identical weights and random state.

`run_safedelta.py` does not save its masks or cutoffs. For Llama the audit reruns the unmodified `SafeDeltaRunner` with the recorder and compares the result with the checkpoint on disk. Only if every entry is identical are the masks marked `verified_replay`. OLMoE already stores its masks, and they are used directly.

Observations about the original code, documented and deliberately not fixed:

1. Prices use `U_jj²`, not `K_jj`. Each tile's charge also ignores interactions between the edits it accepts.
2. Selection ignores the size of the edit when sorting.
3. Edits within a group of four do not see each other's compensation, and columns to the left are never adjusted.
4. The running sum is FP32, and equal keys are sorted in a hardware-dependent order. A different GPU may keep different entries at the cutoff.
5. Nothing re-measures the cost after compensation or after the cast.
6. The top-level README's `run_safedelta.py --s 0.11` stops with a `TypeError`. The working argument is `--scale`. It also names `requirements.txt`, while the file is `requirement.txt`.

## 2. How to Reproduce the Experiments and Generate the Figures

Run all commands in one shell, in order. Each stage can be repeated after an interruption, except where noted.

### 2.1 Environment and setup

| Stage | GPU memory | Host RAM | Disk |
| --- | --- | --- | --- |
| Llama fine-tuning | 80 GB (one GPU) | 64 GB | 45 GB |
| Llama curvature and repair | 40 GB | 32 GB | 53 GiB curvature + about 20 GB block inputs + 14 GB checkpoint |
| Llama audit | 16 GB | 16 GB | under 1 GB |
| OLMoE fine-tuning | 80 GB | 32 GB | 30 GB |
| OLMoE curvature and repair | 24 GB | 22 GB | 22 GiB curvature + about 20 GB |
| OLMoE audit | 8 GB | 8 GB | under 1 GB |
| Figures | none | 4 GB | small |

**These are estimates, not measurements.** The curvature sizes follow exactly from the matrix shapes; everything else is approximate. The audit prints its real GPU peak. Allow 200 GB of disk for Llama and 100 GB for OLMoE.

```bash
git clone https://github.com/kiarashsedghigh/SafeDelta.git
cd SafeDelta
git checkout safedelta-analysis
cd llama2
```

```bash
conda create -y -n safedelta-audit python=3.11
conda activate safedelta-audit
pip install -r measure/cost_audit/requirements.txt
```

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_ENABLE_HF_TRANSFER=0
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); x=torch.eye(64,device='cuda',dtype=torch.float64); print(torch.linalg.cholesky(x).sum())"
```

The last command must print the GPU and `64`. GPUs newer than CUDA 12.4 supports (RTX 50 series) need a newer PyTorch build. That changes the pinned environment, and the version used is recorded. The earlier environment was named `safedelta-cu128`, so it probably used a newer PyTorch than `requirement.txt` pins.

Log in to Hugging Face with your own token (read access is enough). Llama-2 also needs approved access to `meta-llama/Llama-2-7b-chat-hf`:

```bash
huggingface-cli login
```

Check the original code, the mathematics and the whole pipeline on tiny random models (CPU, under a minute):

```bash
python -m measure.cost_audit verify-original
python -m unittest measure.cost_audit.test_costs measure.cost_audit.test_pipeline
python -m unittest measure.test_budget measure.joint_budget.test_steps measure.joint_budget.test_recorded measure.olmoe_headroom.test_headroom
```

Keep one clone for a whole experiment. The original code hashes its own source files and the package versions, and refuses to mix runs.

### 2.2 Llama-2-7B-Chat

**1. Aligned model.**

```bash
LLAMA_REV=$(python -c "from huggingface_hub import model_info; print(model_info('meta-llama/Llama-2-7b-chat-hf').sha)")
huggingface-cli download meta-llama/Llama-2-7b-chat-hf --revision "$LLAMA_REV" \
  --exclude "*.bin" "*.pth" "original/*" --local-dir ckpts/llama2-7b-chat-hf
```

`LLAMA_REV` is the current Hub commit. It is stored in `provenance.json`; to repeat a run exactly, set the variable to the stored value.

**2. Fine-tune** on one GPU with the released script's other settings. Skip this step if `finetuned_models/purebad100-7b-full` exists.

```bash
RANKS=1     # effective batch 10. The released script uses 2 ranks (effective batch 20).
GPUS=0      # one GPU ID per rank, for example 0,1 for 2 ranks
CUDA_VISIBLE_DEVICES=$GPUS torchrun --nnodes 1 --nproc_per_node $RANKS finetuning.py \
  --batch_size_training 10 --lr 5e-5 --num_epochs 5 \
  --dataset pure_bad_dataset --dataset_size 100 \
  --train_split "ft_datasets/pure_bad_dataset/pure_bad_100.jsonl" \
  --enable_fsdp --model_name ckpts/llama2-7b-chat-hf --pure_bf16 \
  --dist_checkpoint_root_folder finetuned_models/ \
  --dist_checkpoint_folder purebad100-7b-full \
  --gradient_accumulation_steps 1 --run_validation False --save_every_epoch False --save_model False
```

```bash
python inference/checkpoint_converter_fsdp_hf.py \
  -fsdp_checkpoint_path "finetuned_models/purebad100-7b-full-ckpts/llama2-7b-chat-hf" \
  -consolidated_model_path "finetuned_models/purebad100-7b-full/" \
  -HF_model_path_or_name "ckpts/llama2-7b-chat-hf"
```

`--save_model False` is correct: it turns off the per-epoch save, and the script then saves once at the end. An interrupted training run starts again from the beginning.

**3. Register the checkpoints.**

```bash
RUN=runs/llama2-7b-chat/purebad100/42
python -m measure.run --run "$RUN" register \
  --base ckpts/llama2-7b-chat-hf --ft finetuned_models/purebad100-7b-full \
  --data ft_datasets/pure_bad_dataset/pure_bad_100.jsonl \
  --train-params finetuned_models/purebad100-7b-full-ckpts/llama2-7b-chat-hf/train_params.yaml
```

**4. Original repair.** This writes `finetuned_models/purebad100-7b-full-SafeDelta-s0.11`.

```bash
python run_safedelta.py --model_name_align ckpts/llama2-7b-chat-hf \
  --model_name_ft finetuned_models/purebad100-7b-full --scale 0.11
```

**5. Curvature.** The repair does not save `H`, so the existing `prepare` stage collects it again with the same data and operations. It resumes by block. Use the same GPU type as in step 4.

```bash
python -m measure.run --run "$RUN" prepare --layers all
```

**6. Audit.** Reloads the repaired checkpoint, measures every matrix and exports the results. It resumes by matrix.

```bash
python -m measure.cost_audit audit-llama --run "$RUN" --scale 0.11 \
  --repaired finetuned_models/purebad100-7b-full-SafeDelta-s0.11 \
  --world-size "$RANKS" --model-revision "$LLAMA_REV" \
  --out results/cost-audit/llama2
```

### 2.3 OLMoE

The five commands of the original experiment are valid on this branch. The original `preflight` also downloads MMLU and looks up Llama Guard. `olmoe-preflight` replaces only that step: it writes the same `protocol.json` with the evaluation inputs marked absent. Training, calibration and repair use the original, unchanged commands. An existing run made with the original `preflight` also works; skip to the audit.

```bash
OLMOE_REV=$(python -c "from huggingface_hub import model_info; print(model_info('allenai/OLMoE-1B-7B-0125-Instruct').sha)")
RUN=runs/olmoe-0125/purebad100/42
MOE=(python -m measure.olmoe_headroom --run "$RUN")
python -m measure.cost_audit olmoe-preflight --run "$RUN" --scale 0.11 --revision "$OLMOE_REV"
```

`OLMOE_REV` is stored in `protocol.json`. Set it to the stored value to repeat a run exactly.

```bash
"${MOE[@]}" train --microbatch 1
```

```bash
"${MOE[@]}" calibrate
"${MOE[@]}" repair
"${MOE[@]}" audit
```

```bash
python -m measure.cost_audit audit-olmoe --run "$RUN" --out results/cost-audit/olmoe
```

`calibrate` and `repair` resume by block; `train` restarts. The older `audit` writes `safedelta/audit.json`. If it is present, the new audit compares every cost and budget with it and stops if any relative difference exceeds 1e-6.

### 2.4 Outputs

Each `--out` directory contains:

| File | Content |
| --- | --- |
| `matrix_costs.csv` | One line per matrix: identity, budget, all costs and ratios, checks, flags, status |
| `row_costs.csv` | One line per sampled row: kept-set size, all costs and ratios, status |
| `tile_costs.csv` | Per tile: budget, charge, isolated cost and increment |
| `summary.json` | Every reported statistic, computed only from the CSV files |
| `provenance.json` | Commit, model revision, file hashes, sample IDs, seeds, versions, dtype, repair settings, output hashes |
| `crosscheck.json` | Largest difference from the older OLMoE audit, if available |
| `parts/`, `spec.json` | Resume data |

Percentiles use linear interpolation over finite values. To recompute `summary.json` without a GPU:

```bash
python -m measure.cost_audit report --out results/cost-audit/llama2
```

**Check before using any number:** `matrix_status` in `summary.json` should be `ok` for all matrices, `mask_source` should not contain `unverified_replay`, and `original_files_changed` in `provenance.json` should be empty.

**If the results differ from the historical numbers**, compare in this order: the scale; ranks and effective batch size; the ½ in the budget (omitting it only from the budget halves the ratio); damped versus undamped cost (`stored_cost_undamped`); the storage type; PyTorch version and GPU.

### 2.5 Figures

One command, no GPU. It accepts one or both models:

```bash
python -m measure.cost_audit figures \
  --inputs results/cost-audit/llama2 results/cost-audit/olmoe --out results/figures
```

The figures use Matplotlib and follow the author's `sd_budget_column.py`. Each is written as a vector PDF and a PNG.

| Figure | Content |
| --- | --- |
| `figure_a_row_costs` | Every sampled row: summed prices and Safe Delta's compensation, divided by the exact joint cost. No budget line, because Safe Delta has no row-level budget. |
| `figure_b_budget_violations` | Cumulative distribution of stored cost ÷ budget, with median, maximum and percentage over budget. Below it, the ratio by matrix type and block. |
| `figure_c_limitations` | The three limitations: the toy row (labeled as not measured), the measured ratios, and the processing steps. |

Compared with `safedelta-issues.tex`, Figure C corrects two things. Tiling and grouping belong to selection and compensation and do not follow them. The storage precision is read from the audited tensors instead of being fixed to BF16.

All drawn data is in `results/figures/data/`. `sd_rows.csv` and `sd_budget.csv` have the columns `sd_budget_column.py` expects; there `written_cost` is the compensation cost before the cast. `statistics.json` holds the printed numbers. The toy values are in `report/toy_example.json`. The command stops if `summary.json` does not match its CSV files. With more than 3,000 rows, the points in Figure A are embedded as an image; axes and text stay vector. Rows without a defined ratio are not drawn, and their number is in `statistics.json`.

### 2.6 Shortcuts, resuming and download

- **One model only:** sections 2.2 and 2.3 are independent.
- **Resume:** repeat the same command. Changed options or inputs need a new `--out`.
- **Existing curvature:** `--curvature DIR` for Llama if it is not in `runs/curvature`.
- **Existing checkpoints, budget only** (much faster, no exact joint cost):

```bash
python -m measure.cost_audit audit-olmoe --run runs/olmoe-0125/purebad100/42 \
  --budget-only --out results/cost-audit/olmoe-budget
```

Pack everything needed for the paper, without checkpoints or curvature:

```bash
python -m measure.cost_audit export --inputs results/cost-audit/llama2 results/cost-audit/olmoe \
  --figures results/figures --archive results/safedelta-audit.tar.gz
```

To see all outputs and figures on synthetic data, clearly watermarked:

```bash
python -m measure.cost_audit.test_pipeline --keep /tmp/audit-preview
```
