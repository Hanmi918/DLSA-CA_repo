# DLSA Repo

This directory contains the  native version of the DLSA project used for
the report experiments.

The current layout is intentionally simplified for submission and browsing:

- only the core package and entry scripts are kept;
- only three curated runnable workflows are exposed directly;
- old one-off experiment configs, temporary run outputs, and generated helper
  configs have been removed from the repository tree.

## What this repo is for

This repo supports three main use cases:

1. **Run the full report experiment suite**
   - IPCA, CA1, CA2, and CA3
   - `K = 3, 5, 8, 10, 15, 20`
2. **Run the best IPCA setting**
   - IPCA with `K = 5`
   - all Stage 1 and Stage 2 parameters remain visible and editable
3. **Run the best CA setting**
   - CA2 with `K = 10`
   - all Stage 1 and Stage 2 parameters remain visible and editable

## Repository layout

```text
DLSA_repo/
|-- configs/
|   |-- base/                  # reusable Stage 1 / Stage 2 base configs
|   `-- runnable/              # the three curated runnable entry points
|-- data/                      # raw data expected by the repo
|-- dlsa_repo/                 # native Python package
|-- results/                   # compact summary files kept with the repo
|-- scripts/                   # convenience PowerShell wrappers
|-- build_composite_rank.py    # optional research utility
|-- recover_stage2_outputs.py  # optional recovery utility
|-- run_experiment.py          # run one experiment config
|-- run_stage1.py              # run one Stage 1 config
|-- run_stage2.py              # run one Stage 2 config
|-- run_suite.py               # run the report batch suite
`-- stage1_sensitivity.py      # optional research utility
```

Runtime output directories such as `runs/` are generated when experiments are
executed. They are not kept in the cleaned repository tree.

## The three curated runnable workflows

### 1. Full report suite

Config:

- `configs/runnable/report_mainline_suite.yaml`

Wrapper script:

- `scripts/run_report_mainline.ps1`

Direct command:

```powershell
cd DLSA_repo
python run_suite.py --config configs/runnable/report_mainline_suite.yaml
```

This suite runs the full report grid:

- `IPCA`: `K = 3, 5, 8, 10, 15, 20`
- `CA1`: `K = 3, 5, 8, 10, 15, 20`
- `CA2`: `K = 3, 5, 8, 10, 15, 20`
- `CA3`: `K = 3, 5, 8, 10, 15, 20`

### 2. Best IPCA experiment

Configs:

- `configs/runnable/ipca_best_k5_experiment.yaml`
- `configs/runnable/ipca_best_k5_stage1.yaml`
- `configs/runnable/ipca_best_k5_stage2.yaml`

Wrapper script:

- `scripts/run_ipca_best_k5.ps1`

Direct command:

```powershell
cd DLSA_repo
python run_experiment.py --config configs/runnable/ipca_best_k5_experiment.yaml
```

`ipca_best_k5_stage1.yaml` and `ipca_best_k5_stage2.yaml` are intentionally
written as full editable configs so they can also serve as templates for new IPCA experiments.

#### How to modify the IPCA experiment

If you want to run a new IPCA experiment, the easiest workflow is:

1. Copy `configs/runnable/ipca_best_k5_stage1.yaml`
2. Copy `configs/runnable/ipca_best_k5_stage2.yaml`
3. Modify the parameters you need
4. Update `configs/runnable/ipca_best_k5_experiment.yaml` so it points to your
   new Stage 1 and Stage 2 config files
5. Run `python run_experiment.py --config <your_experiment_yaml>`

Use `run_experiment.py` when possible. It will automatically run Stage 1 first
and then pass the produced artifact path into Stage 2. If you run `run_stage2.py`
directly, you must manually replace the placeholder `artifact.artifact_path`
with a real Stage 1 artifact directory.

#### IPCA Stage 1 config: what each parameter means

File:

- `configs/runnable/ipca_best_k5_stage1.yaml`

`dataset` section:

- `data_root = ./data` - root folder where the raw CSV input files are stored.
- `monthly_characteristics_csv_path` - monthly firm characteristics file used to build the Stage 1 monthly panel.
- `daily_returns_csv_path` - daily stock return file used to produce out-of-sample daily residuals.
- `risk_free_rate_csv_path` - daily risk-free rate file used to convert raw daily returns into excess returns.
- `monthly_data_filename = MonthlyData-repo-1963.npz` - cached monthly preprocessed file written inside `data/` after preprocessing.
- `daily_returns_filename = DailyReturns-RFadjusted-repo-1963.npz` - cached daily excess-return file written inside `data/`.
- `permnos_filename = permnos-repo-1963.npy` - cached security identifier file written inside `data/`.
- `begin_year = 1963` - first calendar year included in the experiment.
- `end_year = 2016` - last calendar year included in the experiment.
- `preprocess_data = true` - if `true`, rebuild the cached `.npz/.npy` preprocessing files; if `false`, reuse the existing cached files.

`model` section:

- `family = ipca` - selects the IPCA Stage 1 model family.
- `backend = native` - use the native implementation in `DLSA_repo`.
- `run_name = ipca_w120_k5` - name of this Stage 1 run; this controls the output folder name.
- `output_root = ./runs/stage1` - root folder where Stage 1 output will be written.
- `num_factors = 5` - number of latent factors `K` estimated by IPCA.
- `cap_proportion = 0.07` - market-cap screening threshold used by the experiment.
- `initial_months = 444` - number of initial months used before the first out-of-sample period begins.
- `size_window = 120` - rolling estimation window length in months for IPCA.
- `reestimation_freq = 12` - refit the Stage 1 model every 12 months.
- `num_characteristics = 46` - number of firm characteristics included in the current dataset.
- `monthly_data_returns_idx = 0` - column index of the return field inside the preprocessed monthly panel.
- `monthly_data_market_cap_idx = 19` - column index of the market-cap field inside the preprocessed monthly panel.
- `debug = false` - if `true`, print extra diagnostics during Stage 1 execution.
- `emit_comp_mtx = true` - if `true`, write the composition matrix needed by Stage 2 when `use_comp_mtx = true`.

`model.options` section:

- `max_iters = 1500` - maximum number of ALS iterations per estimation window.
- `tol = 0.001` - stopping tolerance for ALS convergence.
- `log_freq = 8` - print ALS progress every 8 iterations.

`model.chunking` section:

- `enabled = true` - if `true`, write `comp_mtx` in chunks instead of one very large array.
- `stride = 125` - number of trading days between adjacent Stage 2 rolling retrains; here it also helps determine chunk layout.
- `target_chunk_mb = 512` - target size of each `comp_mtx` chunk in megabytes.
- `min_chunk_days = 5` - lower bound on how few days one chunk is allowed to contain.

#### IPCA Stage 2 config: what each parameter means

File:

- `configs/runnable/ipca_best_k5_stage2.yaml`

`runtime` section:

- `run_name = ipca_w120_k5_cnn_transformer` - name of this Stage 2 run; this controls the Stage 2 output folder.
- `output_root = ./runs/stage2` - root folder where Stage 2 results will be written.
- `debug = false` - if `true`, print extra Stage 2 diagnostics.
- `device = cuda` - run the neural model on GPU; change to `cpu` if needed.
- `gpu_device_ids` - optional list of GPU ids; leave empty to use the default GPU configuration.
- `backend = native` - use the native Stage 2 implementation in `DLSA_repo`.
- `results_tag = i120k5` - short tag attached to output filenames for easier identification.

`artifact` section:

- `artifact_path = ./artifacts/stage1/placeholder/artifact` - placeholder path inside the template; `run_experiment.py` will replace it automatically with the real Stage 1 artifact path.

`policy.params` section:

- `lookback = 30` - each Stage 2 sample uses the previous 30 trading days as the model input window.
- `dropout = 0.25` - dropout rate used inside the CNN-Transformer policy network.
- `filter_numbers = [1, 8]` - convolution channel widths; this also determines the depth of the convolution stack.
- `filter_size = 2` - kernel width used by the convolution blocks.
- `attention_heads = 4` - number of heads in the Transformer attention layer.
- `hidden_units_factor = 2` - multiplier used to determine the hidden width of the Transformer feed-forward sublayer.
- `normalization_conv = true` - whether to apply normalization inside the convolution blocks.
- `use_transformer = true` - whether to keep the Transformer encoder active.
- `use_convolution = true` - whether to keep the convolution front-end active.

`preprocessor` section:

- `name = cumsum` - transform each input window into cumulative-sum features before feeding it to the policy network.
- `params = {}` - extra preprocessor parameters; empty for the default `cumsum` setup.

`training` section:

- `num_epochs = 100` - maximum number of training epochs inside each rolling Stage 2 retraining period.
- `optimizer_name = Adam` - optimizer used to train the Stage 2 policy.
- `optimizer_opts.lr = 0.001` - learning rate used by the Stage 2 optimizer.
- `batch_size = 64` - mini-batch size used by the Stage 2 training loop.
- `stride = 125` - retrain and rebalance every 125 trading days.
- `rolling_retrain = true` - retrain repeatedly as time rolls forward instead of fitting once and freezing forever.
- `length_training = 1000` - number of trading days used in each Stage 2 training window.
- `early_stopping = false` - early stopping is disabled in this default setup.
- `validation_freq = 10` - when validation is used, evaluate every 10 epochs.
- `save_plots = false` - if `true`, save training/diagnostic plots to the run directory.
- `gpu_data = false` - keep data tensors on CPU until needed instead of preloading everything to GPU memory.

`evaluation` section:

- `start_date = 2004-01-02` - first trading day included in the Stage 2 backtest.
- `end_date = 2016-12-30` - last trading day included in the Stage 2 backtest.
- `use_comp_mtx = true` - map residual-space weights back to asset-space weights using the Stage 1 composition matrix.
- `holding_days = 1` - portfolio holding period in trading days.
- `initial_t = 0` - start from the first Stage 2 subperiod; nonzero resume mode is intentionally not the default path.
- `disable_prefilter = true` - skip the older prefilter shortcut and rely on the cleaned artifact-based pipeline.
- `filter_assets_in_comp_mtx = false` - do not apply an extra asset filter inside the composition-matrix mapping step.
- `weight_policy.name = normal` - use the standard weight-construction rule.
- `weight_policy.type = residuals` - interpret policy outputs as residual-space weights.
- `constraint.name = none` - no additional hard trading constraint is applied.
- `cost_model.name = zero` - use the zero-cost model.
- `cost_model.trans_cost = 0.0` - proportional transaction cost is set to zero.
- `cost_model.hold_cost = 0.0` - holding cost is set to zero.
- `cost_model.apply_during_training = false` - costs are not injected into the training loss.
- `objective.name = sharpe` - optimize the Sharpe-ratio-style objective.

#### Common IPCA experiment modifications

- To test another number of factors, change `model.num_factors` in the Stage 1 config and update the `run_name` and `results_tag` so the new experiment writes into a separate folder.
- To change the Stage 1 rolling window length, modify `model.size_window`.
- To change the Stage 1 refit frequency, modify `model.reestimation_freq`.
- To use a different sample period, modify `dataset.begin_year`, `dataset.end_year`, `evaluation.start_date`, and `evaluation.end_date` together.
- To make the CNN-Transformer deeper or wider, start by changing `policy.params.filter_numbers`, `policy.params.attention_heads`, and `policy.params.hidden_units_factor`.
- To train Stage 2 longer, change `training.num_epochs`.
- To change the retraining frequency, change `training.stride`.
- To change the Stage 2 lookback horizon, change `policy.params.lookback`.
- To run on CPU, change `runtime.device` from `cuda` to `cpu`.
- To save plots, change `training.save_plots` to `true`.

### 3. Best CA experiment

Configs:

- `configs/runnable/ca2_best_k10_experiment.yaml`
- `configs/runnable/ca2_best_k10_stage1.yaml`
- `configs/runnable/ca2_best_k10_stage2.yaml`

Wrapper script:

- `scripts/run_ca2_best_k10.ps1`

Direct command:

```powershell
cd DLSA_repo
python run_experiment.py --config configs/runnable/ca2_best_k10_experiment.yaml
```

`ca2_best_k10_stage1.yaml` and `ca2_best_k10_stage2.yaml` are also kept as
full editable configs so they can be used for additional CA hyperparameter
experiments.

#### How to modify the CA experiment

If you want to run a new CA experiment, the easiest workflow is:

1. Copy `configs/runnable/ca2_best_k10_stage1.yaml`
2. Copy `configs/runnable/ca2_best_k10_stage2.yaml`
3. Modify the parameters you need
4. Update `configs/runnable/ca2_best_k10_experiment.yaml` so it points to your
   new Stage 1 and Stage 2 config files
5. Run `python run_experiment.py --config <your_experiment_yaml>`

Again, `run_experiment.py` is the safest default because it automatically
passes the real Stage 1 artifact path into Stage 2. If you run `run_stage2.py`
directly, you must manually change `artifact.artifact_path`.

#### CA Stage 1 config: what each parameter means

File:

- `configs/runnable/ca2_best_k10_stage1.yaml`

`dataset` section:

- `data_root = ./data` - root folder where the raw CSV input files are stored.
- `monthly_characteristics_csv_path` - monthly firm characteristics file used to build the Stage 1 monthly panel.
- `daily_returns_csv_path` - daily stock return file used to produce out-of-sample daily residuals.
- `risk_free_rate_csv_path` - daily risk-free rate file used to convert raw daily returns into excess returns.
- `monthly_data_filename = MonthlyData-ca-paper-repo-1963.npz` - cached monthly file used by the CA pipeline.
- `daily_returns_filename = DailyReturns-RFadjusted-repo-1963.npz` - cached daily excess-return file written inside `data/`.
- `permnos_filename = permnos-repo-1963.npy` - cached security identifier file written inside `data/`.
- `begin_year = 1963` - first calendar year included in the experiment.
- `end_year = 2016` - last calendar year included in the experiment.
- `preprocess_data = true` - if `true`, rebuild the cached preprocessing files; if `false`, reuse the existing cached files.
- `characteristic_imputation = cross_sectional_median` - fill missing firm characteristics using the cross-sectional median within each month.
- `characteristic_rank_transform = paper_minus_one_to_one` - rank-normalize each characteristic cross-section into the paper-style `[-1, 1]` scale.

`model` section:

- `family = ca` - selects the conditional autoencoder Stage 1 family.
- `backend = native` - use the native implementation in `DLSA_repo`.
- `run_name = ca2_expanding_k10_legacy_chars_filter` - name of this Stage 1 run; this controls the output folder name.
- `output_root = ./runs/stage1` - root folder where Stage 1 output will be written.
- `num_factors = 10` - number of latent factors `K` estimated by the conditional autoencoder.
- `cap_proportion = 0.07` - market-cap screening threshold used by the experiment.
- `initial_months = 444` - number of initial months used before the first out-of-sample period begins.
- `size_window = 444` - size of the training window in months; together with `train_window_mode = expanding`, this means the initial estimation block has length 444 months and then expands forward.
- `reestimation_freq = 12` - refit the Stage 1 model every 12 months.
- `num_characteristics = 46` - number of firm characteristics included in the dataset.
- `monthly_data_returns_idx = 0` - column index of the return field inside the preprocessed monthly panel.
- `monthly_data_market_cap_idx = 19` - column index of the market-cap field inside the preprocessed monthly panel.
- `debug = false` - if `true`, print extra diagnostics during Stage 1 execution.
- `emit_comp_mtx = true` - if `true`, write the composition matrix needed by Stage 2 when `use_comp_mtx = true`.

`model.options` section:

- `preset = paper_ca2` - use the predefined CA2 architecture family.
- `ca_level = 2` - choose CA2 rather than CA1 or CA3.
- `artifact_tag = ca2` - short label attached to CA artifacts.
- `train_window_mode = expanding` - use an expanding estimation window rather than a fixed rolling window.
- `artifact_window_label = expanding_val144` - human-readable label for the CA artifact naming convention.
- `max_train_months = null` - no hard cap is imposed on the expanding window length.
- `factor_side_type = linear` - use a linear factor-side mapping.
- `use_constant_feature = true` - include the constant feature used by the CA implementation.
- `use_market_managed_portfolio = true` - include the market-managed portfolio input used by the CA pipeline.
- `beta_output_bias = false` - do not add a bias term to the beta-side output layer.
- `factor_output_bias = false` - do not add a bias term to the factor-side output layer.
- `use_batch_norm = true` - enable batch normalization in the CA network.
- `l1_lambda = 0.00001` - strength of the CA L1 regularization term.
- `loss_aggregation = observation_weighted` - aggregate the CA loss by observation weight rather than by giving every month equal weight.
- `use_non_nan_chars_filter = true` - keep the practical project setting that filters out stocks with raw missing characteristics at the mask stage.
- `optimizer_name = Adam` - optimizer used to train the CA model.
- `learning_rate = 0.001` - learning rate used by the CA optimizer.
- `weight_decay = 0.0` - weight decay used by the CA optimizer.
- `batch_size_months = 12` - each CA mini-batch contains 12 monthly samples.
- `shuffle_train_months = true` - shuffle the monthly samples before each training epoch.
- `max_epochs = 500` - maximum number of training epochs for the CA Stage 1 model.
- `early_stopping = true` - stop training early if the validation metric stops improving.
- `early_stopping_patience = 20` - number of epochs to wait before stopping when validation no longer improves.
- `validation_months = 144` - size of the validation block in months used by the CA training routine.
- `seed = 0` - random seed used by the CA training procedure.
- `device = auto` - let the repo choose the device automatically for CA Stage 1.

`model.chunking` section:

- `enabled = true` - if `true`, write `comp_mtx` in chunks instead of one very large array.
- `stride = 125` - chunk layout helper for the large composition matrix.
- `target_chunk_mb = 1024` - target size of each `comp_mtx` chunk in megabytes.
- `min_chunk_days = 5` - lower bound on how few days one chunk is allowed to contain.

#### CA Stage 2 config: what each parameter means

File:

- `configs/runnable/ca2_best_k10_stage2.yaml`

This file uses the same Stage 2 structure as the IPCA best setting. The key
difference is simply that it consumes a CA Stage 1 artifact instead of an IPCA
artifact.

`runtime` section:

- `run_name = ca2_expanding_k10_cnn_transformer_legacy_chars_filter` - name of this Stage 2 run; this controls the Stage 2 output folder.
- `output_root = ./runs/stage2` - root folder where Stage 2 results will be written.
- `debug = false` - if `true`, print extra Stage 2 diagnostics.
- `device = cuda` - run the neural model on GPU; change to `cpu` if needed.
- `gpu_device_ids` - optional list of GPU ids; leave empty to use the default GPU configuration.
- `backend = native` - use the native Stage 2 implementation in `DLSA_repo`.
- `results_tag = c2expv144k10_legacy_chars_filter` - short tag attached to output filenames.

`artifact` section:

- `artifact_path = ./artifacts/stage1/placeholder/artifact` - placeholder path inside the template; `run_experiment.py` will replace it automatically.

`policy.params` section:

- `lookback = 30` - each Stage 2 sample uses the previous 30 trading days as the model input window.
- `dropout = 0.25` - dropout rate used inside the CNN-Transformer policy network.
- `filter_numbers = [1, 8]` - convolution channel widths; this also determines the depth of the convolution stack.
- `filter_size = 2` - kernel width used by the convolution blocks.
- `attention_heads = 4` - number of heads in the Transformer attention layer.
- `hidden_units_factor = 2` - multiplier used to determine the hidden width of the Transformer feed-forward sublayer.
- `normalization_conv = true` - whether to apply normalization inside the convolution blocks.
- `use_transformer = true` - whether to keep the Transformer encoder active.
- `use_convolution = true` - whether to keep the convolution front-end active.

`training` section:

- `num_epochs = 100` - maximum number of training epochs inside each rolling Stage 2 retraining period.
- `optimizer_name = Adam` - optimizer used to train the Stage 2 policy.
- `optimizer_opts.lr = 0.001` - learning rate used by the Stage 2 optimizer.
- `batch_size = 64` - mini-batch size used by the Stage 2 training loop.
- `stride = 125` - retrain and rebalance every 125 trading days.
- `rolling_retrain = true` - retrain repeatedly as time rolls forward instead of fitting once and freezing forever.
- `length_training = 1000` - number of trading days used in each Stage 2 training window.
- `early_stopping = false` - early stopping is disabled in this default setup.
- `validation_freq = 10` - when validation is used, evaluate every 10 epochs.
- `save_plots = false` - if `true`, save training/diagnostic plots to the run directory.
- `gpu_data = false` - keep data tensors on CPU until needed instead of preloading everything to GPU memory.

`evaluation` section:

- `start_date = 2004-01-02` - first trading day included in the Stage 2 backtest.
- `end_date = 2016-12-30` - last trading day included in the Stage 2 backtest.
- `use_comp_mtx = true` - map residual-space weights back to asset-space weights using the Stage 1 composition matrix.
- `holding_days = 1` - portfolio holding period in trading days.
- `initial_t = 0` - start from the first Stage 2 subperiod.
- `disable_prefilter = true` - skip the older prefilter shortcut and rely on the cleaned artifact-based pipeline.
- `filter_assets_in_comp_mtx = false` - do not apply an extra asset filter inside the composition-matrix mapping step.
- `weight_policy.name = normal` - use the standard weight-construction rule.
- `weight_policy.type = residuals` - interpret policy outputs as residual-space weights.
- `constraint.name = none` - no additional hard trading constraint is applied.
- `cost_model.name = zero` - use the zero-cost model.
- `cost_model.trans_cost = 0.0` - proportional transaction cost is set to zero.
- `cost_model.hold_cost = 0.0` - holding cost is set to zero.
- `cost_model.apply_during_training = false` - costs are not injected into the training loss.
- `objective.name = sharpe` - optimize the Sharpe-ratio-style objective.

#### Common CA experiment modifications

- To test another number of factors, change `model.num_factors` and update the `run_name` and `results_tag` so the new experiment writes into a separate folder.
- To switch from CA2 to CA1 or CA3, change `model.options.ca_level` and, for clarity, also update `preset`, `artifact_tag`, `run_name`, and `results_tag`.
- To compare expanding versus rolling CA estimation, change `model.options.train_window_mode`.
- To change the CA validation block length, modify `model.options.validation_months`.
- To train CA longer or shorter, change `model.options.max_epochs`.
- To change the CA mini-batch size, change `model.options.batch_size_months`.
- To change the CA optimizer learning rate, change `model.options.learning_rate`.
- To change the practical missing-characteristic rule, change `model.options.use_non_nan_chars_filter`.
- To change the Stage 2 model complexity, modify `policy.params.filter_numbers`, `policy.params.attention_heads`, and `policy.params.hidden_units_factor`.
- To train Stage 2 longer, change `training.num_epochs`.
- To run on CPU, change `runtime.device` from `cuda` to `cpu`.

## Config philosophy

The cleaned config tree has two layers:

- `configs/base/`
  - reusable defaults for Stage 1 data settings, IPCA, CA, and Stage 2
    CNNTransformer settings
- `configs/runnable/`
  - only the submission-ready entry points that a reader is expected to run

This keeps the repository much easier to browse than the previous
experiment-by-experiment config layout.

## Results shipped with the repo

The directory:

- `results/`

contains a compact summary file:

- `results/dlsa_experiment_sr_summary.csv`

which records the Sharpe ratios for the completed `IPCA / CA1 / CA2 / CA3`
experiments across the tested `K` values.

## Optional research utilities

The following scripts are kept because they were useful during the research
process, but they are not required for the three main submission workflows:

- `build_composite_rank.py`
- `recover_stage2_outputs.py`
- `stage1_sensitivity.py`

## Data and dependencies

Install the Python dependencies listed in:

- `requirements.txt`

Then place the required raw input files under:

- `data/`

The project is designed so that, once the data is present, the repo can be
copied to another machine and run directly from this directory.
