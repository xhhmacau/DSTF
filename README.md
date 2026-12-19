# DSTF-Bench: A Shift-Aware Benchmark for Time Series Forecasting in Non-Stationary Environments

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25409405.svg)](https://doi.org/10.5281/zenodo.25409405)

This repository provides the official PyTorch implementation of **DSTF-Bench**, a shift-aware benchmark for evaluating time series forecasting models under non-stationary environments.

DSTF-Bench is designed to diagnose not only whether forecasting performance changes under distribution shift, but also which type of shift is responsible. The benchmark follows a moment-centric taxonomy covering:

- **First-order intra-series shifts**: changes in local mean or baseline level.
- **Second-order intra-series shifts**: changes in variance, volatility, or local fluctuation scale.
- **Inter-series dependency shifts**: changes in cross-variable covariance and dependency structure.

The benchmark includes 15 public real-world datasets, unified offline and online evaluation protocols, representative forecasting backbones and online adaptation methods.

## Software archive

The [v1.0.0 release](https://github.com/xhhmacau/DSTF/releases/tag/v1.0.0) contains the code and documentation for the KDD 2027 paper. The archived version is available on Zenodo at [10.5281/zenodo.25409405](https://doi.org/10.5281/zenodo.25409405). See [Data](#data) for dataset downloads and file names.

## News

- **2026-11**: DSTF-Bench was accepted to the **Datasets and Benchmarks Track at ACM KDD 2027**.
- **2026-06**: Initial public release of the DSTF-Bench codebase.

## Code and data reuse

You may use, modify, and redistribute the original DSTF-Bench code and documentation under the [MIT License](LICENSE), including for commercial use. The [third-party notices](THIRD_PARTY_NOTICES.md) identify upstream components and their applicable terms.

The [benchmark datasets](https://github.com/xhhmacau/Datasets) are available for download and use under the applicable dataset-source terms. The [Electricity dataset record on Zenodo](https://zenodo.org/records/21016755) specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the dataset repository for download and citation information.

## Requirements

Python 3.9 or 3.10 is recommended.

```bash
conda create -n dstf python=3.10 -y
conda activate dstf
pip install -r requirements.txt
```

GPU execution is recommended for all experiments. Select visible devices before launching Python:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py ...
```

If multiple GPUs are exposed, `--gpu` indexes the visible devices. For example, with `CUDA_VISIBLE_DEVICES=2,3`, `--gpu 0` uses physical GPU 2 and `--gpu 1` uses physical GPU 3.

## Data

The [dataset repository](https://github.com/xhhmacau/Datasets) contains 14 CSV files and download instructions for the [Electricity dataset on Zenodo](https://doi.org/10.5281/zenodo.21016755). Download only the files needed for your experiment.

The default paths in [settings.py](settings.py) are relative to `./dataset/`. Copy `electricity.csv` and the other files whose names are unchanged directly into that directory. For the following seven files, use the names and subdirectory shown below.

| Path in the dataset repository | Local path in DSTF |
| --- | --- |
| `Airquality/Aoti.csv` | `dataset/BeijingAQ/Aotizhongxin_2015_2025_cleaned.csv` |
| `Airquality/Daxing.csv` | `dataset/BeijingAQ/Daxing_2015_2025_cleaned.csv` |
| `Airquality/Guanyuan.csv` | `dataset/BeijingAQ/Guanyuan_2015_2025_cleaned.csv` |
| `Airquality/Tiantan.csv` | `dataset/BeijingAQ/Tiantan_2015_2025_cleaned.csv` |
| `Airquality/Wanliu.csv` | `dataset/BeijingAQ/Wanliu_2015_2025_cleaned.csv` |
| `Hydrology/mooloolaba_waves.csv` | `dataset/mooloolaba_waves_complete_records.csv` |
| `PublicSafety/CHI_Crime.csv` | `dataset/CHI_Crime_Cleaned_Hourly.csv` |

Example layout:

```text
dataset/
|-- stock.csv
|-- electricity.csv
|-- wind.csv
|-- NYC_Taxi.csv
|-- CHI_Crime_Cleaned_Hourly.csv
|-- mooloolaba_waves_complete_records.csv
|-- saugeen_river.csv
|-- BeijingAQ/
|   |-- Aotizhongxin_2015_2025_cleaned.csv
|   |-- Daxing_2015_2025_cleaned.csv
|   |-- Guanyuan_2015_2025_cleaned.csv
|   |-- Tiantan_2015_2025_cleaned.csv
|   `-- Wanliu_2015_2025_cleaned.csv
|-- beijing.csv
|-- guangzhou.csv
`-- shenyang.csv
```

Each CSV should contain a timestamp column named `date` followed by numerical variables. Dataset-specific target columns, dimensionalities, and frequencies are defined in `settings.py`.

## Benchmark Datasets

DSTF-Bench covers seven application domains and 15 datasets.

| Dataset key | Domain | Frequency | Variables | Target |
| --- | --- | --- | ---: | --- |
| `stock` | Economy | Daily | 8 | `DailyPrice` |
| `NYC_Taxi` | Traffic | 30 minutes | 1 | `Value` |
| `electricity` | Energy | 1 minute | 7 | `Sub_metering_3` |
| `wind` | Energy | 15 minutes | 1 | `windspeed` |
| `BeijingAQ_Aoti` | Air quality | Hourly | 7 | `AQI` |
| `BeijingAQ_Wanliu` | Air quality | Hourly | 7 | `AQI` |
| `BeijingAQ_Daxing` | Air quality | Hourly | 7 | `AQI` |
| `BeijingAQ_Tiantan` | Air quality | Hourly | 7 | `AQI` |
| `BeijingAQ_Guanyuan` | Air quality | Hourly | 7 | `AQI` |
| `beijing` | Agriculture/environment | Hourly | 2 | `shidu` |
| `guangzhou` | Agriculture/environment | Hourly | 2 | `shidu` |
| `shenyang` | Agriculture/environment | Hourly | 2 | `shidu` |
| `CHI_Crime` | Public safety | Hourly | 4 | `THEFT` |
| `Mooloolaba_Waves` | Ocean waves | 30 minutes | 6 | `Hs` |
| `saugeen_river` | Hydrology | Daily | 1 | `flow` |

## Benchmark Protocols

DSTF-Bench evaluates models under two complementary protocols.

| Protocol | Split | Look-back length | Prediction horizons | Evaluation behavior |
| --- | --- | ---: | --- | --- |
| Offline forecasting | 7:1:2 for most datasets; 4:2:4 for Stock | 96 | 96, 192, 336, 720 | Train once, keep parameters fixed during testing |
| Online forecasting | Chronological stream with train/validation/test periods | 96 | 24, 48, 96 | Process samples causally and update only after delayed labels become available |

The offline protocol measures robustness of a fixed trained model under future non-stationarity. The online protocol measures adaptation under temporally ordered streams without future-label leakage. Offline and online numbers should be compared within the same protocol, not directly across protocols, because they use different horizons and update opportunities.

## Supported Methods

### Main Forecasting Backbones

| Family | Models |
| --- | --- |
| Linear | `OLinear`, `DLinear`, `NLinear` |
| Transformer and attention | `Informer`, `Autoformer`, `PatchTST`, `Crossformer`, `DeformableTST` |
| Convolutional and hierarchical | `TCN`, `SCINet`, `MICN` |
| Decomposition, mixing, and non-stationarity-aware | `Leddam`, `duet`, `TimeBridge`, `TimeMixer`, `TimesNet` |
| State space | `S_Mamba` |


## Usage

### Offline Forecasting

Train and evaluate a fixed forecasting model:

```bash
CUDA_VISIBLE_DEVICES=0 python -u run.py \
  --learning_environment offline \
  --model DLinear \
  --dataset stock \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --itr 1 \
  --train_epochs 10 \
  --batch_size 32 \
  --learning_rate 0.0001 \
  --gpu 0
```

### Online Forecasting

Run causal online updating:

```bash
CUDA_VISIBLE_DEVICES=0 python -u run.py \
  --learning_environment online \
  --model NLinear \
  --dataset stock \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 24 \
  --itr 1 \
  --train_epochs 1 \
  --batch_size 32 \
  --online_learning_rate 0.0001 \
  --gpu 0
```



## Important Arguments

| Argument | Description |
| --- | --- |
| `--learning_environment` | `offline` for fixed-parameter forecasting, `online` for causal stream adaptation |
| `--model` | Forecasting backbone name |
| `--dataset` | Dataset key defined in `settings.py` |
| `--root_path` | Dataset root path, default `./dataset/` |
| `--features` | Forecasting task: `M`, `S`, or `MS` |
| `--target` | Target column for `S` or `MS` tasks |
| `--seq_len` | Look-back length |
| `--label_len` | Decoder warm-up length for encoder-decoder models |
| `--pred_len` | Forecasting horizon |
| `--online_method` | Online adaptation method |
| `--normalization` | Optional normalization wrapper, such as `revin` or `san` |
| `--itr` | Number of repeated runs |
| `--checkpoints` | Checkpoint directory, default `./checkpoints/` |
| `--gpu` | Index of the visible GPU to use |

## Outputs

Experiment outputs are written to:

```text
checkpoints/   # saved model checkpoints
results/       # CSV metric summaries
```


## Repository Structure

```text
DSTF-Bench/
|-- run.py
|-- settings.py
|-- requirements.txt
|-- dataset/
|-- data_provider/
|   |-- offline/
|   `-- online/
|-- exp/
|   |-- offline_exp/
|   `-- online_exp/
|-- models/
|-- layers/
|-- adapter/
`-- utils/
```

## Citation

If you use DSTF-Bench, its code, or its datasets in your research, please cite our paper.

```bibtex
@inproceedings{xu2027dstfbench,
  author    = {Haihua Xu and
               Jianpeng Zhao and
               He Zhang and
               Haoyuan Luo and
               Ziyue Peng and
               Qian Cheng and
               Pengyang Wang},
  title     = {{DSTF-Bench}: A Shift-Aware Benchmark for Time Series Forecasting in Non-Stationary Environments},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  year      = {2027},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  location  = {San Jose, CA, USA},
  series    = {KDD '27},
  doi       = {10.1145/3862868.3871590},
  url       = {https://doi.org/10.1145/3862868.3871590}
}
```

## Acknowledgement

This repository builds on the open-source time series forecasting ecosystem. We thank the authors of the forecasting models and benchmark repositories that made reproducible TSF research possible.
