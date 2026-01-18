# JIT-Transformer: Household Energy Consumption Forecasting

A PyTorch implementation reproducing the paper ["Just In Time Transformers for Household Energy Consumption Forecasting"](https://arxiv.org/abs/2410.16881) by Benali et al. This repository contains code for multi-day energy consumption forecasting based on time series data using JITtrans model.

## 📊 Project Overview

This project implements a specialized Just in time transformer architecture that trains seven separate models to forecast household electricity consumption for 1-7 days ahead. The approach uses a 30-day historical window to predict future consumption patterns with high accuracy.

**Key Features:**
- Multi-horizon forecasting (1-7 days ahead)
- Transformer-based architecture with specialized models per forecast day
- Real-world dataset from UCI Machine Learning Repository
- Comprehensive evaluation metrics (MAE, RMSE, R²)
- Visualization tools for predictions and performance analysis

## 🎯 Performance Results

Performance metrics achieved with 80 epochs and batch size 32:

| Day | MAE (kWh) | RMSE (kWh) | R² Score | Assessment |
|-----|-----------|------------|----------|------------|
| 1   | 1,918     | 2,376      | 0.9879   | Excellent  |
| 2   | 3,107     | 4,238      | 0.9622   | Excellent  |
| 3   | 4,873     | 6,495      | 0.9129   | Very Good  |
| 4   | 6,962     | 9,271      | 0.8257   | Good       |
| 5   | 8,189     | 10,946     | 0.7605   | Good       |
| 6   | 9,448     | 12,611     | 0.6859   | Moderate   |
| 7   | 10,239    | 14,373     | 0.5963   | Moderate   |
| **Avg** | **6,391** | **8,616** | **0.8188** | **Strong** |

**Key Findings:**
- Short-term forecasts (Days 1-2): R² > 0.96 (exceptional accuracy)
- Mid-term forecasts (Days 3-4): R² > 0.82 (strong performance)  
- Long-term forecasts (Days 5-7): R² > 0.60 (moderate accuracy)
- Average R² = 0.82 exceeds industry standard (0.60-0.80)

## 🗂️ Dataset

### Source
This implementation uses the [Individual Household Electric Power Consumption Dataset](https://archive.ics.uci.edu/dataset/235) from UCI Machine Learning Repository (Hebrail & Berard, 2012).

**Dataset Characteristics:**
- 2,075,259 measurements spanning 2006-2010
- Original sampling: 1-minute intervals
- Processed sampling: 1-hour aggregates
- Missing values: 1.25% (removed during preprocessing)
- Synthetic profiles: 3,000 customer households generated

### Data Preparation

Since the original repository did not include the required `cluster_0.parquet` file, I created a preprocessing pipeline:

1. **Download the UCI dataset:**
   ```bash
   # Download household_power_consumption.txt from:
   # https://archive.ics.uci.edu/dataset/235
   ```

2. **Generate the required format:**
   ```bash
   python dataset.py
   ```
   
   This script:
   - Loads the UCI dataset
   - Resamples from minute-level to hourly aggregates
   - Removes missing values
   - Creates 3,000 synthetic customer profiles
   - Generates `cluster_0.parquet` in the required format

## 🚀 Installation

### Prerequisites
- Python 3.8+
- CUDA-enabled GPU (recommended) or CPU

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Vishavjit-Khinda/JIT-Transformer-Paper-Code-Reproduction.git
   cd JIT-Transformer-Paper-Code-Reproduction
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```


## 🎓 Training

### Quick Start

Run the main training script:
```bash
python main.py
```

### Training Configuration

| Parameter | Value | Original Paper |
|-----------|-------|----------------|
| Epochs | 80 | 150 |
| Batch Size | 32 | 64 |
| Encoder Sequence Length | 30 days | 30 days |
| Models Trained | 7 (Days 1-7) | 7 |
| Device | CUDA GPU / CPU | CUDA GPU |


### Training Process

The script will:
1. Load and generate `cluster_0.parquet`
2. Train 7 separate transformer models (one per forecast day)
3. Save models as: `model_1.pth`, `model_2.pth`, ..., `model_7.pth`
4. Generate evaluation plots and performance metrics

## 📁 Project Structure

```
JIT-Transformer/
├── main.py                          # Main training script
├── model.py                         # Transformer architecture
├── dataset.py                       # UCI to parquet converter
├── scaler.pkl                       # Pre-trained scaler
├── requirements.txt                 # Dependencies
├── household_power_consumption.txt  # UCI dataset (download separately)
├── cluster_0.parquet                # Processed dataset (will be generated/ not uploaded due to large size)
├── models/                          # Saved models directory
│   ├── model_1.pth
│   ├── model_2.pth
│   └── ... (through model_7.pth)
└── [Output plots generated after training]
```

## 📈 Output Files

After training completion, the following files are generated:

### Models
- `models/model_1.pth` through `models/model_7.pth` (7 trained models, ~70MB each)

### Processed Dataset
- `cluster_0.parquet`

### Visualizations
- `predictions_days_1_to_4.png` - Days 1-4 forecasts (2×2 grid)
- `predictions_days_5_to_7.png` - Days 5-7 forecasts (2×2 grid)  
- `performance_metrics.png` - MAE, RMSE, R² comparison charts


## 🔧 Modifications from Original Paper

1. **Model Naming Convention:**
   - Changed from: `model_36.pth`, `model_37.pth`, ..., `model_42.pth`
   - Changed to: `model_1.pth`, `model_2.pth`, ..., `model_7.pth`
   - (Simplified indexing for clarity)

2. **Training Epochs:**
   - Reduced to 80 epochs (paper used 150)
   - Provides good balance of accuracy vs. training time

3. **Visualization Enhancements:**
   - Split 7-day plots into two separate figures for readability
   - Added performance metrics bar charts (MAE, RMSE, R²)
   - Enhanced subplot formatting with larger fonts and markers

4. **Dataset Preparation:**
   - Created `dataset.py` to convert UCI data to required parquet format
   - Original repository lacked data preprocessing scripts

## 📚 Citation

If you use this code in your research, please cite the original paper:

```bibtex
@article{benali2024jit,
  title={Just In Time Transformers for Household Energy Consumption Forecasting},
  author={Benali, et al.},
  journal={arXiv preprint arXiv:2410.16881},
  year={2024}
}
```

**Dataset Citation:**
```bibtex
@misc{hebrail2012household,
  author = {Hebrail, Georges and Berard, Alice},
  title = {Individual Household Electric Power Consumption},
  year = {2012},
  publisher = {UCI Machine Learning Repository},
  url = {https://archive.ics.uci.edu/dataset/235}
}
```

## 🙏 Acknowledgments

- Original paper authors: Benali et al.
- UCI Machine Learning Repository for the household power consumption dataset

## 📧 Contact

For questions or suggestions, please contact:
- Email: vishavjit.khinda@gmail.com
- LinkedIn: [linkedin.com/in/vishavjit-khinda](https://linkedin.com/in/vishavjit-khinda)
