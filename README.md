# Energy Demand Forecasting - Edge AI & IoT Project

A comprehensive Edge AI system for energy demand forecasting with model compression, IoT integration, and edge deployment capabilities.

## ⚠️ IMPORTANT DISCLAIMER

**THIS IS A RESEARCH/EDUCATIONAL PROJECT ONLY**

This system is **NOT intended for safety-critical applications** or production use. The models and predictions should not be used for actual energy grid management or critical infrastructure decisions without proper validation and safety measures.

## Project Overview

This project demonstrates a complete Edge AI pipeline for energy demand forecasting, featuring:

- **LSTM-based forecasting models** with multiple compression techniques
- **IoT sensor simulation** and real-time data processing
- **Model optimization** for edge deployment (quantization, pruning, distillation)
- **Multi-platform export** (ONNX, TFLite, CoreML, OpenVINO)
- **Comprehensive evaluation** with accuracy and edge performance metrics
- **Interactive demo** with live simulation and visualization

## Project Structure

```
├── src/                          # Source code
│   ├── models/                   # Model implementations
│   │   └── lstm_forecaster.py    # Core LSTM forecasting model
│   ├── export/                   # Model export utilities
│   │   └── model_compression.py  # Compression and export tools
│   ├── pipelines/                # Data processing pipelines
│   │   └── data_pipeline.py      # IoT data pipeline
│   ├── runtimes/                 # Edge runtime implementations
│   ├── comms/                    # Communication protocols
│   └── utils/                    # Utility functions
│       └── evaluation.py         # Evaluation metrics
├── configs/                      # Configuration files
│   └── training_config.yaml      # Training configuration
├── scripts/                       # Training and deployment scripts
│   └── train.py                  # Main training script
├── demo/                         # Interactive demos
│   └── streamlit_demo.py         # Streamlit dashboard
├── data/                         # Data storage
│   ├── raw/                      # Raw data
│   └── processed/                # Processed data
├── assets/                       # Generated assets
│   ├── models/                   # Exported models
│   └── results/                  # Evaluation results
├── tests/                        # Test suite
├── requirements.txt              # Python dependencies
├── pyproject.toml               # Project configuration
└── README.md                    # This file
```

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kryptologyst/Energy-Demand-Forecasting---Edge-AI-IoT-Project.git
   cd Energy-Demand-Forecasting---Edge-AI-IoT-Project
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

4. **Install development dependencies (optional):**
   ```bash
   pip install -e ".[dev]"
   ```

### Basic Usage

1. **Train models:**
   ```bash
   python scripts/train.py --config configs/training_config.yaml
   ```

2. **Run interactive demo:**
   ```bash
   streamlit run demo/streamlit_demo.py
   ```

3. **Export models only:**
   ```bash
   python scripts/train.py --export-only
   ```

## Model Variants

### Baseline LSTM
- Standard LSTM architecture
- 64 hidden units, 2 layers
- ~50K parameters
- Reference implementation

### Quantized LSTM
- 8-bit dynamic quantization
- ~4x size reduction
- Minimal accuracy loss
- Edge-optimized inference

### Pruned LSTM
- Magnitude-based pruning
- 20% sparsity by default
- Reduced computational load
- Maintained accuracy

### Distilled LSTM
- Knowledge distillation from teacher
- Smaller student model (32 hidden units)
- ~25K parameters
- Fast inference

## 🔧 Configuration

### Training Configuration

Edit `configs/training_config.yaml` to customize:

```yaml
# Model parameters
model:
  window_size: 7          # Days of historical data
  hidden_size: 64         # LSTM hidden size
  num_layers: 2           # Number of LSTM layers
  dropout: 0.2           # Dropout rate
  learning_rate: 0.001    # Learning rate
  batch_size: 32          # Batch size
  epochs: 100            # Training epochs

# Data parameters
data:
  use_synthetic_data: true
  data_days: 365
  base_consumption: 50.0
  seasonal_amplitude: 10.0
  noise_std: 2.0

# Compression settings
compression:
  train_quantized: true
  train_pruned: true
  train_distilled: true
  pruning_sparsity: 0.2
```

### Edge Device Configuration

```yaml
edge_devices:
  raspberry_pi:
    cpu_cores: 4
    memory_mb: 4096
    power_consumption_w: 3.5
  
  jetson_nano:
    cpu_cores: 4
    memory_mb: 4096
    power_consumption_w: 10.0
```

## Evaluation Metrics

### Accuracy Metrics
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error
- **R²**: Coefficient of Determination

### Edge Performance Metrics
- **Latency**: Inference time (p50, p95, p99)
- **Throughput**: Predictions per second
- **Memory Usage**: Peak memory consumption
- **Model Size**: Compressed model size

### Energy-Specific Metrics
- **Peak Demand Accuracy**: Peak prediction accuracy
- **Load Factor Accuracy**: Load factor prediction accuracy
- **Demand Variability Accuracy**: Variability prediction accuracy
- **Energy Efficiency Score**: Combined accuracy/efficiency score

## IoT Integration

### Sensor Simulation
- Realistic energy consumption patterns
- Environmental factors (temperature, humidity)
- Occupancy patterns
- Seasonal variations

### Data Collection
- **MQTT**: Real-time sensor data
- **WebSocket**: Live data streaming
- **CSV Export**: Historical data storage

### Data Pipeline
- Sliding window sequences
- Feature engineering
- Real-time preprocessing
- Edge-optimized data flow

## Deployment Targets

### Supported Formats
- **ONNX**: Cross-platform inference
- **TensorFlow Lite**: Mobile/embedded devices
- **CoreML**: iOS/macOS deployment
- **OpenVINO**: Intel hardware optimization

### Edge Devices
- **Raspberry Pi**: ARM-based SBC
- **Jetson Nano**: NVIDIA edge AI platform
- **Android Devices**: Mobile deployment
- **Generic CPU**: x86/ARM processors

## Interactive Demo

The Streamlit demo provides:

- **Live Dashboard**: Real-time energy monitoring
- **Model Analysis**: Performance comparison
- **Edge Performance**: Device-specific metrics
- **Historical Analysis**: Data exploration

### Running the Demo

```bash
streamlit run demo/streamlit_demo.py
```

Features:
- Interactive parameter tuning
- Real-time visualization
- Model comparison
- Edge device simulation
- Performance profiling

## Testing

### Run Tests
```bash
pytest tests/
```

### Test Coverage
```bash
pytest --cov=src tests/
```

### Linting
```bash
black src/ tests/
ruff check src/ tests/
```

## API Reference

### Core Classes

#### `EnergyForecastingPipeline`
Main pipeline for training and inference.

```python
pipeline = EnergyForecastingPipeline(
    window_size=7,
    hidden_size=64,
    num_layers=2,
    dropout=0.2
)

# Train model
train_loader, test_loader = pipeline.prepare_data(data)
model = pipeline.create_model()
pipeline.train_model(train_loader, epochs=100)

# Make predictions
predictions = pipeline.predict(new_data)
```

#### `ModelCompressor`
Model compression utilities.

```python
compressor = ModelCompressor()

# Quantize model
quantized_model = compressor.quantize_model(
    model, calibration_data, method='dynamic'
)

# Prune model
pruned_model = compressor.prune_model(
    model, sparsity=0.2, method='magnitude'
)
```

#### `DataPipeline`
IoT data processing pipeline.

```python
pipeline = DataPipeline(window_size=7)

# Add sensor reading
reading = SensorReading(timestamp, device_id, energy_consumption)
pipeline.add_sensor_reading(reading)

# Get features for prediction
features = pipeline.get_latest_features()
```

## Research Applications

### Academic Use
- Time series forecasting research
- Edge AI optimization studies
- IoT data processing experiments
- Model compression techniques

### Educational Use
- Machine learning courses
- Edge computing tutorials
- IoT system design
- Energy systems modeling

### Industry Applications
- Smart grid research
- Building energy management
- Industrial IoT prototypes
- Edge AI benchmarking

## Development

### Contributing
1. Fork the repository
2. Create a feature branch
3. Make changes with tests
4. Submit a pull request

### Code Style
- Follow PEP 8 guidelines
- Use type hints
- Add docstrings
- Write comprehensive tests

### Pre-commit Hooks
```bash
pre-commit install
pre-commit run --all-files
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- PyTorch team for the deep learning framework
- Streamlit for the interactive demo framework
- Plotly for visualization capabilities
- The open-source community for various tools and libraries

## Support

For questions, issues, or contributions:

- Create an issue on GitHub
- Check the documentation
- Review the test cases
- Examine the demo code

## Version History

- **v1.0.0**: Initial release with core functionality
- **v1.1.0**: Added model compression techniques
- **v1.2.0**: Enhanced IoT integration
- **v1.3.0**: Improved edge deployment support

---

**Remember: This is a research/educational project. Not for safety-critical applications.**
# Energy-Demand-Forecasting---Edge-AI-IoT-Project
