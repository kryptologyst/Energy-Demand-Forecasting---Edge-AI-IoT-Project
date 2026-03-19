"""Test suite for energy demand forecasting system."""

import pytest
import numpy as np
import torch
import pandas as pd
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.lstm_forecaster import (
    EnergyForecastingPipeline,
    LSTMForecaster,
    QuantizedLSTM,
    generate_synthetic_data,
    set_deterministic_seed,
)
from export.model_compression import ModelCompressor, ModelExporter
from pipelines.data_pipeline import SensorSimulator, SensorReading, DataPipeline
from utils.evaluation import ModelEvaluator, EnergySpecificMetrics


class TestLSTMForecaster:
    """Test cases for LSTM forecaster."""
    
    def test_model_creation(self):
        """Test model creation and initialization."""
        model = LSTMForecaster(
            input_size=1,
            hidden_size=32,
            num_layers=2,
            dropout=0.2
        )
        
        assert isinstance(model, LSTMForecaster)
        assert model.hidden_size == 32
        assert model.num_layers == 2
        
        # Test forward pass
        x = torch.randn(1, 7, 1)
        output = model(x)
        
        assert output.shape == (1, 1)
        assert isinstance(output, torch.Tensor)
    
    def test_model_parameters(self):
        """Test model parameter count."""
        model = LSTMForecaster(hidden_size=64, num_layers=2)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        assert total_params > 0
        assert trainable_params > 0
        assert total_params == trainable_params  # All parameters should be trainable
    
    def test_bidirectional_lstm(self):
        """Test bidirectional LSTM configuration."""
        model = LSTMForecaster(
            hidden_size=32,
            num_layers=1,
            bidirectional=True
        )
        
        x = torch.randn(1, 7, 1)
        output = model(x)
        
        assert output.shape == (1, 1)


class TestQuantizedLSTM:
    """Test cases for quantized LSTM."""
    
    def test_quantization_wrapper(self):
        """Test quantization wrapper creation."""
        base_model = LSTMForecaster(hidden_size=32)
        quantized_model = QuantizedLSTM(base_model, quantization_bits=8)
        
        assert isinstance(quantized_model, QuantizedLSTM)
        assert quantized_model.quantization_bits == 8
        
        # Test forward pass
        x = torch.randn(1, 7, 1)
        output = quantized_model(x)
        
        assert output.shape == (1, 1)


class TestEnergyForecastingPipeline:
    """Test cases for energy forecasting pipeline."""
    
    def setup_method(self):
        """Set up test data."""
        set_deterministic_seed(42)
        self.test_data = generate_synthetic_data(days=100)
        
    def test_pipeline_creation(self):
        """Test pipeline creation."""
        pipeline = EnergyForecastingPipeline(
            window_size=7,
            hidden_size=32,
            num_layers=1
        )
        
        assert pipeline.window_size == 7
        assert pipeline.hidden_size == 32
        assert pipeline.num_layers == 1
    
    def test_data_preparation(self):
        """Test data preparation."""
        pipeline = EnergyForecastingPipeline(window_size=7)
        
        train_loader, test_loader = pipeline.prepare_data(self.test_data)
        
        assert train_loader is not None
        assert test_loader is not None
        
        # Check data loader properties
        assert len(train_loader) > 0
        assert len(test_loader) > 0
    
    def test_model_creation(self):
        """Test model creation."""
        pipeline = EnergyForecastingPipeline()
        model = pipeline.create_model()
        
        assert model is not None
        assert isinstance(model, LSTMForecaster)
        assert pipeline.model is not None
    
    def test_training(self):
        """Test model training."""
        pipeline = EnergyForecastingPipeline(window_size=7, hidden_size=16)
        
        train_loader, test_loader = pipeline.prepare_data(self.test_data)
        model = pipeline.create_model()
        
        # Train for a few epochs
        history = pipeline.train_model(train_loader, epochs=5)
        
        assert isinstance(history, dict)
        assert "train_loss" in history
        assert len(history["train_loss"]) == 5
        
        # Check that loss decreases
        assert history["train_loss"][-1] < history["train_loss"][0]
    
    def test_evaluation(self):
        """Test model evaluation."""
        pipeline = EnergyForecastingPipeline(window_size=7, hidden_size=16)
        
        train_loader, test_loader = pipeline.prepare_data(self.test_data)
        model = pipeline.create_model()
        pipeline.train_model(train_loader, epochs=5)
        
        metrics = pipeline.evaluate_model(test_loader)
        
        assert isinstance(metrics, dict)
        assert "mse" in metrics
        assert "mae" in metrics
        assert "rmse" in metrics
        assert "r2" in metrics
        
        # Check metric values are reasonable
        assert metrics["mse"] > 0
        assert metrics["mae"] > 0
        assert metrics["rmse"] > 0
    
    def test_prediction(self):
        """Test model prediction."""
        pipeline = EnergyForecastingPipeline(window_size=7, hidden_size=16)
        
        train_loader, test_loader = pipeline.prepare_data(self.test_data)
        model = pipeline.create_model()
        pipeline.train_model(train_loader, epochs=5)
        
        # Test prediction on new data
        new_data = self.test_data[-10:]  # Last 10 days
        predictions = pipeline.predict(new_data)
        
        assert isinstance(predictions, np.ndarray)
        assert len(predictions) > 0
        
        # Check prediction values are reasonable
        assert np.all(predictions > 0)  # Energy consumption should be positive


class TestModelCompressor:
    """Test cases for model compression."""
    
    def setup_method(self):
        """Set up test model."""
        self.model = LSTMForecaster(hidden_size=32)
        self.compressor = ModelCompressor()
    
    def test_model_size_calculation(self):
        """Test model size calculation."""
        size_metrics = self.compressor.get_model_size(self.model)
        
        assert isinstance(size_metrics, dict)
        assert "total_mb" in size_metrics
        assert "num_parameters" in size_metrics
        assert size_metrics["total_mb"] > 0
        assert size_metrics["num_parameters"] > 0
    
    def test_quantization(self):
        """Test model quantization."""
        calibration_data = torch.randn(10, 7, 1)
        
        quantized_model = self.compressor.quantize_model(
            self.model,
            calibration_data,
            method='dynamic',
            bits=8
        )
        
        assert quantized_model is not None
        assert quantized_model != self.model  # Should be different object
    
    def test_pruning(self):
        """Test model pruning."""
        original_size = self.compressor.get_model_size(self.model)["num_parameters"]
        
        pruned_model = self.compressor.prune_model(
            self.model,
            sparsity=0.2,
            method='magnitude'
        )
        
        pruned_size = self.compressor.get_model_size(pruned_model)["num_parameters"]
        
        # Pruned model should have fewer parameters
        assert pruned_size < original_size
    
    def test_distillation(self):
        """Test knowledge distillation."""
        # Create teacher and student models
        teacher_model = LSTMForecaster(hidden_size=64)
        student_model = LSTMForecaster(hidden_size=32)
        
        # Create dummy data loader
        data = generate_synthetic_data(days=50)
        pipeline = EnergyForecastingPipeline(window_size=7)
        train_loader, _ = pipeline.prepare_data(data)
        
        # Test distillation
        distilled_model = self.compressor.distill_model(
            teacher_model,
            student_model,
            train_loader,
            epochs=2  # Short training for test
        )
        
        assert distilled_model is not None


class TestModelExporter:
    """Test cases for model export."""
    
    def setup_method(self):
        """Set up test model."""
        self.model = LSTMForecaster(hidden_size=32)
        self.exporter = ModelExporter()
    
    def test_onnx_export(self):
        """Test ONNX export."""
        input_shape = (1, 7, 1)
        output_path = "test_model.onnx"
        
        try:
            exported_path = self.exporter.export_to_onnx(
                self.model,
                input_shape,
                output_path
            )
            
            assert exported_path == output_path
            assert Path(output_path).exists()
            
        finally:
            # Clean up
            if Path(output_path).exists():
                Path(output_path).unlink()


class TestSensorSimulator:
    """Test cases for sensor simulator."""
    
    def test_sensor_creation(self):
        """Test sensor simulator creation."""
        sensor = SensorSimulator(
            device_id="test_device",
            base_consumption=50.0,
            seasonal_amplitude=10.0
        )
        
        assert sensor.device_id == "test_device"
        assert sensor.base_consumption == 50.0
        assert sensor.seasonal_amplitude == 10.0
    
    def test_reading_generation(self):
        """Test sensor reading generation."""
        sensor = SensorSimulator(device_id="test_device")
        
        reading = sensor.generate_reading()
        
        assert isinstance(reading, SensorReading)
        assert reading.device_id == "test_device"
        assert reading.energy_consumption > 0
        assert reading.temperature is not None
        assert reading.humidity is not None
        assert reading.occupancy is not None
    
    def test_reading_consistency(self):
        """Test reading consistency over time."""
        sensor = SensorSimulator(device_id="test_device")
        
        readings = []
        for _ in range(10):
            readings.append(sensor.generate_reading())
        
        # Check that timestamps are increasing
        timestamps = [r.timestamp for r in readings]
        for i in range(1, len(timestamps)):
            assert timestamps[i] > timestamps[i-1]
        
        # Check that energy consumption values are reasonable
        energy_values = [r.energy_consumption for r in readings]
        assert all(val > 0 for val in energy_values)
        assert all(val < 200 for val in energy_values)  # Reasonable upper bound


class TestDataPipeline:
    """Test cases for data pipeline."""
    
    def setup_method(self):
        """Set up test pipeline."""
        self.pipeline = DataPipeline(window_size=7, buffer_size=100)
    
    def test_pipeline_creation(self):
        """Test pipeline creation."""
        assert self.pipeline.window_size == 7
        assert self.pipeline.buffer_size == 100
    
    def test_sensor_reading_addition(self):
        """Test adding sensor readings."""
        reading = SensorReading(
            timestamp=pd.Timestamp.now(),
            device_id="test_device",
            energy_consumption=50.0
        )
        
        self.pipeline.add_sensor_reading(reading)
        
        assert len(self.pipeline.historical_data) == 1
        assert self.pipeline.historical_data[0] == reading
    
    def test_feature_extraction(self):
        """Test feature extraction."""
        # Add some readings
        for i in range(10):
            reading = SensorReading(
                timestamp=pd.Timestamp.now() + pd.Timedelta(minutes=i*15),
                device_id="test_device",
                energy_consumption=50.0 + i
            )
            self.pipeline.add_sensor_reading(reading)
        
        features = self.pipeline.get_features()
        
        assert isinstance(features, np.ndarray)
        if len(features) > 0:
            assert features.shape[1] == 5  # 5 features: energy, hour_sin, hour_cos, dow_sin, dow_cos


class TestModelEvaluator:
    """Test cases for model evaluator."""
    
    def setup_method(self):
        """Set up test evaluator."""
        self.evaluator = ModelEvaluator()
        self.model = LSTMForecaster(hidden_size=32)
    
    def test_accuracy_evaluation(self):
        """Test accuracy evaluation."""
        y_true = np.array([50.0, 55.0, 60.0, 45.0])
        y_pred = np.array([52.0, 53.0, 58.0, 47.0])
        
        metrics = self.evaluator.evaluate_accuracy(y_true, y_pred)
        
        assert isinstance(metrics, dict)
        assert "mse" in metrics
        assert "mae" in metrics
        assert "rmse" in metrics
        assert "r2" in metrics
        assert "mape_percent" in metrics
        
        # Check metric values are reasonable
        assert metrics["mse"] > 0
        assert metrics["mae"] > 0
        assert metrics["rmse"] > 0
    
    def test_edge_performance_evaluation(self):
        """Test edge performance evaluation."""
        input_shape = (1, 7, 1)
        
        metrics = self.evaluator.evaluate_edge_performance(
            self.model,
            input_shape,
            num_runs=10,
            warmup_runs=2
        )
        
        assert isinstance(metrics, dict)
        assert "latency_mean_ms" in metrics
        assert "throughput_fps" in metrics
        assert "peak_memory_mb" in metrics
        
        # Check metric values are reasonable
        assert metrics["latency_mean_ms"] > 0
        assert metrics["throughput_fps"] > 0
    
    def test_model_size_evaluation(self):
        """Test model size evaluation."""
        metrics = self.evaluator.evaluate_model_size(self.model)
        
        assert isinstance(metrics, dict)
        assert "total_mb" in metrics
        assert "num_parameters" in metrics
        assert metrics["total_mb"] > 0
        assert metrics["num_parameters"] > 0


class TestEnergySpecificMetrics:
    """Test cases for energy-specific metrics."""
    
    def test_peak_demand_accuracy(self):
        """Test peak demand accuracy calculation."""
        y_true = np.array([50.0, 60.0, 70.0, 80.0])
        y_pred = np.array([52.0, 58.0, 72.0, 78.0])
        
        accuracy = EnergySpecificMetrics.peak_demand_accuracy(y_true, y_pred)
        
        assert isinstance(accuracy, float)
        assert 0 <= accuracy <= 1
    
    def test_load_factor_accuracy(self):
        """Test load factor accuracy calculation."""
        y_true = np.array([50.0, 60.0, 70.0, 80.0])
        y_pred = np.array([52.0, 58.0, 72.0, 78.0])
        
        accuracy = EnergySpecificMetrics.load_factor_accuracy(y_true, y_pred)
        
        assert isinstance(accuracy, float)
        assert 0 <= accuracy <= 1
    
    def test_demand_variability_accuracy(self):
        """Test demand variability accuracy calculation."""
        y_true = np.array([50.0, 60.0, 70.0, 80.0])
        y_pred = np.array([52.0, 58.0, 72.0, 78.0])
        
        accuracy = EnergySpecificMetrics.demand_variability_accuracy(y_true, y_pred)
        
        assert isinstance(accuracy, float)
        assert 0 <= accuracy <= 1
    
    def test_energy_efficiency_score(self):
        """Test energy efficiency score calculation."""
        y_true = np.array([50.0, 60.0, 70.0, 80.0])
        y_pred = np.array([52.0, 58.0, 72.0, 78.0])
        
        score = EnergySpecificMetrics.energy_efficiency_score(
            y_true, y_pred, model_size_mb=10.0, latency_ms=50.0
        )
        
        assert isinstance(score, float)
        assert 0 <= score <= 1


class TestDataGeneration:
    """Test cases for data generation."""
    
    def test_synthetic_data_generation(self):
        """Test synthetic data generation."""
        data = generate_synthetic_data(days=30)
        
        assert isinstance(data, np.ndarray)
        assert len(data) == 30
        assert all(val > 0 for val in data)  # All values should be positive
    
    def test_deterministic_seed(self):
        """Test deterministic seeding."""
        set_deterministic_seed(42)
        data1 = generate_synthetic_data(days=10)
        
        set_deterministic_seed(42)
        data2 = generate_synthetic_data(days=10)
        
        # Should be identical with same seed
        np.testing.assert_array_equal(data1, data2)
    
    def test_data_variability(self):
        """Test data variability with different seeds."""
        set_deterministic_seed(42)
        data1 = generate_synthetic_data(days=10)
        
        set_deterministic_seed(123)
        data2 = generate_synthetic_data(days=10)
        
        # Should be different with different seeds
        assert not np.array_equal(data1, data2)


# Integration tests
class TestIntegration:
    """Integration tests for the complete system."""
    
    def test_end_to_end_pipeline(self):
        """Test complete end-to-end pipeline."""
        # Generate data
        data = generate_synthetic_data(days=100)
        
        # Create pipeline
        pipeline = EnergyForecastingPipeline(window_size=7, hidden_size=32)
        
        # Prepare data
        train_loader, test_loader = pipeline.prepare_data(data)
        
        # Train model
        model = pipeline.create_model()
        pipeline.train_model(train_loader, epochs=5)
        
        # Evaluate model
        metrics = pipeline.evaluate_model(test_loader)
        
        # Make predictions
        predictions = pipeline.predict(data[-10:])
        
        # Check results
        assert metrics["r2"] > 0  # Should have some predictive power
        assert len(predictions) > 0
        assert all(pred > 0 for pred in predictions)
    
    def test_model_compression_pipeline(self):
        """Test model compression pipeline."""
        # Generate data and train baseline model
        data = generate_synthetic_data(days=100)
        pipeline = EnergyForecastingPipeline(window_size=7, hidden_size=32)
        
        train_loader, test_loader = pipeline.prepare_data(data)
        model = pipeline.create_model()
        pipeline.train_model(train_loader, epochs=5)
        
        # Test compression
        compressor = ModelCompressor()
        
        # Test quantization
        calibration_data = torch.randn(10, 7, 1)
        quantized_model = compressor.quantize_model(
            pipeline.model, calibration_data, method='dynamic'
        )
        
        # Test pruning
        pruned_model = compressor.prune_model(
            pipeline.model, sparsity=0.2, method='magnitude'
        )
        
        # Check that compressed models are different
        assert quantized_model != pipeline.model
        assert pruned_model != pipeline.model


if __name__ == "__main__":
    pytest.main([__file__])
