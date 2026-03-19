"""Main training script for energy demand forecasting."""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from models.lstm_forecaster import (
    EnergyForecastingPipeline,
    generate_synthetic_data,
    set_deterministic_seed,
)
from export.model_compression import ModelCompressor, ModelExporter
from utils.evaluation import ModelEvaluator, ModelComparison, EnergySpecificMetrics

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Configuration dictionary.
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_baseline_model(config: Dict) -> EnergyForecastingPipeline:
    """Train baseline LSTM model.
    
    Args:
        config: Training configuration.
        
    Returns:
        Trained pipeline.
    """
    logger.info("Training baseline LSTM model...")
    
    # Set random seed
    set_deterministic_seed(config.get('seed', 42))
    
    # Generate or load data
    if config.get('use_synthetic_data', True):
        data = generate_synthetic_data(
            days=config.get('data_days', 365),
            base_pattern=config.get('base_consumption', 50.0),
            amplitude=config.get('seasonal_amplitude', 10.0),
            noise_std=config.get('noise_std', 2.0),
            seed=config.get('seed', 42)
        )
    else:
        # Load real data from file
        data_path = config.get('data_path', 'data/processed/energy_data.csv')
        if os.path.exists(data_path):
            import pandas as pd
            df = pd.read_csv(data_path)
            data = df['energy_consumption'].values
        else:
            logger.warning(f"Data file {data_path} not found, using synthetic data")
            data = generate_synthetic_data()
    
    # Create pipeline
    pipeline = EnergyForecastingPipeline(
        window_size=config.get('window_size', 7),
        hidden_size=config.get('hidden_size', 64),
        num_layers=config.get('num_layers', 2),
        dropout=config.get('dropout', 0.2),
        learning_rate=config.get('learning_rate', 0.001),
        batch_size=config.get('batch_size', 32),
        device=config.get('device', 'cpu')
    )
    
    # Prepare data
    train_loader, test_loader = pipeline.prepare_data(
        data, 
        train_split=config.get('train_split', 0.8)
    )
    
    # Create and train model
    model = pipeline.create_model()
    history = pipeline.train_model(
        train_loader,
        epochs=config.get('epochs', 100),
        validation_loader=test_loader
    )
    
    # Evaluate model
    metrics = pipeline.evaluate_model(test_loader)
    logger.info(f"Baseline model metrics: {metrics}")
    
    return pipeline


def train_compressed_models(config: Dict, baseline_pipeline: EnergyForecastingPipeline) -> Dict[str, EnergyForecastingPipeline]:
    """Train compressed versions of the model.
    
    Args:
        config: Training configuration.
        baseline_pipeline: Baseline trained pipeline.
        
    Returns:
        Dictionary of compressed models.
    """
    logger.info("Training compressed models...")
    
    compressed_models = {}
    compressor = ModelCompressor(device=config.get('device', 'cpu'))
    
    # Get test data for calibration
    test_data = generate_synthetic_data(days=30)  # Small dataset for calibration
    test_loader, _ = baseline_pipeline.prepare_data(test_data, train_split=1.0)
    
    # Quantized model
    if config.get('train_quantized', True):
        logger.info("Creating quantized model...")
        quantized_model = compressor.quantize_model(
            baseline_pipeline.model,
            calibration_data=torch.randn(100, config.get('window_size', 7), 1),
            method='dynamic',
            bits=8
        )
        
        # Create new pipeline with quantized model
        quantized_pipeline = EnergyForecastingPipeline(
            window_size=config.get('window_size', 7),
            hidden_size=config.get('hidden_size', 64),
            num_layers=config.get('num_layers', 2),
            dropout=config.get('dropout', 0.2),
            device=config.get('device', 'cpu')
        )
        quantized_pipeline.model = quantized_model
        quantized_pipeline.scaler = baseline_pipeline.scaler
        
        compressed_models['quantized'] = quantized_pipeline
    
    # Pruned model
    if config.get('train_pruned', True):
        logger.info("Creating pruned model...")
        pruned_model = compressor.prune_model(
            baseline_pipeline.model,
            sparsity=config.get('pruning_sparsity', 0.2),
            method='magnitude'
        )
        
        # Create new pipeline with pruned model
        pruned_pipeline = EnergyForecastingPipeline(
            window_size=config.get('window_size', 7),
            hidden_size=config.get('hidden_size', 64),
            num_layers=config.get('num_layers', 2),
            dropout=config.get('dropout', 0.2),
            device=config.get('device', 'cpu')
        )
        pruned_pipeline.model = pruned_model
        pruned_pipeline.scaler = baseline_pipeline.scaler
        
        compressed_models['pruned'] = pruned_pipeline
    
    # Distilled model (smaller student)
    if config.get('train_distilled', True):
        logger.info("Creating distilled model...")
        
        # Create smaller student model
        student_pipeline = EnergyForecastingPipeline(
            window_size=config.get('window_size', 7),
            hidden_size=config.get('student_hidden_size', 32),  # Smaller
            num_layers=config.get('student_num_layers', 1),     # Fewer layers
            dropout=config.get('dropout', 0.2),
            device=config.get('device', 'cpu')
        )
        
        # Train student model
        student_model = student_pipeline.create_model()
        
        # Distill knowledge from teacher
        distilled_model = compressor.distill_model(
            baseline_pipeline.model,  # Teacher
            student_model,             # Student
            test_loader,
            epochs=config.get('distillation_epochs', 50)
        )
        
        student_pipeline.model = distilled_model
        student_pipeline.scaler = baseline_pipeline.scaler
        
        compressed_models['distilled'] = student_pipeline
    
    return compressed_models


def export_models(config: Dict, models: Dict[str, EnergyForecastingPipeline]) -> None:
    """Export models to various formats.
    
    Args:
        config: Export configuration.
        models: Dictionary of trained models.
    """
    logger.info("Exporting models...")
    
    exporter = ModelExporter(device=config.get('device', 'cpu'))
    input_shape = (1, config.get('window_size', 7), 1)
    
    # Create export directory
    export_dir = Path(config.get('export_dir', 'assets/models'))
    export_dir.mkdir(parents=True, exist_ok=True)
    
    for model_name, pipeline in models.items():
        logger.info(f"Exporting {model_name} model...")
        
        # Export to ONNX
        onnx_path = export_dir / f"{model_name}_model.onnx"
        exporter.export_to_onnx(
            pipeline.model,
            input_shape,
            str(onnx_path)
        )
        
        # Export to TFLite (if TensorFlow available)
        tflite_path = export_dir / f"{model_name}_model.tflite"
        exporter.export_to_tflite(str(onnx_path), str(tflite_path))
        
        # Export to CoreML (if available)
        coreml_path = export_dir / f"{model_name}_model.mlmodel"
        exporter.export_to_coreml(
            pipeline.model,
            input_shape,
            str(coreml_path)
        )
        
        # Export to OpenVINO (if available)
        openvino_path = export_dir / f"{model_name}_model.xml"
        exporter.export_to_openvino(str(onnx_path), str(openvino_path))


def evaluate_all_models(config: Dict, models: Dict[str, EnergyForecastingPipeline]) -> None:
    """Evaluate all models and create comparison.
    
    Args:
        config: Evaluation configuration.
        models: Dictionary of trained models.
    """
    logger.info("Evaluating all models...")
    
    evaluator = ModelEvaluator(device=config.get('device', 'cpu'))
    comparison = ModelComparison()
    
    # Generate test data
    test_data = generate_synthetic_data(days=100)
    
    for model_name, pipeline in models.items():
        logger.info(f"Evaluating {model_name} model...")
        
        # Prepare test data
        test_loader, _ = pipeline.prepare_data(test_data, train_split=1.0)
        
        # Create evaluation report
        test_tensor = torch.randn(100, config.get('window_size', 7), 1)
        test_labels = torch.randn(100, 1)
        
        report = evaluator.create_evaluation_report(
            pipeline.model,
            test_tensor,
            test_labels,
            (1, config.get('window_size', 7), 1),
            model_name
        )
        
        comparison.add_model_result(report)
    
    # Create leaderboard
    leaderboard = comparison.create_leaderboard()
    logger.info("Model Comparison Leaderboard:")
    logger.info(f"\n{leaderboard}")
    
    # Save results
    results_dir = Path(config.get('results_dir', 'assets/results'))
    results_dir.mkdir(parents=True, exist_ok=True)
    
    comparison.export_results(str(results_dir / 'model_comparison.csv'))
    comparison.plot_comparison(str(results_dir / 'model_comparison.html'))
    
    # Calculate energy-specific metrics
    energy_metrics = {}
    for model_name, pipeline in models.items():
        # Get test predictions
        test_data = generate_synthetic_data(days=30)
        predictions = pipeline.predict(test_data)
        
        if len(predictions) > 0:
            energy_metrics[model_name] = {
                'peak_demand_accuracy': EnergySpecificMetrics.peak_demand_accuracy(
                    test_data[-len(predictions):], predictions
                ),
                'load_factor_accuracy': EnergySpecificMetrics.load_factor_accuracy(
                    test_data[-len(predictions):], predictions
                ),
                'demand_variability_accuracy': EnergySpecificMetrics.demand_variability_accuracy(
                    test_data[-len(predictions):], predictions
                ),
            }
    
    logger.info("Energy-specific metrics:")
    for model_name, metrics in energy_metrics.items():
        logger.info(f"{model_name}: {metrics}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train energy demand forecasting models')
    parser.add_argument('--config', type=str, default='configs/training_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device to use for training (cpu/cuda)')
    parser.add_argument('--export-only', action='store_true',
                       help='Only export models (skip training)')
    
    args = parser.parse_args()
    
    # Load configuration
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        logger.warning(f"Config file {args.config} not found, using defaults")
        config = {}
    
    # Override device if specified
    config['device'] = args.device
    
    # Set up directories
    os.makedirs('assets/models', exist_ok=True)
    os.makedirs('assets/results', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    
    if not args.export_only:
        # Train baseline model
        baseline_pipeline = train_baseline_model(config)
        
        # Train compressed models
        compressed_models = train_compressed_models(config, baseline_pipeline)
        
        # Combine all models
        all_models = {'baseline': baseline_pipeline, **compressed_models}
        
        # Evaluate all models
        evaluate_all_models(config, all_models)
        
        # Export models
        export_models(config, all_models)
        
        logger.info("Training completed successfully!")
        
        # Save final models
        models_dir = Path('assets/models')
        for model_name, pipeline in all_models.items():
            model_path = models_dir / f"{model_name}_pipeline.pth"
            torch.save({
                'model_state_dict': pipeline.model.state_dict(),
                'scaler': pipeline.scaler,
                'config': config
            }, model_path)
            logger.info(f"Saved {model_name} model to {model_path}")
    
    else:
        logger.info("Export-only mode: loading existing models...")
        # Load existing models and export them
        models_dir = Path('assets/models')
        all_models = {}
        
        for model_file in models_dir.glob('*_pipeline.pth'):
            model_name = model_file.stem.replace('_pipeline', '')
            checkpoint = torch.load(model_file, map_location='cpu')
            
            # Recreate pipeline
            pipeline = EnergyForecastingPipeline(
                window_size=checkpoint['config'].get('window_size', 7),
                hidden_size=checkpoint['config'].get('hidden_size', 64),
                num_layers=checkpoint['config'].get('num_layers', 2),
                dropout=checkpoint['config'].get('dropout', 0.2),
                device=config.get('device', 'cpu')
            )
            
            # Load model state
            pipeline.model.load_state_dict(checkpoint['model_state_dict'])
            pipeline.scaler = checkpoint['scaler']
            
            all_models[model_name] = pipeline
        
        if all_models:
            export_models(config, all_models)
            logger.info("Model export completed!")
        else:
            logger.error("No existing models found to export")


if __name__ == "__main__":
    main()
