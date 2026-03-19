#!/usr/bin/env python3
"""Deployment script for energy demand forecasting models."""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import yaml

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from models.lstm_forecaster import EnergyForecastingPipeline
from export.model_compression import ModelExporter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_model(model_path: str) -> EnergyForecastingPipeline:
    """Load a trained model from checkpoint.
    
    Args:
        model_path: Path to model checkpoint.
        
    Returns:
        Loaded pipeline.
    """
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Recreate pipeline
    pipeline = EnergyForecastingPipeline(
        window_size=checkpoint['config'].get('window_size', 7),
        hidden_size=checkpoint['config'].get('hidden_size', 64),
        num_layers=checkpoint['config'].get('num_layers', 2),
        dropout=checkpoint['config'].get('dropout', 0.2),
        device='cpu'
    )
    
    # Load model state
    pipeline.model.load_state_dict(checkpoint['model_state_dict'])
    pipeline.scaler = checkpoint['scaler']
    
    logger.info(f"Loaded model from {model_path}")
    return pipeline


def deploy_model(
    model_path: str,
    output_dir: str,
    target_formats: List[str] = None,
    device_config: Dict = None
) -> None:
    """Deploy model to various edge formats.
    
    Args:
        model_path: Path to trained model.
        output_dir: Output directory for deployed models.
        target_formats: List of target formats.
        device_config: Device-specific configuration.
    """
    if target_formats is None:
        target_formats = ['onnx', 'tflite', 'coreml']
    
    if device_config is None:
        device_config = {
            'input_shape': (1, 7, 1),
            'opset_version': 11
        }
    
    # Load model
    pipeline = load_model(model_path)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize exporter
    exporter = ModelExporter(device='cpu')
    
    # Export to different formats
    for format_type in target_formats:
        logger.info(f"Exporting to {format_type} format...")
        
        try:
            if format_type == 'onnx':
                onnx_path = output_path / f"model.onnx"
                exporter.export_to_onnx(
                    pipeline.model,
                    device_config['input_shape'],
                    str(onnx_path),
                    opset_version=device_config.get('opset_version', 11)
                )
                logger.info(f"Exported ONNX model to {onnx_path}")
                
            elif format_type == 'tflite':
                # First export to ONNX, then convert to TFLite
                onnx_path = output_path / "temp_model.onnx"
                exporter.export_to_onnx(
                    pipeline.model,
                    device_config['input_shape'],
                    str(onnx_path)
                )
                
                tflite_path = output_path / "model.tflite"
                exporter.export_to_tflite(str(onnx_path), str(tflite_path))
                
                # Clean up temporary ONNX file
                if onnx_path.exists():
                    onnx_path.unlink()
                
                logger.info(f"Exported TFLite model to {tflite_path}")
                
            elif format_type == 'coreml':
                coreml_path = output_path / "model.mlmodel"
                exporter.export_to_coreml(
                    pipeline.model,
                    device_config['input_shape'],
                    str(coreml_path)
                )
                logger.info(f"Exported CoreML model to {coreml_path}")
                
            elif format_type == 'openvino':
                # First export to ONNX, then convert to OpenVINO
                onnx_path = output_path / "temp_model.onnx"
                exporter.export_to_onnx(
                    pipeline.model,
                    device_config['input_shape'],
                    str(onnx_path)
                )
                
                openvino_path = output_path / "model.xml"
                exporter.export_to_openvino(str(onnx_path), str(openvino_path))
                
                # Clean up temporary ONNX file
                if onnx_path.exists():
                    onnx_path.unlink()
                
                logger.info(f"Exported OpenVINO model to {openvino_path}")
                
        except Exception as e:
            logger.error(f"Failed to export to {format_type}: {e}")
    
    # Save model metadata
    metadata = {
        'model_path': model_path,
        'window_size': pipeline.window_size,
        'hidden_size': pipeline.hidden_size,
        'num_layers': pipeline.num_layers,
        'dropout': pipeline.dropout,
        'target_formats': target_formats,
        'device_config': device_config,
        'deployment_timestamp': torch.datetime.now().isoformat()
    }
    
    metadata_path = output_path / "deployment_metadata.yaml"
    with open(metadata_path, 'w') as f:
        yaml.dump(metadata, f, default_flow_style=False)
    
    logger.info(f"Saved deployment metadata to {metadata_path}")


def create_device_config(device_type: str) -> Dict:
    """Create device-specific configuration.
    
    Args:
        device_type: Type of edge device.
        
    Returns:
        Device configuration dictionary.
    """
    configs = {
        'raspberry_pi': {
            'input_shape': (1, 7, 1),
            'opset_version': 11,
            'quantize': True,
            'optimize_for_mobile': True
        },
        'jetson_nano': {
            'input_shape': (1, 7, 1),
            'opset_version': 11,
            'quantize': False,
            'optimize_for_mobile': False
        },
        'android': {
            'input_shape': (1, 7, 1),
            'opset_version': 11,
            'quantize': True,
            'optimize_for_mobile': True
        },
        'ios': {
            'input_shape': (1, 7, 1),
            'opset_version': 11,
            'quantize': True,
            'optimize_for_mobile': True
        },
        'generic': {
            'input_shape': (1, 7, 1),
            'opset_version': 11,
            'quantize': False,
            'optimize_for_mobile': False
        }
    }
    
    return configs.get(device_type, configs['generic'])


def main():
    """Main deployment function."""
    parser = argparse.ArgumentParser(description='Deploy energy demand forecasting models')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--output', type=str, default='deployed_models',
                       help='Output directory for deployed models')
    parser.add_argument('--formats', nargs='+', 
                       choices=['onnx', 'tflite', 'coreml', 'openvino'],
                       default=['onnx', 'tflite', 'coreml'],
                       help='Target deployment formats')
    parser.add_argument('--device', type=str,
                       choices=['raspberry_pi', 'jetson_nano', 'android', 'ios', 'generic'],
                       default='generic',
                       help='Target edge device type')
    parser.add_argument('--config', type=str,
                       help='Path to deployment configuration file')
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = create_device_config(args.device)
    
    # Deploy model
    deploy_model(
        model_path=args.model,
        output_dir=args.output,
        target_formats=args.formats,
        device_config=config
    )
    
    logger.info("Model deployment completed successfully!")


if __name__ == "__main__":
    main()
