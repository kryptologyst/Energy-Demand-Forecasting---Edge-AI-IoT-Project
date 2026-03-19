"""Model compression and optimization utilities for edge deployment."""

import logging
import os
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.quantization import quantize_dynamic, quantize_static
import onnx
import onnxruntime as ort
from sklearn.metrics import mean_squared_error

logger = logging.getLogger(__name__)


class ModelCompressor:
    """Model compression utilities for edge deployment.
    
    Supports quantization, pruning, and knowledge distillation techniques.
    """
    
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
    def quantize_model(
        self, 
        model: nn.Module, 
        calibration_data: torch.Tensor,
        method: str = "dynamic",
        bits: int = 8
    ) -> nn.Module:
        """Quantize a model for edge deployment.
        
        Args:
            model: PyTorch model to quantize.
            calibration_data: Data for calibration (static quantization only).
            method: Quantization method ('dynamic' or 'static').
            bits: Number of bits for quantization (8 or 4).
            
        Returns:
            Quantized model.
        """
        model.eval()
        
        if method == "dynamic":
            if bits == 8:
                quantized_model = quantize_dynamic(
                    model, {nn.LSTM, nn.Linear}, dtype=torch.qint8
                )
            elif bits == 4:
                quantized_model = quantize_dynamic(
                    model, {nn.LSTM, nn.Linear}, dtype=torch.qint4
                )
            else:
                raise ValueError(f"Unsupported bit width: {bits}")
                
        elif method == "static":
            # Prepare model for static quantization
            model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
            torch.quantization.prepare(model, inplace=True)
            
            # Calibrate with provided data
            with torch.no_grad():
                for batch in calibration_data:
                    model(batch.to(self.device))
            
            # Convert to quantized model
            quantized_model = torch.quantization.convert(model)
            
        else:
            raise ValueError(f"Unsupported quantization method: {method}")
        
        logger.info(f"Model quantized using {method} quantization ({bits}-bit)")
        return quantized_model
    
    def prune_model(
        self, 
        model: nn.Module, 
        sparsity: float = 0.2,
        method: str = "magnitude"
    ) -> nn.Module:
        """Prune a model to reduce size and improve efficiency.
        
        Args:
            model: PyTorch model to prune.
            sparsity: Fraction of weights to prune (0.0 to 1.0).
            method: Pruning method ('magnitude', 'structured', 'random').
            
        Returns:
            Pruned model.
        """
        model.eval()
        
        if method == "magnitude":
            # Global magnitude-based pruning
            parameters_to_prune = []
            for name, module in model.named_modules():
                if isinstance(module, (nn.Linear, nn.LSTM)):
                    parameters_to_prune.append((module, 'weight'))
            
            prune.global_unstructured(
                parameters_to_prune,
                pruning_method=prune.L1Unstructured,
                amount=sparsity,
            )
            
        elif method == "structured":
            # Structured pruning for LSTM layers
            for name, module in model.named_modules():
                if isinstance(module, nn.LSTM):
                    prune.ln_structured(
                        module, name='weight_ih_l0', amount=sparsity, n=2, dim=0
                    )
                    prune.ln_structured(
                        module, name='weight_hh_l0', amount=sparsity, n=2, dim=0
                    )
                    
        elif method == "random":
            # Random pruning
            parameters_to_prune = []
            for name, module in model.named_modules():
                if isinstance(module, (nn.Linear, nn.LSTM)):
                    parameters_to_prune.append((module, 'weight'))
            
            prune.global_unstructured(
                parameters_to_prune,
                pruning_method=prune.RandomUnstructured,
                amount=sparsity,
            )
            
        else:
            raise ValueError(f"Unsupported pruning method: {method}")
        
        # Remove pruning reparameterization
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.LSTM)):
                prune.remove(module, 'weight')
        
        logger.info(f"Model pruned using {method} method with {sparsity:.1%} sparsity")
        return model
    
    def distill_model(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        epochs: int = 50,
        temperature: float = 3.0,
        alpha: float = 0.7
    ) -> nn.Module:
        """Distill knowledge from teacher to student model.
        
        Args:
            teacher_model: Pre-trained teacher model.
            student_model: Smaller student model to train.
            train_loader: Training data loader.
            epochs: Number of distillation epochs.
            temperature: Temperature for softmax in distillation.
            alpha: Weight for distillation loss vs hard target loss.
            
        Returns:
            Trained student model.
        """
        teacher_model.eval()
        student_model.train()
        
        optimizer = torch.optim.Adam(student_model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        for epoch in range(epochs):
            total_loss = 0.0
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                
                # Get teacher predictions
                with torch.no_grad():
                    teacher_outputs = teacher_model(batch_x)
                
                # Get student predictions
                student_outputs = student_model(batch_x)
                
                # Calculate distillation loss
                distillation_loss = criterion(student_outputs, teacher_outputs)
                
                # Calculate hard target loss
                hard_loss = criterion(student_outputs, batch_y)
                
                # Combined loss
                loss = alpha * distillation_loss + (1 - alpha) * hard_loss
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if epoch % 10 == 0:
                logger.info(f"Distillation epoch {epoch}: Loss = {total_loss / len(train_loader):.6f}")
        
        logger.info("Knowledge distillation completed")
        return student_model
    
    def get_model_size(self, model: nn.Module) -> Dict[str, float]:
        """Calculate model size metrics.
        
        Args:
            model: PyTorch model.
            
        Returns:
            Dictionary with size metrics in MB.
        """
        param_size = 0
        buffer_size = 0
        
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        total_size = param_size + buffer_size
        
        return {
            "parameters_mb": param_size / (1024 * 1024),
            "buffers_mb": buffer_size / (1024 * 1024),
            "total_mb": total_size / (1024 * 1024),
            "num_parameters": sum(p.numel() for p in model.parameters()),
        }


class ModelExporter:
    """Export models to various edge deployment formats."""
    
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
    def export_to_onnx(
        self, 
        model: nn.Module, 
        input_shape: Tuple[int, ...],
        output_path: str,
        opset_version: int = 11
    ) -> str:
        """Export PyTorch model to ONNX format.
        
        Args:
            model: PyTorch model to export.
            input_shape: Input tensor shape (batch_size, sequence_length, features).
            output_path: Path to save ONNX model.
            opset_version: ONNX opset version.
            
        Returns:
            Path to exported ONNX model.
        """
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(input_shape).to(self.device)
        
        # Export to ONNX
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        
        # Verify ONNX model
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        
        logger.info(f"Model exported to ONNX: {output_path}")
        return output_path
    
    def export_to_tflite(
        self, 
        onnx_path: str, 
        output_path: str,
        quantize: bool = True
    ) -> str:
        """Convert ONNX model to TensorFlow Lite format.
        
        Args:
            onnx_path: Path to ONNX model.
            output_path: Path to save TFLite model.
            quantize: Whether to quantize the TFLite model.
            
        Returns:
            Path to exported TFLite model.
        """
        try:
            import tensorflow as tf
            from onnx_tf.backend import prepare
            
            # Convert ONNX to TensorFlow
            onnx_model = onnx.load(onnx_path)
            tf_rep = prepare(onnx_model)
            tf_rep.export_graph(output_path.replace('.tflite', '_tf'))
            
            # Convert to TFLite
            converter = tf.lite.TFLiteConverter.from_saved_model(
                output_path.replace('.tflite', '_tf')
            )
            
            if quantize:
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.target_spec.supported_types = [tf.float16]
            
            tflite_model = converter.convert()
            
            with open(output_path, 'wb') as f:
                f.write(tflite_model)
            
            logger.info(f"Model exported to TFLite: {output_path}")
            return output_path
            
        except ImportError:
            logger.warning("TensorFlow not available for TFLite export")
            return ""
    
    def export_to_coreml(
        self, 
        model: nn.Module, 
        input_shape: Tuple[int, ...],
        output_path: str
    ) -> str:
        """Export PyTorch model to CoreML format for iOS deployment.
        
        Args:
            model: PyTorch model to export.
            input_shape: Input tensor shape.
            output_path: Path to save CoreML model.
            
        Returns:
            Path to exported CoreML model.
        """
        try:
            import coremltools as ct
            
            model.eval()
            
            # Create dummy input
            dummy_input = torch.randn(input_shape)
            
            # Trace the model
            traced_model = torch.jit.trace(model, dummy_input)
            
            # Convert to CoreML
            coreml_model = ct.convert(
                traced_model,
                inputs=[ct.TensorType(shape=input_shape)],
                outputs=[ct.TensorType()]
            )
            
            # Save model
            coreml_model.save(output_path)
            
            logger.info(f"Model exported to CoreML: {output_path}")
            return output_path
            
        except ImportError:
            logger.warning("CoreML tools not available")
            return ""
    
    def export_to_openvino(
        self, 
        onnx_path: str, 
        output_path: str
    ) -> str:
        """Convert ONNX model to OpenVINO format for Intel hardware.
        
        Args:
            onnx_path: Path to ONNX model.
            output_path: Path to save OpenVINO model.
            
        Returns:
            Path to exported OpenVINO model.
        """
        try:
            from openvino.tools import mo
            from openvino.runtime import Core
            
            # Convert ONNX to OpenVINO IR
            mo.convert_model(
                onnx_path,
                output_dir=output_path.replace('.xml', ''),
                compress_to_fp16=True
            )
            
            logger.info(f"Model exported to OpenVINO: {output_path}")
            return output_path
            
        except ImportError:
            logger.warning("OpenVINO not available")
            return ""


class EdgePerformanceProfiler:
    """Profile model performance on edge devices."""
    
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
    def benchmark_model(
        self, 
        model: nn.Module, 
        input_shape: Tuple[int, ...],
        num_runs: int = 100,
        warmup_runs: int = 10
    ) -> Dict[str, float]:
        """Benchmark model inference performance.
        
        Args:
            model: Model to benchmark.
            input_shape: Input tensor shape.
            num_runs: Number of benchmark runs.
            warmup_runs: Number of warmup runs.
            
        Returns:
            Dictionary with performance metrics.
        """
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(input_shape).to(self.device)
        
        # Warmup runs
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = model(dummy_input)
        
        # Benchmark runs
        times = []
        memory_usage = []
        
        with torch.no_grad():
            for _ in range(num_runs):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                
                start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                
                if torch.cuda.is_available():
                    start_time.record()
                else:
                    import time
                    start_time = time.time()
                
                _ = model(dummy_input)
                
                if torch.cuda.is_available():
                    end_time.record()
                    torch.cuda.synchronize()
                    elapsed = start_time.elapsed_time(end_time) / 1000.0  # Convert to seconds
                    memory = torch.cuda.max_memory_allocated() / (1024 * 1024)  # Convert to MB
                else:
                    elapsed = time.time() - start_time
                    memory = 0.0  # CPU memory tracking not implemented
                
                times.append(elapsed)
                memory_usage.append(memory)
        
        # Calculate statistics
        times = np.array(times)
        memory_usage = np.array(memory_usage)
        
        metrics = {
            "latency_mean_ms": np.mean(times) * 1000,
            "latency_std_ms": np.std(times) * 1000,
            "latency_p50_ms": np.percentile(times, 50) * 1000,
            "latency_p95_ms": np.percentile(times, 95) * 1000,
            "latency_p99_ms": np.percentile(times, 99) * 1000,
            "throughput_fps": 1.0 / np.mean(times),
            "peak_memory_mb": np.max(memory_usage),
            "avg_memory_mb": np.mean(memory_usage),
        }
        
        logger.info(f"Benchmark results: {metrics}")
        return metrics
    
    def compare_models(
        self, 
        models: Dict[str, nn.Module], 
        input_shape: Tuple[int, ...],
        test_data: Optional[torch.Tensor] = None
    ) -> Dict[str, Dict[str, float]]:
        """Compare performance of multiple models.
        
        Args:
            models: Dictionary of model names to models.
            input_shape: Input tensor shape.
            test_data: Optional test data for accuracy comparison.
            
        Returns:
            Dictionary with comparison results.
        """
        results = {}
        
        for name, model in models.items():
            # Performance metrics
            perf_metrics = self.benchmark_model(model, input_shape)
            
            # Model size
            compressor = ModelCompressor()
            size_metrics = compressor.get_model_size(model)
            
            # Accuracy metrics (if test data provided)
            accuracy_metrics = {}
            if test_data is not None:
                model.eval()
                with torch.no_grad():
                    predictions = model(test_data)
                    # Add accuracy calculation here if ground truth available
            
            results[name] = {
                **perf_metrics,
                **size_metrics,
                **accuracy_metrics
            }
        
        return results
