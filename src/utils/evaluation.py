"""Comprehensive evaluation metrics for energy demand forecasting models."""

import logging
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
)
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation for energy demand forecasting."""
    
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
    def evaluate_accuracy(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        scaler: Optional[object] = None,
    ) -> Dict[str, float]:
        """Evaluate model accuracy metrics.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            scaler: Optional scaler for denormalization.
            
        Returns:
            Dictionary with accuracy metrics.
        """
        # Denormalize if scaler provided
        if scaler is not None:
            y_true_denorm = scaler.inverse_transform(y_true.reshape(-1, 1)).flatten()
            y_pred_denorm = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
        else:
            y_true_denorm = y_true.flatten()
            y_pred_denorm = y_pred.flatten()
        
        metrics = {
            "mse": mean_squared_error(y_true_denorm, y_pred_denorm),
            "rmse": np.sqrt(mean_squared_error(y_true_denorm, y_pred_denorm)),
            "mae": mean_absolute_error(y_true_denorm, y_pred_denorm),
            "mape": mean_absolute_percentage_error(y_true_denorm, y_pred_denorm),
            "r2": r2_score(y_true_denorm, y_pred_denorm),
            "mape_percent": mean_absolute_percentage_error(y_true_denorm, y_pred_denorm) * 100,
        }
        
        # Additional energy-specific metrics
        metrics.update({
            "peak_error": np.max(np.abs(y_true_denorm - y_pred_denorm)),
            "peak_error_percent": (np.max(np.abs(y_true_denorm - y_pred_denorm)) / np.mean(y_true_denorm)) * 100,
            "underestimate_rate": np.mean(y_pred_denorm < y_true_denorm),
            "overestimate_rate": np.mean(y_pred_denorm > y_true_denorm),
        })
        
        return metrics
    
    def evaluate_edge_performance(
        self,
        model: torch.nn.Module,
        input_shape: Tuple[int, ...],
        num_runs: int = 100,
        warmup_runs: int = 10,
    ) -> Dict[str, float]:
        """Evaluate model performance on edge devices.
        
        Args:
            model: Model to evaluate.
            input_shape: Input tensor shape.
            num_runs: Number of benchmark runs.
            warmup_runs: Number of warmup runs.
            
        Returns:
            Dictionary with edge performance metrics.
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
                
                start_time = time.time()
                _ = model(dummy_input)
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    memory = torch.cuda.max_memory_allocated() / (1024 * 1024)  # MB
                else:
                    memory = 0.0
                
                end_time = time.time()
                elapsed = end_time - start_time
                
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
        
        return metrics
    
    def evaluate_model_size(self, model: torch.nn.Module) -> Dict[str, float]:
        """Evaluate model size metrics.
        
        Args:
            model: Model to evaluate.
            
        Returns:
            Dictionary with size metrics.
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
            "num_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
    
    def evaluate_robustness(
        self,
        model: torch.nn.Module,
        test_data: torch.Tensor,
        test_labels: torch.Tensor,
        noise_levels: List[float] = [0.01, 0.05, 0.1, 0.2],
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate model robustness to noise.
        
        Args:
            model: Model to evaluate.
            test_data: Test input data.
            test_labels: Test target labels.
            noise_levels: List of noise levels to test.
            
        Returns:
            Dictionary with robustness metrics for each noise level.
        """
        model.eval()
        results = {}
        
        for noise_level in noise_levels:
            # Add noise to test data
            noisy_data = test_data + torch.randn_like(test_data) * noise_level
            
            # Make predictions
            with torch.no_grad():
                predictions = model(noisy_data)
            
            # Calculate metrics
            metrics = self.evaluate_accuracy(
                test_labels.cpu().numpy(),
                predictions.cpu().numpy()
            )
            
            results[f"noise_{noise_level}"] = metrics
        
        return results
    
    def create_evaluation_report(
        self,
        model: torch.nn.Module,
        test_data: torch.Tensor,
        test_labels: torch.Tensor,
        input_shape: Tuple[int, ...],
        model_name: str = "Model",
    ) -> Dict[str, Union[Dict[str, float], str]]:
        """Create comprehensive evaluation report.
        
        Args:
            model: Model to evaluate.
            test_data: Test input data.
            test_labels: Test target labels.
            input_shape: Input tensor shape.
            model_name: Name of the model.
            
        Returns:
            Comprehensive evaluation report.
        """
        # Make predictions
        model.eval()
        with torch.no_grad():
            predictions = model(test_data)
        
        # Calculate all metrics
        accuracy_metrics = self.evaluate_accuracy(
            test_labels.cpu().numpy(),
            predictions.cpu().numpy()
        )
        
        edge_metrics = self.evaluate_edge_performance(model, input_shape)
        size_metrics = self.evaluate_model_size(model)
        robustness_metrics = self.evaluate_robustness(model, test_data, test_labels)
        
        report = {
            "model_name": model_name,
            "accuracy": accuracy_metrics,
            "edge_performance": edge_metrics,
            "model_size": size_metrics,
            "robustness": robustness_metrics,
            "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        
        return report


class ModelComparison:
    """Compare multiple models and create leaderboard."""
    
    def __init__(self):
        self.results: List[Dict[str, Union[Dict[str, float], str]]] = []
        
    def add_model_result(self, result: Dict[str, Union[Dict[str, float], str]]) -> None:
        """Add model evaluation result.
        
        Args:
            result: Model evaluation result.
        """
        self.results.append(result)
    
    def create_leaderboard(self) -> pd.DataFrame:
        """Create model comparison leaderboard.
        
        Returns:
            DataFrame with model comparison results.
        """
        if not self.results:
            return pd.DataFrame()
        
        # Extract key metrics
        leaderboard_data = []
        
        for result in self.results:
            model_name = result["model_name"]
            accuracy = result["accuracy"]
            edge_perf = result["edge_performance"]
            size = result["model_size"]
            
            leaderboard_data.append({
                "Model": model_name,
                "RMSE": accuracy["rmse"],
                "MAE": accuracy["mae"],
                "MAPE (%)": accuracy["mape_percent"],
                "R²": accuracy["r2"],
                "Latency (ms)": edge_perf["latency_mean_ms"],
                "Throughput (FPS)": edge_perf["throughput_fps"],
                "Memory (MB)": edge_perf["peak_memory_mb"],
                "Model Size (MB)": size["total_mb"],
                "Parameters": size["num_parameters"],
            })
        
        df = pd.DataFrame(leaderboard_data)
        
        # Sort by RMSE (lower is better)
        df = df.sort_values("RMSE")
        
        return df
    
    def plot_comparison(self, save_path: Optional[str] = None) -> None:
        """Create comparison plots.
        
        Args:
            save_path: Optional path to save plots.
        """
        if not self.results:
            logger.warning("No results to plot")
            return
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=("Accuracy vs Model Size", "Latency vs Throughput", 
                          "RMSE vs Parameters", "Memory Usage"),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Extract data
        model_names = [r["model_name"] for r in self.results]
        rmse_values = [r["accuracy"]["rmse"] for r in self.results]
        mae_values = [r["accuracy"]["mae"] for r in self.results]
        model_sizes = [r["model_size"]["total_mb"] for r in self.results]
        latencies = [r["edge_performance"]["latency_mean_ms"] for r in self.results]
        throughputs = [r["edge_performance"]["throughput_fps"] for r in self.results]
        parameters = [r["model_size"]["num_parameters"] for r in self.results]
        memory_usage = [r["edge_performance"]["peak_memory_mb"] for r in self.results]
        
        # Plot 1: Accuracy vs Model Size
        fig.add_trace(
            go.Scatter(
                x=model_sizes,
                y=rmse_values,
                mode='markers+text',
                text=model_names,
                textposition="top center",
                name="RMSE vs Size",
                marker=dict(size=10, color='blue')
            ),
            row=1, col=1
        )
        
        # Plot 2: Latency vs Throughput
        fig.add_trace(
            go.Scatter(
                x=latencies,
                y=throughputs,
                mode='markers+text',
                text=model_names,
                textposition="top center",
                name="Latency vs Throughput",
                marker=dict(size=10, color='red')
            ),
            row=1, col=2
        )
        
        # Plot 3: RMSE vs Parameters
        fig.add_trace(
            go.Scatter(
                x=parameters,
                y=rmse_values,
                mode='markers+text',
                text=model_names,
                textposition="top center",
                name="RMSE vs Parameters",
                marker=dict(size=10, color='green')
            ),
            row=2, col=1
        )
        
        # Plot 4: Memory Usage
        fig.add_trace(
            go.Bar(
                x=model_names,
                y=memory_usage,
                name="Memory Usage",
                marker_color='orange'
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title_text="Model Comparison Dashboard",
            showlegend=False,
            height=800,
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Model Size (MB)", row=1, col=1)
        fig.update_yaxes(title_text="RMSE", row=1, col=1)
        
        fig.update_xaxes(title_text="Latency (ms)", row=1, col=2)
        fig.update_yaxes(title_text="Throughput (FPS)", row=1, col=2)
        
        fig.update_xaxes(title_text="Parameters", row=2, col=1)
        fig.update_yaxes(title_text="RMSE", row=2, col=1)
        
        fig.update_xaxes(title_text="Model", row=2, col=2)
        fig.update_yaxes(title_text="Memory (MB)", row=2, col=2)
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Comparison plot saved to {save_path}")
        else:
            fig.show()
    
    def export_results(self, filepath: str) -> None:
        """Export results to CSV.
        
        Args:
            filepath: Path to save CSV file.
        """
        leaderboard = self.create_leaderboard()
        leaderboard.to_csv(filepath, index=False)
        logger.info(f"Results exported to {filepath}")


class EnergySpecificMetrics:
    """Energy-specific evaluation metrics."""
    
    @staticmethod
    def peak_demand_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate accuracy for peak demand prediction.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            
        Returns:
            Peak demand accuracy.
        """
        true_peaks = np.max(y_true)
        pred_peaks = np.max(y_pred)
        
        return 1.0 - abs(true_peaks - pred_peaks) / true_peaks
    
    @staticmethod
    def load_factor_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate accuracy for load factor prediction.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            
        Returns:
            Load factor accuracy.
        """
        true_load_factor = np.mean(y_true) / np.max(y_true)
        pred_load_factor = np.mean(y_pred) / np.max(y_pred)
        
        return 1.0 - abs(true_load_factor - pred_load_factor) / true_load_factor
    
    @staticmethod
    def demand_variability_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate accuracy for demand variability prediction.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            
        Returns:
            Demand variability accuracy.
        """
        true_variability = np.std(y_true) / np.mean(y_true)
        pred_variability = np.std(y_pred) / np.mean(y_pred)
        
        return 1.0 - abs(true_variability - pred_variability) / true_variability
    
    @staticmethod
    def energy_efficiency_score(
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        model_size_mb: float,
        latency_ms: float
    ) -> float:
        """Calculate overall energy efficiency score.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            model_size_mb: Model size in MB.
            latency_ms: Inference latency in ms.
            
        Returns:
            Energy efficiency score (0-1, higher is better).
        """
        # Accuracy component (RMSE-based)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        accuracy_score = 1.0 / (1.0 + rmse / np.mean(y_true))
        
        # Efficiency component (size and latency)
        size_score = 1.0 / (1.0 + model_size_mb / 100.0)  # Normalize around 100MB
        latency_score = 1.0 / (1.0 + latency_ms / 100.0)  # Normalize around 100ms
        
        # Combined score
        efficiency_score = (accuracy_score * 0.6 + size_score * 0.2 + latency_score * 0.2)
        
        return efficiency_score
