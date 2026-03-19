"""Core LSTM model for energy demand forecasting with edge optimization support."""

import logging
import random
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


def set_deterministic_seed(seed: int = 42) -> None:
    """Set deterministic seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EnergyDataset(Dataset):
    """Dataset for energy demand forecasting with sliding window sequences.
    
    Args:
        data: Time series data as numpy array.
        window_size: Number of previous time steps to use for prediction.
        target_col: Column index for target variable.
    """
    
    def __init__(self, data: np.ndarray, window_size: int, target_col: int = 0):
        self.data = data
        self.window_size = window_size
        self.target_col = target_col
        
    def __len__(self) -> int:
        return len(self.data) - self.window_size
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a sequence and its target.
        
        Args:
            idx: Index of the sequence.
            
        Returns:
            Tuple of (input_sequence, target_value).
        """
        sequence = self.data[idx:idx + self.window_size]
        target = self.data[idx + self.window_size, self.target_col]
        
        return torch.FloatTensor(sequence), torch.FloatTensor([target])


class LSTMForecaster(nn.Module):
    """LSTM-based energy demand forecasting model.
    
    Args:
        input_size: Number of input features.
        hidden_size: LSTM hidden state size.
        num_layers: Number of LSTM layers.
        dropout: Dropout rate.
        bidirectional: Whether to use bidirectional LSTM.
    """
    
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True,
        )
        
        # Calculate output size based on bidirectional setting
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        
        self.fc_layers = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size).
            
        Returns:
            Predicted energy demand values.
        """
        lstm_out, _ = self.lstm(x)
        # Use the last time step output
        last_output = lstm_out[:, -1, :]
        prediction = self.fc_layers(last_output)
        return prediction


class QuantizedLSTM(nn.Module):
    """Quantization-aware LSTM model for edge deployment.
    
    Args:
        base_model: Base LSTM model to quantize.
        quantization_bits: Number of bits for quantization (8 or 4).
    """
    
    def __init__(self, base_model: LSTMForecaster, quantization_bits: int = 8):
        super().__init__()
        self.base_model = base_model
        self.quantization_bits = quantization_bits
        
        # Enable quantization
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with quantization.
        
        Args:
            x: Input tensor.
            
        Returns:
            Quantized predictions.
        """
        x = self.quant(x)
        output = self.base_model(x)
        output = self.dequant(output)
        return output


class EnergyForecastingPipeline:
    """Complete pipeline for energy demand forecasting with edge optimization.
    
    Args:
        window_size: Number of previous time steps for prediction.
        hidden_size: LSTM hidden state size.
        num_layers: Number of LSTM layers.
        dropout: Dropout rate.
        learning_rate: Learning rate for training.
        batch_size: Training batch size.
        device: Device to run on ('cpu' or 'cuda').
    """
    
    def __init__(
        self,
        window_size: int = 7,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        device: str = "cpu",
    ):
        self.window_size = window_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        self.scaler = MinMaxScaler()
        self.model: Optional[LSTMForecaster] = None
        self.quantized_model: Optional[QuantizedLSTM] = None
        
        logger.info(f"Using device: {self.device}")
        
    def prepare_data(
        self, 
        data: np.ndarray, 
        train_split: float = 0.8
    ) -> Tuple[DataLoader, DataLoader]:
        """Prepare data for training and testing.
        
        Args:
            data: Raw time series data.
            train_split: Fraction of data to use for training.
            
        Returns:
            Tuple of (train_loader, test_loader).
        """
        # Normalize data
        data_scaled = self.scaler.fit_transform(data.reshape(-1, 1))
        
        # Create sequences
        dataset = EnergyDataset(data_scaled, self.window_size)
        
        # Split data
        train_size = int(len(dataset) * train_split)
        test_size = len(dataset) - train_size
        
        train_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [train_size, test_size]
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )
        test_loader = DataLoader(
            test_dataset, batch_size=self.batch_size, shuffle=False
        )
        
        logger.info(f"Training samples: {len(train_dataset)}")
        logger.info(f"Test samples: {len(test_dataset)}")
        
        return train_loader, test_loader
    
    def create_model(self) -> LSTMForecaster:
        """Create and initialize the LSTM model.
        
        Returns:
            Initialized LSTM model.
        """
        model = LSTMForecaster(
            input_size=1,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        )
        
        model = model.to(self.device)
        self.model = model
        
        logger.info(f"Created model with {sum(p.numel() for p in model.parameters())} parameters")
        return model
    
    def train_model(
        self, 
        train_loader: DataLoader, 
        epochs: int = 100,
        validation_loader: Optional[DataLoader] = None
    ) -> Dict[str, List[float]]:
        """Train the LSTM model.
        
        Args:
            train_loader: Training data loader.
            epochs: Number of training epochs.
            validation_loader: Optional validation data loader.
            
        Returns:
            Training history with loss values.
        """
        if self.model is None:
            self.create_model()
            
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()
        
        history = {"train_loss": [], "val_loss": []}
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            history["train_loss"].append(avg_train_loss)
            
            # Validation
            if validation_loader:
                self.model.eval()
                val_loss = 0.0
                
                with torch.no_grad():
                    for batch_x, batch_y in validation_loader:
                        batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                        outputs = self.model(batch_x)
                        loss = criterion(outputs, batch_y)
                        val_loss += loss.item()
                
                avg_val_loss = val_loss / len(validation_loader)
                history["val_loss"].append(avg_val_loss)
            
            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}: Train Loss = {avg_train_loss:.6f}")
                if validation_loader:
                    logger.info(f"Epoch {epoch}: Val Loss = {avg_val_loss:.6f}")
        
        return history
    
    def evaluate_model(self, test_loader: DataLoader) -> Dict[str, float]:
        """Evaluate the trained model.
        
        Args:
            test_loader: Test data loader.
            
        Returns:
            Dictionary with evaluation metrics.
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
            
        self.model.eval()
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                outputs = self.model(batch_x)
                
                predictions.extend(outputs.cpu().numpy())
                actuals.extend(batch_y.cpu().numpy())
        
        predictions = np.array(predictions).flatten()
        actuals = np.array(actuals).flatten()
        
        # Denormalize predictions
        predictions_denorm = self.scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
        actuals_denorm = self.scaler.inverse_transform(actuals.reshape(-1, 1)).flatten()
        
        metrics = {
            "mse": mean_squared_error(actuals_denorm, predictions_denorm),
            "mae": mean_absolute_error(actuals_denorm, predictions_denorm),
            "rmse": np.sqrt(mean_squared_error(actuals_denorm, predictions_denorm)),
            "r2": r2_score(actuals_denorm, predictions_denorm),
        }
        
        logger.info(f"Evaluation metrics: {metrics}")
        return metrics
    
    def create_quantized_model(self) -> QuantizedLSTM:
        """Create a quantized version of the model for edge deployment.
        
        Returns:
            Quantized LSTM model.
        """
        if self.model is None:
            raise ValueError("Base model not trained yet")
            
        quantized_model = QuantizedLSTM(self.model)
        quantized_model = quantized_model.to(self.device)
        
        # Prepare for quantization
        quantized_model.eval()
        quantized_model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
        
        # Calibrate the model (using dummy data)
        dummy_input = torch.randn(1, self.window_size, 1).to(self.device)
        torch.quantization.prepare(quantized_model, inplace=True)
        
        # Run calibration
        with torch.no_grad():
            quantized_model(dummy_input)
        
        # Convert to quantized model
        torch.quantization.convert(quantized_model, inplace=True)
        
        self.quantized_model = quantized_model
        
        logger.info("Created quantized model for edge deployment")
        return quantized_model
    
    def predict(self, data: np.ndarray, use_quantized: bool = False) -> np.ndarray:
        """Make predictions on new data.
        
        Args:
            data: Input data for prediction.
            use_quantized: Whether to use quantized model.
            
        Returns:
            Predicted values.
        """
        model = self.quantized_model if use_quantized else self.model
        
        if model is None:
            raise ValueError("Model not available")
            
        model.eval()
        
        # Prepare input
        data_scaled = self.scaler.transform(data.reshape(-1, 1))
        
        # Create sequences
        sequences = []
        for i in range(len(data_scaled) - self.window_size):
            sequences.append(data_scaled[i:i + self.window_size])
        
        if not sequences:
            return np.array([])
            
        sequences = np.array(sequences)
        input_tensor = torch.FloatTensor(sequences).to(self.device)
        
        # Make predictions
        with torch.no_grad():
            predictions = model(input_tensor)
            predictions = predictions.cpu().numpy()
        
        # Denormalize
        predictions_denorm = self.scaler.inverse_transform(predictions).flatten()
        
        return predictions_denorm


def generate_synthetic_data(
    days: int = 365,
    base_pattern: float = 50.0,
    amplitude: float = 10.0,
    noise_std: float = 2.0,
    seasonal_period: int = 30,
    seed: int = 42,
) -> np.ndarray:
    """Generate synthetic energy demand data for testing.
    
    Args:
        days: Number of days to generate.
        base_pattern: Base energy consumption level.
        amplitude: Amplitude of seasonal variation.
        noise_std: Standard deviation of noise.
        seasonal_period: Period of seasonal cycle in days.
        seed: Random seed for reproducibility.
        
    Returns:
        Generated energy demand data.
    """
    set_deterministic_seed(seed)
    
    # Create seasonal pattern
    time_points = np.arange(days)
    seasonal_pattern = base_pattern + amplitude * np.sin(time_points * 2 * np.pi / seasonal_period)
    
    # Add noise
    noise = np.random.normal(0, noise_std, days)
    demand = seasonal_pattern + noise
    
    # Ensure positive values
    demand = np.maximum(demand, 1.0)
    
    logger.info(f"Generated {days} days of synthetic energy demand data")
    return demand
