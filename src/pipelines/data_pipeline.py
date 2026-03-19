"""Data pipeline and IoT integration for energy demand forecasting."""

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt
import websockets
from dataclasses import dataclass
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


@dataclass
class SensorReading:
    """Data structure for sensor readings."""
    timestamp: datetime
    device_id: str
    energy_consumption: float
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    occupancy: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None


class SensorSimulator:
    """Simulate IoT sensors for energy demand data collection."""
    
    def __init__(
        self,
        device_id: str,
        base_consumption: float = 50.0,
        seasonal_amplitude: float = 10.0,
        noise_std: float = 2.0,
        temperature_range: Tuple[float, float] = (15.0, 30.0),
        humidity_range: Tuple[float, float] = (30.0, 80.0),
    ):
        self.device_id = device_id
        self.base_consumption = base_consumption
        self.seasonal_amplitude = seasonal_amplitude
        self.noise_std = noise_std
        self.temperature_range = temperature_range
        self.humidity_range = humidity_range
        
        self.current_time = datetime.now()
        
    def generate_reading(self) -> SensorReading:
        """Generate a synthetic sensor reading.
        
        Returns:
            SensorReading object with simulated data.
        """
        # Time-based patterns
        hour = self.current_time.hour
        day_of_year = self.current_time.timetuple().tm_yday
        
        # Base consumption with daily and seasonal patterns
        daily_pattern = 1.0 + 0.3 * np.sin(2 * np.pi * hour / 24)
        seasonal_pattern = 1.0 + 0.2 * np.sin(2 * np.pi * day_of_year / 365)
        
        base_consumption = self.base_consumption * daily_pattern * seasonal_pattern
        
        # Add noise
        noise = np.random.normal(0, self.noise_std)
        energy_consumption = max(0.1, base_consumption + noise)
        
        # Simulate temperature (affects HVAC consumption)
        temperature = np.random.uniform(*self.temperature_range)
        temperature_factor = 1.0 + 0.1 * (temperature - 22.0) / 8.0
        energy_consumption *= temperature_factor
        
        # Simulate humidity
        humidity = np.random.uniform(*self.humidity_range)
        
        # Simulate occupancy (affects lighting and equipment)
        occupancy = np.random.poisson(2) if 6 <= hour <= 22 else 0
        occupancy_factor = 1.0 + 0.2 * occupancy
        energy_consumption *= occupancy_factor
        
        reading = SensorReading(
            timestamp=self.current_time,
            device_id=self.device_id,
            energy_consumption=energy_consumption,
            temperature=temperature,
            humidity=humidity,
            occupancy=occupancy,
            metadata={
                "daily_pattern": daily_pattern,
                "seasonal_pattern": seasonal_pattern,
                "temperature_factor": temperature_factor,
                "occupancy_factor": occupancy_factor,
            }
        )
        
        # Advance time
        self.current_time += timedelta(minutes=15)  # 15-minute intervals
        
        return reading


class DataStreamProcessor:
    """Process streaming sensor data for real-time forecasting."""
    
    def __init__(
        self,
        window_size: int = 7 * 24 * 4,  # 7 days in 15-minute intervals
        buffer_size: int = 1000,
        scaler: Optional[MinMaxScaler] = None,
    ):
        self.window_size = window_size
        self.buffer_size = buffer_size
        self.scaler = scaler or MinMaxScaler()
        
        self.data_buffer: List[SensorReading] = []
        self.is_fitted = False
        
    def add_reading(self, reading: SensorReading) -> None:
        """Add a new sensor reading to the buffer.
        
        Args:
            reading: New sensor reading.
        """
        self.data_buffer.append(reading)
        
        # Maintain buffer size
        if len(self.data_buffer) > self.buffer_size:
            self.data_buffer = self.data_buffer[-self.buffer_size:]
    
    def get_features(self) -> np.ndarray:
        """Extract features from sensor readings.
        
        Returns:
            Feature array for model input.
        """
        if len(self.data_buffer) < self.window_size:
            return np.array([])
        
        # Extract energy consumption values
        energy_values = [r.energy_consumption for r in self.data_buffer[-self.window_size:]]
        
        # Add temporal features
        timestamps = [r.timestamp for r in self.data_buffer[-self.window_size:]]
        hours = [t.hour for t in timestamps]
        days_of_week = [t.weekday() for t in timestamps]
        
        # Create feature matrix
        features = np.column_stack([
            energy_values,
            np.sin(2 * np.pi * np.array(hours) / 24),  # Hour of day (sine)
            np.cos(2 * np.pi * np.array(hours) / 24),  # Hour of day (cosine)
            np.sin(2 * np.pi * np.array(days_of_week) / 7),  # Day of week (sine)
            np.cos(2 * np.pi * np.array(days_of_week) / 7),  # Day of week (cosine)
        ])
        
        return features
    
    def get_scaled_features(self) -> np.ndarray:
        """Get scaled features for model input.
        
        Returns:
            Scaled feature array.
        """
        features = self.get_features()
        
        if len(features) == 0:
            return np.array([])
        
        if not self.is_fitted:
            # Fit scaler on available data
            self.scaler.fit(features)
            self.is_fitted = True
        
        return self.scaler.transform(features)
    
    def get_energy_sequence(self) -> np.ndarray:
        """Get energy consumption sequence for forecasting.
        
        Returns:
            Energy consumption values.
        """
        if len(self.data_buffer) < self.window_size:
            return np.array([])
        
        energy_values = [r.energy_consumption for r in self.data_buffer[-self.window_size:]]
        return np.array(energy_values).reshape(-1, 1)


class MQTTDataCollector:
    """Collect sensor data via MQTT."""
    
    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        topics: List[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
    ):
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.topics = topics or ["sensors/energy/+/reading"]
        self.username = username
        self.password = password
        
        self.client = mqtt.Client()
        self.processor = DataStreamProcessor()
        self.is_connected = False
        
        # Set up callbacks
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_disconnect = self._on_disconnect
        
        if self.username and self.password:
            self.client.username_pw_set(self.username, self.password)
    
    def _on_connect(self, client, userdata, flags, rc):
        """Handle MQTT connection."""
        if rc == 0:
            self.is_connected = True
            logger.info("Connected to MQTT broker")
            
            # Subscribe to topics
            for topic in self.topics:
                client.subscribe(topic)
                logger.info(f"Subscribed to topic: {topic}")
        else:
            logger.error(f"Failed to connect to MQTT broker: {rc}")
    
    def _on_message(self, client, userdata, msg):
        """Handle incoming MQTT messages."""
        try:
            # Parse JSON message
            data = json.loads(msg.payload.decode())
            
            # Create sensor reading
            reading = SensorReading(
                timestamp=datetime.fromisoformat(data["timestamp"]),
                device_id=data["device_id"],
                energy_consumption=data["energy_consumption"],
                temperature=data.get("temperature"),
                humidity=data.get("humidity"),
                occupancy=data.get("occupancy"),
                metadata=data.get("metadata", {}),
            )
            
            # Add to processor
            self.processor.add_reading(reading)
            
        except Exception as e:
            logger.error(f"Error processing MQTT message: {e}")
    
    def _on_disconnect(self, client, userdata, rc):
        """Handle MQTT disconnection."""
        self.is_connected = False
        logger.info("Disconnected from MQTT broker")
    
    def connect(self) -> bool:
        """Connect to MQTT broker.
        
        Returns:
            True if connection successful.
        """
        try:
            self.client.connect(self.broker_host, self.broker_port, 60)
            self.client.loop_start()
            return True
        except Exception as e:
            logger.error(f"Failed to connect to MQTT broker: {e}")
            return False
    
    def disconnect(self):
        """Disconnect from MQTT broker."""
        self.client.loop_stop()
        self.client.disconnect()
    
    def get_latest_features(self) -> np.ndarray:
        """Get latest processed features.
        
        Returns:
            Latest feature array.
        """
        return self.processor.get_scaled_features()


class WebSocketDataCollector:
    """Collect sensor data via WebSocket."""
    
    def __init__(self, uri: str = "ws://localhost:8765"):
        self.uri = uri
        self.processor = DataStreamProcessor()
        self.websocket = None
        self.is_connected = False
    
    async def connect(self) -> bool:
        """Connect to WebSocket server.
        
        Returns:
            True if connection successful.
        """
        try:
            self.websocket = await websockets.connect(self.uri)
            self.is_connected = True
            logger.info(f"Connected to WebSocket: {self.uri}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to WebSocket: {e}")
            return False
    
    async def disconnect(self):
        """Disconnect from WebSocket server."""
        if self.websocket:
            await self.websocket.close()
            self.is_connected = False
            logger.info("Disconnected from WebSocket")
    
    async def listen(self):
        """Listen for incoming WebSocket messages."""
        if not self.websocket:
            return
        
        try:
            async for message in self.websocket:
                try:
                    # Parse JSON message
                    data = json.loads(message)
                    
                    # Create sensor reading
                    reading = SensorReading(
                        timestamp=datetime.fromisoformat(data["timestamp"]),
                        device_id=data["device_id"],
                        energy_consumption=data["energy_consumption"],
                        temperature=data.get("temperature"),
                        humidity=data.get("humidity"),
                        occupancy=data.get("occupancy"),
                        metadata=data.get("metadata", {}),
                    )
                    
                    # Add to processor
                    self.processor.add_reading(reading)
                    
                except Exception as e:
                    logger.error(f"Error processing WebSocket message: {e}")
                    
        except websockets.exceptions.ConnectionClosed:
            logger.info("WebSocket connection closed")
            self.is_connected = False
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
            self.is_connected = False
    
    def get_latest_features(self) -> np.ndarray:
        """Get latest processed features.
        
        Returns:
            Latest feature array.
        """
        return self.processor.get_scaled_features()


class DataPipeline:
    """Main data pipeline for energy demand forecasting."""
    
    def __init__(
        self,
        window_size: int = 7 * 24 * 4,
        buffer_size: int = 1000,
        mqtt_config: Optional[Dict[str, Any]] = None,
        websocket_config: Optional[Dict[str, Any]] = None,
    ):
        self.window_size = window_size
        self.buffer_size = buffer_size
        
        # Initialize data collectors
        self.mqtt_collector = None
        self.websocket_collector = None
        
        if mqtt_config:
            self.mqtt_collector = MQTTDataCollector(**mqtt_config)
        
        if websocket_config:
            self.websocket_collector = WebSocketDataCollector(**websocket_config)
        
        # Initialize processor
        self.processor = DataStreamProcessor(window_size, buffer_size)
        
        # Data storage
        self.historical_data: List[SensorReading] = []
        
    def add_sensor_reading(self, reading: SensorReading) -> None:
        """Add a sensor reading to the pipeline.
        
        Args:
            reading: Sensor reading to add.
        """
        self.processor.add_reading(reading)
        self.historical_data.append(reading)
        
        # Maintain historical data size
        if len(self.historical_data) > self.buffer_size * 2:
            self.historical_data = self.historical_data[-self.buffer_size:]
    
    def get_training_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get training data from historical readings.
        
        Returns:
            Tuple of (X, y) for training.
        """
        if len(self.historical_data) < self.window_size + 1:
            return np.array([]), np.array([])
        
        # Extract energy consumption values
        energy_values = [r.energy_consumption for r in self.historical_data]
        
        # Create sequences
        X, y = [], []
        for i in range(len(energy_values) - self.window_size):
            X.append(energy_values[i:i + self.window_size])
            y.append(energy_values[i + self.window_size])
        
        return np.array(X), np.array(y)
    
    def get_latest_features(self) -> np.ndarray:
        """Get latest features for real-time prediction.
        
        Returns:
            Latest feature array.
        """
        return self.processor.get_scaled_features()
    
    def get_energy_sequence(self) -> np.ndarray:
        """Get latest energy consumption sequence.
        
        Returns:
            Energy consumption sequence.
        """
        return self.processor.get_energy_sequence()
    
    def start_mqtt_collection(self) -> bool:
        """Start MQTT data collection.
        
        Returns:
            True if started successfully.
        """
        if self.mqtt_collector:
            return self.mqtt_collector.connect()
        return False
    
    def stop_mqtt_collection(self):
        """Stop MQTT data collection."""
        if self.mqtt_collector:
            self.mqtt_collector.disconnect()
    
    async def start_websocket_collection(self) -> bool:
        """Start WebSocket data collection.
        
        Returns:
            True if started successfully.
        """
        if self.websocket_collector:
            return await self.websocket_collector.connect()
        return False
    
    async def stop_websocket_collection(self):
        """Stop WebSocket data collection."""
        if self.websocket_collector:
            await self.websocket_collector.disconnect()
    
    def export_data(self, filepath: str) -> None:
        """Export historical data to CSV.
        
        Args:
            filepath: Path to save CSV file.
        """
        if not self.historical_data:
            logger.warning("No historical data to export")
            return
        
        # Convert to DataFrame
        data = []
        for reading in self.historical_data:
            data.append({
                "timestamp": reading.timestamp,
                "device_id": reading.device_id,
                "energy_consumption": reading.energy_consumption,
                "temperature": reading.temperature,
                "humidity": reading.humidity,
                "occupancy": reading.occupancy,
            })
        
        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)
        logger.info(f"Exported {len(data)} records to {filepath}")
    
    def load_data(self, filepath: str) -> None:
        """Load historical data from CSV.
        
        Args:
            filepath: Path to CSV file.
        """
        try:
            df = pd.read_csv(filepath)
            
            for _, row in df.iterrows():
                reading = SensorReading(
                    timestamp=pd.to_datetime(row["timestamp"]),
                    device_id=row["device_id"],
                    energy_consumption=row["energy_consumption"],
                    temperature=row.get("temperature"),
                    humidity=row.get("humidity"),
                    occupancy=row.get("occupancy"),
                )
                
                self.add_sensor_reading(reading)
            
            logger.info(f"Loaded {len(df)} records from {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to load data from {filepath}: {e}")
