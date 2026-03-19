"""Streamlit demo for Energy Demand Forecasting Edge AI system."""

import asyncio
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
import torch
import yaml

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from models.lstm_forecaster import (
    EnergyForecastingPipeline,
    generate_synthetic_data,
    set_deterministic_seed,
)
from pipelines.data_pipeline import SensorSimulator, DataPipeline
from utils.evaluation import ModelEvaluator, EnergySpecificMetrics

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Energy Demand Forecasting - Edge AI Demo",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="warning-box">
    <h4>⚠️ DISCLAIMER</h4>
    <p><strong>This is a research/educational demonstration only.</strong> 
    This system is NOT intended for safety-critical applications or production use. 
    The models and predictions should not be used for actual energy grid management 
    or critical infrastructure decisions without proper validation and safety measures.</p>
</div>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">⚡ Energy Demand Forecasting - Edge AI Demo</h1>', unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.header("Configuration")

# Model selection
model_type = st.sidebar.selectbox(
    "Select Model Type",
    ["Baseline LSTM", "Quantized LSTM", "Pruned LSTM", "Distilled LSTM"],
    help="Choose the model variant to demonstrate"
)

# Device simulation
device_type = st.sidebar.selectbox(
    "Simulate Edge Device",
    ["Raspberry Pi", "Jetson Nano", "Android Device", "Generic CPU"],
    help="Simulate performance on different edge devices"
)

# Data parameters
st.sidebar.subheader("Data Parameters")
days_to_simulate = st.sidebar.slider("Days to Simulate", 7, 365, 30)
base_consumption = st.sidebar.slider("Base Consumption (kWh)", 20.0, 100.0, 50.0)
seasonal_amplitude = st.sidebar.slider("Seasonal Amplitude", 5.0, 20.0, 10.0)
noise_level = st.sidebar.slider("Noise Level", 0.5, 5.0, 2.0)

# Model parameters
st.sidebar.subheader("Model Parameters")
window_size = st.sidebar.slider("Window Size (days)", 3, 14, 7)
hidden_size = st.sidebar.slider("Hidden Size", 16, 128, 64)
num_layers = st.sidebar.slider("Number of Layers", 1, 4, 2)

# Simulation controls
st.sidebar.subheader("Simulation Controls")
if st.sidebar.button("🔄 Reset Simulation"):
    st.rerun()

if st.sidebar.button("▶️ Start Live Simulation"):
    st.session_state.live_simulation = True

if st.sidebar.button("⏸️ Stop Live Simulation"):
    st.session_state.live_simulation = False

# Initialize session state
if 'live_simulation' not in st.session_state:
    st.session_state.live_simulation = False

if 'simulation_data' not in st.session_state:
    st.session_state.simulation_data = []

if 'model_pipeline' not in st.session_state:
    st.session_state.model_pipeline = None

# Device specifications
device_specs = {
    "Raspberry Pi": {"cpu_cores": 4, "memory_mb": 4096, "power_w": 3.5},
    "Jetson Nano": {"cpu_cores": 4, "memory_mb": 4096, "power_w": 10.0},
    "Android Device": {"cpu_cores": 8, "memory_mb": 8192, "power_w": 5.0},
    "Generic CPU": {"cpu_cores": 4, "memory_mb": 8192, "power_w": 15.0},
}

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["📊 Live Dashboard", "🔬 Model Analysis", "⚡ Edge Performance", "📈 Historical Data"])

with tab1:
    st.header("Live Energy Demand Forecasting Dashboard")
    
    # Create model pipeline if not exists
    if st.session_state.model_pipeline is None:
        with st.spinner("Initializing model..."):
            set_deterministic_seed(42)
            
            # Generate training data
            training_data = generate_synthetic_data(
                days=365,
                base_pattern=base_consumption,
                amplitude=seasonal_amplitude,
                noise_std=noise_level
            )
            
            # Create pipeline
            pipeline = EnergyForecastingPipeline(
                window_size=window_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                device="cpu"
            )
            
            # Train model
            train_loader, test_loader = pipeline.prepare_data(training_data)
            model = pipeline.create_model()
            pipeline.train_model(train_loader, epochs=50)  # Reduced for demo
            
            st.session_state.model_pipeline = pipeline
    
    # Create sensor simulator
    sensor = SensorSimulator(
        device_id="demo_sensor_001",
        base_consumption=base_consumption,
        seasonal_amplitude=seasonal_amplitude,
        noise_std=noise_level
    )
    
    # Generate simulation data
    if len(st.session_state.simulation_data) < days_to_simulate:
        for _ in range(days_to_simulate):
            reading = sensor.generate_reading()
            st.session_state.simulation_data.append({
                'timestamp': reading.timestamp,
                'energy_consumption': reading.energy_consumption,
                'temperature': reading.temperature,
                'humidity': reading.humidity,
                'occupancy': reading.occupancy
            })
    
    # Display current metrics
    col1, col2, col3, col4 = st.columns(4)
    
    latest_data = st.session_state.simulation_data[-1]
    
    with col1:
        st.metric(
            "Current Demand",
            f"{latest_data['energy_consumption']:.1f} kWh",
            delta=f"{np.random.uniform(-2, 2):.1f} kWh"
        )
    
    with col2:
        st.metric(
            "Temperature",
            f"{latest_data['temperature']:.1f}°C",
            delta=f"{np.random.uniform(-1, 1):.1f}°C"
        )
    
    with col3:
        st.metric(
            "Humidity",
            f"{latest_data['humidity']:.1f}%",
            delta=f"{np.random.uniform(-5, 5):.1f}%"
        )
    
    with col4:
        st.metric(
            "Occupancy",
            f"{latest_data['occupancy']}",
            delta=f"{np.random.randint(-1, 2)}"
        )
    
    # Prediction section
    st.subheader("🔮 Demand Forecast")
    
    if st.session_state.model_pipeline:
        # Get recent data for prediction
        recent_data = np.array([d['energy_consumption'] for d in st.session_state.simulation_data[-window_size:]])
        
        if len(recent_data) >= window_size:
            # Make prediction
            prediction = st.session_state.model_pipeline.predict(recent_data)
            
            if len(prediction) > 0:
                next_prediction = prediction[0]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric(
                        "Next Day Forecast",
                        f"{next_prediction:.1f} kWh",
                        delta=f"{next_prediction - latest_data['energy_consumption']:.1f} kWh"
                    )
                
                with col2:
                    # Calculate confidence (simplified)
                    confidence = max(0.7, 1.0 - abs(next_prediction - latest_data['energy_consumption']) / latest_data['energy_consumption'])
                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.1%}",
                        delta=f"{(confidence - 0.8) * 100:.1f}%"
                    )
    
    # Real-time charts
    st.subheader("📈 Real-time Charts")
    
    # Convert to DataFrame
    df = pd.DataFrame(st.session_state.simulation_data)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Energy consumption chart
    fig_energy = go.Figure()
    fig_energy.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['energy_consumption'],
        mode='lines',
        name='Energy Consumption',
        line=dict(color='#1f77b4', width=2)
    ))
    
    fig_energy.update_layout(
        title="Energy Consumption Over Time",
        xaxis_title="Time",
        yaxis_title="Energy Consumption (kWh)",
        height=400
    )
    
    st.plotly_chart(fig_energy, use_container_width=True)
    
    # Multi-metric chart
    fig_multi = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Energy Consumption", "Temperature", "Humidity", "Occupancy"),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    fig_multi.add_trace(
        go.Scatter(x=df['timestamp'], y=df['energy_consumption'], name='Energy'),
        row=1, col=1
    )
    
    fig_multi.add_trace(
        go.Scatter(x=df['timestamp'], y=df['temperature'], name='Temperature'),
        row=1, col=2
    )
    
    fig_multi.add_trace(
        go.Scatter(x=df['timestamp'], y=df['humidity'], name='Humidity'),
        row=2, col=1
    )
    
    fig_multi.add_trace(
        go.Scatter(x=df['timestamp'], y=df['occupancy'], name='Occupancy'),
        row=2, col=2
    )
    
    fig_multi.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig_multi, use_container_width=True)

with tab2:
    st.header("Model Analysis & Comparison")
    
    if st.session_state.model_pipeline:
        # Model architecture
        st.subheader("🏗️ Model Architecture")
        
        model_info = {
            "Model Type": model_type,
            "Window Size": f"{window_size} days",
            "Hidden Size": hidden_size,
            "Number of Layers": num_layers,
            "Total Parameters": f"{sum(p.numel() for p in st.session_state.model_pipeline.model.parameters()):,}",
            "Trainable Parameters": f"{sum(p.numel() for p in st.session_state.model_pipeline.model.parameters() if p.requires_grad):,}",
        }
        
        for key, value in model_info.items():
            st.write(f"**{key}:** {value}")
        
        # Model performance metrics
        st.subheader("📊 Performance Metrics")
        
        # Simulate evaluation
        test_data = generate_synthetic_data(days=100)
        predictions = st.session_state.model_pipeline.predict(test_data)
        
        if len(predictions) > 0:
            # Calculate metrics
            actual = test_data[-len(predictions):]
            
            mse = np.mean((actual - predictions) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(actual - predictions))
            mape = np.mean(np.abs((actual - predictions) / actual)) * 100
            r2 = 1 - (np.sum((actual - predictions) ** 2) / np.sum((actual - np.mean(actual)) ** 2))
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("RMSE", f"{rmse:.2f} kWh")
                st.metric("MAE", f"{mae:.2f} kWh")
            
            with col2:
                st.metric("MAPE", f"{mape:.1f}%")
                st.metric("R² Score", f"{r2:.3f}")
            
            with col3:
                # Energy-specific metrics
                peak_accuracy = EnergySpecificMetrics.peak_demand_accuracy(actual, predictions)
                load_factor_accuracy = EnergySpecificMetrics.load_factor_accuracy(actual, predictions)
                
                st.metric("Peak Demand Accuracy", f"{peak_accuracy:.1%}")
                st.metric("Load Factor Accuracy", f"{load_factor_accuracy:.1%}")
        
        # Prediction vs Actual plot
        st.subheader("📈 Prediction vs Actual")
        
        if len(predictions) > 0:
            fig_comparison = go.Figure()
            
            fig_comparison.add_trace(go.Scatter(
                x=list(range(len(actual))),
                y=actual,
                mode='lines',
                name='Actual',
                line=dict(color='#1f77b4')
            ))
            
            fig_comparison.add_trace(go.Scatter(
                x=list(range(len(predictions))),
                y=predictions,
                mode='lines',
                name='Predicted',
                line=dict(color='#ff7f0e')
            ))
            
            fig_comparison.update_layout(
                title="Prediction vs Actual Energy Demand",
                xaxis_title="Time Steps",
                yaxis_title="Energy Consumption (kWh)",
                height=400
            )
            
            st.plotly_chart(fig_comparison, use_container_width=True)
    
    else:
        st.warning("Please initialize the model first by going to the Live Dashboard tab.")

with tab3:
    st.header("Edge Device Performance Analysis")
    
    # Device specifications
    st.subheader("🖥️ Device Specifications")
    
    specs = device_specs[device_type]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("CPU Cores", specs["cpu_cores"])
        st.metric("Memory", f"{specs['memory_mb']} MB")
    
    with col2:
        st.metric("Power Consumption", f"{specs['power_w']} W")
        st.metric("Device Type", device_type)
    
    with col3:
        # Simulated performance metrics
        if st.session_state.model_pipeline:
            # Simulate edge performance
            model_size_mb = sum(p.numel() * p.element_size() for p in st.session_state.model_pipeline.model.parameters()) / (1024 * 1024)
            
            # Adjust performance based on device
            base_latency = 50  # ms
            device_factor = {
                "Raspberry Pi": 2.0,
                "Jetson Nano": 1.5,
                "Android Device": 1.0,
                "Generic CPU": 0.8
            }
            
            simulated_latency = base_latency * device_factor[device_type]
            simulated_throughput = 1000 / simulated_latency
            simulated_memory = model_size_mb * 2  # Model + overhead
            
            st.metric("Model Size", f"{model_size_mb:.1f} MB")
            st.metric("Inference Latency", f"{simulated_latency:.1f} ms")
            st.metric("Throughput", f"{simulated_throughput:.1f} FPS")
            st.metric("Memory Usage", f"{simulated_memory:.1f} MB")
    
    # Performance comparison chart
    st.subheader("📊 Performance Comparison")
    
    devices = list(device_specs.keys())
    latencies = [base_latency * device_factor[device] for device in devices]
    throughputs = [1000 / latency for latency in latencies]
    
    fig_perf = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Inference Latency", "Throughput"),
        specs=[[{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    fig_perf.add_trace(
        go.Bar(x=devices, y=latencies, name='Latency (ms)', marker_color='#1f77b4'),
        row=1, col=1
    )
    
    fig_perf.add_trace(
        go.Bar(x=devices, y=throughputs, name='Throughput (FPS)', marker_color='#ff7f0e'),
        row=1, col=2
    )
    
    fig_perf.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig_perf, use_container_width=True)
    
    # Energy efficiency analysis
    st.subheader("⚡ Energy Efficiency Analysis")
    
    if st.session_state.model_pipeline:
        # Calculate energy efficiency score
        test_data = generate_synthetic_data(days=50)
        predictions = st.session_state.model_pipeline.predict(test_data)
        
        if len(predictions) > 0:
            actual = test_data[-len(predictions):]
            efficiency_score = EnergySpecificMetrics.energy_efficiency_score(
                actual, predictions, model_size_mb, simulated_latency
            )
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Energy Efficiency Score", f"{efficiency_score:.3f}")
                
                # Efficiency breakdown
                rmse = np.sqrt(np.mean((actual - predictions) ** 2))
                accuracy_score = 1.0 / (1.0 + rmse / np.mean(actual))
                size_score = 1.0 / (1.0 + model_size_mb / 100.0)
                latency_score = 1.0 / (1.0 + simulated_latency / 100.0)
                
                st.write("**Efficiency Breakdown:**")
                st.write(f"- Accuracy Score: {accuracy_score:.3f}")
                st.write(f"- Size Score: {size_score:.3f}")
                st.write(f"- Latency Score: {latency_score:.3f}")
            
            with col2:
                # Efficiency gauge
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=efficiency_score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Efficiency Score"},
                    gauge={
                        'axis': {'range': [None, 1]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 0.5], 'color': "lightgray"},
                            {'range': [0.5, 0.8], 'color': "yellow"},
                            {'range': [0.8, 1], 'color': "green"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 0.9
                        }
                    }
                ))
                
                fig_gauge.update_layout(height=300)
                st.plotly_chart(fig_gauge, use_container_width=True)

with tab4:
    st.header("Historical Data Analysis")
    
    if st.session_state.simulation_data:
        df = pd.DataFrame(st.session_state.simulation_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Data summary
        st.subheader("📋 Data Summary")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", len(df))
            st.metric("Date Range", f"{(df['timestamp'].max() - df['timestamp'].min()).days} days")
        
        with col2:
            st.metric("Avg Energy", f"{df['energy_consumption'].mean():.1f} kWh")
            st.metric("Peak Energy", f"{df['energy_consumption'].max():.1f} kWh")
        
        with col3:
            st.metric("Avg Temperature", f"{df['temperature'].mean():.1f}°C")
            st.metric("Avg Humidity", f"{df['humidity'].mean():.1f}%")
        
        with col4:
            st.metric("Avg Occupancy", f"{df['occupancy'].mean():.1f}")
            st.metric("Peak Occupancy", f"{df['occupancy'].max()}")
        
        # Statistical analysis
        st.subheader("📊 Statistical Analysis")
        
        # Correlation matrix
        numeric_cols = ['energy_consumption', 'temperature', 'humidity', 'occupancy']
        corr_matrix = df[numeric_cols].corr()
        
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            title="Correlation Matrix"
        )
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # Distribution plots
        st.subheader("📈 Data Distributions")
        
        fig_dist = make_subplots(
            rows=2, cols=2,
            subplot_titles=numeric_cols,
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        for i, col in enumerate(numeric_cols):
            row = (i // 2) + 1
            col_idx = (i % 2) + 1
            
            fig_dist.add_trace(
                go.Histogram(x=df[col], name=col, nbinsx=20),
                row=row, col=col_idx
            )
        
        fig_dist.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Time series analysis
        st.subheader("⏰ Time Series Analysis")
        
        # Daily patterns
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.day_name()
        
        # Hourly patterns
        hourly_avg = df.groupby('hour')['energy_consumption'].mean()
        
        fig_hourly = go.Figure()
        fig_hourly.add_trace(go.Scatter(
            x=hourly_avg.index,
            y=hourly_avg.values,
            mode='lines+markers',
            name='Average Energy Consumption',
            line=dict(color='#1f77b4', width=3)
        ))
        
        fig_hourly.update_layout(
            title="Average Energy Consumption by Hour",
            xaxis_title="Hour of Day",
            yaxis_title="Energy Consumption (kWh)",
            height=400
        )
        
        st.plotly_chart(fig_hourly, use_container_width=True)
        
        # Weekly patterns
        weekly_avg = df.groupby('day_of_week')['energy_consumption'].mean()
        
        fig_weekly = go.Figure()
        fig_weekly.add_trace(go.Bar(
            x=weekly_avg.index,
            y=weekly_avg.values,
            name='Average Energy Consumption',
            marker_color='#ff7f0e'
        ))
        
        fig_weekly.update_layout(
            title="Average Energy Consumption by Day of Week",
            xaxis_title="Day of Week",
            yaxis_title="Energy Consumption (kWh)",
            height=400
        )
        
        st.plotly_chart(fig_weekly, use_container_width=True)
    
    else:
        st.warning("No historical data available. Please run the simulation first.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.8rem;">
    <p>Energy Demand Forecasting - Edge AI Demo | Research/Educational Use Only</p>
    <p>⚠️ Not for safety-critical applications</p>
</div>
""", unsafe_allow_html=True)
