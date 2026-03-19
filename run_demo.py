#!/usr/bin/env python3
"""Quick start script for Energy Demand Forecasting demo."""

import subprocess
import sys
from pathlib import Path


def main():
    """Run the Streamlit demo."""
    print("🚀 Starting Energy Demand Forecasting Demo...")
    print("⚠️  This is for research/educational use only!")
    print("   Not intended for safety-critical applications.")
    print()
    
    # Check if streamlit is installed
    try:
        import streamlit
    except ImportError:
        print("❌ Streamlit not found. Installing...")
        subprocess.run([sys.executable, "-m", "pip", "install", "streamlit"], check=True)
    
    # Run the demo
    demo_path = Path(__file__).parent / "demo" / "streamlit_demo.py"
    
    if not demo_path.exists():
        print(f"❌ Demo file not found: {demo_path}")
        sys.exit(1)
    
    print("🌐 Starting Streamlit demo...")
    print("📱 Open your browser to the URL shown below")
    print("🛑 Press Ctrl+C to stop the demo")
    print()
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(demo_path),
            "--server.port", "8501",
            "--server.address", "localhost"
        ], check=True)
    except KeyboardInterrupt:
        print("\n👋 Demo stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"❌ Demo failed to start: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
