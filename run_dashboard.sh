#!/bin/bash

echo "Starting Titanic Classification Dashboard..."
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "Launching dashboard..."
streamlit run dashboard.py
