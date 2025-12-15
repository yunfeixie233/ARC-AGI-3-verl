#!/bin/bash

# Setup script for WebShop environment - Environment dependencies only (no data download)

echo "Installing Python dependencies..."
pip install -r requirements.txt

echo "Installing conda dependencies..."
conda install -y mkl
conda install -y -c conda-forge faiss-cpu
conda install -y -c conda-forge openjdk=11

echo "Downloading spaCy NLP models..."
python -m spacy download en_core_web_lg
python -m spacy download en_core_web_sm

echo "Creating necessary directories..."
mkdir -p data
mkdir -p search_engine/resources
mkdir -p search_engine/resources_100
mkdir -p search_engine/resources_1k
mkdir -p search_engine/resources_100k
mkdir -p search_engine/indexes
mkdir -p user_session_logs

echo "Environment setup complete!"
echo "Note: Data files need to be downloaded separately using the original setup.sh script with -d flag"

