#!/bin/bash

# Exit on error, treat unset variables as an error, and propagate pipeline errors
set -euo pipefail

echo "Installing dependencies for the Model Stealing Detection Framework..."
echo "This script will attempt to create a Python virtual environment named 'venv'."

# --- Configuration ---
VENV_NAME="venv"
PYTHON_CMD="python3" # Use python3 explicitly, ensure it's Python 3.7+
REQUIREMENTS_FILE="requirements.txt"
# Consider making PYTORCH_CUDA_VERSION a variable or argument if you often switch
# PYTORCH_INDEX_URL_CUDA="https://download.pytorch.org/whl/cu118" # For CUDA 11.8
PYTORCH_INDEX_URL_CUDA="https://download.pytorch.org/whl/cu121" # Current default on PyTorch website for CUDA 12.1

# --- Check for Python ---
if ! command -v $PYTHON_CMD &> /dev/null
then
    echo "$PYTHON_CMD could not be found. Please install Python 3.7+ and ensure it's in your PATH."
    exit 1
fi

# --- Virtual Environment Setup ---
if [[ "$1" == "--venv" ]]; then
    if [ -d "$VENV_NAME" ]; then
        echo "Virtual environment '$VENV_NAME' already exists. Skipping creation."
        echo "If you want to recreate it, please remove the '$VENV_NAME' directory manually first."
    else
        echo "Creating virtual environment '$VENV_NAME'..."
        if ! $PYTHON_CMD -m venv $VENV_NAME; then
            echo "Failed to create virtual environment. Please check your Python installation."
            exit 1
        fi
        echo "Virtual environment created."
    fi

    OS_TYPE=""
    if [[ "$2" == "--windows" ]]; then
        OS_TYPE="windows"
        source $VENV_NAME/Scripts/activate
    elif [[ "$2" == "--linux" ]]; then
        OS_TYPE="linux"
        source $VENV_NAME/bin/activate
    elif [[ "$2" == "--mac" ]]; then
        OS_TYPE="mac"
        source $VENV_NAME/bin/activate
    else
        echo "Error: Unrecognized OS option '$2'. Please use --windows, --linux, or --mac."
        echo "Usage: $0 --venv [--windows | --linux | --mac]"
        exit 1
    fi
    echo "Virtual environment '$VENV_NAME' activated for this script session."

    # --- Install PyTorch ---
    echo "Installing PyTorch..."
    if [[ "$OS_TYPE" == "mac" ]]; then
        # For Mac, typically installs CPU or MPS version
        if ! pip install torch torchvision torchaudio; then
            echo "Failed to install PyTorch for Mac. Check pip and network."
            exit 1
        fi
    else # Linux or Windows
        # Ask user if they have a CUDA-enabled GPU or install CPU version
        # This part can be made more sophisticated or be documented for the user.
        read -p "Do you want to install PyTorch with CUDA support (requires NVIDIA GPU and CUDA toolkit)? (y/N): " cuda_choice
        if [[ "$cuda_choice" == "y" || "$cuda_choice" == "Y" ]]; then
            echo "Installing PyTorch with CUDA support (using index: $PYTORCH_INDEX_URL_CUDA)."
            echo "If this CUDA version is incorrect for your setup, please install PyTorch manually from https://pytorch.org/."
            if ! pip install torch torchvision torchaudio --index-url $PYTORCH_INDEX_URL_CUDA; then
                echo "Failed to install PyTorch with CUDA. Trying CPU version..."
                if ! pip install torch torchvision torchaudio; then
                     echo "Failed to install PyTorch (CPU version). Please install manually."
                     exit 1
                fi
            fi
        else
            echo "Installing PyTorch (CPU version)."
            if ! pip install torch torchvision torchaudio; then
                 echo "Failed to install PyTorch (CPU version). Please install manually."
                 exit 1
            fi
        fi
    fi
    echo "PyTorch installed successfully."

    # --- Install other requirements ---
    echo "Installing other requirements from $REQUIREMENTS_FILE..."
    if ! pip install -r $REQUIREMENTS_FILE; then
        echo "Failed to install requirements from $REQUIREMENTS_FILE."
        exit 1
    fi

    echo "--------------------------------------------------------------------"
    echo "Installation completed successfully within virtual environment '$VENV_NAME'."
    echo "To activate the virtual environment in your current shell session, run:"
    if [[ "$OS_TYPE" == "windows" ]]; then
        echo "  source $VENV_NAME/Scripts/activate"
    else # Linux or Mac
        echo "  source $VENV_NAME/bin/activate"
    fi
    echo "After activation, you can test the framework, e.g., with 'python main.py --config your_config.yaml'."
    echo "--------------------------------------------------------------------"

else
    echo "Usage: $0 --venv [--windows | --linux | --mac]"
    echo "This script creates a virtual environment and installs dependencies."
    echo "If you prefer to manage your environment manually, install PyTorch for your system"
    echo "(see https://pytorch.org/get-started/locally/) and then run:"
    echo "  pip install -r $REQUIREMENTS_FILE"
    exit 1
fi