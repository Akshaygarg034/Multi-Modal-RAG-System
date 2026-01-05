#!/bin/bash

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CONFIG_FILE="${CONFIG_FILE:-$SCRIPT_DIR/deployment_config/main_config.ini}"
export ENV_FILE_PATH="${ENV_FILE_PATH:-$SCRIPT_DIR/deployment_config/env.ini}"

pip install python-multipart==0.0.20 cryptography==44.0.2

echo "🚀 Generating PEM file for JWT token generation"
cd "$SCRIPT_DIR/client_code"
python3 -m jwt_token_generation.src.main.pem_file_generator

echo "✅ PEM file generated successfully"
