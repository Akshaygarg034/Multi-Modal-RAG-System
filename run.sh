#!/bin/bash

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Use CONFIG_FILE from environment, or default to script directory
export CONFIG_FILE="${CONFIG_FILE:-$SCRIPT_DIR/deployment_config/main_config.ini}"
export ENV_FILE_PATH="${ENV_FILE_PATH:-$SCRIPT_DIR/deployment_config/env.ini}"

python3 -m pip install python-multipart==0.0.20

echo "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++"
echo $CONFIG_FILE
echo "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++"

get_config_value() {
  section=$1
  key=$2
  python3 -c "import configparser; c=configparser.ConfigParser(); c.read('$CONFIG_FILE'); print(c['$section']['$key'])"
}

# Determine SSL validation flag
SSL_VALIDATION=$(get_config_value CERTIFICATE_AND_KEY_PATH SSL_VALIDATION)


STORING_HOST=$(get_config_value API STORING_HOST)
RETRIEVING_HOST=$(get_config_value API RETRIEVING_HOST)
STORING_PORT=$(get_config_value API STORING_PORT)
RETRIEVING_PORT=$(get_config_value API RETRIEVING_PORT)
JWT_HOST=$(get_config_value API JWT_HOST)
JWT_PORT=$(get_config_value API JWT_PORT)
STORING_WORKERS=$(get_config_value API STORING_WORKERS)
RETRIEVING_WORKERS=$(get_config_value API RETRIEVING_WORKERS)
JWT_WORKERS=$(get_config_value API JWT_WORKERS)

if [[ "$SSL_VALIDATION" == "True" ]]; then
    SSL_FILE=$(get_config_value CERTIFICATE_AND_KEY_PATH SSL_FILE_PATH)
    KEY_FILE=$(get_config_value CERTIFICATE_AND_KEY_PATH KEY_FILE_PATH)

    # Validate required config values
    if [[ -z "$STORING_HOST" || -z "$STORING_PORT" || -z "$RETRIEVING_HOST" || -z "$RETRIEVING_PORT" || -z "$SSL_FILE" || -z "$KEY_FILE" ]]; then
        echo "❌ Failed to parse ports or certificate paths from $CONFIG_FILE"
        exit 1
    fi
else
    # Validate required config values
    if [[ -z "$STORING_HOST" || -z "$STORING_PORT" || -z "$RETRIEVING_HOST" || -z "$RETRIEVING_PORT" ]]; then
        echo "❌ Failed to parse ports from $CONFIG_FILE"
        exit 1
    fi
fi

# Start services
cd "$SCRIPT_DIR/client_code" || { echo "❌ Directory not found"; exit 1; }

echo "🚀 Starting store FastAPI app on port $STORING_PORT..."
if [[ "$SSL_VALIDATION" == "True" ]]; then
    nohup python3 -m gunicorn --daemon --error-logfile store.out --capture-output store:app \
        --bind $STORING_HOST:$STORING_PORT \
        --workers $STORING_WORKERS --timeout 36000 --worker-class uvicorn.workers.UvicornWorker --reload \
        --certfile=$SSL_FILE --keyfile=$KEY_FILE &
else
    nohup python3 -m gunicorn --daemon --error-logfile store.out --capture-output store:app \
        --bind $STORING_HOST:$STORING_PORT \
        --workers $STORING_WORKERS --timeout 36000 --worker-class uvicorn.workers.UvicornWorker --reload &
fi

echo "🚀 Starting retrieve FastAPI app on port $RETRIEVING_PORT..."
if [[ "$SSL_VALIDATION" == "True" ]]; then
    nohup python3 -m gunicorn --daemon --error-logfile retrieve.out --capture-output retrieve:app \
        --bind $RETRIEVING_HOST:$RETRIEVING_PORT \
        --workers $RETRIEVING_WORKERS --timeout 36000 --worker-class uvicorn.workers.UvicornWorker --reload \
        --certfile=$SSL_FILE --keyfile=$KEY_FILE &
else
    nohup python3 -m gunicorn --daemon --error-logfile retrieve.out --capture-output retrieve:app \
        --bind $RETRIEVING_HOST:$RETRIEVING_PORT \
        --workers $RETRIEVING_WORKERS --timeout 36000 --worker-class uvicorn.workers.UvicornWorker --reload &
fi

cd "$SCRIPT_DIR/client_code" || { echo "❌ Directory not found"; exit 1; }
echo "🚀 Starting token_generator FastAPI app on port $JWT_PORT.."
if [[ "$SSL_VALIDATION" == "True" ]]; then
    echo "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++"
    nohup CONFIG_FILE_PATH=$SSL_VALIDATION ENV_FILE_PATH=$ENV_FILE_PATH python3 -m gunicorn --daemon --error-logfile token_generator.out --capture-output jwt_token_generation.src.main.token_generator:app \
    --bind $JWT_HOST:$JWT_PORT \
    --workers $JWT_WORKERS --timeout 36000 --worker-class uvicorn.workers.UvicornWorker --reload \
    --certfile=$SSL_FILE --keyfile=$KEY_FILE &
else
    echo "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ SSL_VALIDATION is False"
    # nohup CONFIG_FILE_PATH=$SSL_VALIDATION ENV_FILE_PATH=$ENV_FILE_PATH python3 -m gunicorn --daemon --error-logfile token_generator.out --capture-output jwt_token_generation.src.main.jwt_token_generator.token_generator:app \
    # --bind $JWT_HOST:$JWT_PORT \
    # --workers 1 --timeout 36000 --worker-class uvicorn.workers.UvicornWorker --reload &
    ENV_FILE_PATH=$ENV_FILE_PATH python3 -m gunicorn --error-logfile token_generator.out --capture-output jwt_token_generation.src.main.token_generator:app \
    --bind $JWT_HOST:$JWT_PORT \
    --workers $JWT_WORKERS --timeout 36000 --worker-class uvicorn.workers.UvicornWorker --reload &
fi

echo "✅ Successfully hosted FastAPI apps using config from $CONFIG_FILE"

# Wait for all background processes
wait