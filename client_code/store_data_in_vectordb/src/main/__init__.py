from constant import CONFIG_FILE_PATH_KEY, MAIN_CONFIG_FILE_PATH_FOR_TEST, NETWORK_TYPE
import os
from pathlib import Path
import configparser

config = {}
config_file_path = os.getenv(CONFIG_FILE_PATH_KEY, MAIN_CONFIG_FILE_PATH_FOR_TEST)
def load_config():
    print(f'Path: {config_file_path}')
    path = Path(config_file_path)
    if not path.exists():
        raise FileNotFoundError(f"The configuration file at {config_file_path} does not exist.")
    if not path.is_file():
        raise IsADirectoryError(f"The path {config_file_path} is a directory, not a file.")

    config = configparser.ConfigParser()
    config.read(path)
    return config