from data_acquisition.src.main.local_source import LocalSource
from data_acquisition.src.main.base_fetch_data import BaseFetchData
import os
from constant import STORE_LOG
from logger_config import Logger
from config_loader import load_config
api_config = load_config()
logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"],STORE_LOG)).get_logger()


def main(config):
    source_type = config.get("source_type", "local")

    if source_type == "local":
        logger.info("==> Processing local file")
        handler = LocalSource(config)
        handler.fetch_data()
    elif source_type in ["no_source", ""]:
        logger.info("==> No source - using provided text directly")
        handler = BaseFetchData(
            config.get("metadata", {}),
            config.get("folder_path", "."),
            api_config["OCR"]["OCR_ENABLED"],
            source_type=source_type
        )
        handler.fetch_data_common()
    else:
        raise ValueError(f"Unsupported source type: '{source_type}'. Use 'local' or 'no_source'.")

