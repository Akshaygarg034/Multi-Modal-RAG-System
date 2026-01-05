import os
import re
import shutil
from pdf2image import convert_from_path
from data_acquisition.src.main.base_fetch_data import BaseFetchData
from pool_executor_manager import PoolExecutorManager
from logger_config import Logger
from config_loader import load_config
from constant import STORE_LOG

api_config = load_config()
logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"], STORE_LOG)).get_logger()

SUPPORTED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg", "docx", "txt"}


class LocalSource:
    def __init__(self, config):
        self.file_path = config["file_path"]
        self.metadata = config["metadata"]
        self.folder_path = config["folder_path"]
        self.dump_path_documents = os.path.join(self.folder_path, "documents")
        self.dump_path_meta = os.path.join(self.folder_path, "meta")

    @staticmethod
    def sanitize_filename(name):
        name = re.sub(r'[^a-zA-Z0-9._-]', '_', name)
        name = name.replace("..", "_")
        return name

    def fetch_data(self):
        os.makedirs(self.dump_path_documents, exist_ok=True)
        os.makedirs(self.dump_path_meta, exist_ok=True)

        if os.path.isdir(self.file_path):
            self._process_folder()
        elif os.path.isfile(self.file_path):
            self._process_single_file(self.file_path)
        else:
            raise FileNotFoundError(f"Path not found: {self.file_path}")

    def _process_folder(self):
        """Process all supported files in the given folder."""
        logger.info(f"Processing folder: {self.file_path}")

        files = [
            f for f in os.listdir(self.file_path)
            if os.path.isfile(os.path.join(self.file_path, f))
            and f.rsplit(".", 1)[-1].lower() in SUPPORTED_EXTENSIONS
        ]

        if not files:
            raise ValueError(f"No supported files found in {self.file_path}. Supported: {SUPPORTED_EXTENSIONS}")

        logger.info(f"Found {len(files)} supported files to process.")

        for filename in files:
            full_path = os.path.join(self.file_path, filename)
            self._process_single_file(full_path)

        # Set modified_doc_name to None so downstream processes ALL files
        self.metadata["modified_doc_name"] = None
        logger.info(f"Folder processing complete. {len(files)} files ingested.")

    def _process_single_file(self, filepath):
        """Process a single file - copy/convert and save metadata."""
        logger.info(f"Processing file: {filepath}")

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        filename = os.path.basename(filepath)
        name_without_ext, ext = os.path.splitext(filename)
        ext = ext.lstrip(".").lower()

        if ext not in SUPPORTED_EXTENSIONS:
            logger.warning(f"Skipping unsupported file: {filename}")
            return

        sanitized_name = self.sanitize_filename(name_without_ext)

        # Update metadata for this file
        self.metadata["documentname"] = sanitized_name
        self.metadata["doctype"] = ext
        if "modified_doc_name" not in self.metadata or self.metadata.get("modified_doc_name") is not None:
            self.metadata["modified_doc_name"] = sanitized_name

        if ext == "pdf":
            self._process_pdf(filepath, sanitized_name)
        elif ext in ["png", "jpg", "jpeg"]:
            self._process_image(filepath, sanitized_name, ext)
        elif ext in ["docx", "txt"]:
            self._process_text_doc(filepath, sanitized_name, ext)

        # Save metadata for this file
        meta_to_save = {k: v for k, v in self.metadata.items() if k not in ["all_text", "word_coordinates"]}
        BaseFetchData.save_json(meta_to_save, sanitized_name, self.dump_path_meta)

    def _process_pdf(self, filepath, sanitized_name):
        logger.info(f"Converting PDF to images: {sanitized_name}")
        images = convert_from_path(filepath)

        executor = PoolExecutorManager.get("thread")
        futures = []
        for i, image in enumerate(images):
            futures.append(executor.submit(self._save_page_image, image, i, sanitized_name))
        [f.result() for f in futures]

        # For multi-page PDFs, set modified_doc_name to None so chunker processes all pages
        self.metadata["modified_doc_name"] = None
        logger.info(f"PDF converted to {len(images)} page images.")

    def _save_page_image(self, image, page_idx, sanitized_name):
        image_filename = f"{sanitized_name}_page_{page_idx + 1}.png"
        image_path = os.path.join(self.dump_path_documents, image_filename)
        image.save(image_path, "PNG")
        logger.debug(f"Saved page: {image_filename}")

    def _process_image(self, filepath, sanitized_name, ext):
        dest_filename = f"{sanitized_name}.{ext}"
        dest_path = os.path.join(self.dump_path_documents, dest_filename)
        shutil.copy2(filepath, dest_path)
        logger.debug(f"Copied image: {dest_filename}")

    def _process_text_doc(self, filepath, sanitized_name, ext):
        dest_filename = f"{sanitized_name}.{ext}"
        dest_path = os.path.join(self.dump_path_documents, dest_filename)
        shutil.copy2(filepath, dest_path)
        logger.debug(f"Copied document: {dest_filename}")
