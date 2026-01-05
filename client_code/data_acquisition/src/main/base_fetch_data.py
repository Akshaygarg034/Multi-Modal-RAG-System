import logging
import os
import json
import re

logger = logging.getLogger(__name__)

class BaseFetchData:

    """! @ # $ % ^ & * ( ) + = { } [ ] | \ : ; " ' < > , ? ~ ` these special characters are replaced with _ in the filename and .. is replaced with _ to prevent directory traversal issues. """
    @staticmethod
    def sanitize_filename(name):
        name = re.sub(r'[^a-zA-Z0-9._-]', '_', name)
        name = name.replace("..", "_")
        return name

    @staticmethod
    def save_json(data, file_name, folder_path):
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)  # Create the folder if it doesn't exist
        if data.get("modified_doc_name"):
            file_name = data["modified_doc_name"]

        file_name = BaseFetchData.sanitize_filename(file_name)

        file_path = os.path.join(folder_path, file_name)+".json" #file_name.
        json_file = None
        try:
            json_file = open(file_path, 'w')
            json.dump(data, json_file, indent=4)
        finally:
            if json_file:
                json_file.close()
        logger.debug(f"Saved JSON data to {file_path}")

    def __init__(self, metadata, folder_path, ocr_enabled, source_type=None):
        self.metadata = metadata
        self.dump_path_meta_data = os.path.join(folder_path,"meta")
        self.ocr_enabled = ocr_enabled
        self.source_type = source_type

    def fetch_data_common(self):
        metadata = self.metadata.copy()
        doc_type = metadata.get("doctype")
        all_text = metadata.get("all_text", "")
        supported_image_docs = ["png", "jpg", "jpeg", "pdf"]
        
        if self.source_type in ["no_source", ""]:
            if all_text:
                logger.info(f"Saving metadata for input request'")
                doc_name = metadata["documentname"]
                metadata.pop("all_text", None)
                metadata.pop("word_coordinates", None)
                BaseFetchData.save_json(metadata, doc_name, self.dump_path_meta_data)
            else:
                logger.error(f"OCR data or all_text not found")
                raise ValueError(f"OCR data or all_text not found")

        elif self.ocr_enabled == "true":
            # OCR enabled but no valid source type provided, without a document we cannot fetch its OCR data
            logger.info("OCR enabled but valid source type is missing!")
            raise ValueError("Valid source type is required for OCR enabled!")
            
        else:
            # OCR disabled and document is an image type so we need a source type to fetch the document
            if doc_type in supported_image_docs:
                logger.info(f"{doc_type} with OCR disabled. Needed source type")
                raise ValueError(f"We don't support OCR disabled for '{doc_type}', this document type requires a sourcetype!")
            else:
                # OCR disabled and document is non-image type so we only expect all_text
                if all_text:
                    logger.info(f"Saving metadata for non-image doc '{doc_type}'")
                    doc_name = metadata["documentname"]
                    metadata.pop("all_text", None)
                    metadata.pop("word_coordinates", None)
                    BaseFetchData.save_json(metadata, doc_name, self.dump_path_meta_data)
                else:
                    logger.error(f"OCR is disabled but OCR data (all_text) not found for '{doc_type}'!")
                    raise ValueError(f"OCR is disabled but all_text not found for '{doc_type}'!")
