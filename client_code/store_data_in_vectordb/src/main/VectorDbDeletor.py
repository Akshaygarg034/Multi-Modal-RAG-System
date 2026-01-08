import time
from pymilvus import connections, Collection, utility
from config_loader import load_config
from logger_config import Logger
import os
from constant import STORE_LOG

api_config = load_config()
logger = Logger(
    __name__,
    log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"], STORE_LOG)
).get_logger()


class VectorDbDeleter:
    def __init__(self, collection_name):
        self.collection_name = collection_name
        self.host = api_config["VDB_CREDS"]["HOST"]
        self.port = api_config["VDB_CREDS"]["PORT"]
        self.user = api_config["VDB_CREDS"]["USER"]
        self.password = api_config["VDB_CREDS"]["P_WORD"]

        self._connect()
        self._load_collection()

    def _connect(self):
        connections.connect(
            alias="delete_connection",
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password
        )
        logger.info("Connected to Milvus for deletion")

    def close(self):
        connections.disconnect(alias="delete_connection")
        logger.info("Disconnected from Milvus")

    # =========================
    # COLLECTION LOAD
    # =========================
    def _load_collection(self):
        if self.collection_name not in utility.list_collections(using="delete_connection"):
            raise ValueError(f"Collection '{self.collection_name}' does not exist in Milvus!")

        self.collection = Collection(
            self.collection_name,
            using="delete_connection"
        )
        self.collection.load()
        logger.info(f"Collection '{self.collection_name}' loaded")

    # =========================
    # EXPRESSION BUILDER
    # =========================
    def _build_expr(self, filter_dict):
        """
        Converts:
        {"doc_name": "abc.pdf", "page_number": "1"}

        into:
        metadata["doc_name"] == "abc.pdf" and metadata["page_number"] == "1"
        """
        if not filter_dict:
            raise ValueError(f"delete_on_key dict cannot be empty for deletion!")

        expr_parts = []
        for key, value in filter_dict.items():
            expr_parts.append(f'metadata["{key}"] == "{value}"')

        return " and ".join(expr_parts)

    def delete_by_metadata(self, filter_dict):
        """
        Deletes documents directly using metadata filter (no batching, no ID fetch)
        """
        if not filter_dict:
            raise ValueError("delete_on_key dict cannot be empty for deletion!")

        expr = self._build_expr(filter_dict)
        logger.info(f"Delete expression: {expr}")
        try:
            before_results = self.collection.query(
                expr=expr,
                output_fields=["id"],
                limit=16384
            )
            before_count = len(before_results)
        except Exception as e:
            logger.warning(f"Count before delete failed: {e}")
            before_count = -1

        self.collection.delete(expr=expr)
        self.collection.flush()
        logger.info("Deletion executed successfully")
        try:
            after_results = self.collection.query(
                expr=expr,
                output_fields=["id"],
                limit=16384
            )
            after_count = len(after_results)
        except Exception as e:
            logger.warning(f"Count after delete failed: {e}")
            after_count = -1

        if before_count >= 0 and after_count >= 0:
            deleted_count = before_count - after_count
        else:
            deleted_count = None
        logger.info(f"Deleted records (approx): {deleted_count}")
        return deleted_count