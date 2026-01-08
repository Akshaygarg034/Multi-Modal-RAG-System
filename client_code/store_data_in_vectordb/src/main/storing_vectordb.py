import numpy as np
import pandas as pd
from pymilvus import utility,Collection, DataType, connections, FieldSchema, CollectionSchema, MilvusClient, DataType
import json
import os
import time
from tqdm import tqdm
from collections import defaultdict
from scipy.sparse import csr_matrix
import re
import constant as constants
from datetime import datetime, timedelta
import random
from tqdm import tqdm
from store_data_in_vectordb.src.main import load_config
from constant import STORE_LOG
from logger_config import Logger
from config_loader import load_config
api_config = load_config()
logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"],STORE_LOG)).get_logger()

pattern = r"(_Sheet\d+)|(_page_\d+$)"
special_symbols = [
    "!","#","$","%","&","'","(",")","*","+",",","-",".","/",":",";","<",
    "="," >", "?", "@", "[", "\\", "]", "^", "_", "`", "{", "|", "}", "~",
    '"', '±', '§', '©', '®', '™', 'µ', '¶', '÷', '×', '°', '•', '²', '³', 
    '¼', '½', '¾', '∞', '∑', '∏', '∫', '√', '∆', '∇', '∂', '≈', '≠', '≥', 
    '≤', '⊕', '⊗', '⊥', '∈', '∉', '∩', '∪', '∧', '∨', '¬', '∀', '∃', '∅',
    '∝', '∠', '⊆', '⊂', '⊇', '⊃', '≡', '⇒', '⇔', '∴', '∵', '↔', '←', '↑',
    '→', '↓', '↕', '↖', '↗', '↘', '↙','',' ','[]'
]


class VectorDb():
    def __init__(self,sink_settings):
        self.collection_name = sink_settings["collectionName"]
        self.metric_type = sink_settings["metricType"]
        self.index_type = sink_settings["indexType"]
        self.batch_size = sink_settings["batch_size"]  if "batch_size" in sink_settings else 1000
        self.make_connection(sink_settings)
        self.load_collection()
        
    def index_params_selecter(self, index_type):
        if index_type in ["AUTOINDEX", "FLAT"]:
            return {}
        elif index_type in ["IVF_SQ8","IVF_FLAT"]:   
            return {"nlist": 128}
        elif index_type == "IVF_PQ":
            return {"nlist": 128, "m": 16}
        elif index_type == "HNSW":
            return {"M": 64, "efConstruction": 128}
        elif index_type == "SCANN":
            return {"nlist": 128}
        else:
            raise ValueError("Invalid index type provided!!!")
        
    def make_connection(self,sink_settings):
        host = sink_settings["vectorDbHost"]
        port = sink_settings["vectorDbport"]
        user = sink_settings["userName"]
        password_value = sink_settings["password"] 

        connection_args = {
            "alias": "connection",
            "host": host,
            "port": port,
            "user": user,
            "password": password_value  
        }

        connections.connect(**connection_args)
        logger.info("\n=============Connected to vectordb successfully=============\n")

    def save_metadata_tracker(self, data, tracker_path, prefix=''):
        meta_info_to_dump = {}
        meta_schema = {}
        sample_metadata = {}

        def add_to_schema(key, value):
            meta_schema[key] = type(value).__name__

        def process_dict(data_dict, prefix=''):
            nonlocal sample_metadata
            if not sample_metadata:
                sample_metadata = data_dict

            for key, value in data_dict.items():
                current_prefix = f"{prefix}.{key}" if prefix else key
                process_item(value, current_prefix)

        def process_list(data_list, prefix=''):
            for item in data_list:
                process_item(item, prefix)

        def process_item(item, prefix=''):
            if isinstance(item, dict):
                process_dict(item, prefix)
            elif isinstance(item, list):
                process_list(item, prefix)
            else:
                add_to_schema(prefix, item)

        process_item(data, prefix)

        meta_info_to_dump["sample"] = sample_metadata
        meta_info_to_dump["schema"] = meta_schema

        with open(tracker_path, 'w') as f:
            json.dump(meta_info_to_dump, f, indent=4)
            logger.debug(f"Created metadata file at: {tracker_path}")

    """! @ # $ % ^ & * ( ) + = { } [ ] | \ : ; " ' < > , ? ~ ` these special characters are replaced with _ in the filename and .. is replaced with _ to prevent directory traversal issues. """
    @staticmethod
    def sanitize_filename(name):
        name = re.sub(r'[^a-zA-Z0-9._-]', '_', name)
        name = name.replace("..", "_")
        return name

    def update_and_save_metadata_tracker(self, item, meta_data_path, metadata, tracker_path):
        meta = {}
        if str(item[1]['text']) not in special_symbols:
            meta["dense"] = np.asarray(item[0], dtype=np.float64)
            meta["text"] = str(item[1]["text"])
            base_name_without_extension = VectorDb.sanitize_filename(item[1]["doc_name"])
            meta_data_file_path = os.path.join(meta_data_path, re.sub(pattern, '', base_name_without_extension))+ '.json'
            match = re.search(r'(?:page_|Sheet)(\d+)', base_name_without_extension, re.IGNORECASE)
            page_number = match.group(1) if match else None
            if os.path.exists(meta_data_file_path): 
                with open(meta_data_file_path, 'r') as f:
                    meta_json = json.load(f)
                    if page_number:
                        meta_json["page_number"] = page_number
            else:
                meta_json = {"doc_name":item[1]["doc_name"]}
            meta_json=validate_and_clean_metadata(meta_json)
            meta["metadata"] = dict(meta_json)
            self.save_metadata_tracker(meta["metadata"],tracker_path)
            metadata.append(meta)


    def store_vectordb(self,document,meta_data_path, metadata_of_folder, delete_on_key,local_config):
        """Initialize or load existing metadata tracker"""
        tracker_folder_path = local_config["DEFAULT"]["metadata_tracker"]
        tracker_path = f"{tracker_folder_path}/{self.collection_name}.json"
        tracker_dir = os.path.dirname(tracker_path)
        
        # Check if the directory exists, create it if not
        if not os.path.exists(tracker_dir):
            logger.debug(f"Directory {tracker_dir} not found. Creating it.")
            os.makedirs(tracker_dir, exist_ok=True)
  
        metadata = []
        if not document and not metadata_of_folder:
            metadata = []
        else:
            for item in document:
                self.update_and_save_metadata_tracker(item, meta_data_path,metadata, tracker_path)
        if delete_on_key :
            self.delete_or_update_document(self.db_collection, metadata, delete_on_key, self.batch_size)
        else:
            for i in tqdm(range(0, len(metadata), self.batch_size)):
                self.db_collection.insert(metadata[i:i+self.batch_size])
                logger.info("Succesfully dumped data in vectordb")
        # self.save_metadata_tracker(metadata_tracker, self.collection_name, columns)
        self.close_connection()
    
    def close_connection(self):
        connections.disconnect(alias="connection")

    def recreate_collection(self):
        if self.collection_name in utility.list_collections():
            utility.drop_collection(self.collection_name)
            logger.debug(f"Collection '{self.collection_name}' existed and was deleted.")
                    

    def create_collection(self):
        fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="dense", dtype=DataType.FLOAT_VECTOR, dim=768),  
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="metadata", dtype=DataType.JSON)
    ]
     
        schema = CollectionSchema(fields, "A collection for vector search")
        self.db_collection = Collection(
            name=self.collection_name,
            schema=schema,
            using="connection",
            properties={"collection.autoindex.enabled": True}
        )

        # Create index for dense vectors
        dense_index_params = {
            "metric_type": self.metric_type,
            "index_type": self.index_type,
            "params": self.index_params_selecter(self.index_type)
        }
        self.db_collection.create_index(
            field_name="dense",
            index_params=dense_index_params
        )
        logger.debug(f"Collection '{self.collection_name}' created successfully with auto-indexing enabled.")
        
    def load_collection_with_retry(self, collection):
        max_retries = 3
        for attempt in range(max_retries):
            try:
                collection.load()
                logger.info("Collection loaded successfully after data insertion.")
                return
            except Exception as e:
                logger.error(f"Attempt {attempt + 1} failed to load collection: {e}", exc_info=True)
                if attempt == max_retries - 1:
                    raise
                logger.info("Retrying...")
                time.sleep(5)

    def load_collection(self):
        if self.collection_name in utility.list_collections(using="connection"):
            logger.info("collection existed")
            self.db_collection =  Collection(self.collection_name,using="connection")
            self.db_collection.load()
        else:
            logger.info("not existed hence creating")
            self.create_collection()
            self.load_collection_with_retry(self.db_collection)

    def delete_or_update_document(self, collection, new_data, update_on_key, batch_size):
        expr = " and ".join([f'metadata["{k}"] == "{v}"' for k, v in update_on_key.items()])

        results = collection.query (expr=expr,output_fields=["id"],limit=16384)
        if not results:
            logger.debug("No document found with such key and values, hence no deletion can happen!")
            if new_data:
                logger.debug("No document found with such key and values, hence inserting new data!")
                for i in tqdm(range(0, len(new_data),batch_size)):
                    collection.insert(new_data[i:i+batch_size])
                    logger.debug("Succesfully dumped data in vector db")
            return
        ids_to_delete = [res["id"] for res in results]
        collection.delete(expr=f"id in {ids_to_delete}")
        logger.debug(f"Deleted document(s) with ID(s): {ids_to_delete}")
        if new_data:
            for i in tqdm(range(0, len(new_data), batch_size)):
                collection.insert(new_data[i:i+batch_size])
                logger.debug("Succesfully dumped data in vector db")

def normalize(k):
    return k.lower().replace(" ", "").replace("_", "")

def get_size(d):
    return len(json.dumps(d, ensure_ascii=False).encode("utf-8"))

def validate_and_clean_metadata(metadata: dict) -> dict:
    if not isinstance(metadata, dict):
        metadata = {}
        
    MAX_BYTES = 65535

    important_keys = {
        "parentFolderIndex",
        "documentname",
        "objectindex",
        "objecttype",
        "owner",
        "author",
        "filecategory",
        "documenttype",
        "parentObjectType",
        "version",
        "recordnumber",
        "modifieddate",
        "publicationdate",
        "doctype",
        "accesseddate",
        "ownerindex",
        "boxid",
    }
    #Mandatory removal of modified_doc_name
    if "modified_doc_name" in metadata:
        del metadata["modified_doc_name"]

    normalized_important = {normalize(k) for k in important_keys}

    if get_size(metadata) <= MAX_BYTES:
        return metadata

    removable_keys = [
        key for key in metadata
        if normalize(key) not in normalized_important
    ]
    
    removable_keys.sort(
        key=lambda k: len(str(metadata.get(k, ""))),
        reverse=True
    )
    for key in removable_keys:
        del metadata[key]

        if get_size(metadata) <= MAX_BYTES:
            return metadata

    raise ValueError(
        "Metadata size exceeds 64KB even after removing non-essential and essential fields."
    )

def main(config):
    collection_name = config[constants.COLLECTION_NAME]
    local_config =load_config()
    host_name = local_config["VDB_CREDS"][constants.HOST_NAME]
    port = int(local_config["VDB_CREDS"][constants.PORT])
    metric_type = config.get("metric_type") if config.get("metric_type", "") != "" else "IP"
    index_type = config.get("index_type") if config.get("index_type", "") != "" else "IVF_FLAT" 
    user_name = local_config["VDB_CREDS"]["USER"]
    p_word = local_config["VDB_CREDS"]["P_WORD"]
    folder_path = config["folder_path"]
    batch_size =  config.get("batch_size") if config.get("batch_size", "") != "" else 1000 
    delete_on_key = config["delete_on_key"] if "delete_on_key" in config else {}
    if ("source" in config and len(config["source"])!=0) and ("objecttype" in config["source"]["metadata"]) and (config["source"]["metadata"]["objecttype"] in ["F"]):
        document = {}
        metadata = validate_and_clean_metadata(config["source"]["metadata"])
    elif ("source" in config and len(config["source"])!=0) and len(config["source"]["metadata"]) == 0:
         document = {}
         metadata = {}
    else:
        chunk_path_json = os.path.join(folder_path,"embeddings","embeddings.json")
        with open(chunk_path_json, 'r') as chunk_file:
            document = json.load(chunk_file)
        metadata={}

    meta_data_path = folder_path+"/meta"
        
    if meta_data_path == "NA" or meta_data_path == "":
         meta_data_path = None

    obj = VectorDb({
      "collectionName": collection_name,
      "vectorDbHost": host_name,
      "vectorDbport": port,
      "metricType":metric_type,
      "indexType": index_type,
      "userName":user_name,
      "password": p_word,
      "batch_size":batch_size
    })
    obj.store_vectordb(document,meta_data_path, metadata, delete_on_key,local_config)

