import asyncio
from concurrent.futures import ProcessPoolExecutor
import subprocess
from fastapi import FastAPI, HTTPException, Request, Depends
import os
import shutil
import uuid
from data_acquisition.src.main.source_factory import main as source_main
from ocr.src.main.ocr_factory import main as ocr_main
from chunking_inference.src.main.chunking_controller import main as chunk_main
from data_cleaning.src.main.main import main as cleaning_main
from embedding_inference.src.main.embedding_formation import main as embedding_main
from store_data_in_vectordb.src.main.storing_vectordb import main as storing_main
from chunking_inference.src.main.nonlayout import semantic_chunker
from datetime import datetime
import json
from load_model import lo_ad
from pool_executor_manager import PoolExecutorManager
import multiprocessing
import os
import re
import numpy as np
from jwt_verification import verify_jwt_token
from config_loader import load_config
from logger_config import Logger
from constant import STORE_LOG
import torch
from store_data_in_vectordb.src.main.VectorDbDeletor import VectorDbDeleter

# Set multiprocessing start method to "spawn" for Kubernetes compatibility
try:
    multiprocessing.set_start_method("spawn", force=True)
except RuntimeError:
    # If already set, continue
    pass


api_config = load_config()
torch_thread_storing=int(api_config["WORKERS"]["TORCH_THREADS_STORING"])


# Set environment variables for better Kubernetes compatibility  
os.environ['OMP_THREAD_LIMIT'] = api_config["WORKERS"]["TORCH_THREADS_STORING"]
os.environ['TOKENIZERS_PARALLELISM'] = 'true'


logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"], STORE_LOG)).get_logger()

logger.debug("Start method:" + multiprocessing.get_start_method())

lo_ad().load_model(api_config)
model_dict = lo_ad().get_model()
max_pipeline_workers=int(api_config["WORKERS"]["MAX_PIPELINE_WORKERS_STORING"])
logger.debug(f"Max pipeline workers: {max_pipeline_workers}")

print("Torch_thread_storing per worker------>",torch_thread_storing)
print("Max_pipeline_workers allowed------>",max_pipeline_workers)

# Initialize executor lazily to avoid module-level issues
_executor = None

def _initialize_worker():
    try:
        torch.set_num_threads(torch_thread_storing)
    except Exception:
        pass

def get_executor():
    global _executor
    if _executor is None:
        _executor = ProcessPoolExecutor(
            max_workers=max_pipeline_workers,
            initializer=_initialize_worker,
        )
    return _executor
app = FastAPI()

def warmup_models(model_dict, logger):
    """
    Warms up loaded models in store by running small dummy inferences.
    Ensures first real API request is fast.
    """
    logger.info("Starting warmup for store models...")
    timings = {}

    # Warmup Doclayout YOLOv10 
    try:
        yolo = model_dict.get("yolov10_invoice")
        if yolo:
            dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
            response = yolo.predict(dummy_img)
            logger.debug(f"DoclayoutYOLO warmup response: {response}")
            logger.info("YOLOv10 invoice model warmup complete.")
    except Exception as e:
        logger.error(f"YOLOv10 warmup failed: {e}", exc_info=True)

    # Warmup SentenceTransformer (embedding model)
    try:
        st_model = model_dict.get("sentence_transformer")
        if st_model:
            response = st_model.encode(["Warmup embedding"])
            logger.debug(f"Embedding model warmup response: {response}")
            logger.info("Embedding warmup complete.")
    except Exception as e:
        logger.error(f"SentenceTransformer warmup failed: {e}", exc_info=True)

    # Warmup Non-layout BERT pipeline
    try:
        chunker = semantic_chunker.NONLAYChunker()
        response = list(chunker.chunk_text("John Doe joined Company in 2025 at New Delhi."))
        logger.debug(f"BERT non-layout model warmup response: {response}")
        logger.info(f"BERT non-layout warmup complete. Produced {len(response)} chunks.")
    except Exception as e:
        logger.error(f"BERT non-layout warmup failed: {e}", exc_info=True)

    # Warmup PII / Gibberish
    try:
        anonymizer = model_dict.get("Anonymize")
        gibberish = model_dict.get("Gibberish")

        if anonymizer:
            response = anonymizer.scan("Dummy text with email test@example.com")
            logger.debug(f"Anonymizer warmup response: {response}")
            logger.info("Anonymizer warmup complete.")
        if gibberish:
            response = gibberish.scan("Warmup normal text")
            logger.debug(f"Gibberish warmup response: {response}")
            logger.info("Gibberish detector warmup complete.")
    except Exception as e:
        logger.error(f"PII/Gibberish/Secrets warmup failed: {e}", exc_info=True)

    logger.info(f"Warmup finished with timings (seconds): {timings}")
    return timings

def append_folder_path(data,main_json_key,keys_to_append):
    for key_to_append in keys_to_append:
        data[main_json_key][key_to_append] = data[key_to_append]
    return data[main_json_key]

def delete_debug_folders(folder):
    doc_folder = folder + "/documents"
    ocr_folder = folder + "/ocr"
    chunk_folder = folder + "/chunks"
    embedd_folder = folder + "/embeddings"
    folder_to_delete = [doc_folder,ocr_folder,chunk_folder,embedd_folder]
    for f_del in folder_to_delete:
        shutil.rmtree((f_del))


def perform_data_aquisition(data, process):
        source_config = append_folder_path(data,"source",["folder_path"])
        source_main(source_config)
        process["source"] = "Done"


def perform_ocr(data, process):
    if data["source"]["source_type"] in ["no_source", ""]:
        return

    # For folder input, always attempt OCR (it only processes image files internally)
    # For single file, check if it's an image/PDF type
    doctype = data["source"]["metadata"].get("doctype", "")
    is_folder = os.path.isdir(data["source"].get("file_path", ""))

    if is_folder or doctype in ["pdf", "png", "jpg", "jpeg"]:
        ocr_config = append_folder_path(data,"ocr_info",["folder_path","source" ])
        ocr_main(ocr_config)
        ocr_path = os.path.join(data["folder_path"],"ocr")
        if os.path.exists(ocr_path) and len(os.listdir(ocr_path))>0:
            process["ocr"] = "Done"
        else:
            process["ocr"] = "Skipped"


def perform_chunking(data, process):
    doctype = data["source"]["metadata"].get("doctype", "")
    is_folder = os.path.isdir(data["source"].get("file_path", ""))

    if is_folder or data["source"]["source_type"] in ["no_source", ""] or doctype not in ["csv", "xlsx", "xls", "json"]:
        chunking_config = append_folder_path(data,"chunking",["folder_path", "source"])
        chunk_main(chunking_config)
        chunks_path = os.path.join(data["folder_path"],"chunks")
        if os.path.exists(chunks_path) and len(os.listdir(chunks_path))>0:
            process["chunking"] = "Done"
        else:
            process["chunking"] = "Issue"


def perform_data_cleaning(data, process):
    if (data["source"]["source_type"] in ["no_source", ""]) or len(data["source"]["metadata"]) != 0 and data["source"]["metadata"]["doctype"] not in ["csv","xlsx", "xls", "json"]:
        if "data_cleaning"  in data and len(data["data_cleaning"])!=0:
            cleaning_config = append_folder_path(data,"data_cleaning",["folder_path"])
            cleaning_main(cleaning_config)
            process["data_cleaning"] = "Done"
        else:
            process["data_cleaning"] = "Issue"


def perform_data_embedding(data, process):
    if "embedding_model"  in data and len(data["embedding_model"])!=0:
        embedding_config = append_folder_path(data,"embedding_model",["folder_path","device"] )
        embedding_main(embedding_config)
        process["embedding"] = "Done"
    else:
        process["embedding"] = "Issue"


def perform_data_storing(data, process):
    if "vectordb"  in data and len(data["vectordb"])!=0:
        vectordb_config = append_folder_path(data,"vectordb",["folder_path","device", "source"] ) 
        storing_main(vectordb_config)
        process["storing"] = "Done"
    else:
        process["storing"] = "Issue"


def is_valid_str(val):
    """Check if a string is non-empty and doesn't contain HTML/script characters."""
    return isinstance(val, str) and val.strip() and not re.search(r'[<>{}"]', val)
 
 
def validate_collection_name(name):
    """Validate vectordb collection name rules."""
    if not isinstance(name, str):
        raise ValueError("Collection name must be a string")
    if not re.match(r"^[A-Za-z_]\w*$", name):
        raise ValueError("Collection name must start with a letter/underscore and contain only alphanumerics and underscores")
    if len(name) >= 255:
        raise ValueError("Collection name too long (must be < 255 characters)")
 
def validate_input(data):
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Invalid input format. Top-level JSON must be an object.")
 
    source = data.get("source", {})
    if source.get("source_type") == "local" and not source.get("file_path"):
        raise HTTPException(status_code=400, detail="'file_path' is required for local source")
 
    # Validate 'vectordb' section
    vectordb = data.get("vectordb", {})
    if "collection_name" not in vectordb or not vectordb["collection_name"]:
        raise HTTPException(status_code=400, detail="Missing 'collection_name' in 'vectordb' section")
    validate_collection_name(vectordb["collection_name"])

def run_process(raw_data):
    logger.debug(f"Input Data: {raw_data}")
    input_json_path = api_config["DEFAULT"]["api_json"]
    data = {}
    if os.path.exists(input_json_path):
        with open(input_json_path, 'r') as f:
            input_json = json.load(f) 
    else:
        raise HTTPException(status_code=400, detail="API JSON path is not valid or not exists at path {}".format(input_json_path))

    data = input_json["store"]
    
    # Set source config for local file
    data["source"]["source_type"] = "local"
    data["source"]["file_path"] = raw_data.get("file_path", "")

    # Set metadata (user-provided fields + internal OCR placeholders)
    metadata = raw_data.get("metadata", {})
    metadata["all_text"] = {}
    metadata["word_coordinates"] = {}
    data["source"]["metadata"] = metadata

    # Data cleaning settings from config
    data["data_cleaning"]["gibberish"] = api_config["DATACLEANING"]["GIBBERISH"]
    data["data_cleaning"]["privacy_and_secrets"] = api_config["DATACLEANING"]["PRIVACY_AND_SECRETS"]
    data["data_cleaning"]["gibberish_threshold"] = api_config["DATACLEANING"]["GIBBERISH_THRESHOLD"]

    # Vectordb settings from request
    data["vectordb"]["collection_name"] = raw_data.get("vdb_collection_name", "")
    data["vectordb"]["delete_on_key"] = raw_data.get("delete_on_key", {})
    validate_input(data)  

    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    unique_id = str(uuid.uuid4())[:8]

    debug_folder = api_config["DEFAULT"]["debug_folder"]
    data["folder_path"] = f"{debug_folder}/{current_time}_{unique_id}"
    os.makedirs(data["folder_path"],exist_ok=True)

    json_file = None
    try:
        json_file = open(data["folder_path"] + "/input_json.json", "w", encoding="utf-8")
        json.dump(data, json_file, indent=4)
    finally:
        if json_file:
            json_file.close()

    process = {
        "source":"skipped",
        "ocr":"skipped",
        "chunking":"skipped",
        "data_cleaning":"skipped",
        "embedding":"skipped",
        "storing":"skipped"
    }

    od_time_process = "NA"
    ocr_time_process = "NA"
    chunking_time_process= "NA"
    data_cleaning_time_process= "NA"
    embedding_time_process= "NA"
    storing_time_process= "NA"
    try:
        if len(data["source"]["metadata"]) != 0:
            od_in_time = datetime.now()
            perform_data_aquisition(data, process)
            od_out_time = datetime.now()
            od_time_process = (od_out_time - od_in_time).total_seconds()

            ocr_in_time = datetime.now()
            perform_ocr(data, process)
            ocr_out_time = datetime.now()
            ocr_time_process = (ocr_out_time - ocr_in_time).total_seconds()


            chunking_in_time = datetime.now()
            perform_chunking(data, process)
            chunking_out_time = datetime.now()
            chunking_time_process = (chunking_out_time - chunking_in_time).total_seconds()

            data_clean_in_time= datetime.now()
            perform_data_cleaning(data, process)
            data_clean_out_time = datetime.now()
            data_cleaning_time_process = (data_clean_out_time - data_clean_in_time).total_seconds()
            
            embedding_in_time = datetime.now()
            perform_data_embedding(data, process)
            embedding_out_time = datetime.now()
            embedding_time_process = (embedding_out_time - embedding_in_time).total_seconds()

        storing_in_time = datetime.now()
        perform_data_storing(data, process)
        storing_out_time = datetime.now()
        storing_time_process = (storing_out_time - storing_in_time).total_seconds()

        message = "Processing completed"

        debug =api_config["DEFAULT"]["debug"]
        
        if debug == "false":
            delete_debug_folders(data["folder_path"])

        if debug == "true":
            response_final = {
            "message": message,
            "od_time_process":od_time_process,
            "ocr_time_process":ocr_time_process,
            "chunking_time_process":chunking_time_process,
            "data_cleaning_time_process":data_cleaning_time_process,
            "embedding_time_process":embedding_time_process,
            "storing_time_process":storing_time_process,
                            }
        else:
            response_final =  {
            "message": message}

        dump_final_response(data, response_final)
        return response_final
    except Exception as e:
        logger.debug(f"Exception : {e}", exc_info= True)
        error_msg = f"{str(e)}"
        raise RuntimeError(error_msg)

def dump_final_response(data, response_final):
    json_file = None
    try:
        json_file = open(data["folder_path"]+"/response_json.json", "w", encoding="utf-8")
        json.dump(response_final, json_file, indent=4)
    finally:
        if json_file:
            json_file.close()

@app.on_event("startup")
async def startup_event():
    # Warm up models at startup
    warmup_models(model_dict, logger)
    
@app.on_event("shutdown")
async def shutdown_event():
    port = int(api_config["API"]["STORING_PORT"])
    try:
        logger.info(f"Trying to kill all processes using port {port}...")
        subprocess.run(["fuser", "-k", f"{port}/tcp"], check=True)
        logger.info(f"Port {port} cleaned up.")
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to kill port {port}: {e}", exc_info=True)
    
    # Clean up the executor
    global _executor
    if _executor is not None:
        logger.info("Shutting down ProcessPoolExecutor...")
        _executor.shutdown(wait=True)
        _executor = None
        logger.info("ProcessPoolExecutor shutdown complete.")

def validate_and_modify_doc_name(metadata):
    """
    Ensures final stored filename (with .json) is <= MAX_LEN chars.
    Uses FULL UUID and truncates document name if needed.
    """
    metadata['modified_doc_name'] = None

    doc_name = metadata.get('documentname', '') 

    if len(doc_name) >= 245:

        if not isinstance(doc_name, str) or not doc_name:
            metadata['modified_doc_name'] = None
            return metadata

        uid = str(uuid.uuid4())

        MAX_LEN = 245
        EXT = ".json"

        fixed_length = len(uid) + 1 + len(EXT)
        allowed_doc_len = MAX_LEN - fixed_length

        if allowed_doc_len < 0:
            metadata['modified_doc_name'] = uid[:MAX_LEN]
            return metadata

        truncated_doc_name = doc_name[:allowed_doc_len]

        final_name = f"{uid}_{truncated_doc_name}"

        metadata['modified_doc_name'] = final_name
    return metadata


@app.post("/bundle_storing") #
async def bundle_storing(request: Request,authorization: str = Depends(verify_jwt_token)):
    if authorization is not None:
        return authorization
    try:
        input_data = await request.json()
        if input_data.get("metadata") not in [None, '', {}]:
            input_data['metadata'] = validate_and_modify_doc_name(input_data['metadata'])
        elif input_data.get("metadata") in [None, '', {}] and input_data.get("delete_on_key") not in [None, '', {}]:
            vector_db_deleter = VectorDbDeleter(input_data["vdb_collection_name"])
            value=vector_db_deleter.delete_by_metadata(input_data["delete_on_key"])
            vector_db_deleter.close()
            return {"message": "Deletion completed successfully, deleted count: {}".format(value)}
        else:
            raise HTTPException(status_code=400, detail="Invalid input: 'metadata' is required for document processing or 'delete_on_key' is required for deletion")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON input")

    try:
        logger.info(f"Current multiprocessing start method: {multiprocessing.get_start_method()}")
        logger.info(f"ProcessPoolExecutor status: {get_executor()}")
        loop = asyncio.get_event_loop()
        logger.info("Starting process execution...")

        result = await asyncio.wait_for(
            loop.run_in_executor(get_executor(), run_process, input_data),
            timeout=None
        ) 
        logger.info("Process execution completed successfully")
        return result
    except asyncio.TimeoutError:
        logger.info("Process execution timed out after 5 minutes")
        raise HTTPException(status_code=408, detail="Request timeout - process execution took too long")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))