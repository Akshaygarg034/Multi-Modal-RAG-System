from concurrent.futures import ProcessPoolExecutor
from multiprocessing import shared_memory
import pickle
import subprocess
from fastapi import FastAPI, HTTPException, Request, Depends
import uvicorn
import os
import json
from datetime import datetime
from shared_mem import close_and_unlink_shared_memory, create_shared_memory
from vector_retrieval.src.main.main import main as retrieve_main
from vector_retrieval.src.main.vector_db import connect
from vector_retrieval.src.main.inference_engine import LLM
from sentence_transformers import SentenceTransformer
import time
import logging
from itertools import islice
import uuid
import asyncio
import multiprocessing
import re
import unicodedata
from config_loader import load_config
from jwt_verification import verify_jwt_token
import ast
import torch
from logger_config import Logger
from constant import RETRIEVAL_LOG, embedding_base_model

app = FastAPI()
api_config = load_config()
logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"], RETRIEVAL_LOG)).get_logger()


class SessionData:
    def __init__(self):
        self.remaining_docs = []
        self.query = None
        self.meta_time = None
        self.embed_time = None
        self.search_time = None
        self.decompose_time = None
        self.overall_time = None
        self.limit = None
        self.last_access_time = time.time()

models = {}

def init_worker_models():
    """
    Initializes and warms up the models for each worker process.
    This runs once per ProcessPoolExecutor worker.
    """
    global worker_models
    logger.info(f"[Worker {os.getpid()}] Initializing worker models...")
    embedding_model_path = api_config["MODEL_PATHS"]["Models_Path"] + embedding_base_model

    # Load embedding model
    embedding_model = SentenceTransformer(embedding_model_path, trust_remote_code=True, device="cpu")
    
    # Warmup embedding model
    warmup_text = "Warmup test query " * 100
    _ = embedding_model.encode(warmup_text)

    models['embedding_model'] = embedding_model
    logger.info(f"[Worker {os.getpid()}] Worker models initialized and warmed up.")

def create_cfg(cfg,api_config):
    INPUT_JSON_FILENAME = api_config["DEFAULT"]["api_json"]
    try:
        if os.path.exists(INPUT_JSON_FILENAME):
            with open(INPUT_JSON_FILENAME, "r") as json_file:
                input_json = json.load(json_file)
                data = input_json["retrieve"]
                
                for section, values in data.items():
                    section = section.upper()
                    cfg[section] = {}
                    for key, value in values.items():
                        if isinstance(value, bool):
                            value = str(value).upper()
                        cfg[section][key.replace(" ", "").upper()] = str(value)

    except Exception:
        logger.error("Failed during startup preload", exc_info=True)


async def expire_sessions_task():
    while True:
        now = time.time()
        for session_id in shared_list:
            shm = shared_memory.SharedMemory(create=False, name=session_id)
            session = pickle.loads(shm.buf)
            if now - session.last_access_time > 120:  # 2 minutes
                close_and_unlink_shared_memory(session_id)
                shared_list.remove(session_id)
                logger.debug(f"Session {session_id} expired and cleaned up.")
            shm.close()
        await asyncio.sleep(30)  # Check every 30 seconds


cfg = {}
create_cfg(cfg,api_config)
manager = None
shared_list = None
process_executor = None

def warmup_task():
    return "warmup"

@app.on_event("startup")
def startup_event():
    global manager, shared_list, process_executor
    multiprocessing.set_start_method("spawn", force=True)
    from multiprocessing import Manager

    manager = Manager()
    shared_list = manager.list()

    max_pipeline_workers = int(os.getenv("MAX_PIPELINE_WORKERS_RETRIEVAL",api_config["WORKERS"]["MAX_PIPELINE_WORKERS_RETRIEVAL"]))
    logger.debug(f"Max pipeline workers: {max_pipeline_workers}")
    process_executor = ProcessPoolExecutor(
        max_workers=max_pipeline_workers,
        initializer=init_worker_models
    )

    # Force worker creation and model warmup at startup
    futures = [process_executor.submit(warmup_task) for _ in range(max_pipeline_workers)]
    for f in futures:
        f.result()  # block until workers are ready

    asyncio.create_task(expire_sessions_task())
    logger.info("✅ All worker models warmed up at startup.")


def deep_search(metadata, key, value):
    """
    Recursively searches for a key-value pair in nested metadata.
    Returns True if found, otherwise False.
    """
    if isinstance(metadata, dict):
        for k, v in metadata.items():
            if k == key and v == value:
                return True
            elif isinstance(v, (dict, list)):
                return deep_search(v, key, value)
    elif isinstance(metadata, list):
        for item in metadata:
            if isinstance(item, dict) and deep_search(item, key, value):
                return True
    return False


def sort_key(x, key):
    value = x['metadata'].get(key, "")
    if isinstance(value, str) and "T" in value and "Z" in value:
        try:
            return datetime.fromisoformat(value.replace("Z", ""))
        except ValueError:
            pass 
    return value


def batch_generator(data, batch_size=10):
    it = iter(data)
    while True:
        batch = list(islice(it, batch_size))
        if not batch:
            break
        yield batch

def get_unique_documents(batch, query, llm, limit, llm_flag):
    seen_keys = set()
    unique_docs = []
    if  llm_flag.lower() == "true":
        batch = generate_relevancy_prompt_with_context(query, batch, llm)

    for item in batch:
        object_index = item['metadata'].get('objectindex', None)
        document_name = item['metadata'].get('documentname', None)
        key = (object_index, document_name) if object_index else (document_name,)
        if key not in seen_keys:
            seen_keys.add(key)
            unique_docs.append(item)
            if len(unique_docs) == limit:
                break

    return unique_docs

def process_batches(query, filtered_response, llm, limit, session, llm_flag):
    if len(session.remaining_docs) == 0:
        generator = batch_generator(filtered_response, batch_size=10)
        session.remaining_docs = list(generator)
        if not session.remaining_docs:  # This handles the empty case
            return [], [] 
    try:
        first_batch = session.remaining_docs.pop(0)
    except StopIteration:
        return []
    unique_docs = get_unique_documents(first_batch, query, llm, limit, llm_flag)
    return unique_docs,first_batch  

def format_quotes(response: str) -> str:
    start = response.find('```')
    end = response.rfind('```')
    if start == -1 or end == -1:
        raise ValueError("Input string does not contain valid boundaries")
    return response[start:end+3]

def format_sql(response: str) -> str:
    if response.startswith('```sql'):
        response = response[6:]
    if response.endswith('```'):
        response = response[:-3]
    return response

def format_json(response: str) -> str:
    if response.startswith('```json'):
        response = response[6:]
    if response.endswith('```'):
        response = response[:-3]
    return response
def format_json(response: str) -> str:
    start = response.find('{')
    end = response.rfind('}')
    if start == -1 or end == -1:
        raise ValueError("Input string does not contain valid JSON boundaries")
    return response[start:end+1]


def generate_relevancy_prompt_with_context(query, documents, llm):
    doc_items = []
    for idx, doc in enumerate(documents):
        document_id = doc.get("doc_id", None)
        document_text = doc.get("text", "N/A") # truncate if needed
        doc_items.append(f"Document ID: {document_id}\n   Document Snippet: {document_text}")

    doc_block = "\n\n".join(doc_items)
    prompt = f"""
    You are a domain expert tasked with identifying documents that are highly relevant to a given query.
    Your task is to find which document is relevant to query by analysis the content of the document
    You will receive:
    - A search query
    - A list of documents (in JSON format), each containing:
        - "DocumentID" (string, do not change this)
        - "text" (a snippet from the document)

    ### Objective:
    Analyse the given text corresponding to the query to find the relevant document
    Check if the text satisfies the query or able to answer the query.

    ### Instructions:
    - **Do not change the original "DocumentID" or "text" fields**.
    - Mark a document as **"Relevance": "1"** if the query can be answered by it or if it satisfies the condition of query
    - **Do not skip any document to be added in the result**.

    ### Query:
    "{query}"

    ### Documents:
    {doc_block}

    ### Output Format:
    Return the result for **all the documents** in JSON format, like below:
    Provide reasoning that how you approached towards this relevancy decision of 0 or 1 , step by step.
    JSON Format:
    {{
        "Documents":[
                    {{ 
                    "DocumentID": "DocumentID", 
                    "text": "text", 
                    "Relevance": "Relevance",
                    "reasoning":"reasoning" 
                    }}
                    ]
    }}

    Do not leave any key in output empty! Make sure you included all the documents from doc block into the output.
    """
    start_llm = time.time()
    raw_response = llm.generate(prompt, output_schema='json')['message']['content']
    logger.debug(f"raw_response:{raw_response}")
    end_llm  =time.time() -start_llm
    logger.debug(f"************llm evaluate time: {end_llm}")
    # try:
    if 'sql' in raw_response:
        formatted_res = format_sql(raw_response)
    elif '```' in raw_response:
        formatted_res = format_quotes(raw_response)
    try:
        formatted_res = ast.literal_eval(raw_response.strip().removeprefix("```json").removesuffix("```").strip())
    except json.JSONDecodeError as e:
        logger.error(f"Failed to decode JSON: {e}", exc_info=True)
        formatted_res = raw_response
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}", exc_info=True)
        formatted_res = raw_response
    parsed_response = formatted_res.get("Documents") or formatted_res.get("documents")

    relevant_docnames =[]
    for d in parsed_response:
        if isinstance(d, dict) and "Relevance" in d and d["Relevance"] == "1":
            relevant_docnames.append(d["DocumentID"])
    filtered_doc = []
    for doc in documents:
        doc_id = str(doc.get("doc_id", ""))
        if doc_id in relevant_docnames:
            filtered_doc.append(doc)
    return filtered_doc


def is_valid_str(val: str) -> bool:
    if not isinstance(val, str) or not val.strip():
        return False
    stripped_val = val.strip()
    return (
        not re.search(r'[<>{}"\'`]', stripped_val) and
        not re.match(r'^<.*>$', stripped_val)  
    )

def is_safe_query(val: str) -> bool:
    if not isinstance(val, str) or not val.strip():
        return False

    normalized_val = unicodedata.normalize("NFKC", val).lower()
    sanitized_val = re.sub(r'[ï¿½<>\"\'`]', '', normalized_val)

    blocked_patterns = [
        "script", "onerror", "onload", "iframe", "svg", "object", "alert(",
        "javascript:", "redirect 302", "https://",
        "&delete", "location.href", "window.location"
    ]
    return not any(pattern in sanitized_val for pattern in blocked_patterns)

def validate_required_fields(vectordb: dict, keys: list):
    for key in keys:
        if key not in vectordb:
            raise ValueError(f"Missing required field: '{key}'")

def validate_collection_name(name: str):
    if not is_valid_str(name):
        raise ValueError("Invalid or unsafe value for: 'COLLECTION'")
    if not re.match(r"^[A-Za-z_]\w*$", name):
        raise ValueError("Invalid format for 'COLLECTION' name.")
    if len(name) >= 255:
        raise ValueError("'COLLECTION' name must be less than 255 characters.")

def validate_positive_int_field(value, field_name):
    if not str(value).strip().isdigit() or int(value) <= 0:
        raise ValueError(f"'{field_name}' must be a positive integer.")

def validate_optional_field(field_name: str, value):
    if value and (not is_valid_str(value) or not is_safe_query(value)):
        raise ValueError(f"Unsafe or invalid value for optional field: '{field_name}'")

def validate_input(vectordb: dict):
    required_keys = ["COLLECTION", "TOP_K", "LIMIT"]
    validate_required_fields(vectordb, required_keys)

    validate_collection_name(vectordb["COLLECTION"])
    validate_positive_int_field(vectordb["TOP_K"], "TOP_K")
    validate_positive_int_field(vectordb["LIMIT"], "LIMIT")

def _handle_new_session(raw_data, shared_list):
    """
    Handles the entire process for a new session: initialization,
    retrieval, processing, and final response generation.
    """
    start_time = time.time()
    session_id = str(uuid.uuid4())
    session = SessionData()
    session.last_access_time = time.time()
    process_status = {}

    
    # Update runtime values
    logger.info("Updating runtime values...")
    vectordb = cfg["VECTORDB"]
    vectordb["COLLECTION"] = raw_data.get("vdb_collection_name", vectordb["COLLECTION"])
    vectordb["USER"] = api_config["VDB_CREDS"]["USER"]
    vectordb["PASS"] = api_config["VDB_CREDS"]["P_WORD"]
    vectordb["HOST"] = api_config["VDB_CREDS"]["HOST"]
    vectordb["PORT"] = api_config["VDB_CREDS"]["PORT"]
    vectordb["LLM_FLAG"] = raw_data.get("llm_response_filter","false")
    vectordb["QUERY"] = raw_data.get("query", "")
    vectordb["TOP_K"] = top_k_input if (top_k_input := raw_data.get("no_of_items_to_fetch")) and str(top_k_input).strip().isdigit() else vectordb["TOP_K"]
    vectordb["LIMIT"] = limit_input if (limit_input := raw_data.get("max_limit")) and str(limit_input).strip().isdigit() else vectordb["LIMIT"]
    validate_input(vectordb) 
    logger.info("Connecting to vector database...")
    # Reconnect to vector DB with updated runtime values
    connection_params = {
        'host': vectordb['HOST'],
        'port': vectordb['PORT'],
        'user': vectordb['USER'],
        'pass': vectordb['PASS'],
        'collection': vectordb['COLLECTION']
    }
    collection = connect(connection_params)
    models['vectordb_collection'] = collection
    models['collection_name'] = vectordb['COLLECTION']
    models['top_k'] = vectordb['TOP_K']
    
    logger.info("Calling retrieve_main...")
    result,session.embed_time, session.meta_time, session.search_time, session.decompose_time = retrieve_main(cfg,models)
    session.query = result[0]["query"]
    response = result[0]["result"]
    process_status['retrieve'] = 'Success!!!' 
    key = raw_data.get("sort_by", "")   

    # Sort response
    response.sort(key=lambda x: sort_key(x, key))  
    document_type = raw_data.get("search_criteria", {})
    filtered_response = []
    for item in response:
        metadata = item.get("metadata", {})
        match_found = all(deep_search(metadata, k, v) for k, v in document_type.items())
        if match_found:
            filtered_response.append(item)

    if  vectordb["LLM_FLAG"].lower() == "true":
        llm= LLM(cfg)
    else:   
        llm = "NA"
    session.limit=vectordb["LIMIT"]
    unique_docs, first_batch = process_batches(session.query, filtered_response, llm, session.limit, session, vectordb["LLM_FLAG"] )
    session.overall_time = time.time()-start_time
    session.last_access_time = time.time()
    create_shared_memory(session, session_id)
    shared_list.append(session_id)
    return {"sessionid": session_id,"query":session.query, "result":unique_docs,"meta_filter_creation_time":session.meta_time,"embedding_creation_time":session.embed_time,"search_time":session.search_time,"decomposition_time":session.decompose_time,"overall_api_time":session.overall_time,"overall_result":first_batch }

def run_process(raw_data, shared_list):
    NUM_CPUS = os.cpu_count()
    logger.debug(f"Number of CPUs: {NUM_CPUS}")
    torch.set_num_threads(int(api_config["WORKERS"]["TORCH_THREADS_RETRIEVAL"]))
    logger.debug(f"Set torch threads to: {api_config['WORKERS']['TORCH_THREADS_RETRIEVAL']}")
    logger.debug(f"Input Data: {raw_data}")
    try:
        session_id = raw_data.get("sessionid")

        if session_id not in [""," ","NA"]:
            result = get_next_batch(session_id, raw_data, shared_list)
            return result
        else:
            return _handle_new_session(raw_data, shared_list)
            
    except Exception as e:
        logger.error(f"Exception : {e}", exc_info=True)
        error_msg = f"{str(e)}"
        raise RuntimeError(error_msg)
    
def get_next_batch(session_id, raw_data, shared_list):
    start_time = time.time()
    if session_id not in shared_list:
        return "Invalid Session Id"
    shm = shared_memory.SharedMemory(create=False, name=session_id)
    session = pickle.loads(shm.buf)
    if len(session.remaining_docs) == 0:
        return "No more documents available"
    shm.close()
    session.last_access_time = time.time()
    vectordb = cfg["VECTORDB"]
    vectordb["COLLECTION"] = raw_data.get("vdb_collection_name", vectordb["COLLECTION"])
    vectordb["USER"] = api_config["VDB_CREDS"]["USER"]
    vectordb["PASS"] = api_config["VDB_CREDS"]["P_WORD"]
    vectordb["QUERY"] = raw_data.get("query", "")
    vectordb["LLM_FLAG"] = raw_data.get("llm_response_filter","false")
    vectordb["TOP_K"] = top_k_input if (top_k_input := raw_data.get("no_of_items_to_fetch")) and str(top_k_input).strip().isdigit() else vectordb["TOP_K"]
    vectordb["LIMIT"] = limit_input if (limit_input := raw_data.get("max_limit")) and str(limit_input).strip().isdigit() else vectordb["LIMIT"]
    if  vectordb["LLM_FLAG"].lower() == "true":
        llm= LLM(cfg)
    else:
        llm = "NA"
    validate_input(vectordb) 
    try:
        unique_docs, next_batch = process_batches(session.query, session.remaining_docs[0], llm, session.limit, session, vectordb["LLM_FLAG"])
        end_time = time.time()-start_time
        session.overall_time  = session.overall_time + end_time
        close_and_unlink_shared_memory(session_id)
        create_shared_memory(session, session_id)
        return {"sessionid": session_id,"query":session.query, "result":unique_docs,"meta_filter_creation_time":session.meta_time,"embedding_creation_time":session.embed_time,"search_time":session.search_time,"decomposition_time":session.decompose_time, "overall_api_time":session.overall_time,"overall_result":next_batch }
    except Exception as e:
        raise HTTPException(status_code=400, detail= str(e))

@app.on_event("shutdown")
async def shutdown_event():
    port = int(os.getenv("RETRIEVING_PORT"))
    try:
        logger.info(f"Trying to kill all processes using port {port}...")
        subprocess.run(["fuser", "-k", f"{port}/tcp"], check=True)
        logger.info(f"Port {port} cleaned up.")
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to kill port {port}: {e}", exc_info=True)


@app.post("/bundle_retrieve") #
async def bundle_retrieve(request: Request,authorization: str = Depends(verify_jwt_token)):
    if authorization is not None:
        return authorization
    try:
        raw_data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON input")
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(process_executor, run_process, raw_data, shared_list)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
