from http.client import HTTPException
import os
import json
import torch
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
import onnxruntime as ort  # Assuming you're using ONNX Runtime
import time
from load_model import lo_ad
torch.set_float32_matmul_precision("high")
import concurrent.futures
import numpy as np
from typing import Optional as TypeOptional
import torch 
from pool_executor_manager import PoolExecutorManager
from constant import STORE_LOG
from logger_config import Logger
from config_loader import load_config
api_config = load_config()
logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"],STORE_LOG)).get_logger()
torch.set_num_threads(int(api_config["WORKERS"]["TORCH_THREADS_STORING"]))
model_dict = lo_ad().get_model()


# Main function where the loop is parallelized
def scan_promptt(scanners: list, prompt: str, fail_fast: bool = True):
    sanitized_prompt = prompt
    results_valid = {}
    results_score = {}

    if len(scanners) == 0 or prompt.strip() == "":
        return sanitized_prompt, results_valid, results_score, None

    start_time = time.time()

    sanitized_prompt=prompt

    for scanner in scanners:
        result = scan_with_scanner(scanner, sanitized_prompt)
        scanner_name = result['scanner_name']
        sanitized_prompt = result['sanitized_prompt']
        is_valid = result['is_valid']
        risk_score = result['risk_score']

        results_valid[scanner_name] = is_valid
        results_score[scanner_name] = risk_score
        
        if fail_fast and not is_valid and scanner_name in ["Toxicity","Language", "BanTopics","Gibberish"]:
            return "", results_valid, results_score, None

    elapsed_time = time.time() - start_time

    return sanitized_prompt, results_valid, results_score, round(elapsed_time, 6)


_gibberish_labels = ["word salad", "noise"]


# Function that will run in parallel for each scanner
def scan_with_scanner(scanner, sanitized_prompt):
    start_time_scanner = time.time()
    if type(scanner).__name__ == "Anonymize":
        analyzer_results = scanner._analyzer.analyze(
            text=scanner.remove_single_quotes(sanitized_prompt),
            language=scanner._language,
            entities=scanner._entity_types,
            allow_list=scanner._allowed_names,
            score_threshold=scanner._threshold,
        )
        sanitized_prompt, is_valid, risk_score = scanner.scan(sanitized_prompt)
        risk_score = str(analyzer_results)
    elif type(scanner).__name__=="Gibberish":
        results_all = scanner._classifier(scanner._match_type.get_inputs(sanitized_prompt))
        complete_result = dict(zip([result["label"] for result in results_all if result["label"] in _gibberish_labels], [round(
                result["score"],2,) for result in results_all if result["label"] in _gibberish_labels]))
        sanitized_prompt, is_valid, risk_score = sanitized_prompt, True, complete_result
           
        if any(value > scanner._threshold for value in complete_result.values()):
            is_valid = False
        risk_score = complete_result
    else:
        sanitized_prompt, is_valid, risk_score = scanner.scan(sanitized_prompt)

    elapsed_time_scanner = time.time() - start_time_scanner

    result = {
        'scanner_name': type(scanner).__name__,
        'sanitized_prompt': sanitized_prompt,
        'is_valid': is_valid,
        'risk_score': risk_score,
        'elapsed_time_scanner': round(elapsed_time_scanner, 6)
    }

    return result


class DataClean:
    def __init__(self, config =None):
        self.config = config
        self.input_valid = self.config
        self.device = "cpu"


    def validate_data_cleaning(self, user_input):
        input_prompt = user_input
        input_scanners = self.get_all_data_cleaning_scanners()
        # check all the important security checks first before doing any
        # check if there is jailbreaking attempt in user prompt or not:
        sanitized_prompt, _, results_score, elapsed_time = scan_promptt(input_scanners, input_prompt, True)
        
        return sanitized_prompt, results_score, elapsed_time

    def get_all_data_cleaning_scanners(self):

        input_scanners_list = [model_dict["Anonymize"], model_dict["Gibberish"], model_dict["Secrets"]]
        
        return input_scanners_list

    def data_clean(self, user_input):
        try:
            starttime = time.time()
            sanitized_prompt, results_score, _ = self.validate_data_cleaning(user_input)
            final_time =  round(time.time() - starttime,6)
            return {"status": "success", "User_Input": str(sanitized_prompt), "results_scores":results_score, "elapsed_time":  final_time}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

def get_text(config=None):
    folder_path = config["folder_path"]
    if os.path.exists(folder_path+"/chunks"):
        data_path = folder_path+"/chunks"
    else:
        data_path = folder_path+"/ocr"
    if data_path:
        data_files = os.listdir(data_path)
        if data_files:
            return [os.path.join(data_path, file) for file in data_files]
        else:
            raise FileNotFoundError(f"No files present in {data_path}")
    else:
        raise ValueError("Data source not found, please update the path to your data source")
    
def get_type(json_text):
    # Determine the type of data based on keys
    if 'all_text' in json_text:
        type_of_data = "OCR"
    elif 'predictions' in json_text:
        type_of_data = "Chunks"
    else:
        type_of_data = "Unknown" 
    return type_of_data   

def process_chunk(chunk, cleaner):
    result = cleaner.data_clean(chunk["text"])
    chunk["text"] = result["User_Input"]

def process_chunks(file, json_text, cleaner):
    text_chunks = json_text["predictions"]
    for chunk in text_chunks:
        process_chunk(chunk, cleaner)
    with open(file, 'w') as f:
        json.dump(json_text, indent=4, fp=f)

def process_ocr(file, json_text, cleaner):
    text = json_text["all_text"]
    result = cleaner.data_clean(text)
    json_text['cleaned_text'] = result["User_Input"]
    with open(file, 'w') as f:
        json.dump(json_text, indent=4, fp=f)

def process_file(file, cleaner):
    try:
        with open(file, 'r') as f:
            file_extension = os.path.splitext(file)[1].lower()

            if file_extension == '.txt':
                text = f.read()
                result = cleaner.data_clean(text)
                cleaned_text = result["User_Input"]
                with open(file, 'w') as f_out:
                    f_out.write(cleaned_text)

            elif file_extension == '.json':
                json_text = json.load(f)
                type_of_data = get_type(json_text)

                if type_of_data == "OCR":
                    process_ocr(file, json_text, cleaner)
                elif type_of_data == "Chunks":
                    process_chunks(file, json_text, cleaner)
                else:
                    raise ValueError(f"Data type is {file_extension}, make sure if OCR has all_text key or if chunks have predictions key")
            else:
                raise ValueError(f"File type {file_extension} is not supported, try with json or txt files")

    except Exception as e:
        logger.error(f"Error processing file {file}: {e}", exc_info=True)


# Main function with ThreadPoolExecutor
def main(config):
    logger.info("Into Data Cleaner")
    cleaner = DataClean(config)
    data_files = get_text(config=config)
    executor = PoolExecutorManager.get("thread")
    futures = []

    for file in data_files:
        futures.append(executor.submit(process_file, file, cleaner))

    [f.result() for f in futures]
                
