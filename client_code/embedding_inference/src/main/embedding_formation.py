from sentence_transformers import SentenceTransformer
from pymilvus.model.hybrid import BGEM3EmbeddingFunction
import numpy as np
import os
import json
from tqdm import tqdm
from pool_executor_manager import PoolExecutorManager
from load_model import lo_ad
import multiprocessing
NUM_CPUS = os.cpu_count()
import torch
from constant import STORE_LOG
from logger_config import Logger
from config_loader import load_config
api_config = load_config()
logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"],STORE_LOG)).get_logger()
torch.set_num_threads(int(api_config["WORKERS"]["TORCH_THREADS_STORING"]))


class Embedding:
    def __init__(self,config):
        self.model_dict = lo_ad().get_model()
        logger.info(f"Start method:{multiprocessing.get_start_method()}")
    
    def embed(self, text, model):
        return model.encode(text)
    
    def process_json_files(self,config):
        logger.info("Into Embedding")
        folder_path = config["folder_path"]
        if os.path.exists(folder_path+"/chunks"):
            input_directory = folder_path+"/chunks"
        else:
            input_directory = folder_path+"/ocr"
        output_file = folder_path+"/embeddings"
        output_data = []
        # Iterate over all JSON files in the input directory
        futures = []
        executor = PoolExecutorManager.get("thread")
        for json_file in tqdm(os.listdir(input_directory)):
            if json_file.endswith(".json"):
                futures.append(executor.submit(self.single_file_embedding, input_directory, json_file, output_data))

        [f.result() for f in futures]
                
        if not os.path.exists(output_file):
            os.mkdir(output_file)
        # Dump the output data into a JSON file
        file_path = os.path.join(output_file,"embeddings.json")
        with open(file_path, 'w') as file:
            json.dump(output_data, file)

    
    def single_file_embedding(self, input_directory, json_file, output_data):
        model = self.model_dict["sentence_transformer"]
        
        input_path = os.path.join(input_directory, json_file)
        with open(input_path, 'r') as file:
            data = json.load(file)

        if ("all_text" in list(data.keys()) or "cleaned_text" in list(data.keys())) :
            if "cleaned_text" in list(data.keys()):
                embedding = self.embed(data['cleaned_text'], model)
            else:
                embedding = self.embed(data['all_text'], model)
            embedding=embedding.tolist()
            # embeddings.append(embedding.tolist()) s
            image_filename, _ = os.path.splitext(json_file)
            doc_name = image_filename
            formatted_result = [embedding, {"doc_name": doc_name, 'text':data['cleaned_text'] if "cleaned_text" in list(data.keys()) else data['all_text']}]
            output_data.append(formatted_result)
        else:
        # Embed the text and add metadata
            # embeddings = []
            doc_name = data["metadata"]["image_name"]
            is_text_present=False
            for prediction in data['predictions']:
                if not prediction["text"].strip():  # Skip if text is empty or just spaces
                    continue
                is_text_present = True
                embedding = self.embed(prediction['text'], model).tolist()
                formatted_result = [embedding, {"doc_name": doc_name, 'text':prediction['text']}]
                output_data.append(formatted_result)
            if not is_text_present:
                raise ValueError(
    f"No valid textual content found. All extracted text entries are either empty, whitespace, or non-informative. "
    f"Please verify the input document quality.")

def main(config):
    Embedding(config).process_json_files(config)

