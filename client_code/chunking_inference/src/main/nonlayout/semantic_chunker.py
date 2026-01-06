import numpy as np
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from load_model import lo_ad
model_dict = lo_ad().get_model()
import torch 
from typing import List, Dict, Union
from docx import Document
import re
import os
import json
from constant import STORE_LOG
from logger_config import Logger
from config_loader import load_config
api_config = load_config()
logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"],STORE_LOG)).get_logger()
torch.set_num_threads(int(api_config["WORKERS"]["TORCH_THREADS_STORING"]))




class NONLAYChunker:
    def __init__(self):
        self.pipe = model_dict["pipe"]

    def split_into_semantic_chunks(self,text, ners):
        begin_index = 0
        for ner in ners:
            chunk = text[begin_index: ner["end"]]
            yield chunk
            begin_index = ner["end"]
        yield text[begin_index:]
   
    def chunk_text(self, text: str):
        output = self.pipe(text)
        yield from self.split_into_semantic_chunks(text, output)
        
    def analyze_chunking(self, text: str) -> Dict[str, Union[List[str], int]]:
        chunks = list(self.chunk_text(text))  # <-- Force evaluation of generator
        return {
            'chunks': [{"text": chunk} for chunk in chunks],
            'num_chunks': len(chunks),
            'avg_chunk_length': np.mean([len(chunk.split()) for chunk in chunks])
        }
    
    """! @ # $ % ^ & * ( ) + = { } [ ] | \ : ; " ' < > , ? ~ ` these special characters are replaced with _ in the filename and .. is replaced with _ to prevent directory traversal issues. """
    @staticmethod
    def sanitize_filename(name):
        name = re.sub(r'[^a-zA-Z0-9._-]', '_', name)
        name = name.replace("..", "_")
        return name
    
    def get_chunk(self, config):
        logger.info("Into Nonlay Chunker new one")
        folder_path = config["folder_path"]
        doc_folder = os.path.join(folder_path,"documents")
        output_folder = os.path.join(folder_path,"chunks")
        os.makedirs(output_folder, exist_ok=True)
        result = {"metadata":{}}
        if config["source"]['metadata']["modified_doc_name"] is None:
            file =  config["source"]["metadata"]["documentname"]
        else:
            file = config["source"]["metadata"]["modified_doc_name"]

        doc_type = config["source"]["metadata"]["doctype"]
        if  len(config["source"]["metadata"]["all_text"])!=0:
            result["metadata"]["image_name"] = file
            for page_text in config["source"]["metadata"]["all_text"]:
                analysis = self.analyze_chunking(config["source"]["metadata"]["all_text"][page_text])
                if "predictions" not in result:
                    result["predictions"] = analysis["chunks"]
                else:
                    result["predictions"].extend(analysis["chunks"])
            base_name_without_extenstion = NONLAYChunker.sanitize_filename(file)
            output_file_path = os.path.join(output_folder,base_name_without_extenstion +".json")
            with open(output_file_path, 'w') as output_file:
                json.dump(result, output_file, indent=4)
                logger.info("Non layout chunking successful!")
        else:
            path = f"{doc_folder}/{file}.{doc_type}"
            if path.lower().endswith(".docx"):
                doc = Document(path)
                text_file= "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
            else:
                with open(path,"r",encoding="utf-8") as file_to_read:
                    text_file = file_to_read.read()
                    logger.debug(text_file)
            if len(text_file)==0:
                raise ValueError("Cannot process further as the document is empty, hence breaking the pipeline!")
            else:
                analysis = self.analyze_chunking(text_file)
                result["metadata"]["image_name"] = file
                result["predictions"] = analysis["chunks"]
                base_name_without_extenstion = NONLAYChunker.sanitize_filename(file)
                output_file_path = os.path.join(output_folder,base_name_without_extenstion +".json")
                with open(output_file_path, 'w') as output_file:
                    json.dump(result, output_file, indent=4)
                    logger.info("Non layout chunking successful!")



