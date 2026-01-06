from constant import VGT, YOLOV8, DOCLAYOUT, NONLAYOUT
from collections import defaultdict
import os
from chunking_inference.src.main.nonlayout import semantic_chunker
from chunking_inference.src.main.doclayout import doclay_chunker

class ChunkInference():
    def chunking_process(self,model_name):
        switcher = {
            DOCLAYOUT : doclay_chunker.DOCLAYChunker(),
            NONLAYOUT : semantic_chunker.NONLAYChunker()
        }
        if model_name not in switcher:
            raise ValueError(f"Unsupported model name: {model_name}")
        
        return switcher[model_name]


def main(config):
    metadata = config["source"]["metadata"]
    source_type = config["source"]["source_type"]
    folder_path = config["folder_path"]
    doc_folder = os.path.join(folder_path, "documents")

    if source_type in ["no_source", ""]:
        model_name = NONLAYOUT
    elif metadata.get("doctype") in ["png", "jpg", "pdf"]:
        model_name = DOCLAYOUT
    else:
        # Check if the documents folder has image files (folder input with mixed types)
        has_images = any(
            f.lower().endswith(('.png', '.jpg', '.jpeg'))
            for f in os.listdir(doc_folder)
        ) if os.path.exists(doc_folder) else False

        has_text_docs = any(
            f.lower().endswith(('.docx', '.txt'))
            for f in os.listdir(doc_folder)
        ) if os.path.exists(doc_folder) else False

        if has_images:
            model_name = DOCLAYOUT
        elif has_text_docs:
            model_name = NONLAYOUT
        else:
            model_name = NONLAYOUT

    print("model_name: ", model_name)
    
    chunk_inference = ChunkInference()
    src_object = chunk_inference.chunking_process(model_name)
    src_object.get_chunk(config)

    # For folder input: if we ran layout chunker but there are also text docs, run non-layout too
    if model_name == DOCLAYOUT and os.path.exists(doc_folder):
        has_text_docs = any(
            f.lower().endswith(('.docx', '.txt'))
            for f in os.listdir(doc_folder)
        )
        if has_text_docs:
            print("Also running NONLAYOUT chunker for text documents...")
            nonlay_object = chunk_inference.chunking_process(NONLAYOUT)
            nonlay_object.get_chunk(config)
