from ocr.src.main.utils import ocr_gv 
from ocr.src.main.utils import ocr_tesseract
from ocr.src.main.utils.constants import GOOGLE_VISION, TESSERACT
import os
import json
import constant as constants
from tqdm import tqdm
from pool_executor_manager import PoolExecutorManager
from config_loader import load_config

class OCR():
    def perform_operation(self, ocr_type, ocr_config):
        switcher = {
            TESSERACT: ocr_tesseract.Tessaract,
            GOOGLE_VISION: ocr_gv.GVOcr,
        }
        return switcher[ocr_type](config = ocr_config)

def main(config):
    folder_path = config["folder_path"]
    doc_folder = os.path.join(folder_path,"documents")
    ocr_folder = os.path.join(folder_path,"ocr")
    if not os.path.exists(ocr_folder):
        os.mkdir(ocr_folder)
    ocr_config = load_config()
    algo_name = ocr_config["OCR"][constants.OCR_TYPE]
    if len(config["source"]["metadata"]["all_text"])==0 or len(config["source"]["metadata"]["word_coordinates"])==0:
        if algo_name == "tesseract":
            ocr_config = prepare_tesseract_config(config)
        else:
            ocr_config = prepare_gv_config(config)
        
        ocr_object = OCR().perform_operation(algo_name, ocr_config)
        
        futures=[]
        executor = PoolExecutorManager.get("thread")
        valid_files = [f for f in os.listdir(doc_folder) if f.lower().endswith((".jpg", ".png"))]
        for filename in tqdm(valid_files):
            futures.append(executor.submit(single_image_ocr, filename, doc_folder, ocr_folder, ocr_object))
        [f.result() for f in futures]

    else:
        all_ocr_cordinates = config["source"]["metadata"]["word_coordinates"]
        all_ocr_text = config["source"]["metadata"]["all_text"]
        for page_number in all_ocr_cordinates:
            page_number_int = int(page_number.split("_")[1]) + 1
            output_filename = create_output_filename(config, page_number_int)
            output_path = os.path.join(ocr_folder, output_filename)
            data = {"all_text":all_ocr_text[page_number],"word_coordinates":all_ocr_cordinates[page_number]}
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=4)


def prepare_tesseract_config(config):
    tessaract_psm = config[constants.TESSARACT_CONFIG][constants.PSM]
    tessaract_oem = config[constants.TESSARACT_CONFIG][constants.OEM]
    tessaract_language = config[constants.TESSARACT_CONFIG][constants.LANGUAGE]
    ocr_config = {
        'psm':tessaract_psm,
        'oem':tessaract_oem,
        'language':tessaract_language
    }
    return ocr_config


def prepare_gv_config(config):
    lan=config[constants.GV_CONFIG][constants.LANGUAGE]
    feature_type=config[constants.GV_CONFIG][constants.FEATURE_TYPE]
    credentials_path="../gv.json" if constants.GOOGLE_VISION_API_KEY_PATH in config[constants.GV_CONFIG] else config[constants.GV_CONFIG][constants.GOOGLE_VISION_API_KEY_PATH]
    ocr_config = {
        'language':lan,
        'feature_type':feature_type,
        'google_vision_api_key_path':credentials_path
    }
    return ocr_config


def create_output_filename(config, page_number_int):
    output_filename = ""
    if config["source"]["metadata"]["doctype"] not in ["png", "jpeg", "jpg"]:
        output_filename = config["source"]["metadata"]["documentname"] + f"_page_{page_number_int}.json"
    else:   
        output_filename = config["source"]["metadata"]["documentname"] + ".json"
    return output_filename

def single_image_ocr(filename, doc_folder, ocr_folder, ocr_object):
    image_filename, _ = os.path.splitext(filename)
    output_filename = f"{image_filename}.json"
    output_path = os.path.join(ocr_folder, output_filename)
    if not os.path.exists(output_path):
        image_path = os.path.join(doc_folder,filename)
        data = ocr_object.perform_ocr(image_path)
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=4)

