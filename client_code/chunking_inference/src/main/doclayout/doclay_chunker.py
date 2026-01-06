import os
import json
import constant as constants
from tqdm import tqdm
from pool_executor_manager import PoolExecutorManager
from load_model import lo_ad
model_dict = lo_ad().get_model()
import torch
from shapely.geometry import box as shapely_box
from chunking_inference.src.main.doclayout.postprocessing import Postprocess
from constant import STORE_LOG
from logger_config import Logger
from config_loader import load_config
api_config = load_config()
logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"],STORE_LOG)).get_logger()
torch.set_num_threads(int(api_config["WORKERS"]["TORCH_THREADS_STORING"]))

class DOCLAYChunker:

    def __init__(self):
        self.yolo = model_dict["yolov10_invoice"]

    @staticmethod
    def iou(box1, box2):
        x1, y1, x2, y2 = box1
        x3, y3, x4, y4 = box2

        xi1 = max(x1, x3)
        yi1 = max(y1, y3)
        xi2 = min(x2, x4)
        yi2 = min(y2, y4)

        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        box1_area = (x2 - x1) * (y2 - y1)
        box2_area = (x4 - x3) * (y4 - y3)

        union_area = box1_area + box2_area - inter_area
        return inter_area / union_area if union_area > 0 else 0

    @staticmethod
    def remove_overlapping(predictions, iou_threshold=0.5):
        keep = []
        for pred in sorted(predictions, key=lambda x: (x['bbox'][1], x['bbox'][0])):
            if all(DOCLAYChunker.iou(pred['bbox'][:4], kept['bbox'][:4]) < iou_threshold for kept in keep):
                keep.append(pred)
        return keep

    @staticmethod
    def merge_boxes(boxes):
        x1 = min(b[0] for b in boxes)
        y1 = min(b[1] for b in boxes)
        x2 = max(b[2] for b in boxes)
        y2 = max(b[3] for b in boxes)
        return [x1, y1, x2, y2]

    @staticmethod
    def group_words_by_line(words, line_threshold=15):
        words = sorted(words, key=lambda w: (w['top'], w['left']))
        lines = []
        current_line = [words[0]]

        for word in words[1:]:
            if abs(word['top'] - current_line[-1]['top']) <= line_threshold:
                current_line.append(word)
            else:
                lines.append(current_line)
                current_line = [word]
        lines.append(current_line)
        return lines

    def is_inside_bbox(self, word_bbox, pred_bbox,pixel_error=3.3):
        """
        Check if the OCR word bounding box is inside the predicted bbox.
        word_bbox: [x1, y1, x2, y2]
        pred_bbox: [x_min, y_min, x_max, y_max]
        """
        x_min_pred, y_min_pred, x_max_pred, y_max_pred = pred_bbox[:4]
        x_min_word, y_min_word, x_max_word, y_max_word = word_bbox
        return (
        (x_min_pred - pixel_error) <= x_min_word <= (x_max_pred + pixel_error) and
        (y_min_pred - pixel_error) <= y_min_word <= (y_max_pred + pixel_error) and
        (x_min_pred - pixel_error) <= x_max_word <= (x_max_pred + pixel_error) and
        (y_min_pred - pixel_error) <= y_max_word <= (y_max_pred + pixel_error)
    )
        
    def extract_text_from_bboxes(self, pred_bboxes, word_coordinates):
        """
        Extract text from words inside predicted bounding boxes.
        pred_bboxes: List of YOLO bboxes, each in the format [x_min, y_min, x_max, y_max]
        word_coordinates: List of OCR word data with their coordinates
        """
        extracted_texts = []
        
        for bbox in pred_bboxes:
            bbox_text = []
            for word in word_coordinates:
                word_bbox = [word['x1'], word['y1'], word['x2'], word['y2']]
                if self.is_inside_bbox(word_bbox, bbox):
                    bbox_text.append(word['word'])
            extracted_texts.append(" ".join(bbox_text))
        
        return extracted_texts

    @staticmethod
    def are_lines_close(bbox1, bbox2, threshold=20):
        """Check if two bboxes are vertically or horizontally close."""
        b1 = shapely_box(*bbox1[:4])
        b2 = shapely_box(*bbox2[:4])
        return b1.distance(b2) <= threshold

    @staticmethod
    def _filter_contained_boxes(merged):
        final_merged = []
        for i, item1 in enumerate(merged):
            bbox1 = shapely_box(*item1['bbox'][:4])
            if not any(
                i != j and shapely_box(*item2['bbox'][:4]).contains(bbox1)
                for j, item2 in enumerate(merged)
            ):
                final_merged.append(item1)
        return final_merged

    @staticmethod
    def merge_close_missing_texts(missing_predicts, threshold=20):
        if not missing_predicts:  # This handles None and empty list both
            return []
        merged = []
        used = [False] * len(missing_predicts)

        for i, item1 in enumerate(missing_predicts):
            if used[i] or item1['label'] != 'MissingText':
                continue
            current_text = item1['text']
            current_bbox = item1['bbox'][:4]

            for j in range(i + 1, len(missing_predicts)):
                item2 = missing_predicts[j]
                if used[j] or item2['label'] != 'MissingText':
                    continue

                if DOCLAYChunker.are_lines_close(current_bbox, item2['bbox'], threshold):
                    # Merge text and bbox
                    current_text += " " + item2['text']
                    x1 = min(current_bbox[0], item2['bbox'][0])
                    y1 = min(current_bbox[1], item2['bbox'][1])
                    x2 = max(current_bbox[2], item2['bbox'][2])
                    y2 = max(current_bbox[3], item2['bbox'][3])
                    current_bbox = [x1, y1, x2, y2]
                    used[j] = True

            merged.append({
                'label': 'MissingText',
                'text': current_text,
                'bbox': current_bbox + [0.90, 0.0]
            })
            used[i] = True

        # Remove merged boxes that are fully contained within another merged box
        final_merged=  DOCLAYChunker._filter_contained_boxes(merged)

        return final_merged

    @staticmethod
    def _get_missing_predicts(missing_words ):
        missing_predicts = []
        if missing_words:
            lines = DOCLAYChunker.group_words_by_line(missing_words)
            
            for line in lines:
                line_text = " ".join(w['word'] for w in line)
                line_bbox = DOCLAYChunker.merge_boxes([[w['x1'], w['y1'], w['x2'], w['y2']] for w in line])

                missing_predicts.append({
                    'label': 'MissingText',
                    'text': line_text,
                    'bbox': line_bbox + [0.90, 0.0]  # Dummy score & rotation
                })
        return missing_predicts

    @staticmethod
    def _get_missing_words(boxes, word_coordinates):
        missing_words = []
        pred_boxes_clean = [shapely_box(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in boxes]

        for word_info in word_coordinates:
            wx1, wy1 = word_info['x1'], word_info['y1']
            wx2, wy2 = word_info['x2'], word_info['y2']
            word_box = shapely_box(wx1, wy1, wx2, wy2)

            # Check if it intersects any predicted box
            matched = any(pred_box.intersects(word_box) for pred_box in pred_boxes_clean)

            if not matched:
                missing_words.append(word_info)
        return missing_words
    
    @staticmethod
    def get_model_predict(texts_inside_bboxes,labels , boxes):
        predictions = []
        for i, text in enumerate(texts_inside_bboxes):
            output = {}
            output["label"] = labels[i]
            output["text"] = text
            output["bbox"] = [float(j) for j in boxes[i]]
            if output["label"] not in ["Figure"]:
                predictions.append(output)
        return predictions

    def get_prediction(self, image_for_prediction, ocr_path, device):
        import time
        image_name = image_for_prediction.rsplit("/",1)[1].rsplit(".",1)[0]
        ocr_path = os.path.join(ocr_path, f"{image_name}.json")
        with open(ocr_path, 'r') as f:
            ocr_data = json.load(f)
        all_text = ocr_data.get("all_text", "")
        word_coordinates = ocr_data.get("word_coordinates", [])
        if not all_text and not word_coordinates:
            logger.debug(f"Empty OCR content for {image_name}. Possibly a blank image.")
            return None
        # model = 
        results = self.yolo.predict(image_for_prediction, imgsz=1024,  conf=0.2, device=device, verbose = False)
        result = {}
        result[image_name] = {}
        for i, result in enumerate(results):
            idx2label = result.names
            boxes = result.boxes.data       # Boxes object for bbox outputs
            classes = result.boxes.cls      # Classes object for bbox outputs
            labels = [idx2label[i.detach().cpu().item()] for i in classes]
            ocr_info = {"all_text":all_text, "word_coordinates":word_coordinates}
            texts_inside_bboxes = self.extract_text_from_bboxes(boxes, word_coordinates)
            predictions = DOCLAYChunker.get_model_predict(texts_inside_bboxes, labels, boxes)
            predictions = DOCLAYChunker.remove_overlapping(predictions, iou_threshold=0.3)
            pred_boxes = []
            for p in predictions:
                x1, y1, x2, y2 = p['bbox'][:4]
                pred_boxes.append({'bbox': [x1, y1, x2, y2], 'obj': p})      
            missing_words = DOCLAYChunker._get_missing_words(boxes, word_coordinates)
            missing_predicts = DOCLAYChunker._get_missing_predicts(missing_words)
            merged_missing = DOCLAYChunker.merge_close_missing_texts(missing_predicts, threshold=25)  # tweak threshold as needed
            predictions.extend(merged_missing)
            final_predictions = Postprocess.process_invoice(predictions)
            return final_predictions, ocr_info

    def get_chunk(self, config):
        logger.info("Into YOLO Chunker")
        folder_path = config["folder_path"]
        document_folder = os.path.join(folder_path,"documents")
        ocr_path = os.path.join(folder_path,"ocr")
        output_folder_path = os.path.join(folder_path,"chunks")
        device ="cpu" if constants.DEVICE not in config else config[constants.DEVICE]
        os.makedirs(output_folder_path, exist_ok=True)
        os.makedirs(ocr_path, exist_ok=True)
        executor = PoolExecutorManager.get("process")
        futures = []
        for root, dirs, files in os.walk(document_folder):
            if config["source"]['metadata']["modified_doc_name"] is not None:
                files = [f for f in files if f.rsplit(".",1)[0] == config["source"]['metadata']["modified_doc_name"]]
            for file in tqdm(files):
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    futures.append(executor.submit(self.get_chunk_for_single_file, root, file, output_folder_path, ocr_path, device))
        [f.result() for f in futures]

    """! @ # $ % ^ & * ( ) + = { } [ ] | \ : ; " ' < > , ? ~ ` these special characters are replaced with _ in the filename and .. is replaced with _ to prevent directory traversal issues. """
    @staticmethod
    def sanitize_filename(name):
        name = re.sub(r'[^a-zA-Z0-9._-]', '_', name)
        name = name.replace("..", "_")
        return name

    def get_chunk_for_single_file(self, root, file, output_folder_path, ocr_path, device):
        final_result = {"metadata":{}}
        full_path = os.path.join(root, file)
        _, base_name = os.path.split(full_path)
        base_name_without_extenstion, _ = DOCLAYChunker.sanitize_filename(base_name)
        output_file_path = os.path.join(output_folder_path, base_name_without_extenstion + ".json")
        result = self.get_prediction(full_path, ocr_path, device)
        if result is None:
            return None
        prediction, _ = result 
        final_result["metadata"]["image_name"] = file
        final_result["predictions"] =  prediction
        with open(output_file_path, 'w') as output_file:
            json.dump(final_result, output_file, indent=4)

