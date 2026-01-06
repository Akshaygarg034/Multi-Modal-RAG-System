from google.cloud import vision
import os
import json



class GVOcr():
    def __init__(self,config) -> None:
        self.ocr_config = config

    def perform_ocr(self, image_path):
        """
        Performs OCR on all images in a folder using Tesseract and dumps data to a JSON file.

        Args:
            image_folder: Path to the folder containing images.
            output_folder: Path to the folder for storing the JSON file.
        """
        ocr_string, word_data = self._perform_ocr_on_image(image_path,self.ocr_config)
        data={"all_text":ocr_string,"word_coordinates":word_data}
        return data

    def _perform_ocr_on_image(self, image_path,gv_config):
        """
        Performs OCR on a single image using Google Cloud Vision and dumps data to a JSON file.

        Args:
            image_path: Path to the image file.
            output_folder: Path to the folder for storing the JSON file.
        """

        with open(image_path, 'rb') as image_file:
            content = image_file.read()

        credentials_path = gv_config["google_vision_api_key_path"]

        client = vision.ImageAnnotatorClient.from_service_account_json(credentials_path)
        image = vision.Image(content=content)

        # Set context with language hints
        language = gv_config["language"]
        image_context = {"language_hints": [language]}

        feature_type = gv_config["feature_type"]
        if feature_type == "textDetection":
            response = client.text_detection(image=image, image_context=image_context)
        elif feature_type == "documentTextDetection":
            response = client.document_text_detection(image=image, image_context=image_context)
        else:
            raise ValueError(f"Invalid feature_type: {feature_type}")

        word_coordinates = []
        all_text = ""
        for i, text in enumerate(response.text_annotations):
            if i != 0:
                # Extract word coordinates
                vertices = text.bounding_poly.vertices
                x1 = min(vertex.x for vertex in vertices)
                y1 = min(vertex.y for vertex in vertices)
                x2 = max(vertex.x for vertex in vertices)
                y2 = max(vertex.y for vertex in vertices)
                word_coordinates.append({
                    "word": text.description,
                    "left": x1,
                    "top": y1,
                    "width": x2 - x1,
                    "height": y2 - y1,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })
            else:
                all_text = text.description

        return all_text, word_coordinates
    