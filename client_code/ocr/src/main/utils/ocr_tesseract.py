import numpy as np
import json
import pytesseract
from PIL import Image
import os
import json



class Tessaract():
  def __init__(self,config) -> None:
    self.ocr_config = config
  def perform_ocr(self, image_path):
    """
    Performs OCR on all images in a folder using Tesseract and dumps data to a JSON file.

    Args:
        image_folder: Path to the folder containing images.
        output_folder: Path to the folder for storing the JSON file.
    """
    ocr_string, word_data = self._perform_ocr_on_image(image_path)
    data={"all_text":ocr_string,"word_coordinates":word_data}
    return data
   
  def _perform_ocr_on_image(self, image_path):
    """
    Performs OCR on a single image and returns recognized text and word information.

    Args:
        image_path: Path to the image file.

    Returns:
        A tuple containing:
            - Recognized text string.
            - List of dictionaries with word information (word, coordinates, confidence).
    """

    with Image.open(image_path) as img:
      img = img.convert('RGB')
      np_array = np.array(img)
      image = np_array[..., ::-1]
    ocr_string = pytesseract.image_to_string(image)

    # Extract detailed data
    ocr_data = pytesseract.image_to_data(image,
                                        output_type=pytesseract.Output.DICT)

    word_data = []
    for i, text in enumerate(ocr_data["text"]):
      if text != "":
        word_data.append({
            "word": text,
            "left": ocr_data["left"][i],
            "top": ocr_data["top"][i],
            "width": ocr_data["width"][i],
            "height": ocr_data["height"][i],
            "x1": ocr_data["left"][i],
            "y1": ocr_data["top"][i],
            "x2": ocr_data["left"][i] + ocr_data["width"][i],
            "y2": ocr_data["top"][i] + ocr_data["height"][i]
        })
    return ocr_string, word_data
