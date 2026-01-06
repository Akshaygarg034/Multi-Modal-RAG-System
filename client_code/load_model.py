from doclayout_yolo import YOLOv10
from sentence_transformers import SentenceTransformer
from llm_guard import input_scanners
from llm_guard.model import Model 
from llm_guard.vault import Vault
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import torch
from constant import layout_chunking_model, embedding_base_model, non_layout_model, pii_model, gibberish_model




class lo_ad:
    vault = Vault()
    model_dict = {}
    use_onnx = False

    def load_model(self,config):
        # Device setup
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # === DoclayoutYolo Model ===
        yolo_model_file_invoice = config["MODEL_PATHS"]["Models_Path"] + layout_chunking_model

        # Load invoice model
        yolo_invoice_model = YOLOv10(yolo_model_file_invoice, task="detect", verbose=False)
        yolo_invoice_model.to("cpu")
        yolo_invoice_model.imfzm = 1024
        yolo_invoice_model.conf = 0.2
        yolo_invoice_model.verbose = False
                
        # === Sentence Transformer ===
        model_name = config["MODEL_PATHS"]["Models_Path"] + embedding_base_model
        model = SentenceTransformer(model_name, trust_remote_code=True,device=device)

        # === Bert Nonlayout Model ===
        bert_model_path = config["MODEL_PATHS"]["Models_Path"] + non_layout_model
        bert_model = AutoModelForTokenClassification.from_pretrained(bert_model_path,num_labels=2,id2label={0: "O",1: "separator"},label2id={"O": 0,"separator": 1})
        bert_model.to(device)
        tokenizer_kwargs = {}
        if "modernbert" in bert_model_path:
            tokenizer_kwargs = {"model_max_length": 1024}
        bert_tokenizer = AutoTokenizer.from_pretrained(bert_model_path, **tokenizer_kwargs)
        pipe = pipeline(
            "ner",
            model=bert_model,
            tokenizer=bert_tokenizer,
            device=0 if device == "cuda" else -1,
            aggregation_strategy="simple",
            stride=bert_tokenizer.model_max_length // 2,
        )
        
        # === Add All Models to Model Dict ===
        lo_ad.model_dict["yolov10_invoice"] = yolo_invoice_model
        lo_ad.model_dict["sentence_transformer"] = model
        lo_ad.model_dict["pipe"] = pipe
        model_anonymize = Model(path=config["MODEL_PATHS"]["Models_Path"] + pii_model)
        lo_ad.model_dict["Anonymize"] = input_scanners.Anonymize(vault=lo_ad.vault, use_onnx=lo_ad.use_onnx, recognizer_conf= {"DEFAULT_MODEL": model_anonymize}, entity_types=["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "IP_ADDRESS", "URL"])
        model_gibberish = Model(path=config["MODEL_PATHS"]["Models_Path"] + gibberish_model)
        lo_ad.model_dict["Gibberish"] = input_scanners.Gibberish(use_onnx=lo_ad.use_onnx, threshold=float(config["DATACLEANING"]["GIBBERISH_THRESHOLD"]), model=model_gibberish)
        lo_ad.model_dict["Secrets"] = input_scanners.Secrets()

    def get_model(self):
        return lo_ad.model_dict
