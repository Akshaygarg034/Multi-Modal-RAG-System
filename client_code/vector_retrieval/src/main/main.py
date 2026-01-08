import os
from datetime import datetime
import pandas as pd
from vector_retrieval.src.main.inference_engine import LLM
from vector_retrieval.src.main.vector_db import caller as vectordb_caller
import time
from logger_config import Logger
from config_loader import load_config
from constant import RETRIEVAL_LOG
api_config = load_config()
logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"],RETRIEVAL_LOG)).get_logger()


class Retriever():

    def remove_duplicates(self, results):
        """Removes duplicates based on the document ID using pandas for speed."""
        if not results:
            return []

        df = pd.DataFrame(results)
        df = df.drop_duplicates(subset='doc_id', keep='first')
        return df.to_dict(orient='records')

    def run_query_manager(self, user_query, cfg, models,topk, llm_flag):
        end_result = {
            "query": user_query,
            "vector_response": ""
        }

        if  llm_flag.lower() == "true":
            llm= LLM(cfg)
        else:
            llm = "NA"

        user_query = [user_query]
        for query_item in user_query:
            s5 = time.time()
            vector_text = ""
            caller_time = time.time()
            res, _ ,_ , e_time,m_time,s_time,dc_time = vectordb_caller(query_item, models, llm,topk, llm_flag)
            total_caller_time = time.time() - caller_time
            logger.debug("************caller time  " + str(total_caller_time))
            d_time = time.time()
            vector_text = self.remove_duplicates(res)
            dup_time = time.time() - d_time
            logger.debug("************remove duplicates time  "+ str(dup_time) )
            end_result["vector_response"] = vector_text
            s6 = time.time()
            logger.debug("************Total unstrucrtured time  "+ str(s6-s5))

        return vector_text,e_time,m_time,s_time , dc_time

def main(cfg, models):
    retriever = Retriever()

    db_name = cfg["VECTORDB"]["COLLECTION"]
    res_path = f"./results/{db_name}.csv"
    res_dir = os.path.dirname(res_path)
    query_from_config = cfg["VECTORDB"]["QUERY"]
    llm_flag = cfg["VECTORDB"]["LLM_FLAG"]
    results = []
    topk = int(cfg["VECTORDB"]["TOP_K"])
    if not os.path.exists(res_dir):
        logger.info(f"Directory {res_dir} not found. Creating it.")
        os.makedirs(res_dir, exist_ok=True)


    if query_from_config:
        user_query = query_from_config

        # Process the query
        res,e_time,m_time,s_time, dc_time = retriever.run_query_manager(user_query, cfg, models,topk, llm_flag)
        results.append({"query": user_query, "result": res})
    return results,e_time,m_time,s_time, dc_time

