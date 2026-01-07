import os
from dotenv import load_dotenv
from pymilvus import connections, Collection
import re
import time
from config_loader import load_config
from vector_retrieval.src.main.vector_db.constants import metadata_prompt, decomposition_prompt
from logger_config import Logger
from constant import RETRIEVAL_LOG

api_config = load_config()
load_dotenv()
logger = Logger(__name__,log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"],RETRIEVAL_LOG)).get_logger()

import json

def postprocess(query):
    """
    Postprocess the query string:
    - Remove unnecessary parentheses in the query 
    - Replace '=' with '=='.
    - Fix unclosed quotes by ensuring every open quote has a corresponding close quote.
    
    Args:
        query (str): The query string to process.
    
    Returns:
        str: The processed query string.
    """
    metadata = query
    if '{' in metadata or '}' in metadata:
        metadata = metadata.replace('{', '').replace('}', '')
    if "ARRAY" not in metadata:
        metadata = metadata.replace('(', '').replace(')', '')
    if " AND " in metadata:
        metadata = metadata.replace(' AND ', ' and ')
    if " OR " in metadata:
        metadata = metadata.replace(' OR ', ' or ')
    
    metadata = metadata.replace(' = ', ' == ')
    
    metadata = fix_unclosed_quotes(metadata)
    return metadata

def fix_unclosed_quotes(query):
    """
    Fix unclosed quotes in the input query by ensuring every open quote has a corresponding close quote.
    
    Args:
        query (str): The query string to process.
    
    Returns:
        str: The processed query string with properly closed quotes.
    """
    def fix_quotes_within_brackets(match):
        """
        Fix unclosed quotes inside brackets (e.g., `['key_name]`).
        """
        content = match.group(1)
        if content.count("'") % 2 != 0:
            content = content + "'"
        return f"[{content}]"

    # Fix quotes within brackets
    query = re.sub(r"\[(.*?)\]", fix_quotes_within_brackets, query)

    # Fix unbalanced quotes for string values
    open_quotes = []
    fixed_str = []

    for char in query:
        if char in {"'", '"'}:
            if open_quotes and open_quotes[-1] == char:
                open_quotes.pop()  # Close the last open quote
            else:
                open_quotes.append(char)  # Open a new quote
        fixed_str.append(char)

    # Append unmatched quotes at the end
    fixed_str.extend(open_quotes)
    return ''.join(fixed_str)

def prepare_prompt(query, metadata, task):
    schema = metadata["schema"]
    prompt_template = get_prompt( schema, query,task)
    return prompt_template, schema


def run_llm_and_process(llm, prompt_template,task):
    raw_response = llm.generate(prompt_template, output_schema='json')['message']['content']
    if task == "conversion":
        response = postprocess(raw_response)
        return json.loads(response)
    return json.loads(raw_response)

def update_metatracker_data(json_data):
    meta_schema = {}
    sample_metadata = {}
    # Capture first valid sample
    if not sample_metadata:
        sample_metadata = json_data
    # Update schema dynamically
    for key, value in json_data.items():
        if key not in meta_schema:
            meta_schema[key] = type(value).__name__
    return sample_metadata, meta_schema

def metadata_extractor(db_name, metadata_path=api_config["DEFAULT"]["metadata_tracker"]):
    os.makedirs(metadata_path, exist_ok=True)
    metadata_file = os.path.join(metadata_path, f"{str(db_name)}.json")
    if not os.path.exists(metadata_file):
        logger.debug("Meta_data tracker doesn't exist, hence creating it!")
        meta_info_to_dump = {}
        collection = Collection(name=db_name)
        query_results = collection.query(expr="", limit=10, output_fields=["metadata"])
        for row in query_results:
            if "metadata" in row:
                json_data = row["metadata"]
                if isinstance(json_data, dict):
                    sample_metadata, meta_schema = update_metatracker_data(json_data)
        meta_info_to_dump["sample"] = sample_metadata
        meta_info_to_dump["schema"] = meta_schema
        with open(metadata_file, 'w') as f:
            json.dump(meta_info_to_dump, f, indent=4)
            logger.info(f"Created metadata file at: {metadata_file}")
    with open(metadata_file, 'r') as f:
        db_info = json.load(f)   
    metadata = db_info
    return metadata

def llm_execution_operation(query, llm,metadata,task):
    prompt_template, _ = prepare_prompt( query, metadata,task)
    response = run_llm_and_process(llm, prompt_template,task)
    logger.debug(f"llm extractor:{response}")
    return response


def connect(params):
    connections.connect(
    host=params['host'],
    port=params['port'],
    user=params['user'],
    password=params['pass']
    )

    collection = Collection(name=params['collection'])

    return collection

def vector_search(embedding_model, query, collection, top_k, metadata_filter):
    start_embed = time.time()
    t1 = time.time()
    tokenizer = embedding_model.tokenizer
    tokens = tokenizer.encode(query, add_special_tokens=False)
    t2 = time.time()
    logger.debug(f"Tokenization time: {t2 - t1} seconds")
    num_tokens = len(tokens)    
    logger.debug(f"Number of tokens: {num_tokens}")
    try:
        dense_query = embedding_model.encode(query).tolist()
    except Exception:
        dense_query = embedding_model.encode_queries([query])["dense"][0]
    end_embed = time.time()
    total_embed = end_embed - start_embed
    if isinstance(dense_query[0], float):
        dense_query = [dense_query]
    search_result=[]
    k_divident = top_k * len(query)
    index_type = collection.index().to_dict()["index_param"].get('metric_type', 'IP')  
    search_param = {
            "data": dense_query,
            "anns_field": "dense",
            "param": {
                "metric_type": index_type
            },
            "limit": top_k,  
        }
        

    if metadata_filter:     
        results = collection.search(
        data=search_param['data'],
        anns_field=search_param['anns_field'],
        param=search_param['param'],
        limit=search_param['limit'],
        output_fields=['text', 'metadata'],
        consistency_level="Strong",
        expr=metadata_filter
        )  
    else:
        results = collection.search(
        data=search_param['data'],
        anns_field=search_param['anns_field'],
        param=search_param['param'],
        limit=search_param['limit'],
        output_fields=['text', 'metadata'],
        consistency_level="Strong"
        )  

    # Process dense search results
    for res in results:
        for hit in res:
            search_result.append({
                'retrieval_score': float(hit.distance),
                'doc_id': hit.id,
                'text': hit.entity.text,
                'metadata': hit.entity.metadata
            })
    return search_result, total_embed, k_divident


def search(collection, query, embedding_model, top_k=5,metadata_filter=[]):  
    if not collection or not query or not embedding_model:
        raise ValueError("Missing required parameters for search")
    
    
    issue = False
    try:
        search_results, t, k_divident = vector_search(
                                embedding_model=embedding_model,
                                query=query, 
                                collection=collection, 
                                top_k=top_k,
                                metadata_filter=metadata_filter
                                )
        if  search_results == []:
            logger.debug("Empty result with metadata filter")
            logger.debug("Retrying search without metadata")
            search_results, t, k_divident = vector_search(
                embedding_model=embedding_model,
                query=query,
                collection=collection,
                top_k=top_k,
                metadata_filter=None           
                )

    except Exception as e:
            issue = True
            logger.error(f"Issue in executing metadata filter: {e}", exc_info=True)
            logger.debug("Retrying search without metadata")
            
            search_results, t, k_divident = vector_search(
                embedding_model=embedding_model,
                query=query,
                collection=collection,
                top_k=top_k,
                metadata_filter=None
            )

    return [search_results, (metadata_filter, issue),t,k_divident]

def milvus_search_caller(user_query, models, topk, metadata_filter):
    results, filter_success, e_time, k_divident= search(
        models['vectordb_collection'], 
        user_query, 
        models['embedding_model'], 
        top_k=topk, 
        metadata_filter=metadata_filter
    )

    return results, filter_success,e_time, k_divident

def caller(user_query, models, llm,topk, llm_flag):
   
    if not user_query or not models:
        raise ValueError("Missing required parameters")
    metadata_data = metadata_extractor(models['collection_name'])
    start_dc = time.time()
    if llm_flag.lower()=="false":
        semantic_query = user_query
        final_filter = ""
        m_time = "NA"
        dc_time = "NA"
    else:
        decomposed_query = llm_execution_operation(user_query, llm,metadata_data,"decomposition")
        end_dc = time.time()
        dc_time = end_dc-start_dc
        metadata_query  = decomposed_query["meta_query"]
        semantic_query = decomposed_query["semantic_query"]
        if metadata_query not in ["",None,"null","NA"," "]:
            start_mf = time.time()
            metadata_conversion_json = llm_execution_operation(metadata_query, llm,metadata_data,"metadata")
            end_mf = time.time()
            m_time = end_mf-start_mf
            final_filter = metadata_conversion_json["metadata_filter"]
            logger.debug(f"metadata_conversion_query: {final_filter}")
        else:
            final_filter = ""
            m_time = "NA"

    start_seach = time.time()
    results,filter_success,e_time, k_divident = milvus_search_caller(semantic_query,models,topk, final_filter)
    end_search = time.time()
    s_time = end_search-start_seach
    return [results, filter_success,k_divident, e_time,m_time,s_time, dc_time]



def get_prompt(schema=None, query=None,task=None):
    if task == "decomposition":
        return decomposition_prompt.format(schema=schema, query=query)  
    elif task == "metadata":
        return metadata_prompt.format(schema=schema, query=query)