from ollama import Client
from constant import CONFIG_FILE_PATH_KEY, MAIN_CONFIG_FILE_PATH_FOR_TEST,RETRIEVAL_LOG
import os
from pathlib import Path
import configparser
import openai
from logger_config import Logger
from config_loader import load_config
api_config = load_config()
logger = Logger(__name__, log_file=os.path.join(api_config["OUTPUT"]["LOG_FOLDER_PATH"], RETRIEVAL_LOG)).get_logger()

config = {}
config_file_path = os.getenv(CONFIG_FILE_PATH_KEY, MAIN_CONFIG_FILE_PATH_FOR_TEST)
def load_config():
    logger.debug(f'Path: {config_file_path}')
    path = Path(config_file_path)
    if not path.exists():
        raise FileNotFoundError(f"The configuration file at {config_file_path} does not exist.")
    if not path.is_file():
        raise IsADirectoryError(f"The path {config_file_path} is a directory, not a file.")

    config = configparser.ConfigParser()
    config.read(path)
    return config

def format_quotes(response: str) -> str:
    start = response.find('```')
    end = response.rfind('```')
    
    if start == -1 or end == -1:
        raise ValueError("Input string does not contain valid boundaries")
    return response[start:end+3]

def format_sql(response: str) -> str:
    if response.startswith('```sql'):
        response = response[6:]
    if response.endswith('```'):
        response = response[:-3]
    return response


def format_json(response: str) -> str:
    start = response.find('{')
    end = response.rfind('}')
    
    if start == -1 or end == -1:
        raise ValueError("Input string does not contain valid JSON boundaries")
    return response[start:end+1]

class LLM:

    def __init__(self, api_config):
        self.llm_config = load_config()
        self.model_family = self.llm_config["LLM"]["TYPE"]
        if self.model_family == 'llama':
            self.model_name = self.llm_config["OLLAMA"]["MODEL_NAME"]
            self.client = self.get_llama_object()
        elif self.model_family == 'openai':
            self.model_name = self.llm_config["OPENAI"]["MODEL_NAME"]
            self.client = openai.OpenAI(
                api_key=self.llm_config["OPENAI"]["OPENAI_API_KEY"]
            )
        else:
            raise ValueError(f"Unsupported LLM type: {self.model_family}. Use 'llama' or 'openai'.")

    def get_llama_object(self) -> Client:
        """
        Creates and returns an Ollama LLM client object.

        Args:
            config: A ConfigParser object containing the model configuration.

        Returns:
            An Ollama Client object.
        """
        try:
            url = self.llm_config["OLLAMA"]["LLM_URL"]
            client = Client(host=f"{url}")
            return client

        except Exception as e:
            raise RuntimeError(f"Failed to create LLM object: {e}")
        
    def ollama_generate(self, prompt: str, output_schema='json'):
            temperature = 0
            
            response = self.client.chat(model=self.model_name, 
                format=output_schema,
                options={
                    'temperature':temperature,
                    'seed': 42
                },                        
                messages=[
                {
                    'role': 'user',
                    'content': prompt,
                },
            ])

            if 'sql' in response:
                formatted_res = format_sql(response['message']['content'])
            elif '```' in response:
                formatted_res = format_quotes(response['message']['content'])
            else:
                formatted_res = response['message']['content']

            return {'message':{'content':formatted_res}}

    def openai_generate(self, prompt: str):
        """
        Generates text from an OpenAI LLM model.

        Args:
            prompt: The prompt to send to the model.

        Returns:
            A JSON string containing the model's response.
        """

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    'role': 'user',
                    'content': str(prompt)
                },
            ],
            temperature=0.2,
            top_p=0.1,
            seed=42
        )

        if 'json' in response.choices[0].message.content:
            formatted_res = format_json(response.choices[0].message.content)
        elif 'sql' in response.choices[0].message.content:
            formatted_res = format_sql(response.choices[0].message.content)
        else:
            formatted_res = response.choices[0].message.content
        return {'message':{'content':formatted_res}}

    def generate(self, prompt: str,output_schema='json') -> str:
        """
        Generates text from an LLM model.

        Args:
            prompt: The prompt to send to the model.
            config: A ConfigParser object containing the model configuration.

        Returns:
            A JSON string containing the model's response.
        """
        if self.model_family == 'llama': 
            return self.ollama_generate(prompt, output_schema=output_schema)
        elif self.model_family == 'openai':
            return self.openai_generate(prompt)
        else:
            raise ValueError(f"Unsupported LLM type: {self.model_family}")
            