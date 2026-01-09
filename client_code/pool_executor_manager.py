from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import os
from threading import Lock
import multiprocessing

# Set multiprocessing start method to "spawn" for Kubernetes compatibility
try:
    multiprocessing.set_start_method("spawn", force=True)
except RuntimeError:
    # If already set, continue
    pass

from config_loader import load_config 
config = load_config()

max_image_workers = int(config["WORKERS"]["MAX_IMAGE_WORKERS"])

class PoolExecutorManager:
    _instance = None
    _lock = Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialize_executors()
        return cls._instance

    def _initialize_executors(self):
        self._thread_executor = ThreadPoolExecutor(max_workers=max_image_workers)
        self._process_executor = ProcessPoolExecutor(max_workers=max_image_workers)

    @staticmethod
    def get(executor_type: str = "thread"):
        instance = PoolExecutorManager()
        if executor_type == "thread":
            return instance._thread_executor
        elif executor_type == "process":
            return instance._process_executor
        else:
            raise ValueError(f"Unknown executor_type: {executor_type}")

    @staticmethod
    def shutdown(wait=True):
        if PoolExecutorManager._instance:
            PoolExecutorManager._instance._thread_executor.shutdown(wait=wait)
            PoolExecutorManager._instance._process_executor.shutdown(wait=wait)
            PoolExecutorManager._instance = None
