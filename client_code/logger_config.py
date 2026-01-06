import logging
import os

class Logger:
    def __init__(self, name: str, log_file: str = None, level=logging.DEBUG):
        """
        Initialize a logger instance.

        Args:
            name (str): Name of the logger (usually __name__).
            log_file (str): Optional file path to save logs.
            level (int): Logging level (default: DEBUG).
        """
        self.log_er = logging.getLogger(name)
        self.log_er.setLevel(level)

        # Avoid duplicate handlers if already added
        if not self.log_er.handlers:
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )

            # Console handler
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            self.log_er.addHandler(console_handler)

            # File handler (if provided)
            if log_file:
                # Ensure directory exists
                os.makedirs(os.path.dirname(log_file), exist_ok=True)
                file_handler = logging.FileHandler(log_file, mode="a")
                file_handler.setFormatter(formatter)
                self.log_er.addHandler(file_handler)

    def get_logger(self):
        return self.log_er
