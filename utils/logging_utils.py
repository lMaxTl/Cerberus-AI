import logging
import os
import sys
from logging.handlers import RotatingFileHandler

def setup_logging(log_dir: str,
                  log_filename: str = "experiment.log",
                  level: int = logging.INFO,
                  max_bytes: int = 10*1024*1024, # 10 MB
                  backup_count: int = 5) -> None:
    """
    Configures logging for the experiment.

    Creates a main log file for the experiment and also logs to stdout.
    Uses a RotatingFileHandler for the log file.

    Args:
        log_dir (str): Directory where the log file will be saved.
        log_filename (str, optional): Name of the log file. Defaults to "experiment.log".
        level (int, optional): Logging level. Defaults to logging.INFO.
        max_bytes (int, optional): Maximum size of the log file before rotation. Defaults to 10MB.
        backup_count (int, optional): Number of backup log files to keep. Defaults to 5.
    """
    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    log_filepath = os.path.join(log_dir, log_filename)

    # Get the root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level) # Set the level on the root logger

    # Remove any existing handlers to avoid duplicate logging
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Basic formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                                  datefmt='%Y-%m-%d %H:%M:%S')

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler (rotating)
    file_handler = RotatingFileHandler(log_filepath,
                                       maxBytes=max_bytes,
                                       backupCount=backup_count,
                                       encoding='utf-8')
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    logging.info(f"Logging configured. Log file: {log_filepath}")
    logging.info(f"Log level set to: {logging.getLevelName(level)}")