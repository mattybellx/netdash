# dataset_manager.py: Manages the list of folders containing image datasets.

import logging
from pathlib import Path

# Configure logging for tracking events.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class dataset_manager:
    data_folders = []

    # Set the list of folders for datasets.
    @staticmethod
    def set_folders(folders):
        dataset_manager.data_folders = [str(Path(f).resolve()) for f in folders]
        logging.info(f"Set folders: {dataset_manager.data_folders}")