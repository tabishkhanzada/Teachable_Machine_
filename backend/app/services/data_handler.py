import os
import uuid
from fastapi import UploadFile
from app.config import DATASET_DIR

class DataHandler:
    @staticmethod
    def save_samples(class_name: str, files: list[UploadFile]) -> int:
        # Step 1: Normalize class name to lowercase/strip spaces to keep folders clean
        clean_class_name = class_name.strip().replace(" ", "_")
        class_folder = os.path.join(DATASET_DIR, clean_class_name)
        
        # Step 2: Automatically create the folder if it doesn't exist yet
        os.makedirs(class_folder, exist_ok=True)
        
        saved_count = 0
        # Step 3: Loop through files and save them with completely random UUID names
        for file in files:
            # Keep original extension (.jpg, .png, etc.)
            ext = os.path.splitext(file.filename)[1]
            random_filename = f"{uuid.uuid4()}{ext}"
            file_path = os.path.join(class_folder, random_filename)
            
            # Write bytes to disk
            with open(file_path, "wb") as buffer:
                buffer.write(file.file.read())
            saved_count += 1
            
        return saved_count