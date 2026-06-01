from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from app.services.data_handler import DataHandler

router = APIRouter()

@router.post("/upload-sample")
async def upload_sample(
    class_name: str = Form(...), 
    files: list[UploadFile] = File(...)
):
    if not class_name.strip():
        raise HTTPException(status_code=400, detail="Class name cannot be empty.")
    
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
        
    try:
        count = DataHandler.save_samples(class_name, files)
        return {
            "status": "success", 
            "message": f"Successfully saved {count} samples for class '{class_name}'."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save images: {str(e)}")