from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.ml_engine import MLEngine

router = APIRouter()
ml_engine = MLEngine()

@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file:
        raise HTTPException(status_code=400, detail="No testing image file provided.")
        
    try:
        # Read file image data stream raw bytes
        image_bytes = await file.read()
        result = ml_engine.predict_image(image_bytes)
        
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
            
        return result
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal prediction server error: {str(e)}")