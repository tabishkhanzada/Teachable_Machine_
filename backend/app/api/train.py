from fastapi import APIRouter, HTTPException
from app.services.ml_engine import MLEngine

router = APIRouter()
ml_engine = MLEngine()

@router.post("/train")
async def train_model():
    try:
        result = ml_engine.train_classifier()
        
        # Catch our custom string error messages from the engine gracefully
        if "Error" in result:
            raise HTTPException(status_code=400, detail=result)
            
        return {"status": "success", "message": result}
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal training server error: {str(e)}")