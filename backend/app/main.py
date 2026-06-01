import uvicorn
from fastapi import FastAPI
from app.api import upload, train, predict  # Added predict here

app = FastAPI(title="Teachable Machine Backend Server")

# Include the routers
app.include_router(upload.router, tags=["Upload"])
app.include_router(train.router, tags=["Train"])
app.include_router(predict.router, tags=["Predict"])  # Added predict here

@app.get("/")
def read_root():
    return {"message": "FastAPI ML Backend is running!"}

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)