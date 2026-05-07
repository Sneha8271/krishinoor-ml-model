from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import shutil
import os
from inference import PlantDiseaseAnalyzer

app = FastAPI(title="KrishiNoor ML Backend", description="Plant Disease Classification API for Android")

# Initialize the analyzer globally so it's loaded only once into memory
# (Requires train.py to have produced best_model.pth and classes.json)
try:
    analyzer = PlantDiseaseAnalyzer(model_path="best_model.pth")
    print("Analyzer loaded successfully!")
except Exception as e:
    print(f"Warning: Analyzer failed to load on startup: {e}")
    analyzer = None

@app.post("/predict")
async def predict_plant_disease(image: UploadFile = File(...)):
    """
    Endpoint for the Android Kotlin App to upload a leaf picture 
    and get back the structured Plant and Disease breakdown.
    """
    if analyzer is None:
        return JSONResponse(status_code=500, content={"error": "Model not trained or available yet."})

    # Temporarily save the uploaded image for inference
    temp_file_path = f"temp_{image.filename}"
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)

    try:
        # Run the field-ready inference
        result = analyzer.analyze(temp_file_path)
    except Exception as e:
        os.remove(temp_file_path)
        return JSONResponse(status_code=500, content={"error": str(e)})

    # Cleanup temporary file
    if os.path.exists(temp_file_path):
        os.remove(temp_file_path)

    return result

if __name__ == "__main__":
    import uvicorn
    # To run this local API for Android emulator:
    print("Run using: uvicorn api:app --host 0.0.0.0 --port 8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
