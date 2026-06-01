import os
import joblib
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from sklearn.linear_model import LogisticRegression
from app.config import DATASET_DIR, MODEL_PATH, CLASSES_PATH, IMAGE_SIZE

class MLEngine:
    def __init__(self):
        # FIX: Added the underscore between MobileNet and V3
        self.weights = models.MobileNet_V3_Small_Weights.DEFAULT
        self.backbone = models.mobilenet_v3_small(weights=self.weights)
        self.backbone.eval()  # Set to evaluation mode (we are not training MobileNet itself)
        
        # Define uniform image preprocessing transformations
        self.transform = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])

    def extract_features(self, image_path: str) -> torch.Tensor:
        """Loads an image, applies preprocessing, and extracts its feature vector."""
        image = Image.open(image_path).convert("RGB")
        tensor = self.transform(image).unsqueeze(0)  # Add batch dimension
        
        with torch.no_grad():
            # Extract features from the layer right before the final classification head
            features = self.backbone.features(tensor)
            features = self.backbone.avgpool(features)
            features = torch.flatten(features, 1)
            
        return features.squeeze(0)

    def train_classifier(self) -> str:
        """Scans dataset directories, extracts features, and trains a Logistic Regression model."""
        X = []
        y = []
        
        # Get all subfolders (class labels) inside the dataset directory
        classes = sorted([d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))])
        
        # Graceful Error Control: Ensure we have at least 2 distinct classes to train a classifier [cite: 49]
        if len(classes) < 2:
            return "Error: You need at least 2 different classes with images to train the model."
            
        class_to_idx = {class_name: idx for idx, class_name in enumerate(classes)}
        
        # Step 1: Scan folders and build the training feature matrix
        for class_name in classes:
            class_folder = os.path.join(DATASET_DIR, class_name)
            image_files = [f for f in os.listdir(class_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            # Graceful Error Control: Ensure folders aren't completely empty [cite: 49]
            if len(image_files) == 0:
                return f"Error: The class folder '{class_name}' contains no images."
                
            for img_file in image_files:
                img_path = os.path.join(class_folder, img_file)
                try:
                    features = self.extract_features(img_path)
                    X.append(features.numpy())
                    y.append(class_to_idx[class_name])
                except Exception:
                    continue # Skip broken images gracefully
                    
        if not X:
            return "Error: No valid images found to train on."

        # Step 2: Train a blazing fast Logistic Regression model on top of extracted features [cite: 31]
        classifier = LogisticRegression(max_iter=1000)
        classifier.fit(X, y)
        
        # Step 3: Save model weights and class labels as local files [cite: 32]
        joblib.dump(classifier, MODEL_PATH)
        joblib.dump(classes, CLASSES_PATH)
        
        return f"Success: Model trained successfully on {len(classes)} classes ({len(X)} total samples)."

    def predict_image(self, image_bytes) -> dict:
        """Loads a single test image, extracts features, and scores it against the saved model."""
        import io
        
        # Rule 3: Graceful Error Control - Check if model files exist before loading [cite: 49]
        if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASSES_PATH):
            return {"error": "Model has not been trained yet. Please hit the /train endpoint first."}
            
        # Step 1: Load saved classifier and class label structures
        classifier = joblib.load(MODEL_PATH)
        classes = joblib.load(CLASSES_PATH)
        
        try:
            # Step 2: Convert incoming network bytes into a PIL Image
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            
            # Rule 1: Pre-processing Uniformity - Resize to 224x224 and normalize identically [cite: 41, 45]
            tensor = self.transform(image).unsqueeze(0)
            
            # Step 3: Deep learning feature extraction using MobileNetV3 [cite: 35]
            with torch.no_grad():
                features = self.backbone.features(tensor)
                features = self.backbone.avgpool(features)
                features = torch.flatten(features, 1)
                
            features_np = features.squeeze(0).numpy().reshape(1, -1)
            
            # Step 4: Extract confidence percentage probabilities [cite: 35]
            probabilities = classifier.predict_proba(features_np)[0]
            
            # Formulate a clean result dictionary mapping string names to percentage values
            predictions = {classes[i]: float(probabilities[i]) for i in range(len(classes))}
            
            # Get the top overall predicted label name
            top_class = classes[probabilities.argmax()]
            
            return {
                "status": "success",
                "prediction": top_class,
                "confidence_scores": predictions
            }
            
        except Exception as e:
            return {"error": f"Failed to process image prediction: {str(e)}"}