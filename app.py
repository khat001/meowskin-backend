from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import io
from huggingface_hub import hf_hub_download

app = Flask(__name__)
CORS(app)  # Enable CORS for Flutter app to access

# Global variable to store the model
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Your actual disease classes
CLASS_LABELS = [
    'Dermatitis',
    'Feline Acne',
    'Healthy',
    'Mange',
    'Ringworm'
]

# Image preprocessing - must match your training preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def load_efficientnet_model(repo_id, filename):
    """
    Load EfficientNetV2-S model from Hugging Face Hub
    """
    global model

    try:
        print(f"Downloading model from {repo_id}/{filename}...")

        # Download model from Hugging Face
        model_path = hf_hub_download(repo_id=repo_id, filename=filename)
        print(f"Model downloaded to: {model_path}")

        # ✅ Initialize EfficientNetV2-S (same as training)
        num_classes = len(CLASS_LABELS)
        model = models.efficientnet_v2_s(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

        # Load the trained weights
        print("Loading model weights...")
        checkpoint = torch.load(model_path, map_location=device)

        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
        else:
            model.load_state_dict(checkpoint)

        model.to(device)
        model.eval()

        print(f"Model loaded successfully!")
        print(f"Device: {device}")
        print(f"Classes: {CLASS_LABELS}")
        return True

    except Exception as e:
        print(f"Error loading model: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def predict_image(image_bytes):
    """
    Make prediction on image
    """
    try:
        # Open and convert image to RGB
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

        print(f"Image size: {image.size}")

        # Preprocess
        input_tensor = transform(image).unsqueeze(0).to(device)

        # Predict
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        # Get all predictions sorted by confidence
        sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)

        all_predictions = []
        for i in range(len(CLASS_LABELS)):
            all_predictions.append({
                'class': CLASS_LABELS[sorted_indices[0][i].item()],
                'confidence': float(sorted_probs[0][i].item())
            })

        result = {
            'success': True,
            'predicted_class': CLASS_LABELS[predicted.item()],
            'confidence': float(confidence.item()),
            'all_predictions': all_predictions
        }

        print(f"Prediction: {result['predicted_class']} ({result['confidence']*100:.2f}%)")

        return result

    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            'success': False,
            'error': str(e)
        }


@app.route('/')
def home():
    """Health check endpoint"""
    return jsonify({
        'status': 'running',
        'message': 'Cat Skin Disease Classifier API',
        'model_loaded': model is not None,
        'classes': CLASS_LABELS,
        'device': str(device)
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediction endpoint
    Expects: multipart/form-data with 'image' file
    """
    if model is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded. Please check server logs.'
        }), 500

    if 'image' not in request.files:
        return jsonify({
            'success': False,
            'error': 'No image provided. Please send image with key "image"'
        }), 400

    file = request.files['image']

    if file.filename == '':
        return jsonify({
            'success': False,
            'error': 'Empty filename'
        }), 400

    try:
        print(f"\n--- New Prediction Request ---")
        print(f"Filename: {file.filename}")

        # Read image bytes
        image_bytes = file.read()
        print(f"Image size: {len(image_bytes)} bytes")

        # Make prediction
        result = predict_image(image_bytes)

        return jsonify(result)

    except Exception as e:
        print(f"Error in /predict endpoint: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/classes', methods=['GET'])
def get_classes():
    """Get available disease classes"""
    return jsonify({
        'classes': CLASS_LABELS,
        'num_classes': len(CLASS_LABELS)
    })


if __name__ == '__main__':
    print("\n" + "="*50)
    print("CAT SKIN DISEASE CLASSIFIER API")
    print("="*50 + "\n")

    # ⚠️ Configuration
    HUGGINGFACE_REPO = 'katty0169/cat_skin_model'
    MODEL_FILENAME = 'efficientnetv2s/2025-10-07_10-25-47/best_model.pth'

    print("Configuration:")
    print(f"  HuggingFace Repo: {HUGGINGFACE_REPO}")
    print(f"  Model File: {MODEL_FILENAME}")
    print(f"  Classes: {CLASS_LABELS}")
    print(f"  Device: {device}\n")

    # Load model on startup
    print("Loading model from Hugging Face...\n")
    success = load_efficientnet_model(HUGGINGFACE_REPO, MODEL_FILENAME)

    if success:
        print("\n" + "="*50)
        print("Server is ready!")
        print("="*50 + "\n")
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        print("\n" + "="*50)
        print("Failed to load model")
        print("="*50)
        print("\nPlease check:")
        print("1. HUGGINGFACE_REPO is correct")
        print("2. MODEL_FILENAME exists in your repo")
        print("3. Your HuggingFace repo is public")
        print("4. Model was saved correctly")
