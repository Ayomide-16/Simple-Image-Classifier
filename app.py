import os
import shutil
from flask import Flask, request, render_template, redirect, url_for, send_from_directory, jsonify
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from werkzeug.utils import secure_filename

# Get the base directory of the application
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

# Configuration
class Config:
    """Application configuration."""
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    UNIDENTIFIED_FOLDER = os.path.join(BASE_DIR, "uploads", "unidentified")
    MODEL_PATH = os.path.join(BASE_DIR, "models", "my_model.h5")
    TRAIN_DIR = os.path.join(BASE_DIR, "data", "dataset", "train")
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
    CONFIDENCE_THRESHOLD = 70.0  # Below this, show "Mark as Unidentified" option

app.config.from_object(Config)

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['UNIDENTIFIED_FOLDER'], exist_ok=True)

def allowed_file(filename):
    """Check if file has an allowed extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# Load the trained model
try:
    model = tf.keras.models.load_model(app.config['MODEL_PATH'])
    print(f"✓ Model loaded successfully from {app.config['MODEL_PATH']}")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    model = None

# Get class labels from training data generator
class_labels = {}
if os.path.exists(app.config['TRAIN_DIR']):
    try:
        train_datagen = ImageDataGenerator(rescale=1. / 255)
        train_generator = train_datagen.flow_from_directory(
            app.config['TRAIN_DIR'],
            target_size=(224, 224),
            batch_size=32,
            class_mode='categorical',
            shuffle=False
        )
        class_labels = {v: k for k, v in train_generator.class_indices.items()}
        print(f"✓ Found {len(class_labels)} classes: {list(class_labels.values())}")
    except Exception as e:
        print(f"✗ Could not load class labels from training data: {e}")
        class_labels = {0: 'hair_dryer', 1: 'kite', 2: 'necktie'}
        print(f"  Using fallback labels: {list(class_labels.values())}")
else:
    class_labels = {0: 'hair_dryer', 1: 'kite', 2: 'necktie'}
    print(f"⚠ Training data not found, using fallback labels: {list(class_labels.values())}")


def preprocess_image(img_path, target_size=(224, 224)):
    """Load and preprocess image for prediction."""
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Normalize pixel values
    return img_array


def get_confidence_color(confidence, is_uncertain=False):
    """
    Return a color class based on confidence level.
    
    Learning Point: Color coding helps users quickly understand results:
    - Green (>=80%): High confidence, likely correct
    - Yellow (50-79%): Medium confidence, might need verification
    - Red (<50%): Low confidence, probably wrong
    """
    if is_uncertain:
        return 'danger'  # Always red for uncertain
    if confidence >= 80:
        return 'success'  # Green
    elif confidence >= 50:
        return 'warning'  # Yellow
    else:
        return 'danger'   # Red


def is_prediction_uncertain(predictions, margin_threshold=0.7):
    """
    Detect if the model is "confused" about its prediction.
    
    LEARNING POINT: Margin-Based Uncertainty Detection
    ================================================
    When a model is confident, its top prediction is MUCH higher than others.
    When confused, predictions are close together.
    
    IMPORTANT: Neural networks are often OVERCONFIDENT on out-of-distribution
    data (images they weren't trained on). So we use STRICT thresholds:
    - Margin must be >= 70% (huge gap between top 2 predictions)
    - Top confidence must be >= 90%
    
    This means: "Only trust predictions when the model is EXTREMELY sure"
    
    Args:
        predictions: Array of prediction probabilities
        margin_threshold: Minimum difference between top 2 predictions (default 0.7 = 70%)
    
    Returns:
        True if uncertain, False if confident
    """
    # Flatten predictions array and sort descending
    probs = predictions.flatten()
    sorted_probs = np.sort(probs)[::-1]
    
    # Get top two predictions
    top1 = sorted_probs[0]
    top2 = sorted_probs[1] if len(sorted_probs) > 1 else 0
    
    # Calculate margin between top two
    margin = top1 - top2
    
    # Require VERY high confidence because neural nets are overconfident
    min_confidence = 0.9  # At least 90% confident
    
    # Print for debugging/learning
    print(f"    Top predictions: {sorted_probs[:3]}")
    print(f"    Margin: {margin:.3f} (threshold: {margin_threshold})")
    print(f"    Top confidence: {top1:.3f} (min: {min_confidence})")
    
    # Uncertain if margin is too small OR top prediction is too low
    is_uncertain = margin < margin_threshold or top1 < min_confidence
    print(f"    Decision: {'UNCERTAIN' if is_uncertain else 'CONFIDENT'}")
    
    return is_uncertain


@app.route('/', methods=['GET', 'POST'])
def index():
    error = None
    
    if request.method == 'POST':
        # Check if model is loaded
        if model is None:
            error = "Model not available. Please check server logs."
            return render_template('index.html', filename=None, error=error)
        
        # Check if file is part of the request
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(upload_path)

            try:
                # Preprocess image and get prediction
                img_array = preprocess_image(upload_path)
                predictions = model.predict(img_array)
                predicted_class = np.argmax(predictions, axis=1)[0]
                confidence = float(np.max(predictions) * 100)
                
                # Check if model is uncertain (predictions too close together)
                uncertain = is_prediction_uncertain(predictions)
                
                # Map prediction to label - but if uncertain, label as "Unidentified"
                if uncertain:
                    label = "Unidentified"
                    show_unidentified = True
                    confidence_color = get_confidence_color(confidence, is_uncertain=True)
                else:
                    label = class_labels.get(predicted_class, "Unknown")
                    show_unidentified = confidence < app.config['CONFIDENCE_THRESHOLD']
                    confidence_color = get_confidence_color(confidence)

                return render_template('result.html', 
                                     label=label, 
                                     filename=filename,
                                     confidence=confidence,
                                     confidence_display=f"{confidence:.1f}%",
                                     confidence_color=confidence_color,
                                     show_unidentified=show_unidentified)
            except Exception as e:
                error = f"Error processing image: {str(e)}"
                return render_template('index.html', filename=None, error=error)
        else:
            error = "Invalid file type. Please upload an image file."
            return render_template('index.html', filename=None, error=error)
    
    return render_template('index.html', filename=None, error=error)


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """
    Serve uploaded files.
    
    Learning Point: We use send_from_directory() which is a Flask function
    (not an app method). It safely serves files from a directory, preventing
    path traversal attacks.
    """
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/mark-unidentified/<filename>', methods=['POST'])
def mark_unidentified(filename):
    """
    Move an image to the unidentified folder for later review.
    
    Learning Point: This creates a feedback loop for improving your model!
    Images marked as "unidentified" can be:
    1. Reviewed by a human
    2. Correctly labeled
    3. Added to training data
    4. Used to retrain and improve the model
    """
    try:
        source = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        destination = os.path.join(app.config['UNIDENTIFIED_FOLDER'], filename)
        
        if os.path.exists(source):
            shutil.move(source, destination)
            return jsonify({
                'success': True, 
                'message': f'Image marked as unidentified and saved for review.'
            })
        else:
            return jsonify({
                'success': False, 
                'message': 'File not found.'
            }), 404
    except Exception as e:
        return jsonify({
            'success': False, 
            'message': str(e)
        }), 500


@app.route('/health')
def health_check():
    """Health check endpoint for container orchestration."""
    status = {
        'status': 'healthy' if model is not None else 'degraded',
        'model_loaded': model is not None,
        'classes': list(class_labels.values())
    }
    return status, 200 if model else 503


if __name__ == '__main__':
    debug = os.environ.get('FLASK_DEBUG', 'False').lower() in ('true', '1', 'yes')
    host = os.environ.get('FLASK_HOST', '127.0.0.1')
    port = int(os.environ.get('FLASK_PORT', 5000))
    
    print(f"\n{'='*50}")
    print(f"Starting Image Classifier Application")
    print(f"Debug Mode: {debug}")
    print(f"Server: http://{host}:{port}")
    print(f"{'='*50}\n")
    
    app.run(debug=debug, host=host, port=port)
