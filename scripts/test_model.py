import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf

# Get base directory (project root)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

# Set paths using relative paths
test_dir = os.path.join(PROJECT_DIR, "data", "dataset", "test")
model_path = os.path.join(PROJECT_DIR, "models", "my_model.h5")

# Verify paths exist
if not os.path.exists(test_dir):
    raise FileNotFoundError(f"Test directory not found: {test_dir}")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model not found: {model_path}")

print(f"Test directory: {test_dir}")
print(f"Model path: {model_path}")

# Configuration
img_size = (224, 224)
batch_size = 32

# Create test data generator
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

print(f"\nFound {test_generator.samples} test images")
print(f"Classes: {list(test_generator.class_indices.keys())}")

# Load the trained model
print(f"\nLoading model from: {model_path}")
model = tf.keras.models.load_model(model_path)

# Evaluate the model
print("\nEvaluating model...")
loss, accuracy = model.evaluate(test_generator, verbose=1)

print(f"\n{'='*40}")
print(f"Test Results:")
print(f"{'='*40}")
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"{'='*40}")
