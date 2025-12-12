import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf
from tensorflow.keras import layers, models

# Get base directory (project root)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

# Set directory paths using relative paths
train_dir = os.path.join(PROJECT_DIR, "data", "dataset", "train")
val_dir = os.path.join(PROJECT_DIR, "data", "dataset", "validate")
model_save_path = os.path.join(PROJECT_DIR, "models", "my_model.h5")

# Verify directories exist
for dir_path, name in [(train_dir, "Training"), (val_dir, "Validation")]:
    if not os.path.exists(dir_path):
        raise FileNotFoundError(f"{name} directory not found: {dir_path}")

print(f"Training directory: {train_dir}")
print(f"Validation directory: {val_dir}")
print(f"Model will be saved to: {model_save_path}")

# Create ImageDataGenerators with data augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)
val_datagen = ImageDataGenerator(rescale=1./255)

# Define image size and batch size
img_size = (224, 224)
batch_size = 32

# Create data generators
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

validation_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

print(f"\nFound {train_generator.samples} training images")
print(f"Found {validation_generator.samples} validation images")
print(f"Classes: {list(train_generator.class_indices.keys())}")

# Load a pre-trained model (MobileNetV2) without its top layers
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Freeze base model

# Build your model
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),  # Added dropout for regularization
    layers.Dense(train_generator.num_classes, activation='softmax')
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Train the model
print("\nStarting training...")
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // batch_size,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // batch_size,
    epochs=10
)

# Ensure models directory exists
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

# Save the trained model
model.save(model_save_path)
print(f"\n✓ Model trained and saved successfully to: {model_save_path}")

# Print final metrics
print(f"\nFinal Training Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
