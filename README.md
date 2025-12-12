# 🧠 Image Classifier - My Computer Vision Learning Project

> *A Flask-based image classification web app built while learning Computer Vision and Deep Learning fundamentals.*

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Flask](https://img.shields.io/badge/Flask-2.x-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📖 About This Project

This project was created as part of my journey learning **Computer Vision** and **Deep Learning**. It started as a simple exercise to understand how image classification works, and evolved into a fully functional web application with modern features.

### What I Learned Building This:
- 🔍 **Transfer Learning** - Using pre-trained models (MobileNetV2) to classify images
- 🖼️ **Image Preprocessing** - Resizing, normalization, and data augmentation
- 🌐 **Flask Web Development** - Building RESTful APIs and serving ML models
- 🎨 **Modern UI/UX** - Glassmorphism design, drag-and-drop uploads
- 🤔 **Uncertainty Detection** - Handling out-of-distribution predictions gracefully

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎯 **Image Classification** | Classifies images into 3 categories: Hair Dryer, Kite, Necktie |
| 📤 **Drag & Drop Upload** | Modern upload interface with image preview |
| 📊 **Confidence Scoring** | Visual progress bar with color-coded confidence levels |
| 🏷️ **Smart Uncertainty Detection** | Automatically flags predictions when the model is unsure |
| 🔴 **"Mark as Unidentified"** | Users can tag incorrect predictions for model improvement |
| 🐳 **Docker Ready** | Containerized for easy deployment |

---

## 🖼️ Screenshots

### Upload Page
Modern glassmorphism design with drag-and-drop functionality.

### Result Page  
Shows prediction with confidence bar and option to mark as unidentified.

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/image-classifier.git
cd image-classifier

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate
# Activate (Linux/Mac)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

Visit `http://127.0.0.1:5000` in your browser!

---

## 🐳 Docker Deployment

```bash
# Build
docker build -t image-classifier .

# Run
docker run -p 5000:5000 image-classifier
```

---

## 📁 Project Structure

```
image-classifier/
├── app.py              # Main Flask application
├── requirements.txt    # Python dependencies
├── Dockerfile          # Docker configuration
├── Procfile           # Heroku deployment
├── models/
│   └── my_model.h5    # Trained CNN model (MobileNetV2)
├── Templates/
│   ├── Index.html     # Upload page
│   └── result.html    # Prediction result page
├── scripts/
│   ├── train_model.py # Model training script
│   └── test_model.py  # Model evaluation
└── data/dataset/
    ├── train/         # Training images
    ├── validate/      # Validation images
    └── test/          # Test images
```

---

## 🧠 How It Works

1. **Upload**: User uploads an image via the web interface
2. **Preprocess**: Image is resized to 224x224 and normalized
3. **Predict**: MobileNetV2 model classifies the image
4. **Uncertainty Check**: Margin-based algorithm detects if model is unsure
5. **Display**: Results shown with confidence bar and appropriate feedback

### Uncertainty Detection Logic
```python
# Model confident: predictions far apart
hair_dryer: 0.95, kite: 0.03, necktie: 0.02  # ✅ Trust

# Model confused: predictions close together  
hair_dryer: 0.40, kite: 0.35, necktie: 0.25  # ❌ Mark as Uncertain
```

---

## 🔧 Training Your Own Model

```bash
# 1. Organize images in data/dataset/{train,validate,test}/{class_name}/

# 2. Run training
python scripts/train_model.py

# 3. Evaluate
python scripts/test_model.py
```

---

## 🤝 Contributing

This was a learning project, but contributions are welcome! Feel free to:
- 🐛 Report bugs
- 💡 Suggest features
- 🔍 Add more classes to the model

---

## 📄 License

MIT License - feel free to use this for your own learning journey!

---

## 🙏 Acknowledgments

- **TensorFlow/Keras** for making deep learning accessible
- **MobileNetV2** pre-trained model from ImageNet
- Everyone who creates free learning resources for Computer Vision

---

*Built with ❤️ while learning Computer Vision*
