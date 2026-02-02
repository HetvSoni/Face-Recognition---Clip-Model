# CLIP-Based Image Classification with SVM

This project implements an image classification system using OpenAI's CLIP (Contrastive Language-Image Pre-Training) model for feature extraction combined with a Support Vector Machine (SVM) classifier.

## Overview

The system uses CLIP to extract high-quality image embeddings and trains an SVM classifier on top of these features for image classification tasks. The model is designed to classify images into different categories based on your training data.

## Features

- **CLIP Feature Extraction**: Leverages OpenAI's pre-trained CLIP model (ViT-B/32) to generate robust image embeddings
- **SVM Classification**: Uses a linear kernel SVM for efficient and accurate classification
- **Model Persistence**: Saves trained models to disk for reuse without retraining
- **Batch Processing**: Efficiently processes images in batches using PyTorch DataLoader
- **Visualization**: Includes functionality to visualize sample predictions
- **Evaluation Metrics**: Provides accuracy scores and detailed classification reports

## Requirements

Install the required dependencies using pip:

```bash
pip install torch torchvision transformers matplotlib
pip install scikit-learn
pip install openai-clip
```

### Dependencies

- Python 3.10+
- PyTorch
- torchvision
- transformers
- matplotlib
- scikit-learn
- openai-clip
- ftfy
- PIL (Pillow)
- NumPy

## Project Structure

```
project/
├── data/
│   ├── train/          # Training images organized by class
│   │   ├── class1/
│   │   ├── class2/
│   │   └── ...
│   ├── test/           # Testing images organized by class
│   │   ├── class1/
│   │   ├── class2/
│   │   └── ...
│   └── svm_model.pkl   # Saved SVM model (generated after training)
└── Clip.ipynb          # Main notebook
```

## Dataset Organization

Your dataset should be organized in the following structure:

```
data/
├── train/
│   ├── category1/
│   │   ├── image1.jpg
│   │   ├── image2.png
│   │   └── ...
│   ├── category2/
│   │   ├── image1.jpg
│   │   └── ...
│   └── ...
└── test/
    ├── category1/
    │   ├── image1.jpg
    │   └── ...
    ├── category2/
    │   └── ...
    └── ...
```

Supported image formats: PNG, JPG, JPEG

## Usage

### 1. Configure Paths

Update the dataset paths in the notebook to match your directory structure:

```python
train_dataset_dir = Path(r'path/to/your/train/directory')
test_dataset_dir = Path(r'path/to/your/test/directory')
model_save_path = Path(r'path/to/save/svm_model.pkl')
```

### 2. Run the Notebook

Execute the cells in order:

1. **Install Dependencies**: Installs required packages
2. **Load CLIP Model**: Downloads and initializes the CLIP model
3. **Train/Load Model**: Either trains a new SVM or loads an existing one
4. **Evaluate**: Tests the model and displays performance metrics

### 3. Model Training

The notebook automatically:
- Checks if a pre-trained model exists at the specified path
- If found, loads the existing model
- If not found, trains a new SVM on your training data and saves it

### 4. Evaluation

After training/loading, the model:
- Extracts embeddings from test images
- Makes predictions
- Displays accuracy and classification report
- Can visualize sample predictions (optional)

## How It Works

1. **Feature Extraction**: 
   - CLIP processes each image through its vision encoder
   - Generates a 512-dimensional embedding vector per image

2. **Training**:
   - Embeddings are extracted for all training images
   - An SVM with a linear kernel is trained on these embeddings
   - The model learns to map embeddings to class labels

3. **Inference**:
   - New images are processed through CLIP
   - The SVM predicts the class based on the embedding

## Performance

The model outputs:
- **Test Accuracy**: Overall classification accuracy
- **Classification Report**: Per-class precision, recall, and F1-scores

## Visualization

Uncomment the visualization code to see sample predictions:

```python
visualize_samples(image_paths=test_dataset.image_paths, 
                 labels=test_labels, 
                 predictions=test_predictions, 
                 dataset=test_dataset)
```

This displays random test images with their true and predicted labels.

## GPU Support

The code automatically detects and uses CUDA if available:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

For faster processing, use a CUDA-enabled GPU.

## Customization

### Batch Size
Adjust the batch size in DataLoader:
```python
train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
```

### SVM Kernel
Change the SVM kernel if needed:
```python
svm = SVC(kernel='rbf')  # Options: 'linear', 'rbf', 'poly', 'sigmoid'
```

### CLIP Model
Use a different CLIP variant:
```python
model, preprocess = clip.load("ViT-L/14", device=device)  # Larger model
```

## Notes

- The first run will download the CLIP model (~350MB for ViT-B/32)
- Training time depends on dataset size and hardware
- The SVM model file will be saved for future use
- Ensure sufficient RAM for large datasets

## Troubleshooting

**Out of Memory Error**: Reduce batch size or use a smaller CLIP model

**Slow Training**: Enable GPU support or reduce dataset size

**Import Errors**: Ensure all dependencies are installed correctly

## License

This project uses OpenAI's CLIP model. Please refer to [OpenAI's usage guidelines](https://github.com/openai/CLIP) for licensing information.

## Acknowledgments

- OpenAI for the CLIP model
- PyTorch team for the deep learning framework
- scikit-learn for machine learning utilities
