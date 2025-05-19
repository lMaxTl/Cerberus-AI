# Models and Datasets Documentation

This document provides an overview of the implemented machine learning models and datasets within the framework. All components are designed to be modular and adhere to standardized interfaces for ease of use, extension, and integration into experiments.

## General Usage Notes

### Configuration
Models and datasets are primarily configured via YAML files when running experiments through the `ExperimentRunner`. The examples below show how to instantiate them programmatically using the factories, which is similar to how the `ExperimentRunner` would do it based on the configuration.

### Resource Management
The framework includes a `ResourceManager` (`core.resource_manager.ResourceManager`) that handles device allocation (CPU/GPU) and memory optimization. Models and datasets that inherit from their respective base classes (`BaseModel`, `BaseDataset`) typically leverage this for device management. When a `device` parameter is passed to a model or dataset, it's usually a string like `"cuda"`, `"cpu"`, or `"cuda:0"`, which the component's internal resource manager then resolves.

### Error Handling
The framework aims for robust error handling. This includes:
*   Validation of input shapes and parameters.
*   Detection of missing data files.
*   Graceful handling of data loading issues, potentially creating empty datasets to prevent crashes in certain scenarios (though this should be monitored).

## MNIST Model (`models.mnist_model.MNISTModel`)

An implementation of a simple Convolutional Neural Network (CNN) for classifying handwritten digits from the MNIST dataset. It utilizes the framework's `ModelInterface`.

### Architecture
The `MNISTModel` (wrapping a `SimpleCNN` internally) consists of:
*   Two convolutional layers, each followed by ReLU activation and max-pooling.
*   Dropout layers for regularization.
*   Two fully connected layers.
*   A Log-Softmax output layer for classification (compatible with `NLLLoss`).

### Programmatic Usage Example
```python
from core.factory import ModelFactory
from torch.utils.data import DataLoader

# Model Configuration (as it might appear in YAML, translated to dict)
model_config = {
    'model_name': 'mnist_model',       # Registered name in model_registry
    'module': 'models.mnist_model',    # For validator and fallback
    'class_name': 'MNISTModel',        # For validator and fallback
    'args': {
        'input_shape': (1, 32, 32),    # Default: (1 channel, 32 height, 32 width)
        'num_classes': 10,
        # 'model_path': 'path/to/pretrained_weights.pth' # Optional
    }
}

# Create Model instance
# The 'device' argument to create_model will be passed to the model's constructor
mnist_model = ModelFactory.create_model(model_config, device='cuda')

# Train the model
train_params = {'num_epochs': 10, 'lr': 0.001, 'verbose': 1}
mnist_model.train(train_loader, **train_params)

# Make predictions
input_data = torch.randn(16, 1, 32, 32) # Example batch
predictions, probabilities = mnist_model.predict(input_data)

# Evaluate the model 
accuracy = mnist_model.evaluate(test_loader)
print(f"MNIST Model Accuracy: {accuracy:.2f}%")

# Save the model
mnist_model.save('path/to/save/mnist_model.pth')

# Load the model
mnist_model.load('path/to/save/mnist_model.pth')

# Get model information
model_info = mnist_model.get_model_info()
print(model_info)
```

### Constructor Parameters (for `args` in YAML or direct instantiation)
*   `input_shape` (Tuple[int, ...]): Shape of the input data (excluding batch dimension). Default: `(1, 32, 32)`.
*   `num_classes` (int): Number of output classes. Default: `10`.
*   `device` (Optional[str]): Device for computation (e.g., `'cpu'`, `'cuda'`, `'cuda:0'`). If `None`, automatically determined. Passed by factories/runner.
*   `model_path` (Optional[str]): Path to load pre-trained model weights during initialization.


## ERENO Model (`models.ereno_model.ERENOModel`)

An implementation of a Multi-Layer Perceptron (MLP) for classifying tabular data, particularly suited for datasets like ERENO (Intrusion Detection in Smart Grids). It adheres to the `ModelInterface`.

### Architecture
The `ERENOModel` (wrapping a `SimpleMLP` internally) consists of:
*   Multiple fully connected layers with configurable hidden dimensions.
*   ReLU activation functions.
*   Batch normalization layers for more stable training.
*   Dropout layers for regularization.
*   A Log-Softmax output layer for classification.

### Programmatic Usage Example
```python
from core.factory import ModelFactory
from torch.utils.data import DataLoader 

# Model Configuration
model_config = {
    'model_name': 'ereno_model',        # Registered name
    'module': 'models.ereno_model',     # For validator
    'class_name': 'ERENOModel',         # For validator
    'args': {
        'input_dim': 41,                # Number of input features
        'num_classes': 2,               # Or more, depending on the ERENO dataset version
        'hidden_dims':,   # Example hidden layer dimensions
        'dropout_rate': 0.3,
        # 'model_path': 'path/to/pretrained_ereno.pth' # Optional
    }
}

# Create Model instance
ereno_model = ModelFactory.create_model(model_config, device='cuda')

# Train (example parameters)
train_params = {'num_epochs': 50, 'lr': 0.001, 'weight_decay': 1e-5, 'verbose': 1}
ereno_model.train(train_loader, **train_params)

# Predict (assuming input_data is a torch.Tensor of shape [N, input_dim])
input_data = torch.randn(16, 41)
predictions, probabilities = ereno_model.predict(input_data)

# Evaluate
accuracy = ereno_model.evaluate(test_loader)
print(f"ERENO Model Accuracy: {accuracy:.2f}%")
```

### Constructor Parameters (for `args` in YAML or direct instantiation)
*   `input_dim` (int): Number of input features. Default: `41`.
*   `num_classes` (int): Number of output classes. Default: `2`.
*   `hidden_dims` (List[int]): List of dimensions for the hidden layers. Default: `[128, 64]`.
*   `dropout_rate` (float): Dropout rate for regularization. Default: `0.3`.
*   `device` (Optional[str]): Computation device.
*   `model_path` (Optional[str]): Path to load pre-trained model weights.

---

## MNIST Dataset (`data.mnist_dataset.MNISTDataset`)

Handles the classic MNIST dataset of handwritten digits, implementing the `DatasetInterface`.

### Properties
*   Provides access to training, validation, and test sets.
*   60,000 training images, 10,000 test images.
*   10 classes (digits 0-9).
*   Grayscale images, typically 28x28 pixels, can be resized (e.g., to 32x32).
*   Pixel values can be normalized.

### Programmatic Usage Example
```python
from core.factory import DatasetFactory

# Dataset Configuration
dataset_config = {
    'dataset_type': 'mnist_dataset',        # Registered name
    'module': 'data.mnist_dataset',         # For validator
    'class_name': 'MNISTDataset',           # For validator
    'data_path': './data/mnist_data',       # Path to store/find MNIST data
    'args': {
        'validation_split': 0.1,            # Fraction of training data for validation
        'download': True,                   # Download if not found
        'normalize': True,                  # Apply normalization (e.g., (0.1307,), (0.3081,))
        'resize': True,                     # Resize images
        'target_size': (32, 32)             # Target size if resize is True
    },
    'batch_size': 64,
    'initial_seed_size': 200                # For attack's initial seed pool
}

# Create Dataset Handler instance
mnist_dataset_handler = DatasetFactory.create_dataset(dataset_config)

# Load data (returns DataLoaders)
train_loader, test_loader = mnist_dataset_handler.load_data(batch_size=dataset_config['batch_size'])

# Get validation loader
validation_loader = mnist_dataset_handler.get_validation_loader(batch_size=dataset_config['batch_size'])

# Get seed loader for attacks (unlabeled data, typically from test or train set)
seed_loader = mnist_dataset_handler.get_seed_loader(
    seed_size=dataset_config['initial_seed_size'],
    batch_size=dataset_config['batch_size']
)

# Get a single sample (image tensor, label tensor)
image, label = mnist_dataset_handler.get_sample(index=0, train=True) # From training set

# Get dataset information
info = mnist_dataset_handler.get_dataset_info()
print(info)
# Expected output: {'name': 'MNIST', 'type': 'image', 'classes': 10, ...}
```

### Constructor Parameters (`args` in YAML for `MNISTDataset`)
*   `data_path` (str): Directory to store/find the MNIST dataset. Default: `'./data'`.
*   `validation_split` (float): Fraction of the training set to use for validation. Default: `0.1`.
*   `download` (bool): Whether to download the dataset if not found locally. Default: `True`.
*   `normalize` (bool): Whether to apply standard MNIST normalization. Default: `True`.
*   `resize` (bool): Whether to resize images. Default: `True`.
*   `target_size` (Tuple[int, int]): Target image dimensions if `resize` is True. Default: `(32, 32)`.
*   `device` (Optional[str]): Device for `BaseDataset`'s resource manager, though data is typically loaded as CPU tensors by PyTorch datasets.

---

## ERENO Dataset (`data.ereno_dataset.ERENODataset`)

Handles a dataset for Intrusion Detection in Smart Grids, typically in ARFF format. Implements `DatasetInterface`.

### Properties
*   Processes tabular data from ARFF files.
*   Handles both numerical and categorical features.
*   Applies preprocessing steps like standardization (for numerical) and one-hot encoding (for categorical).
*   Suitable for multi-class classification tasks.

### Programmatic Usage Example
```python
from core.factory import DatasetFactory

# Dataset Configuration
dataset_config = {
    'dataset_type': 'ereno_dataset',        # Registered name
    'module': 'data.ereno_dataset',         # For validator
    'class_name': 'ERENODataset',           # For validator
    'data_path': './data/ereno_data_dir',   # Directory containing ARFF files
    'args': {
        'train_filename': 'train.arff',     # Name of the training ARFF file
        'test_filename': 'test.arff',       # Name of the test ARFF file
        'val_split_ratio': 0.2              # Renamed from validation_split for consistency with ERENO class
    },
    'batch_size': 64,
    'initial_seed_size': 150
}

# Create Dataset Handler instance
ereno_dataset_handler = DatasetFactory.create_dataset(dataset_config)

# Load data
train_loader, test_loader = ereno_dataset_handler.load_data(batch_size=dataset_config['batch_size'])

# Get validation loader
validation_loader = ereno_dataset_handler.get_validation_loader(batch_size=dataset_config['batch_size'])

# Get seed loader
seed_loader = ereno_dataset_handler.get_seed_loader(
    seed_size=dataset_config['initial_seed_size'],
    batch_size=dataset_config['batch_size']
)

# Get dataset information
info = ereno_dataset_handler.get_dataset_info()
print(info)
# Expected: {'name': 'ERENO', 'type': 'tabular', 'classes': N, ...}
```

### Constructor Parameters (`args` in YAML for `ERENODataset`)
*   `data_path` (str): Path to the directory containing ERENO ARFF files. (Handled by `DatasetFactory` from top-level `data_path`).
*   `train_filename` (str): Name of the training ARFF file within `data_path`. Default: `'train.arff'`.
*   `test_filename` (str): Name of the test ARFF file within `data_path`. Default: `'test.arff'`.
*   `val_split_ratio` (float): Fraction of training data for validation. Default: `0.2`.

---

### Dummy Data for Testing

If actual data files are unavailable or for quick tests, you can create dummy input tensors:

```python
import torch

# Dummy data for MNISTModel (assuming model is on 'cpu')
mnist_model = ModelFactory.create_model({'model_name':'mnist_model', 'module':'models.mnist_model', 'class_name':'MNISTModel', 'args':{}}, device='cpu')
dummy_mnist_input = torch.randn(1, 1, 32, 32) # Single image batch
predictions, probabilities = mnist_model.predict(dummy_mnist_input)

# Dummy data for ERENOModel (assuming model is on 'cpu' and input_dim=41)
ereno_model = ModelFactory.create_model({'model_name':'ereno_model', 'module':'models.ereno_model', 'class_name':'ERENOModel', 'args':{'input_dim':41}}, device='cpu')
dummy_ereno_input = torch.randn(1, 41) # Single sample batch
predictions, probabilities = ereno_model.predict(dummy_ereno_input)
```