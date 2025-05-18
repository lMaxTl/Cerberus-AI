# Dokumentation der Modelle und Datensätze

## MNIST Modell

Das MNIST-Modell ist eine Implementierung eines einfachen Convolutional Neural Network (CNN) für die Klassifizierung von handgeschriebenen Ziffern. Es verwendet die verbesserte Framework-Architektur und bietet eine standardisierte Schnittstelle für Training, Vorhersage und Evaluation.

### Architektur

Die Architektur des MNIST-Modells besteht aus:
- 2 Faltungsschichten (Convolutional Layers) mit ReLU-Aktivierung und Max-Pooling
- Dropout-Schichten zur Regularisierung
- 2 vollständig verbundene Schichten (Fully Connected Layers)
- Log-Softmax-Ausgabeschicht für die Klassifikation

### Verwendung

```python
from core.factory import ModelFactory

# Modell-Konfiguration
model_config = {
    'model_name': 'mnist_model',
    'args': {
        'input_shape': (1, 32, 32),
        'num_classes': 10,
        'device': 'cuda'  # Optional, verwendet CPU wenn nicht angegeben
    }
}

# Modell erstellen
mnist_model = ModelFactory.create_model(model_config)

# Modell trainieren
mnist_model.train(train_loader, num_epochs=10, lr=0.001)

# Vorhersagen treffen
predictions, probabilities = mnist_model.predict(input_data)

# Modell evaluieren
accuracy = mnist_model.evaluate(test_loader)

# Modell speichern
mnist_model.save('path/to/model.pt')

# Modell laden
mnist_model.load('path/to/model.pt')
```

### Parameter

- `input_shape`: Form der Eingabedaten (ohne Batch-Dimension), Standard ist (1, 32, 32)
- `num_classes`: Anzahl der Ausgabeklassen, Standard ist 10
- `device`: Gerät für die Berechnung ('cpu', 'cuda' oder spezifischer GPU-Index)
- `model_path`: Pfad zu vortrainierten Modellgewichten (optional)

## ERENO Modell

Das ERENO-Modell ist eine Implementierung eines Multi-Layer Perceptron (MLP) für die Klassifizierung von tabellarischen Daten, insbesondere für die Erkennung von Eindringversuchen in Smart Grids. Es verwendet die verbesserte Framework-Architektur und bietet eine standardisierte Schnittstelle für Training, Vorhersage und Evaluation.

### Architektur

Die Architektur des ERENO-Modells besteht aus:
- Mehreren vollständig verbundenen Schichten (Fully Connected Layers) mit konfigurierbaren Dimensionen
- ReLU-Aktivierungsfunktionen
- Batch-Normalisierung für stabileres Training
- Dropout-Schichten zur Regularisierung
- Log-Softmax-Ausgabeschicht für die Klassifikation

### Verwendung

```python
from core.factory import ModelFactory

# Modell-Konfiguration
model_config = {
    'model_name': 'ereno_model',
    'args': {
        'input_dim': 41,
        'num_classes': 2,
        'hidden_dims': [128, 64],
        'dropout_rate': 0.3,
        'device': 'cuda'  # Optional, verwendet CPU wenn nicht angegeben
    }
}

# Modell erstellen
ereno_model = ModelFactory.create_model(model_config)

# Modell trainieren
ereno_model.train(train_loader, num_epochs=50, lr=0.001, weight_decay=1e-5)

# Vorhersagen treffen
predictions, probabilities = ereno_model.predict(input_data)

# Modell evaluieren
accuracy = ereno_model.evaluate(test_loader)

# Modell speichern
ereno_model.save('path/to/model.pt')

# Modell laden
ereno_model.load('path/to/model.pt')
```

### Parameter

- `input_dim`: Anzahl der Eingabemerkmale, Standard ist 41
- `num_classes`: Anzahl der Ausgabeklassen, Standard ist 2
- `hidden_dims`: Liste der Dimensionen der versteckten Schichten, Standard ist [128, 64]
- `dropout_rate`: Dropout-Rate für die Regularisierung, Standard ist 0.3
- `device`: Gerät für die Berechnung ('cpu', 'cuda' oder spezifischer GPU-Index)
- `model_path`: Pfad zu vortrainierten Modellgewichten (optional)

## MNIST Datensatz

Der MNIST-Datensatz ist eine Implementierung des klassischen MNIST-Datensatzes für handgeschriebene Ziffern. Er verwendet die verbesserte Framework-Architektur und bietet eine standardisierte Schnittstelle für das Laden, Vorverarbeiten und Aufteilen der Daten.

### Eigenschaften

- 60.000 Trainingsbilder und 10.000 Testbilder
- 10 Klassen (Ziffern 0-9)
- Graustufenbilder mit einer Größe von 28x28 Pixeln (standardmäßig auf 32x32 skaliert)
- Normalisierte Pixelwerte im Bereich [-1, 1]

### Verwendung

```python
from core.factory import DatasetFactory

# Datensatz-Konfiguration
dataset_config = {
    'dataset_type': 'mnist_dataset',
    'args': {
        'data_path': './data',
        'validation_split': 0.1,
        'download': True,
        'normalize': True,
        'resize': True,
        'target_size': (32, 32)
    }
}

# Datensatz erstellen
mnist_dataset = DatasetFactory.create_dataset(dataset_config)

# Daten laden
train_loader, test_loader = mnist_dataset.load_data(batch_size=64)

# Validierungsdaten laden
validation_loader = mnist_dataset.get_validation_loader(batch_size=64)

# Seed-Daten für Angriffe laden
seed_loader = mnist_dataset.get_seed_loader(seed_size=100, batch_size=32)

# Einzelne Probe abrufen
image, label = mnist_dataset.get_sample(index=0, train=True)

# Datensatzinformationen abrufen
info = mnist_dataset.get_dataset_info()
```

### Parameter

- `data_path`: Pfad zum Verzeichnis mit dem MNIST-Datensatz, Standard ist './data'
- `validation_split`: Anteil der Trainingsdaten für die Validierung, Standard ist 0.1
- `download`: Ob der Datensatz heruntergeladen werden soll, wenn er nicht gefunden wird, Standard ist True
- `normalize`: Ob die Daten normalisiert werden sollen, Standard ist True
- `resize`: Ob die Bilder skaliert werden sollen, Standard ist True
- `target_size`: Zielgröße für die Skalierung, Standard ist (32, 32)
- `device`: Gerät für die Berechnung ('cpu', 'cuda' oder spezifischer GPU-Index)

## ERENO Datensatz

Der ERENO-Datensatz ist eine Implementierung eines Datensatzes für die Erkennung von Eindringversuchen in Smart Grids. Er verwendet die verbesserte Framework-Architektur und bietet eine standardisierte Schnittstelle für das Laden, Vorverarbeiten und Aufteilen der Daten.

### Eigenschaften

- Tabellarische Daten im ARFF-Format
- Numerische und kategorische Merkmale
- Vorverarbeitung mit Standardisierung und One-Hot-Encoding
- Klassifikationsaufgabe mit mehreren Klassen

### Verwendung

```python
from core.factory import DatasetFactory

# Datensatz-Konfiguration
dataset_config = {
    'dataset_type': 'ereno_dataset',
    'args': {
        'data_path': './data/ereno',
        'train_filename': 'train.arff',
        'test_filename': 'test.arff',
        'val_split_ratio': 0.2
    }
}

# Datensatz erstellen
ereno_dataset = DatasetFactory.create_dataset(dataset_config)

# Daten laden
train_loader, test_loader = ereno_dataset.load_data(batch_size=64)

# Validierungsdaten laden
validation_loader = ereno_dataset.get_validation_loader(batch_size=64)

# Seed-Daten für Angriffe laden
seed_loader = ereno_dataset.get_seed_loader(seed_size=100, batch_size=32)

# Einzelne Probe abrufen
features, label = ereno_dataset.get_sample(index=0, train=True)

# Datensatzinformationen abrufen
info = ereno_dataset.get_dataset_info()
```

### Parameter

- `data_path`: Pfad zum Verzeichnis mit dem ERENO-Datensatz
- `train_filename`: Name der Trainings-ARFF-Datei, Standard ist 'train.arff'
- `test_filename`: Name der Test-ARFF-Datei, Standard ist 'test.arff'
- `val_split_ratio`: Anteil der Trainingsdaten für die Validierung, Standard ist 0.2

## Hinweise zur Verwendung

### Dummy-Daten für Tests

Wenn keine echten Datendateien verfügbar sind, können Dummy-Daten für Tests verwendet werden:

```python
import torch

# Dummy-Daten für MNIST
dummy_mnist_input = torch.randn(1, 1, 32, 32)
predictions, probabilities = mnist_model.predict(dummy_mnist_input)

# Dummy-Daten für ERENO
dummy_ereno_input = torch.randn(1, 41)
predictions, probabilities = ereno_model.predict(dummy_ereno_input)
```

### Ressourcenmanagement

Das Framework verfügt über ein integriertes Ressourcenmanagement, das die Geräteauswahl und Speicheroptimierung automatisch handhabt:

```python
from core.resource_manager import ResourceManager

# Ressourcenmanager mit bevorzugtem Gerät erstellen
resource_manager = ResourceManager(preferred_device='cuda')

# Gerät abrufen
device = resource_manager.get_device()

# Tensor auf das richtige Gerät verschieben
tensor = resource_manager.to_device(tensor)

# Speicher optimieren
resource_manager.optimize_memory()
```

### Fehlerbehandlung

Das Framework bietet robuste Fehlerbehandlung und Validierung:

- Fehlende Datendateien werden erkannt und gemeldet
- Ungültige Eingabeformen werden validiert und Fehler werden ausgelöst
- Leere Datensätze werden erstellt, wenn Daten nicht geladen werden können, um Abstürze zu vermeiden
