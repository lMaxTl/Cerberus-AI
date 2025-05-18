# Dokumentation der Angriffsmodule

## Übersicht

Dieses Dokument beschreibt die implementierten Model Stealing Angriffe im verbesserten Framework. Die Angriffe sind modular aufgebaut und folgen einer einheitlichen Schnittstelle, was die Erweiterbarkeit und Wiederverwendbarkeit fördert.

## Angriffstypen

Das Framework unterstützt folgende Haupttypen von Model Stealing Angriffen:

1. **Jacobian-Based Attack**: Nutzt die Jacobi-Matrix des Zielmodells, um ein Ersatzmodell zu trainieren.
2. **Tramer Line Search Attack**: Implementiert den Tramer-Algorithmus mit Liniensuche zur Modellextraktion.
3. **Papernot Attack**: Implementiert den Papernot-Angriff mit iterativer Verfeinerung und Datenerweiterung.
4. **FGSM-basierte Angriffe**: Verschiedene Varianten des Fast Gradient Sign Method Angriffs.
   - Targeted FGSM
   - Non-Targeted FGSM
   - Targeted IFGSM (Iterative FGSM)
   - Non-Targeted IFGSM
   - Targeted MIFGSM (Momentum Iterative FGSM)
5. **Saliency Map Attack**: Implementiert den Papernot Saliency Map Angriff.

## Architektur

Alle Angriffe folgen einer gemeinsamen Architektur:

- **AttackInterface**: Definiert die grundlegende Schnittstelle für alle Angriffe.
- **BaseAttack**: Implementiert gemeinsame Funktionalität für alle Angriffe.
- **Spezifische Angriffe**: Erben von BaseAttack und implementieren spezifische Angriffsmethoden.

## Verwendung

### Grundlegende Verwendung

```python
from core.factory import AttackFactory, ModelFactory
from attacks.jacobian_based_attack import JacobianBasedAttack

# Zielmodell erstellen
target_model_config = {
    'model_name': 'mnist_model',
    'args': {
        'input_shape': (1, 28, 28),
        'num_classes': 10
    }
}
target_model = ModelFactory.create_model(target_model_config)

# Angriff konfigurieren
attack_config = {
    'attack_type': 'jacobian_based_attack',
    'args': {
        'num_iterations': 10,
        'lambda_param': 0.1
    }
}

# Ersatzmodell-Parameter
substitute_model_args = {
    'input_shape': (1, 28, 28),
    'num_classes': 10
}

# Angriff erstellen und ausführen
attack = AttackFactory.create_attack(
    config=attack_config,
    target_model=target_model,
    substitute_model_class=MnistModel,
    substitute_model_args=substitute_model_args,
    initial_seed_loader=train_loader
)

# Angriff ausführen
stolen_model = attack.steal_model()

# Angriff auswerten
results = attack.evaluate_attack(test_loader)
```

### Verteilte Angriffe

Das Framework unterstützt auch verteilte Angriffe mit mehreren Clients:

```python
from distributed.distributed_attack_manager import DistributedAttackManager
from distributed.round_robin import RoundRobinCoordinator

# Verteilten Angriffsmanager erstellen
coordinator = RoundRobinCoordinator(num_clients=5)
distributed_manager = DistributedAttackManager(coordinator=coordinator)

# Angriff mit verteiltem Manager erstellen
attack = AttackFactory.create_attack(
    config=attack_config,
    target_model=target_model,
    substitute_model_class=MnistModel,
    substitute_model_args=substitute_model_args,
    initial_seed_loader=train_loader,
    distributed_attack_manager=distributed_manager
)

# Angriff ausführen
stolen_model = attack.steal_model()
```

## Detaillierte Beschreibung der Angriffe

### Jacobian-Based Attack

Der Jacobian-Based Attack nutzt die Jacobi-Matrix des Zielmodells, um ein Ersatzmodell zu trainieren. Der Angriff besteht aus folgenden Schritten:

1. Initialisierung eines Ersatzmodells
2. Abfrage des Zielmodells für eine initiale Datenmenge
3. Training des Ersatzmodells auf den abgefragten Daten
4. Berechnung der Jacobi-Matrix des Ersatzmodells
5. Erzeugung neuer Datenpunkte basierend auf der Jacobi-Matrix
6. Wiederholung der Schritte 3-5 für eine bestimmte Anzahl von Iterationen

Parameter:
- `num_iterations`: Anzahl der Iterationen
- `lambda_param`: Schrittweite für die Datenerweiterung
- `substitute_epochs`: Anzahl der Trainingsiterationen pro Runde

### Tramer Line Search Attack

Der Tramer Line Search Attack implementiert den Tramer-Algorithmus mit Liniensuche zur Modellextraktion. Der Angriff besteht aus folgenden Schritten:

1. Initialisierung eines Ersatzmodells
2. Abfrage des Zielmodells für eine initiale Datenmenge
3. Training des Ersatzmodells auf den abgefragten Daten
4. Durchführung einer Liniensuche, um neue Datenpunkte zu finden
5. Abfrage des Zielmodells für die neuen Datenpunkte
6. Wiederholung der Schritte 3-5 für eine bestimmte Anzahl von Iterationen

Parameter:
- `num_iterations`: Anzahl der Iterationen
- `num_line_search_points`: Anzahl der Punkte für die Liniensuche
- `line_search_step`: Schrittweite für die Liniensuche

### Papernot Attack

Der Papernot Attack implementiert den Papernot-Angriff mit iterativer Verfeinerung und Datenerweiterung. Der Angriff besteht aus folgenden Schritten:

1. Initialisierung eines Ersatzmodells
2. Abfrage des Zielmodells für eine initiale Datenmenge
3. Training des Ersatzmodells auf den abgefragten Daten
4. Berechnung der Jacobi-Matrix des Ersatzmodells
5. Erzeugung neuer Datenpunkte basierend auf der Jacobi-Matrix
6. Abfrage des Zielmodells für die neuen Datenpunkte
7. Wiederholung der Schritte 3-6 für eine bestimmte Anzahl von Iterationen

Parameter:
- `num_substitute_epochs`: Anzahl der Iterationen
- `jacobian_step_size`: Schrittweite für die Datenerweiterung
- `epochs_per_substitute_epoch`: Anzahl der Trainingsiterationen pro Runde

### FGSM-basierte Angriffe

Die FGSM-basierten Angriffe nutzen den Fast Gradient Sign Method Algorithmus, um Adversarial Examples zu erzeugen. Es gibt verschiedene Varianten:

#### Targeted FGSM

Erzeugt Adversarial Examples, die vom Modell als eine bestimmte Zielklasse klassifiziert werden.

Parameter:
- `epsilon`: Maximale Perturbation
- `data_range`: Gültiger Wertebereich für die Daten

#### Non-Targeted FGSM

Erzeugt Adversarial Examples, die vom Modell falsch klassifiziert werden.

Parameter:
- `epsilon`: Maximale Perturbation
- `data_range`: Gültiger Wertebereich für die Daten

#### Targeted IFGSM (Iterative FGSM)

Eine iterative Variante des Targeted FGSM.

Parameter:
- `epsilon`: Maximale Perturbation
- `alpha`: Schrittweite pro Iteration
- `num_iter`: Anzahl der Iterationen
- `data_range`: Gültiger Wertebereich für die Daten

#### Non-Targeted IFGSM

Eine iterative Variante des Non-Targeted FGSM.

Parameter:
- `epsilon`: Maximale Perturbation
- `alpha`: Schrittweite pro Iteration
- `num_iter`: Anzahl der Iterationen
- `data_range`: Gültiger Wertebereich für die Daten

#### Targeted MIFGSM (Momentum Iterative FGSM)

Eine Variante des Targeted IFGSM mit Momentum.

Parameter:
- `epsilon`: Maximale Perturbation
- `alpha`: Schrittweite pro Iteration
- `steps`: Anzahl der Iterationen
- `decay`: Momentum-Faktor
- `data_range`: Gültiger Wertebereich für die Daten

### Saliency Map Attack

Der Saliency Map Attack implementiert den Papernot Saliency Map Angriff, der eine Saliency Map verwendet, um die wichtigsten Features für die Klassifikation zu identifizieren und zu manipulieren.

Parameter:
- `theta`: Perturbationswert pro Feature
- `max_features`: Maximale Anzahl zu verändernder Features
- `max_iter`: Maximale Anzahl von Iterationen
- `increase`: Ob Feature-Werte erhöht oder verringert werden sollen
- `data_range`: Gültiger Wertebereich für die Daten

## Erweiterbarkeit

Das Framework ist so konzipiert, dass es einfach um neue Angriffe erweitert werden kann. Um einen neuen Angriff hinzuzufügen:

1. Erstellen Sie eine neue Klasse, die von `BaseAttack` erbt
2. Implementieren Sie die Methode `_perform_attack`
3. Registrieren Sie den Angriff im Registry

Beispiel:

```python
from attacks.base_attack import BaseAttack
from core.registry import attack_registry

@attack_registry.register("my_new_attack")
class MyNewAttack(BaseAttack):
    def __init__(self, target_model, substitute_model_class, substitute_model_args, **kwargs):
        super().__init__(
            target_model=target_model,
            attack_name="MyNewAttack",
            substitute_model_class=substitute_model_class,
            substitute_model_args=substitute_model_args,
            **kwargs
        )
        
        # Angriffsspezifische Initialisierung
        
    def _perform_attack(self):
        # Implementierung des Angriffs
        pass
```

## Validierung und Tests

Das Framework enthält umfangreiche Validierungs- und Testfunktionalitäten:

- `AttackValidator`: Validiert die korrekte Registrierung und Instanziierung von Angriffen
- `validate_attacks.py`: Skript zur Validierung aller registrierten Angriffe
- `integration_test.py`: Führt einen vollständigen Integrationstest des Frameworks durch

## Ressourcenmanagement

Das Framework enthält einen `ResourceManager`, der die Ressourcennutzung optimiert:

- Automatische Geräteauswahl (CPU/GPU)
- Speicheroptimierung
- Ressourcenverfolgung

## Fazit

Die implementierten Model Stealing Angriffe bieten eine solide Grundlage für die Forschung an Modelldiebstahl und Verteidigungsmechanismen. Das modulare Design ermöglicht einfache Erweiterbarkeit und Wiederverwendbarkeit, während die umfangreichen Validierungs- und Testfunktionalitäten die Zuverlässigkeit sicherstellen.
