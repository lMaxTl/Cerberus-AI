import os
import logging
import torch
import numpy as np
import pandas as pd
import arff  # liac-arff
from torch.utils.data import DataLoader, TensorDataset, random_split, Dataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Dict, Tuple, Any, Optional, List
logger = logging.getLogger(__name__)

class ERENODatasetGAN(Dataset):
    """
    ERENO IEC 61850 IDS dataset tailored for GAN training.
    Handles loading, preprocessing (scaling for numeric, index-encoding for categorical),
    and splitting, providing data suitable for models with internal embedding layers.
    """
    
    def __init__(
        self,
        data_path: str,
        train_filename: str = 'train.arff',
        test_filename: str = 'test.arff', 
        val_split_ratio: float = 0.2,
        random_seed: int = 42,
    ):
        """
        Initialize the ERENO dataset for GANs.
        
        Args:
            data_path: Path to the directory containing the ARFF files.
            train_filename: Name of the training ARFF file.
            test_filename: Name of the testing ARFF file.
            val_split_ratio: Fraction of the training data to use for validation.
            random_seed: Seed for reproducible splits.
        """        
        self.data_path = data_path
        self.train_filepath = os.path.join(data_path, train_filename)
        self.test_filepath = os.path.join(data_path, test_filename)
        self.val_split_ratio = val_split_ratio
        self.random_seed = random_seed
        
        self._train_data_tensors: Optional[Tuple[torch.Tensor, ...]] = None
        self._val_data_tensors: Optional[Tuple[torch.Tensor, ...]] = None
        self._test_data_tensors: Optional[Tuple[torch.Tensor, ...]] = None
        
        self._feature_names_original: Optional[List[str]] = None
        self._numeric_feature_names: Optional[List[str]] = None
        self._categorical_feature_names_original: Optional[List[str]] = None
        self._target_name: Optional[str] = None
        
        self._numeric_scaler: Optional[StandardScaler] = None
        self._categorical_label_encoders: Optional[Dict[str, LabelEncoder]] = None
        self._target_label_encoder: Optional[LabelEncoder] = None
        
        self._num_numerical_features: Optional[int] = None
        self._num_categorical_features_original: Optional[int] = None
        self._categorical_feature_original_cardinalities: Optional[Dict[str, int]] = None # Key: col_name
        
        self._num_classes: Optional[int] = None
        self._class_labels_original: Optional[List[str]] = None

        self._is_prepared = False
        self._prepare_datasets_for_gan() 


    def _load_arff_to_df(self, filepath: str) -> pd.DataFrame:
        """
        Loads an ARFF file into a pandas DataFrame with basic type inference and imputation.
        (Identisch zur Version in deiner ursprünglichen Klasse, ggf. anpassen)
        """
        try:
            with open(filepath, 'r') as f:
                arff_data = arff.load(f)
            
            attributes = arff_data['attributes']
            data = arff_data['data']
            col_names = [attr[0] for attr in attributes]
            df = pd.DataFrame(data, columns=col_names)

            for col, (attr_name, attr_type) in zip(df.columns, attributes):
                if isinstance(attr_type, str) and attr_type.lower() == 'numeric':
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                elif isinstance(attr_type, list):
                    df[col] = df[col].astype(str)
            
            if df.isnull().values.any():
                logger.warning(f"Missing values detected in {filepath}. Applying imputation.")
                for col in df.columns:
                    if df[col].isnull().any():
                        if pd.api.types.is_numeric_dtype(df[col]):
                            median_val = df[col].median()
                            df[col].fillna(median_val, inplace=True)
                        else:
                            mode_val = df[col].mode()[0]
                            df[col].fillna(mode_val, inplace=True)
            return df
        except FileNotFoundError:
            logger.error(f"ARFF file not found at {filepath}")
            raise
        except Exception as e:
            logger.error(f"Error loading or parsing ARFF file {filepath}: {e}")
            raise

    def _prepare_datasets_for_gan(self):
        """
        Loads, preprocesses, and splits the ERENO dataset for GAN training.
        - Numeric features are scaled.
        - Original categorical features are index-encoded (LabelEncoder per column).
        - Target labels are index-encoded.
        TensorDatasets are created containing: (scaled_numeric_data, indexed_categorical_data, indexed_labels)
        """
        if self._is_prepared:
            return

        logger.info("Loading ERENO dataset for GAN...")
        df_train_full = self._load_arff_to_df(self.train_filepath)
        df_test = self._load_arff_to_df(self.test_filepath)
        
        if df_train_full.empty or df_test.empty:
            logger.error("Failed to load training or testing data for GAN. Aborting.")
            return # Or raise error
        
        self._target_name = df_train_full.columns[-1]
        
        X_train_full_df = df_train_full.drop(columns=[self._target_name])
        y_train_full_str = df_train_full[self._target_name]
        X_test_df = df_test.drop(columns=[self._target_name])
        y_test_str = df_test[self._target_name]
        
        self._feature_names_original = X_train_full_df.columns.tolist()
        self._numeric_feature_names = X_train_full_df.select_dtypes(include=np.number).columns.tolist()
        self._categorical_feature_names_original = X_train_full_df.select_dtypes(exclude=np.number).columns.tolist()
        
        self._num_numerical_features = len(self._numeric_feature_names)
        self._num_categorical_features_original = len(self._categorical_feature_names_original)

        # 1. Process Numeric Features (Scaling) - bleibt gleich
        self._numeric_scaler = StandardScaler()
        X_train_numeric_scaled = self._numeric_scaler.fit_transform(X_train_full_df[self._numeric_feature_names])
        X_test_numeric_scaled = self._numeric_scaler.transform(X_test_df[self._numeric_feature_names])
        logger.info("Numeric features scaled.")

        # 2. Process Original Categorical Features (Index-Encoding per column)
        self._categorical_label_encoders = {}
        self._categorical_feature_original_cardinalities = {}
        
        X_train_cat_indexed_list = []
        X_test_cat_indexed_list = []

        for cat_col in self._categorical_feature_names_original:
            le = LabelEncoder()
            # NEU: Fitte den Encoder auf der Vereinigung der Werte aus Training und Test
            combined_column_data = pd.concat([
                X_train_full_df[cat_col].astype(str), 
                X_test_df[cat_col].astype(str)
            ]).unique() # .unique() stellt sicher, dass jeder Wert nur einmal vorkommt
            le.fit(combined_column_data) # Fitte auf allen bekannten einzigartigen Werten

            # Transformiere Trainings- und Testdaten separat
            train_col_indexed = le.transform(X_train_full_df[cat_col].astype(str))
            test_col_indexed = le.transform(X_test_df[cat_col].astype(str))
            
            X_train_cat_indexed_list.append(train_col_indexed.reshape(-1, 1))
            X_test_cat_indexed_list.append(test_col_indexed.reshape(-1, 1))
            
            self._categorical_label_encoders[cat_col] = le
            self._categorical_feature_original_cardinalities[cat_col] = len(le.classes_)
        
        if X_train_cat_indexed_list:
            X_train_cat_indexed = np.concatenate(X_train_cat_indexed_list, axis=1)
            X_test_cat_indexed = np.concatenate(X_test_cat_indexed_list, axis=1)
        else:
            X_train_cat_indexed = np.empty((len(X_train_full_df), 0), dtype=np.int64)
            X_test_cat_indexed = np.empty((len(X_test_df), 0), dtype=np.int64)
        logger.info("Original categorical features index-encoded.")

        # 3. Process Target Labels (Index-Encoding)
        self._target_label_encoder = LabelEncoder()
        # NEU: Fitte den Target-Encoder auf der Vereinigung der Labels aus Training und Test
        combined_target_labels = pd.concat([y_train_full_str, y_test_str]).unique()
        self._target_label_encoder.fit(combined_target_labels)
        
        # Transformiere Trainings- und Testlabels separat
        y_train_full_indexed = self._target_label_encoder.transform(y_train_full_str)
        y_test_indexed = self._target_label_encoder.transform(y_test_str)
        
        self._class_labels_original = list(self._target_label_encoder.classes_)
        self._num_classes = len(self._class_labels_original)
        logger.info(f"Target labels encoded. Found {self._num_classes} classes.")

        # Convert to Tensors
        X_train_numeric_tensor = torch.tensor(X_train_numeric_scaled, dtype=torch.float32)
        X_train_cat_indexed_tensor = torch.tensor(X_train_cat_indexed, dtype=torch.long)
        y_train_full_indexed_tensor = torch.tensor(y_train_full_indexed, dtype=torch.long)

        X_test_numeric_tensor = torch.tensor(X_test_numeric_scaled, dtype=torch.float32)
        X_test_cat_indexed_tensor = torch.tensor(X_test_cat_indexed, dtype=torch.long)
        y_test_indexed_tensor = torch.tensor(y_test_indexed, dtype=torch.long)

        # Split training data into training and validation sets
        num_train_samples = len(X_train_numeric_tensor)
        if self.val_split_ratio > 0 and self.val_split_ratio < 1:
            val_size = int(self.val_split_ratio * num_train_samples)
            train_size = num_train_samples - val_size
            
            temp_full_train_dataset = TensorDataset(X_train_numeric_tensor, X_train_cat_indexed_tensor, y_train_full_indexed_tensor)
            
            train_subset, val_subset = random_split(
                temp_full_train_dataset, [train_size, val_size],
                generator=torch.Generator().manual_seed(self.random_seed)
            )
            self._train_data_tensors = tuple(train_subset.dataset.tensors[i][train_subset.indices] for i in range(len(train_subset.dataset.tensors)))
            self._val_data_tensors = tuple(val_subset.dataset.tensors[i][val_subset.indices] for i in range(len(val_subset.dataset.tensors)))
            logger.info(f"Train/validation split complete: {len(self._train_data_tensors[0])} train, {len(self._val_data_tensors[0])} validation samples.")
        else:
            self._train_data_tensors = (X_train_numeric_tensor, X_train_cat_indexed_tensor, y_train_full_indexed_tensor)

            self._val_data_tensors = (
                torch.empty((0, self._num_numerical_features), dtype=torch.float32),
                torch.empty((0, self._num_categorical_features_original), dtype=torch.long),
                torch.empty((0,), dtype=torch.long)
            )
            logger.info("Using full training set for training, no validation split.")

        self._test_data_tensors = (X_test_numeric_tensor, X_test_cat_indexed_tensor, y_test_indexed_tensor)
        
        self._is_prepared = True
        logger.info("GAN Datasets prepared.")

    def get_data_loaders(self, batch_size: int = 64, shuffle_train: bool = True, pin_memory: bool = True) \
            -> Tuple[DataLoader, Optional[DataLoader], DataLoader]:
        """
        Creates and returns DataLoaders for train, validation (optional), and test sets.
        Each batch will yield: (numeric_features, categorical_feature_indices, label_indices)
        
        Args:
            batch_size: Batch size for the DataLoaders.
            shuffle_train: Whether to shuffle the training data.
            pin_memory: Whether to use pin_memory for DataLoaders.
            
        Returns:
            Tuple of (train_loader, validation_loader, test_loader).
            validation_loader can be None if val_split_ratio was 0.
        """
        if not self._is_prepared:
            self._prepare_datasets_for_gan()
        
        train_dataset = TensorDataset(*self._train_data_tensors)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle_train, pin_memory=pin_memory)
        
        val_loader = None
        if len(self._val_data_tensors[0]) > 0: 
            val_dataset = TensorDataset(*self._val_data_tensors)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin_memory)
            
        test_dataset = TensorDataset(*self._test_data_tensors)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin_memory)
        
        return train_loader, val_loader, test_loader

    @property
    def num_numerical_features(self) -> Optional[int]:
        return self._num_numerical_features
    
    @property
    def num_categorical_features_original(self) -> Optional[int]:
        return self._num_categorical_features_original
        
    @property
    def categorical_feature_original_cardinalities_list(self) -> Optional[List[int]]:
        """Returns a list of cardinalities for original categorical features, in their defined order."""
        if self._categorical_feature_original_cardinalities and self._categorical_feature_names_original:
            return [self._categorical_feature_original_cardinalities[col_name] 
                    for col_name in self._categorical_feature_names_original]
        return None
        
    @property
    def num_classes(self) -> Optional[int]:
        return self._num_classes

    @property
    def class_labels_original_list(self) -> Optional[List[str]]:
        return self._class_labels_original

    @property
    def numeric_feature_names_list(self) -> Optional[List[str]]:
        return self._numeric_feature_names

    @property
    def categorical_feature_names_original_list(self) -> Optional[List[str]]:
        return self._categorical_feature_names_original