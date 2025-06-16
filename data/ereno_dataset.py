"""
ERENO dataset implementation for the improved framework.

This module provides an implementation of the ERENO dataset using the improved framework's
dataset interface.
"""

import os
import logging
import torch
import numpy as np
import pandas as pd
import arff  # liac-arff
from torch.utils.data import DataLoader, TensorDataset, random_split, Dataset
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from typing import Dict, Tuple, Any, Optional, List

from data.base_dataset import BaseDataset
from core.registry import dataset_registry

logger = logging.getLogger(__name__)

@dataset_registry.register('ereno_dataset')
class ERENODataset(BaseDataset):
    """
    Implementation of the ERENO IEC 61850 IDS dataset using the improved framework's dataset interface.
    Handles loading, preprocessing (scaling, one-hot encoding), and splitting.
    """
    
    def __init__(
        self,
        data_path: str,
        train_filename: str = 'train.arff',
        test_filename: str = 'test.arff',
        val_split_ratio: float = 0.2,
        **kwargs
    ):
        """
        Initialize the ERENO dataset.
        
        Args:
            data_path: Path to the directory containing the ARFF files
            train_filename: Name of the training ARFF file
            test_filename: Name of the testing ARFF file
            val_split_ratio: Fraction of the training data to use for validation
            **kwargs: Additional keyword arguments
        """        
        self.data_path = data_path
        self.train_filepath = os.path.join(data_path, train_filename)
        self.test_filepath = os.path.join(data_path, test_filename)
        self.val_split_ratio = val_split_ratio
        
        self._train_dataset: Optional[TensorDataset] = None
        self._validation_dataset: Optional[TensorDataset] = None
        self._test_dataset: Optional[TensorDataset] = None
        
        self._feature_names: Optional[List[str]] = None
        self._numeric_features: Optional[List[str]] = None
        self._categorical_features: Optional[List[str]] = None
        self._target_name: Optional[str] = None
        self._preprocessor: Optional[ColumnTransformer] = None
        self._label_encoder: Optional[LabelEncoder] = None
        self._num_features: Optional[int] = None
        self._num_classes: Optional[int] = None
        self._class_labels: Optional[List[str]] = None
        self._processed_feature_names: Optional[List[str]] = None
        
        super().__init__(data_path=data_path, validation_split=val_split_ratio, **kwargs)

    
    def _load_arff(self, filepath: str) -> pd.DataFrame:
        """
        Load an ARFF file into a pandas DataFrame.
        
        Args:
            filepath: Path to the ARFF file
            
        Returns:
            DataFrame containing the data
            
        Raises:
            FileNotFoundError: If the file does not exist
            Exception: If there is an error loading or parsing the file
        """
        try:
            with open(filepath, 'r') as f:
                arff_data = arff.load(f)
            
            attributes = arff_data['attributes']
            data = arff_data['data']
            col_names = [attr[0] for attr in attributes]
            
            df = pd.DataFrame(data, columns=col_names)
            
            # Infer types based on ARFF attributes (handle numeric and nominal/string)
            for col, (attr_name, attr_type) in zip(df.columns, attributes):
                if isinstance(attr_type, str) and attr_type.lower() == 'numeric':
                    # Attempt conversion, handle potential '?' or other non-numeric markers
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                elif isinstance(attr_type, list):  # Nominal attributes
                    # Ensure string type, handle potential missing markers
                    df[col] = df[col].astype(str)
            
            # Check for missing values introduced by 'coerce' or present in ARFF as '?'
            if df.isnull().values.any():
                logger.warning(f"Missing values detected in {filepath}. Applying imputation.")
                # Basic imputation: fill numeric with median, categorical with mode
                for col in df.columns:
                    if df[col].isnull().any():
                        if pd.api.types.is_numeric_dtype(df[col]):
                            median_val = df[col].median()
                            df[col].fillna(median_val, inplace=True)
                            logger.info(f"Imputed missing numeric values in '{col}' with median ({median_val}).")
                        else:  # Assume categorical/object
                            mode_val = df[col].mode()[0]
                            df[col].fillna(mode_val, inplace=True)
                            logger.info(f"Imputed missing categorical values in '{col}' with mode ('{mode_val}').")
            
            return df
        
        except FileNotFoundError:
            logger.error(f"ARFF file not found at {filepath}")
            raise
        except Exception as e:
            logger.error(f"Error loading or parsing ARFF file {filepath}: {e}")
            raise
    
    def _prepare_datasets(self):
        """
        Load, preprocess, and split the ERENO dataset.
        """
        logger.info("Loading ERENO dataset...")
        df_train_full = self._load_arff(self.train_filepath)
        df_test = self._load_arff(self.test_filepath)
        
        if df_train_full.empty or df_test.empty:
            logger.error("Failed to load training or testing data. Aborting.")
            return
        
        logger.info(f"Loaded {len(df_train_full)} training samples and {len(df_test)} test samples.")
        
        # Identify target column (usually the last one in ARFF)
        self._target_name = df_train_full.columns[-1]
        logger.info(f"Identified target column: '{self._target_name}'")
        
        # Separate features (X) and target (y)
        X_train_full = df_train_full.drop(columns=[self._target_name])
        y_train_full_str = df_train_full[self._target_name]
        X_test = df_test.drop(columns=[self._target_name])
        y_test_str = df_test[self._target_name]
        
        self._feature_names = X_train_full.columns.tolist()
        
        # Identify numeric and categorical features
        self._numeric_features = X_train_full.select_dtypes(include=np.number).columns.tolist()
        self._categorical_features = X_train_full.select_dtypes(exclude=np.number).columns.tolist()
        
        logger.info(f"Numeric features ({len(self._numeric_features)}): {self._numeric_features}")
        logger.info(f"Categorical features ({len(self._categorical_features)}): {self._categorical_features}")
        
        # Create preprocessing pipelines
        numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
        
        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Create a column transformer
        self._preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self._numeric_features),
                ('cat', categorical_transformer, self._categorical_features)
            ],
            remainder='passthrough'  # Keep other columns if any
        )
        
        # Fit preprocessor on the full training data and transform
        logger.info("Fitting preprocessor on training data...")
        X_train_full_processed = self._preprocessor.fit_transform(X_train_full)
        logger.info("Transforming training and test data...")
        X_test_processed = self._preprocessor.transform(X_test)
        
        # Get feature names after one-hot encoding
        try:
            ohe_feature_names = self._preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(self._categorical_features)
            self._processed_feature_names = self._numeric_features + list(ohe_feature_names)
            self._num_features = X_train_full_processed.shape[1]
            logger.info(f"Data preprocessing complete. Number of features after encoding: {self._num_features}")
        except Exception as e:
            logger.warning(f"Could not get feature names after OHE: {e}. Using count.")
            self._processed_feature_names = None  # Fallback
            self._num_features = X_train_full_processed.shape[1]
        
        # Encode labels
        self._label_encoder = LabelEncoder()
        logger.info("Fitting label encoder on training labels...")
        y_train_full_encoded = self._label_encoder.fit_transform(y_train_full_str)
        logger.info("Transforming test labels...")
        y_test_encoded = self._label_encoder.transform(y_test_str)  # Use the same encoder
        
        self._class_labels = list(self._label_encoder.classes_)
        self._num_classes = len(self._class_labels)
        logger.info(f"Labels encoded. Found {self._num_classes} classes: {self._class_labels}")
        logger.info(f"Class mapping: {dict(zip(self._class_labels, range(self._num_classes)))}")
        
        # Split training data into training and validation sets
        train_size = int((1.0 - self.val_split_ratio) * len(X_train_full_processed))
        val_size = len(X_train_full_processed) - train_size
        
        if train_size <= 0 or val_size <= 0:
            logger.warning("Dataset too small for validation split or invalid ratio. Using full training set for training.")
            X_train_processed = X_train_full_processed
            y_train_encoded = y_train_full_encoded
            # Create empty validation set
            X_val_processed = np.empty((0, self._num_features), dtype=X_train_processed.dtype)
            y_val_encoded = np.empty((0,), dtype=y_train_encoded.dtype)
        else:
            logger.info(f"Splitting training data into {train_size} training and {val_size} validation samples...")
            # Create temporary TensorDataset for splitting
            full_train_tensor_dataset = TensorDataset(
                torch.tensor(X_train_full_processed, dtype=torch.float32),
                torch.tensor(y_train_full_encoded, dtype=torch.long)
            )
            train_subset, val_subset = random_split(
                full_train_tensor_dataset, [train_size, val_size],
                generator=torch.Generator().manual_seed(42)  # For reproducibility
            )
            # Extract tensors back for storage
            self._train_dataset = TensorDataset(*[train_subset.dataset.tensors[i][train_subset.indices] for i in range(len(train_subset.dataset.tensors))])
            self._validation_dataset = TensorDataset(*[val_subset.dataset.tensors[i][val_subset.indices] for i in range(len(val_subset.dataset.tensors))])
            logger.info("Train/validation split complete.")
        
        # Create final TensorDatasets if not already created
        if self._train_dataset is None:  # Case where validation split failed
            self._train_dataset = TensorDataset(
                torch.tensor(X_train_processed, dtype=torch.float32),
                torch.tensor(y_train_encoded, dtype=torch.long)
            )
        if self._validation_dataset is None:
            self._validation_dataset = TensorDataset(
                torch.tensor(X_val_processed, dtype=torch.float32),
                torch.tensor(y_val_encoded, dtype=torch.long)
            )
        
        self._test_dataset = TensorDataset(
            torch.tensor(X_test_processed, dtype=torch.float32),
            torch.tensor(y_test_encoded, dtype=torch.long)
        )
        
        logger.info(f"Datasets created: {len(self._train_dataset)} train, {len(self._validation_dataset)} validation, {len(self._test_dataset)} test samples.")
    
    def load_data(self, batch_size: int = 64) -> Tuple[DataLoader, DataLoader]:
        """
        Create and return the train and test DataLoader for the ERENO dataset.
        
        Args:
            batch_size: Batch size for the DataLoaders
            
        Returns:
            Tuple of (train_loader, test_loader)
        """
        if self._train_dataset is None or self._test_dataset is None:
            raise RuntimeError("Failed to load datasets.")
        
        train_loader = DataLoader(
            self._train_dataset,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True
        )
        
        test_loader = DataLoader(
            self._test_dataset,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=True
        )
        
        return train_loader, test_loader
    
    def get_validation_loader(self, batch_size: int = 64) -> DataLoader:
        """
        Create and return a DataLoader for the validation dataset.
        
        Args:
            batch_size: Batch size for the DataLoader
            
        Returns:
            DataLoader for the validation set
        """
        if self._validation_dataset is None:
            logger.warning("Validation dataset not loaded yet. Attempting to load...")
            self._load_and_preprocess_data()
            if self._validation_dataset is None:
                raise RuntimeError("Failed to load validation dataset.")
        
        if len(self._validation_dataset) == 0:
            logger.warning("Validation dataset is empty. Returning DataLoader with no data.")
        
        validation_loader = DataLoader(
            self._validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=True
        )
        
        return validation_loader
    
    # Additional helper properties
    @property
    def num_features(self) -> Optional[int]:
        """
        Return the number of features after preprocessing.
        
        Returns:
            Number of features
        """
        return self._num_features
    
    @property
    def num_classes(self) -> Optional[int]:
        """
        Return the number of target classes.
        
        Returns:
            Number of classes
        """
        return self._num_classes
    
    @property
    def class_labels(self) -> Optional[List[str]]:
        """
        Return the original string labels of the classes.
        
        Returns:
            List of class labels
        """
        return self._class_labels
    
    @property
    def feature_names(self) -> Optional[List[str]]:
        """
        Return the original feature names before preprocessing.
        
        Returns:
            List of feature names
        """
        return self._feature_names
    
    @property
    def processed_feature_names(self) -> Optional[List[str]]:
        """
        Return the feature names after preprocessing (including OHE).
        
        Returns:
            List of processed feature names
        """
        return self._processed_feature_names
    
    def get_seed_loader(self, seed_size: int, batch_size: int) -> DataLoader:
        """
        Create a DataLoader with a class-balanced, unlabeled subset of the processed training dataset.
        
        Args:
            seed_size: Desired approximate number of samples in the seed dataset
            batch_size: Batch size for the returned DataLoader
            
        Returns:
            DataLoader containing the seed data (features only, dummy labels)
        """
        if self.train_dataset is None or not hasattr(self.train_dataset, 'tensors'):
            raise RuntimeError("Training dataset not available or not a TensorDataset.")
        if self.num_classes is None or self.num_classes <= 0:
            raise RuntimeError("Number of classes not determined.")
        
        train_features = self.train_dataset.tensors[0]
        train_labels = self.train_dataset.tensors[1]
        
        num_classes = self.num_classes
        samples_per_class = seed_size // num_classes
        actual_seed_size = samples_per_class * num_classes
        
        if samples_per_class == 0:
            raise ValueError(f"Seed size ({seed_size}) is too small for {num_classes} classes.")
        
        if actual_seed_size != seed_size:
            logger.warning(f"Adjusted seed size to {actual_seed_size} ({samples_per_class} per class).")
        
        selected_indices = []
        for i in range(num_classes):
            # Find indices for the current class within the _train_dataset
            class_indices = torch.where(train_labels == i)[0]
            
            if len(class_indices) < samples_per_class:
                raise ValueError(f"Not enough samples in the training subset for class {i}. "
                               f"Found {len(class_indices)}, need {samples_per_class}.")
            
            # Randomly choose samples_per_class indices
            chosen_indices_idx = torch.randperm(len(class_indices))[:samples_per_class]
            selected_indices.extend(class_indices[chosen_indices_idx].tolist())
        
        # Shuffle the selected indices
        np.random.shuffle(selected_indices)
        
        # Extract only the data (X) using the selected indices
        seed_data_x = train_features[selected_indices]
        
        # Create dummy labels
        seed_data_y = torch.zeros(actual_seed_size, dtype=torch.long)  # Dummy labels
        seed_dataset = TensorDataset(seed_data_x, seed_data_y)
        
        seed_loader = DataLoader(
            seed_dataset,
            batch_size=batch_size,
            shuffle=False,  # Already shuffled
            pin_memory=True
        )
        
        logger.info(f"Created class-balanced seed loader with {len(seed_dataset)} samples.")
        
        return seed_loader
    
    def get_dataset_info(self):
        """
        Return information about the dataset.
        
        Returns:
            Dictionary with dataset information
        """
        return {
            'name': 'ERENO',
            'type': 'tabular',
            'classes': self.num_classes,
            'input_features': self.num_features,
            'train_samples': len(self._train_dataset) if self._train_dataset else 0,
            'test_samples': len(self._test_dataset) if self._test_dataset else 0,
            'validation_samples': len(self._validation_dataset) if self._validation_dataset else 0,
            'feature_names': self.feature_names,
            'class_labels': self.class_labels
        }
    
    def get_feature_metadata(self, num_total_features: int = 103) -> Dict[str, Any]:
        """
        Generates feature metadata for the ERENO dataset based on its ARFF structure
        and assuming a total of 'num_total_features' after One-Hot Encoding.

        Returns:
            A dictionary containing 'types', 'ohe_groups', and 'editable_mask'.
        """
        num_numeric = 58
        num_total_features = 103

        feature_types = [""] * num_total_features
        editable_mask_list = [False] * num_total_features 

        _numeric_original_names_for_reference = [
            'Time', 
            'isbA', 
            'isbB', 
            'isbC', 
            'ismA', 
            'ismB', 
            'ismC', 
            'vsbA', 
            'vsbB', 
            'vsbC', 
            'vsmA', 
            'vsmB', 
            'vsmC',
            'isbARmsValue', 'isbBRmsValue', 'isbCRmsValue', 'ismARmsValue', 'ismBRmsValue', 'ismCRmsValue',
            'vsbARmsValue', 'vsbBRmsValue', 'vsbCRmsValue', 'vsmARmsValue', 'vsmBRmsValue', 'vsmCRmsValue',
            'isbATrapAreaSum', 'isbBTrapAreaSum', 'isbCTrapAreaSum', 'ismATrapAreaSum', 'ismBTrapAreaSum', 'ismCTrapAreaSum',
            'vsbATrapAreaSum', 'vsbBTrapAreaSum', 'vsbCTrapAreaSum', 'vsmATrapAreaSum', 'vsmBTrapAreaSum', 'vsmCTrapAreaSum',
            't', 'GooseTimestamp', 'SqNum', 'StNum', 'cbStatus', 'frameLen', 'gooseTimeAllowedtoLive', 'gooseLen',
            'confRev', 'numDatSetEntries', 'APDUSize', 'stDiff', 'sqDiff', 'gooseLengthDiff', 'cbStatusDiff',
            'apduSizeDiff', 'frameLengthDiff', 'timestampDiff', 'tDiff', 'timeFromLastChange', 'delay',
            'ethDst_01:a0:f4:08:2f:77', 'ethDst_FF:FF:FF:FF:FF:11', 'ethDst_FF:FF:FF:FF:FF:22', 'ethDst_FF:FF:FF:FF:FF:33',
            'ethDst_FF:FF:FF:FF:FF:44', 'ethDst_FF:FF:FF:FF:FF:55', 'ethDst_FF:FF:FF:FF:FF:77', 'ethDst_FF:FF:FF:FF:FF:AA',
            'ethDst_FF:FF:FF:FF:FF:AB', 'ethDst_FF:FF:FF:FF:FF:BB', 'ethDst_FF:FF:FF:FF:FF:CC', 'ethDst_FF:FF:FF:FF:FF:DD',
            'ethDst_FF:FF:FF:FF:FF:EE', 'ethDst_FF:FF:FF:FF:FF:FF', 'ethSrc_00:a0:f4:08:2f:77', 'ethSrc_FF:FF:FF:FF:FF:11',
            'ethSrc_FF:FF:FF:FF:FF:33', 'ethSrc_FF:FF:FF:FF:FF:44', 'ethSrc_FF:FF:FF:FF:FF:55', 'ethSrc_FF:FF:FF:FF:FF:66',
            'ethSrc_FF:FF:FF:FF:FF:77', 'ethSrc_FF:FF:FF:FF:FF:AA', 'ethSrc_FF:FF:FF:FF:FF:AB', 'ethSrc_FF:FF:FF:FF:FF:BB',
            'ethSrc_FF:FF:FF:FF:FF:CC', 'ethSrc_FF:FF:FF:FF:FF:DD', 'ethSrc_FF:FF:FF:FF:FF:FF', 'ethType_0x000077b7',
            'ethType_0x000088b8', 'gooseAppid_0x00003001', 'gooseAppid_0x00003002', 'TPID_0x7101', 'TPID_0x8100',
            'gocbRef_LD/LLN0$IntLockB', 'gocbRef_LD/LLN0$GO$gcbA', 'datSet_LD/LLN0$IntLockA', 'datSet_AA1C1Q01A1LD0/LLN0$InterlockingC',
            'goID_InterlockingA', 'goID_InterlockingF', 'test_FALSE', 'test_TRUE', 'ndsCom_FALSE', 'ndsCom_TRUE',
            'protocol_GOOSE', 'protocol_SV'
        ]

        non_editable_indices_numeric = [
            0, # Time
            37, # t
            38, # GooseTimestamp
            48, # stDiff
            49, # sqDiff
            50, # gooseLengthDiff
            51, # cbStatusDiff
            52, # apduSizeDiff
            53, # frameLengthDiff
            54, # timestampDiff
            55, # tDiff
            56, # timeFromLastChange
            57, # delay
            39, # SqNum
            40, # StNum
            45, # confRev
        ]
        integer_like_indices_numeric = [
            39, # SqNum
            40, # StNum
            41, # cbStatus
            45, # confRev
            46, # numDatSetEntries
            42, # frameLen
            43, # gooseTimeAllowedtoLive
            44, # gooseLen
            47, # APDUSize
        ]
        positive_integer_like_indices_numeric = [
            42, # frameLen
            43, # gooseTimeAllowedtoLive
            44, # gooseLen
            47, # APDUSize
            46, # numDatSetEntries
        ]

        for i in range(num_numeric):
            if i in positive_integer_like_indices_numeric:
                feature_types[i] = 'positive_integer'
            elif i in integer_like_indices_numeric:
                feature_types[i] = 'integer'
            else:
                feature_types[i] = 'continuous'
            
            editable_mask_list[i] = not (i in non_editable_indices_numeric)



        ohe_groups = [
            list(range(58, 58 + 14)),  # ethDst
            list(range(72, 72 + 13)),  # ethSrc
            list(range(85, 85 + 2)),   # ethType
            list(range(87, 87 + 2)),   # gooseAppid
            list(range(89, 89 + 2)),   # TPID
            list(range(91, 91 + 2)),   # gocbRef
            list(range(93, 93 + 2)),   # datSet 
            list(range(95, 95 + 2)),   # goID
            list(range(97, 97 + 2)),   # test
            list(range(99, 99 + 2)),   # ndsCom
            list(range(101, 101 + 2))  # protocol
        ]

        
        ohe_group_prefixes_for_type = [ 
            ("ethDst", 14), ("ethSrc", 13), ("ethType", 2), ("gooseAppid", 2),
            ("TPID", 2), ("gocbRef", 2), ("datSet", 2), ("goID", 2),
            ("test", 2), ("ndsCom", 2), ("protocol", 2)
        ]

        current_idx = num_numeric
        for prefix, num_cols in ohe_group_prefixes_for_type:
            for _ in range(num_cols):
                if prefix in ["test", "ndsCom"]:
                    feature_types[current_idx] = f'binary_ohe_member_{prefix}'
                else:
                    feature_types[current_idx] = f'ohe_member_{prefix}'
                editable_mask_list[current_idx] = True
                current_idx += 1

        return {
            "types": feature_types,
            "ohe_groups": ohe_groups,
            "editable_mask": torch.tensor(editable_mask_list, dtype=torch.bool),
            "processed_feature_names": self._processed_feature_names,
            "dataset_name_for_specific_corrections": "ERENO",
        }
    
    def is_tabular(self) -> bool:
        """
        Check if the dataset is tabular.
        
        Returns:
            True, since ERENO dataset is tabular.
        """
        return True
