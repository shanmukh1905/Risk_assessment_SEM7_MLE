"""
Data preprocessing module for backorder prediction
Handles all data cleaning, missing values, encoding, and balancing
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.experimental import enable_iterative_imputer  # ✅ MUST BE FIRST
from sklearn.impute import SimpleImputer, IterativeImputer
from imblearn.under_sampling import RandomUnderSampler
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import config   

class DataPreprocessor:
    """
    Complete data preprocessing pipeline for backorder prediction
    """
    
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.undersampler = None
        self.imputer = None
        
    def log(self, message):
        """Print message if verbose is True"""
        if self.verbose:
            print(f"[PREPROCESSING] {message}")
            
    def load_data(self):
        """Load raw training and test data"""
        self.log("Loading raw data...")
        
        train_path = config.get_data_path('raw_train_path')
        test_path = config.get_data_path('raw_test_path')
        
        if not train_path.exists():
            raise FileNotFoundError(f"Training data not found at {train_path}")
        if not test_path.exists():
            raise FileNotFoundError(f"Test data not found at {test_path}")
            
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        
        self.log(f"Training data shape: {train_df.shape}")
        self.log(f"Test data shape: {test_df.shape}")
        
        return train_df, test_df
    
    def handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        self.log("Handling missing values...")
        
        df_clean = df.copy()
        
        # Handle performance columns (-99.0 indicates missing)
        perf_cols = config.get_performance_columns()
        for col in perf_cols:
            if col in df_clean.columns:
                # Replace -99.0 with NaN
                df_clean[col] = df_clean[col].replace(-99.0, np.nan)
                self.log(f"Found {df_clean[col].isna().sum()} missing values in {col}")
        
        # Handle lead_time missing values
        if 'lead_time' in df_clean.columns:
            lead_time_missing = df_clean['lead_time'].isna().sum()
            if lead_time_missing > 0:
                self.log(f"Found {lead_time_missing} missing values in lead_time")
                # Fill with median
                df_clean['lead_time'] = df_clean['lead_time'].fillna(df_clean['lead_time'].median())
        
        # Impute performance columns using IterativeImputer
        if any(col in df_clean.columns for col in perf_cols):
            available_perf_cols = [col for col in perf_cols if col in df_clean.columns]
            
            if df_clean[available_perf_cols].isna().any().any():
                self.log("Imputing performance columns using IterativeImputer...")
                self.imputer = IterativeImputer(random_state=42, max_iter=10)
                df_clean[available_perf_cols] = self.imputer.fit_transform(df_clean[available_perf_cols])
        
        # Drop any remaining rows with missing values
        initial_shape = df_clean.shape[0]
        df_clean = df_clean.dropna()
        final_shape = df_clean.shape[0]
        
        if initial_shape != final_shape:
            self.log(f"Dropped {initial_shape - final_shape} rows with missing values")
            
        return df_clean
    
    def encode_binary_columns(self, df):
        """Convert Yes/No columns to 1/0"""
        self.log("Encoding binary columns...")
        
        df_encoded = df.copy()
        binary_cols = config.get_binary_columns()
        
        # Add target column to binary encoding if it exists
        target_col = config.get_target_column()
        if target_col in df_encoded.columns:
            binary_cols = binary_cols + [target_col]
        
        for col in binary_cols:
            if col in df_encoded.columns:
                # Check unique values
                unique_vals = df_encoded[col].unique()
                self.log(f"Column {col} unique values: {unique_vals}")
                
                # Map Yes/No to 1/0
                df_encoded[col] = df_encoded[col].map({'Yes': 1, 'No': 0})
                
                # Check if mapping was successful
                if df_encoded[col].isna().any():
                    self.log(f"Warning: Some values in {col} couldn't be mapped. Filling with 0.")
                    df_encoded[col] = df_encoded[col].fillna(0)
        
        return df_encoded
    
    def remove_unnecessary_columns(self, df):
        """Remove columns not needed for modeling"""
        self.log("Removing unnecessary columns...")
        
        df_clean = df.copy()
        
        # Remove ID column
        id_col = config.data_config['data'].get('id_column', 'sku')
        if id_col in df_clean.columns:
            self.log(f"Dropping ID column: {id_col}")
            df_clean = df_clean.drop(columns=[id_col])
        
        return df_clean
    
    def basic_feature_engineering(self, df):
        """Create basic engineered features"""
        self.log("Creating basic engineered features...")
        
        df_feat = df.copy()
        
        # Performance trend
        if 'perf_6_month_avg' in df_feat.columns and 'perf_12_month_avg' in df_feat.columns:
            df_feat['performance_trend'] = df_feat['perf_6_month_avg'] - df_feat['perf_12_month_avg']
        
        # Sales to forecast ratio
        if 'sales_1_month' in df_feat.columns and 'forecast_3_month' in df_feat.columns:
            df_feat['sales_to_forecast_ratio'] = df_feat['sales_1_month'] / (df_feat['forecast_3_month'] + 1)
        
        # Inventory to sales ratio
        if 'national_inv' in df_feat.columns and 'sales_1_month' in df_feat.columns:
            df_feat['inventory_to_sales_ratio'] = df_feat['national_inv'] / (df_feat['sales_1_month'] + 1)
        
        # Transit to inventory ratio
        if 'in_transit_qty' in df_feat.columns and 'national_inv' in df_feat.columns:
            df_feat['transit_to_inventory_ratio'] = df_feat['in_transit_qty'] / (df_feat['national_inv'] + 1)
        
        # Average sales (3 and 6 months)
        if 'sales_3_month' in df_feat.columns and 'sales_6_month' in df_feat.columns:
            df_feat['avg_sales_3_6_months'] = (df_feat['sales_3_month'] + df_feat['sales_6_month']) / 2
        
        # Risk score calculation (simplified version from paper)
        if 'perf_6_month_avg' in df_feat.columns and 'sales_1_month' in df_feat.columns:
            # Supplier risk (lower performance = higher risk)
            df_feat['supplier_risk_score'] = (100 - df_feat['perf_6_month_avg']) / 100
            
            # Demand risk (higher sales variability = higher risk)
            df_feat['demand_risk_score'] = df_feat['sales_1_month'] / (df_feat['sales_3_month'] + 1)
            
            # Combined risk score
            df_feat['total_risk_score'] = df_feat['supplier_risk_score'] + df_feat['demand_risk_score']
        
        # Additional robust feature engineering
        if 'sales_1_month' in df_feat.columns and 'sales_6_month' in df_feat.columns:
            df_feat['sales_1_to_6_ratio'] = df_feat['sales_1_month'] / (df_feat['sales_6_month'] + 1)
        if 'forecast_3_month' in df_feat.columns and 'forecast_9_month' in df_feat.columns:
            df_feat['forecast_3_to_9_ratio'] = df_feat['forecast_3_month'] / (df_feat['forecast_9_month'] + 1)
        if 'national_inv' in df_feat.columns:
            df_feat['low_inventory_flag'] = (df_feat['national_inv'] < 10).astype(int)
        if 'lead_time' in df_feat.columns:
            df_feat['high_lead_time_flag'] = (df_feat['lead_time'] > df_feat['lead_time'].median()).astype(int)
        
        self.log(f"Added {len([col for col in df_feat.columns if col not in df.columns])} new features")
        
        return df_feat
    
    def balance_data(self, X, y):
        """Handle severe class imbalance using under-sampling"""
        self.log("Balancing dataset...")
        
        # Check class distribution
        class_counts = pd.Series(y).value_counts()
        self.log(f"Original class distribution:")
        for class_val, count in class_counts.items():
            percentage = (count / len(y)) * 100
            self.log(f"  Class {class_val}: {count} samples ({percentage:.2f}%)")
        
        # Apply random under-sampling
        self.undersampler = RandomUnderSampler(random_state=42)
        X_balanced, y_balanced = self.undersampler.fit_resample(X, y)
        
        # Check new distribution
        balanced_class_counts = pd.Series(y_balanced).value_counts()
        self.log(f"Balanced class distribution:")
        for class_val, count in balanced_class_counts.items():
            percentage = (count / len(y_balanced)) * 100
            self.log(f"  Class {class_val}: {count} samples ({percentage:.2f}%)")
        
        self.log(f"Dataset size reduced from {X.shape[0]} to {X_balanced.shape[0]} samples")
        
        return X_balanced, y_balanced
    
    def save_processed_data(self, data, filename_key, include_target=True):
        """Save processed data to specified path"""
        filepath = config.get_data_path(filename_key)
        
        # Create directory if it doesn't exist
        os.makedirs(filepath.parent, exist_ok=True)
        
        # Save data
        data.to_csv(filepath, index=False)
        self.log(f"Saved processed data to {filepath}")
        
        return filepath
    
    def get_feature_target_split(self, df):
        """Split features and target from dataframe"""
        target_col = config.get_target_column()
        
        if target_col in df.columns:
            X = df.drop(columns=[target_col])
            y = df[target_col]
            return X, y
        else:
            # Test data might not have target column
            return df, None
    
    def process_single_dataset(self, df, is_training_data=True):
        """Process a single dataset through the complete pipeline"""
        self.log(f"Processing {'training' if is_training_data else 'test'} dataset...")
        
        # Step 1: Handle missing values
        df_clean = self.handle_missing_values(df)
        
        # Step 2: Encode binary columns
        df_encoded = self.encode_binary_columns(df_clean)
        
        # Step 3: Remove unnecessary columns
        df_no_id = self.remove_unnecessary_columns(df_encoded)
        
        # Step 4: Feature engineering
        df_featured = self.basic_feature_engineering(df_no_id)
        
        self.log(f"Final dataset shape: {df_featured.shape}")
        
        return df_featured
    
    def run_complete_pipeline(self):
        """Run the complete preprocessing pipeline"""
        self.log("="*50)
        self.log("STARTING COMPLETE PREPROCESSING PIPELINE")
        self.log("="*50)
        
        # Load data
        train_df, test_df = self.load_data()
        
        # Process training data
        train_processed = self.process_single_dataset(train_df, is_training_data=True)
        
        # Process test data
        test_processed = self.process_single_dataset(test_df, is_training_data=False)
        
        # Split features and target for training data
        X_train, y_train = self.get_feature_target_split(train_processed)
        
        # For test data (might not have target)
        X_test, y_test = self.get_feature_target_split(test_processed)
        
        # Save processed training data
        self.save_processed_data(train_processed, 'processed_train_path')
        self.save_processed_data(test_processed, 'processed_test_path')
        
        # Save engineered features for analysis
        import os, joblib
        os.makedirs('data/features', exist_ok=True)
        train_processed.to_csv('data/features/train_engineered_features.csv', index=False)
        test_processed.to_csv('data/features/test_engineered_features.csv', index=False)
        
        # Save preprocessing objects (imputer, undersampler)
        os.makedirs('models/model_artifacts', exist_ok=True)
        if self.imputer is not None:
            joblib.dump(self.imputer, 'models/model_artifacts/iterative_imputer.pkl')
        if self.undersampler is not None:
            joblib.dump(self.undersampler, 'models/model_artifacts/undersampler.pkl')
        
        # Balance training data
        if y_train is not None:
            X_train_balanced, y_train_balanced = self.balance_data(X_train, y_train)
            
            balanced_df = X_train_balanced.copy()
            balanced_df[config.get_target_column()] = y_train_balanced
            
            # Save balanced data
            self.save_processed_data(balanced_df, 'balanced_train_path')
            
            # Save balanced features
            balanced_df.to_csv('data/features/train_balanced_features.csv', index=False)
            
            # Generate and save preprocessing report
            os.makedirs('results/reports', exist_ok=True)
            report_content = f"# Preprocessing Report\n\n"
            report_content += f"## Train shape: {train_df.shape}\n"
            report_content += f"## Test shape: {test_df.shape}\n"
            report_content += f"## Engineered features: {len([col for col in train_processed.columns if col not in train_df.columns])}\n"
            report_content += f"## Final train features: {X_train_balanced.shape[1]}\n"
            report_content += f"## Final test features: {X_test.shape[1]}\n"
            with open('results/reports/preprocessing_report.md', 'w') as f:
                f.write(report_content)
            
            self.log("="*50)
            self.log("PREPROCESSING PIPELINE COMPLETED SUCCESSFULLY!")
            self.log("="*50)
            
            return X_train_balanced, y_train_balanced, X_test, y_test
        else:
            self.log("="*50)
            self.log("PREPROCESSING PIPELINE COMPLETED SUCCESSFULLY!")
            self.log("="*50)
            
            return X_train, y_train, X_test, y_test

# Convenience function for easy usage
def preprocess_data(verbose=True):
    """
    Run complete preprocessing pipeline
    Returns: X_train_balanced, y_train_balanced, X_test, y_test
    """
    preprocessor = DataPreprocessor(verbose=verbose)
    return preprocessor.run_complete_pipeline()

# For testing the module directly
if __name__ == "__main__":
    print("Running data preprocessing pipeline...")
    X_train, y_train, X_test, y_test = preprocess_data()
    print(f"\nFinal Results:")
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    if y_train is not None:
        print(f"Target distribution: {pd.Series(y_train).value_counts().to_dict()}")
