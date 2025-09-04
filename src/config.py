"""
Configuration management for the project
"""
import yaml
import os
from pathlib import Path

class Config:
    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.data_config = self._load_data_config()
        
    def _load_data_config(self):
        """Load data configuration or use defaults"""
        config_path = self.project_root / 'configs' / 'data_config.yaml'
        
        # Default configuration if YAML doesn't exist
        default_config = {
            'data': {
                'raw_train_path': 'data/raw/train.csv',
                'raw_test_path': 'data/raw/test.csv',
                'processed_train_path': 'data/processed/train_processed.csv',
                'processed_test_path': 'data/processed/test_processed.csv',
                'balanced_train_path': 'data/processed/train_balanced.csv',
                'target_column': 'went_on_backorder',
                'id_column': 'sku',
                'binary_columns': [
                    'potential_issue', 'deck_risk', 'oe_constraint',
                    'ppap_risk', 'stop_auto_buy', 'rev_stop'
                ],
                'performance_columns': [              # ✅ ADD THIS LINE
                    'perf_6_month_avg', 'perf_12_month_avg'  # ✅ ADD THIS LINE
                ],                                    # ✅ ADD THIS LINE
                'important_features': [
                    'national_inv', 'perf_6_month_avg', 'perf_12_month_avg',
                    'sales_1_month', 'sales_3_month', 'lead_time',
                    'forecast_3_month', 'min_bank', 'in_transit_qty', 'sales_6_month'
                ]
            }
        }

        
        if config_path.exists():
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        else:
            return default_config
    
    def get_data_path(self, key):
        return self.project_root / self.data_config['data'][key]
    
    def get_target_column(self):
        return self.data_config['data']['target_column']
    
    def get_binary_columns(self):
        return self.data_config['data']['binary_columns']
    
    def get_performance_columns(self):
        return self.data_config['data']['performance_columns']
    
    def get_important_features(self):
        return self.data_config['data']['important_features']

# Global config instance
config = Config()
