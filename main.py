"""
Main script to run the complete ML pipeline for Supply Chain Risk Prediction
Usage: python main.py --mode preprocess
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

def run_preprocessing():
    """Run data preprocessing pipeline"""
    print("="*60)
    print("RUNNING DATA PREPROCESSING")
    print("="*60)
    
    try:
        from data.preprocessing import preprocess_data
        
        # Run complete preprocessing
        X_train, y_train, X_test, y_test = preprocess_data(verbose=True)
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Balanced training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        
        if y_train is not None:
            import pandas as pd
            class_dist = pd.Series(y_train).value_counts()
            print(f"Training target distribution: {dict(class_dist)}")
        
        print("\nProcessed files saved to:")
        print("- data/processed/train_processed.csv")
        print("- data/processed/test_processed.csv") 
        print("- data/processed/train_balanced.csv")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during preprocessing: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def run_training():
    """Run model training with Bayesian optimization and GPU support option"""
    print("="*60)
    print("RUNNING MODEL TRAINING")
    print("="*60)

    try:
        from models.lightgbm_model import train_lightgbm_model
        import os

        os.makedirs('models/trained_models', exist_ok=True)
        os.makedirs('results/metrics', exist_ok=True)

        use_gpu = True  # Set to True to enable GPU training

        print("🔧 Training Bayesian-Optimized LightGBM model...")
        success, metrics = train_lightgbm_model(use_optimization=True, n_trials=50, use_gpu=use_gpu)

        if success:
            print("" + "="*60)
            print("TRAINING COMPLETED SUCCESSFULLY!")
            print("="*60)
            print(f"Final Model Performance:")
            print(f"  Accuracy:  {metrics.get('accuracy', 0):.4f}")
            print(f"  Precision: {metrics.get('precision', 0):.4f}")
            print(f"  Recall:    {metrics.get('recall', 0):.4f}")
            print(f"  ROC AUC:   {metrics.get('roc_auc', 0):.4f}")

            paper_targets = {'accuracy': 0.88, 'recall': 0.89, 'roc_auc': 0.957}
            print(f"📊 Comparison with Paper Results:")
            for metric, target in paper_targets.items():
                actual = metrics.get(metric, 0)
                status = "✅" if actual >= target * 0.95 else "⚠️"  # 95% threshold
                print(f"  {metric.title()}: {actual:.4f} vs {target:.4f} {status}")

            print(f"💾 Model and metrics saved to:")
            print(f"  - models/trained_models/bo_lightgbm_model.pkl")
            print(f"  - results/metrics/model_performance.json")

            return True
        else:
            print("❌ Training failed!")
            return False

    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def run_evaluation():
    """Run model evaluation (placeholder for now)"""
    print("="*60)
    print("RUNNING MODEL EVALUATION") 
    print("="*60)
    print("🚧 Model evaluation will be implemented in the next step...")
    return True

def run_full_pipeline():
    """Run complete pipeline"""
    print("="*60)
    print("RUNNING FULL ML PIPELINE")
    print("="*60)
    
    # Step 1: Preprocessing
    if not run_preprocessing():
        print("❌ Preprocessing failed. Stopping pipeline.")
        return False
    
    # Step 2: Training (placeholder)
    print("\n⏭️  Training step will be added next...")
    
    # Step 3: Evaluation (placeholder) 
    print("⏭️  Evaluation step will be added next...")
    
    print("\n✅ Pipeline completed successfully!")
    return True

def main():
    """Main function with argument parsing"""
    parser = argparse.ArgumentParser(
        description='Supply Chain Risk Prediction ML Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode preprocess          # Run only preprocessing
  python main.py --mode train              # Run only training
  python main.py --mode evaluate           # Run only evaluation  
  python main.py --mode full               # Run complete pipeline
        """
    )
    
    parser.add_argument(
        '--mode', 
        choices=['preprocess', 'train', 'evaluate', 'full'],
        default='full', 
        help='Which part of the pipeline to run'
    )
    
    parser.add_argument(
        '--verbose', 
        action='store_true', 
        help='Enable verbose output'
    )
    
    args = parser.parse_args()
    
    print(f"🚀 Starting ML Pipeline - Mode: {args.mode}")
    print(f"📊 Project: Supply Chain Risk Prediction")
    print(f"🤖 Model: Bayesian-Optimized LightGBM\n")
    
    # Route to appropriate function
    success = False
    
    if args.mode == 'preprocess':
        success = run_preprocessing()
    elif args.mode == 'train':
        success = run_training()
    elif args.mode == 'evaluate':
        success = run_evaluation()
    elif args.mode == 'full':
        success = run_full_pipeline()
    
    # Final status
    if success:
        print(f"\n✅ {args.mode.upper()} mode completed successfully!")
        
        # Next steps guidance
        if args.mode == 'preprocess':
            print("\n📋 Next steps:")
            print("1. Check the processed data in data/processed/")
            print("2. Run: python main.py --mode train")
            
    else:
        print(f"\n❌ {args.mode.upper()} mode failed!")
        print("Please check the error messages above and fix the issues.")
        sys.exit(1)

if __name__ == "__main__":
    main()
