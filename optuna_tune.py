import optuna
import os
import shutil
import subprocess
import sys
import time
import json
from datetime import datetime
from pathlib import Path
import glob

# Base config template - all parameters that don't change
BASE_CONFIG = """# Dataset
DATASET_PATH=lfw2

# Pairs (LFW protocol)
PAIR_SOURCE=lfw_protocol
LFW_PAIRS_TRAIN_PATH=Test_train_split/validation_train_base.txt
LFW_PAIRS_VAL_PATH=Test_train_split/validation_train_val.txt
LFW_PAIRS_TEST_PATH=Test_train_split/pairsDevTest.txt

# Images
IMAGE_SIZE=105
NORMALIZATION_STATS_PATH=data/normalization_stats.npy
USE_DATA_STATS=true

# Augmentation (train)
USE_AUGMENTATION=true
ROTATION_RANGE=10
HORIZONTAL_FLIP_PROB=0.5
NOISE_STD={noise_std}
NOISE_PROB=0.8
TRAIN_AUGMENTATION_REPEATS=1

# Model
ENCODER_CHANNELS=64,128,128,256
ENCODER_KERNELS=10,7,4,4
ENCODER_STRIDES=1,1,1,1
ENCODER_POOLING=2,2,2,0
EMBEDDING_SIZE={embedding_size}
USE_BATCHNORM={use_batchnorm}
USE_DROPOUT={use_dropout}
DROPOUT_RATE=0.3

# Training
LEARNING_RATE={learning_rate}
BATCH_SIZE={batch_size}
NUM_EPOCHS={num_epochs}

OPTIMIZER={optimizer}
WEIGHT_DECAY={weight_decay}

MOMENTUM=0.9
LR_SCHEDULER={lr_scheduler}
LR_PATIENCE=2
LR_FACTOR=0.5
EARLY_STOPPING_PATIENCE=5

# Loss
LOSS_TYPE={loss_type}
CONTRASTIVE_MARGIN={contrastive_margin}
SAME_CLASS_WEIGHT=1.0
DIFF_CLASS_WEIGHT={diff_class_weight}

# Paths
CHECKPOINT_DIR=checkpoints
LOG_DIR=logs
RESULTS_DIR=results
BEST_MODEL_PATH=checkpoints/best_model.pth

# Runtime
DEVICE=cuda
NUM_WORKERS=8
PIN_MEMORY=true
"""

OPTUNA_DIR = "OPTUNA"
STUDY_DB = "optuna_study.db"

def create_config_file(trial_dir, params):
    """Create a new config.env file with the given parameters."""
    config_path = os.path.join(trial_dir, "config.env")
    
    # Fill in the template
    config_content = BASE_CONFIG.format(
        noise_std=params['noise_std'],
        embedding_size=params['embedding_size'],
        use_batchnorm=str(params['use_batchnorm']).lower(),
        use_dropout=str(params['use_dropout']).lower(),
        learning_rate=params['learning_rate'],
        batch_size=params['batch_size'],
        num_epochs=params.get('num_epochs', 10),  # Default epochs
        optimizer=params['optimizer'],
        weight_decay=params['weight_decay'],
        lr_scheduler=params['lr_scheduler'],
        loss_type=params['loss_type'],
        contrastive_margin=params.get('contrastive_margin', 1.0),
        diff_class_weight=params.get('diff_class_weight', 1.0)
    )
    
    with open(config_path, 'w') as f:
        f.write(config_content)
    
    return config_path

def run_training(trial_dir, config_path):
    """Run train_model.py with the given config and return metrics."""
    original_dir = os.getcwd()
    original_config = "config.env"
    backup_config = "config.env.backup"
    
    try:
        # Backup original config if it exists
        if os.path.exists(original_config):
            shutil.copy2(original_config, backup_config)
        
        # Copy trial config to root directory
        shutil.copy2(config_path, original_config)
        
        # Run training from root directory using the same Python interpreter
        # Preserve environment variables (including venv paths)
        python_executable = sys.executable
        env = os.environ.copy()
        
        # On Windows, try to activate venv if it exists
        # Check for common venv locations
        venv_paths = [
            os.path.join(original_dir, "venv", "Scripts", "python.exe"),
            os.path.join(original_dir, "env", "Scripts", "python.exe"),
            os.path.join(original_dir, ".venv", "Scripts", "python.exe"),
        ]
        
        # Use venv python if found, otherwise use sys.executable
        for venv_python in venv_paths:
            if os.path.exists(venv_python):
                python_executable = venv_python
                # Add venv Scripts to PATH
                venv_scripts = os.path.dirname(venv_python)
                if 'PATH' in env:
                    env['PATH'] = venv_scripts + os.pathsep + env['PATH']
                else:
                    env['PATH'] = venv_scripts
                break
        
        result = subprocess.run(
            [python_executable, "train_model.py"],
            capture_output=True,
            text=True,
            timeout=7200,  # 2 hour timeout per trial
            cwd=original_dir,
            env=env
        )
        
        # Check if training succeeded
        if result.returncode != 0:
            print(f"Trial {os.path.basename(trial_dir)} failed with error:\n{result.stderr[:500]}")
            return None
        
        # Find the latest experiment report in root results directory
        results_dir = os.path.join(original_dir, "results")
        if not os.path.exists(results_dir):
            print(f"No results directory found")
            return None
        
        # Get the most recent results directory
        result_dirs = [d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d))]
        if not result_dirs:
            print(f"No result subdirectories found")
            return None
        
        latest_dir = max(result_dirs, key=lambda x: os.path.getmtime(os.path.join(results_dir, x)))
        report_path = os.path.join(results_dir, latest_dir, f"experiment_report_{latest_dir}.txt")
        
        if not os.path.exists(report_path):
            print(f"Report file not found: {report_path}")
            return None
        
        # Move results to trial directory
        trial_results_dir = os.path.join(trial_dir, "results")
        if os.path.exists(trial_results_dir):
            shutil.rmtree(trial_results_dir)
        shutil.move(os.path.join(results_dir, latest_dir), trial_results_dir)
        
        # Also move checkpoints and logs if they exist
        if os.path.exists("checkpoints"):
            trial_checkpoints = os.path.join(trial_dir, "checkpoints")
            if os.path.exists(trial_checkpoints):
                shutil.rmtree(trial_checkpoints)
            shutil.move("checkpoints", trial_checkpoints)
        
        if os.path.exists("logs"):
            trial_logs = os.path.join(trial_dir, "logs")
            if os.path.exists(trial_logs):
                shutil.rmtree(trial_logs)
            shutil.move("logs", trial_logs)
        
        # Update report path
        report_path = os.path.join(trial_results_dir, f"experiment_report_{latest_dir}.txt")
        
        # Parse the report
        metrics = parse_experiment_report(report_path)
        
        return metrics
        
    except subprocess.TimeoutExpired:
        print(f"Trial {os.path.basename(trial_dir)} timed out after 2 hours")
        return None
    except Exception as e:
        print(f"Error running trial {os.path.basename(trial_dir)}: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        # Restore original config
        if os.path.exists(backup_config):
            shutil.move(backup_config, original_config)

def parse_experiment_report(report_path):
    """Parse the experiment report and extract metrics."""
    metrics = {}
    with open(report_path, 'r') as f:
        lines = f.readlines()
        in_results = False
        for line in lines:
            line = line.strip()
            if line == "Results:":
                in_results = True
                continue
            if in_results and ':' in line:
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                try:
                    # Try to convert to float
                    metrics[key] = float(value)
                except ValueError:
                    metrics[key] = value
    
    return metrics

def objective(trial):
    """Optuna objective function."""
    # Suggest hyperparameters
    # Use suggest_categorical for all discrete choices
    noise_std = trial.suggest_categorical('noise_std', [0.05, 0.1, 0.2])
    embedding_size = trial.suggest_categorical('embedding_size', [1024, 2048, 4096])
    use_batchnorm = trial.suggest_categorical('use_batchnorm', [True])
    use_dropout = trial.suggest_categorical('use_dropout', [False])
    learning_rate = trial.suggest_categorical('learning_rate', [0.0001, 0.0005, 0.001])
    batch_size = trial.suggest_categorical('batch_size', [32, 64])
    optimizer = trial.suggest_categorical('optimizer', ['adamw'])
    weight_decay = trial.suggest_categorical('weight_decay', [0.0005, 0.001])
    lr_scheduler = trial.suggest_categorical('lr_scheduler', ['stepLR'])
    loss_type = trial.suggest_categorical('loss_type', ['bce', 'contrastive'])
    
    # Debug: print selected parameters
    print(f"\n[Trial {trial.number}] Selected params: optimizer={optimizer}, lr_scheduler={lr_scheduler}, loss_type={loss_type}, batch_size={batch_size}, learning_rate={learning_rate}")
    
    # Conditional parameters
    if loss_type == 'contrastive':
        contrastive_margin = trial.suggest_categorical('contrastive_margin', [1.0, 1.2, 1.4])
        diff_class_weight = 1.0  # Not used for contrastive
    else:
        contrastive_margin = 1.0  # Default, not used for BCE
        diff_class_weight = trial.suggest_categorical('diff_class_weight', [1.0, 2.0])
    
    # Create trial directory
    trial_number = trial.number
    trial_dir = os.path.join(OPTUNA_DIR, f"trial_{trial_number}")
    os.makedirs(trial_dir, exist_ok=True)
    
    # Store parameters
    params = {
        'noise_std': noise_std,
        'embedding_size': embedding_size,
        'use_batchnorm': use_batchnorm,
        'use_dropout': use_dropout,
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'optimizer': optimizer,
        'weight_decay': weight_decay,
        'lr_scheduler': lr_scheduler,
        'loss_type': loss_type,
        'contrastive_margin': contrastive_margin,
        'diff_class_weight': diff_class_weight,
        'num_epochs': 10  # Fixed for now, can be made configurable
    }
    
    # Save parameters to JSON
    params_path = os.path.join(trial_dir, "params.json")
    with open(params_path, 'w') as f:
        json.dump(params, f, indent=2)
    
    # Create config file
    config_path = create_config_file(trial_dir, params)
    
    # Measure time
    start_time = time.time()
    
    # Run training
    metrics = run_training(trial_dir, config_path)
    
    elapsed_time = time.time() - start_time
    
    if metrics is None:
        # Return a very bad score if training failed
        return float('-inf')
    
    # Save timing info
    metrics['training_time_seconds'] = elapsed_time
    metrics_path = os.path.join(trial_dir, "metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Use test accuracy as the objective (what we want to maximize)
    test_accuracy = metrics.get('final_test_accuracy', 0.0)
    
    # Store additional info in trial user attributes
    trial.set_user_attr('loss_type', loss_type)
    trial.set_user_attr('test_roc_auc', metrics.get('final_test_roc_auc', 0.0))
    trial.set_user_attr('test_f1', metrics.get('final_test_f1', 0.0))
    trial.set_user_attr('training_time', elapsed_time)
    
    return test_accuracy

def generate_summary_report(study):
    """Generate a summary report with top 5 trials for each loss type."""
    report_path = os.path.join(OPTUNA_DIR, "summary_report.txt")
    
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("OPTUNA HYPERPARAMETER OPTIMIZATION SUMMARY REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Trials: {len(study.trials)}\n")
        f.write(f"Best Trial Number: {study.best_trial.number}\n")
        f.write(f"Best Test Accuracy: {study.best_value:.4f}\n\n")
        
        # Separate by loss type
        bce_trials = [t for t in study.trials if t.user_attrs.get('loss_type') == 'bce' and t.state == optuna.trial.TrialState.COMPLETE]
        contrastive_trials = [t for t in study.trials if t.user_attrs.get('loss_type') == 'contrastive' and t.state == optuna.trial.TrialState.COMPLETE]
        
        # Sort by value (test accuracy)
        bce_trials.sort(key=lambda x: x.value, reverse=True)
        contrastive_trials.sort(key=lambda x: x.value, reverse=True)
        
        # Top 5 BCE trials
        f.write("=" * 80 + "\n")
        f.write("TOP 5 TRIALS - BCE LOSS\n")
        f.write("=" * 80 + "\n\n")
        for i, trial in enumerate(bce_trials[:5], 1):
            f.write(f"Rank {i} - Trial {trial.number}\n")
            f.write(f"  Test Accuracy: {trial.value:.4f}\n")
            f.write(f"  Test ROC AUC: {trial.user_attrs.get('test_roc_auc', 0.0):.4f}\n")
            f.write(f"  Test F1: {trial.user_attrs.get('test_f1', 0.0):.4f}\n")
            f.write(f"  Training Time: {trial.user_attrs.get('training_time', 0.0):.2f} seconds\n")
            f.write(f"  Parameters:\n")
            for key, value in trial.params.items():
                f.write(f"    {key}: {value}\n")
            f.write("\n")
        
        # Top 5 Contrastive trials
        f.write("=" * 80 + "\n")
        f.write("TOP 5 TRIALS - CONTRASTIVE LOSS\n")
        f.write("=" * 80 + "\n\n")
        for i, trial in enumerate(contrastive_trials[:5], 1):
            f.write(f"Rank {i} - Trial {trial.number}\n")
            f.write(f"  Test Accuracy: {trial.value:.4f}\n")
            f.write(f"  Test ROC AUC: {trial.user_attrs.get('test_roc_auc', 0.0):.4f}\n")
            f.write(f"  Test F1: {trial.user_attrs.get('test_f1', 0.0):.4f}\n")
            f.write(f"  Training Time: {trial.user_attrs.get('training_time', 0.0):.2f} seconds\n")
            f.write(f"  Parameters:\n")
            for key, value in trial.params.items():
                f.write(f"    {key}: {value}\n")
            f.write("\n")
        
        # Overall statistics
        f.write("=" * 80 + "\n")
        f.write("OVERALL STATISTICS\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"BCE Trials: {len(bce_trials)}\n")
        if bce_trials:
            f.write(f"  Best BCE Accuracy: {bce_trials[0].value:.4f}\n")
            f.write(f"  Average BCE Accuracy: {sum(t.value for t in bce_trials) / len(bce_trials):.4f}\n")
        
        f.write(f"\nContrastive Trials: {len(contrastive_trials)}\n")
        if contrastive_trials:
            f.write(f"  Best Contrastive Accuracy: {contrastive_trials[0].value:.4f}\n")
            f.write(f"  Average Contrastive Accuracy: {sum(t.value for t in contrastive_trials) / len(contrastive_trials):.4f}\n")
    
    print(f"\nSummary report saved to: {report_path}")

def main():
    """Main function to run Optuna optimization."""
    # Create OPTUNA directory
    os.makedirs(OPTUNA_DIR, exist_ok=True)
    
    # Always create a new study with unique name to avoid conflicts
    import datetime
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    new_study_name = f'siamese_hyperparameter_optimization_{timestamp}'
    print(f"Creating new study: {new_study_name}")
    print(f"Study will be saved to: {STUDY_DB}\n")
    
    # Create study with TPESampler for better exploration
    # TPESampler ensures better diversity in parameter selection
    study = optuna.create_study(
        direction='maximize',
        study_name=new_study_name,
        storage=f'sqlite:///{STUDY_DB}',
        load_if_exists=False,
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=10)
    )
    
    print("Starting Optuna hyperparameter optimization...")
    print(f"Study will be saved to: {STUDY_DB}")
    print(f"Results will be saved to: {OPTUNA_DIR}/")
    print("\nPress Ctrl+C to stop early (results will be saved)\n")
    
    try:
        # Run optimization
        study.optimize(objective, n_trials=100, show_progress_bar=True)
    except KeyboardInterrupt:
        print("\n\nOptimization interrupted by user. Saving results...")
    
    # Generate summary report
    generate_summary_report(study)
    
    print("\nOptimization complete!")
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best test accuracy: {study.best_value:.4f}")
    print(f"\nBest parameters:")
    for key, value in study.best_trial.params.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    main()

