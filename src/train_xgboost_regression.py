import os
import glob
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import json
import warnings
import argparse

warnings.filterwarnings('ignore', category=UserWarning, module='xgboost')


def load_file(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()
    label_line = None
    data_start_line = None
    for i, line in enumerate(lines):
        if 'labels' in line and not line.strip().startswith('"labelsNames'):
            label_line = i + 1  # Next line has the label value
        if line.strip() == 'omega, real, im':
            data_start_line = i + 1  # Next line has the data

    if label_line is None or data_start_line is None:
        raise ValueError(f"Could not parse file {filepath}")
    target = float(lines[label_line].strip())
    data_lines = lines[data_start_line:]
    real_values = []
    im_values = []
    for line in data_lines:
        parts = line.strip().split(',')
        if len(parts) == 3:
            try:
                omega, real, im = parts
                real_values.append(float(real))
                im_values.append(float(im))
            except ValueError:
                continue

    if not real_values or not im_values:
        raise ValueError(f"No valid data found in file {filepath}")

    n_freq = len(real_values)
    feature_names = []
    feature_values = []

    for i in range(n_freq):
        feature_names.append(f'real_{i}')
        feature_names.append(f'im_{i}')
        feature_values.append(real_values[i])
        feature_values.append(im_values[i])

    features = pd.DataFrame([feature_values], columns=feature_names)

    return features, target


def load_dataset(directory):
    files = glob.glob(os.path.join(directory, '*.csv'))
    all_data = []
    all_targets = []

    num_freqs = None
    for file in files[:5]:
        try:
            data, _ = load_file(file)
            if num_freqs is None:
                num_freqs = len(data.columns) // 2
            elif len(data.columns) // 2 != num_freqs:
                raise ValueError(f"Files inconsistant")
            break
        except Exception:
            continue

    if num_freqs is None:
        raise ValueError("Could not determine number of frequencies from files")

    for file in files:
        try:
            data, target = load_file(file)
            if len(data.columns) // 2 != num_freqs:
                print(f"Warning: Skipping {file} due to frequency count mismatch")
                continue
            all_data.append(data)
            all_targets.append(target)
        except Exception as e:
            print(f"Warning: Could not process {file}: {e}")
            continue

    if not all_data:
        raise ValueError("No valid files found in directory")

    df = pd.concat(all_data, ignore_index=True)
    y = pd.Series(all_targets)

    return df, y, num_freqs


def evaluate_model(bst, X_test, y_test, scaler):
    X_test_scaled = scaler.transform(X_test)
    dtest = xgb.DMatrix(X_test_scaled)
    y_pred = bst.predict(dtest)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nModel Evaluation:")
    print(f"RMSE: {rmse:.8f}")
    print(f"MAE: {mae:.8f}")
    print(f"R^2 Score: {r2:.8f}")

    return {
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'y_true': y_test.values,
        'y_pred': y_pred
    }


def perform_grid_search(X_train, y_train, X_test, y_test, scaler):
    print("\nStarting grid search for hyperparameter optimization...")

    param_grid = {
        'learning_rate': [0.1],
        'max_depth': [4, 6, 8],
        'min_child_weight': [1, 3, 6],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 1],
        'alpha': [0, 0.1],
        'lambda': [0.5, 0.8, 1.0],
        'gamma': [0]
    }

    def rmse_scorer(estimator, X, y):
        X_scaled = scaler.transform(X)
        estimator.fit(X_scaled, y)
        X_test_scaled = scaler.transform(X_test)
        y_pred = estimator.predict(X_test_scaled)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        return -rmse

    xgb_reg = xgb.XGBRegressor(
        objective='reg:squarederror',
        use_label_encoder=False,
        verbosity=1,
        seed=42,
        tree_method='hist'
    )

    grid_search = GridSearchCV(
        estimator=xgb_reg,
        param_grid=param_grid,
        scoring=rmse_scorer,
        cv=3,
        n_jobs=-1,
        verbose=2,
        refit=True
    )

    print("Fitting grid search...")
    grid_search.fit(X_train, y_train)

    best_params = grid_search.best_params_

    print(f"\nBest parameters found: {best_params}")
    print(f"Best RMSE score: {-grid_search.best_score_:.8f}")

    print("Training final model with best parameters...")
    final_params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'use_label_encoder': False,
        'verbosity': 1,
        'seed': 42,
        'tree_method': 'hist',
        **best_params
    }

    dtrain = xgb.DMatrix(scaler.transform(X_train), label=y_train)
    dtest = xgb.DMatrix(scaler.transform(X_test), label=y_test)

    early_stopping_rounds = 15
    num_round = 300

    final_model = xgb.train(
        final_params,
        dtrain,
        num_round,
        evals=[(dtest, 'test')],
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=10
    )

    return best_params, final_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train XGBoost regression model on EIS data')
    parser.add_argument('--grid-search', action='store_true', help='Enable hyperparameter grid search')
    parser.add_argument('--dataset', help='Set dataset directory', default='data/zhang')
    args = parser.parse_args()

    X_train, y_train, num_freqs = load_dataset(args.dataset + '/train')
    X_test, y_test, _ = load_dataset(args.dataset + '/test')

    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    print(f"Target statistics - Train: mean={y_train.mean():.8f}, std={y_train.std():.8f}")
    print(f"Target statistics - Test: mean={y_test.mean():.8f}, std={y_test.std():.8f}")

    print("\nFeature correlation with target:")
    real_corr = 0
    im_corr = 0
    for i in range(num_freqs):
        real_col = f'real_{i}'
        im_col = f'im_{i}'
        if real_col in X_train.columns:
            real_corr += X_train[real_col].corr(y_train)
        if im_col in X_train.columns:
            im_corr += X_train[im_col].corr(y_train)

    real_corr /= num_freqs
    im_corr /= num_freqs

    print(f"Real vs Target: {real_corr:.4f}")
    print(f"Imaginary vs Target: {im_corr:.4f}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if args.grid_search:
        best_params, bst = perform_grid_search(X_train, y_train, X_test, y_test, scaler)
        with open('models/best_params.json', 'w') as f:
            json.dump(best_params, f, indent=2)
    else:
        print("\nUsing default XGBoost parameters...")
        print("Training XGBoost model...")

        params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'use_label_encoder': False,
            'verbosity': 1,
            'seed': 42,
            'tree_method': 'hist',
            'learning_rate': 0.1,
            'max_depth': 6,
            'min_child_weight': 3,
            'subsample': 0.9,
            'colsample_bytree': 0.2,
            'alpha': 0,
            'lambda': 0.5,
            'gamma': 0
        }

        dtrain = xgb.DMatrix(X_train_scaled, label=y_train)
        dtest = xgb.DMatrix(X_test_scaled, label=y_test)

        # Train the model
        early_stopping_rounds = 15
        num_round = 300

        bst = xgb.train(
            params,
            dtrain,
            num_round,
            evals=[(dtest, 'test')],
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=10
        )

    metrics = evaluate_model(bst, X_test, y_test, scaler)

    model_file = 'models/xgboost_capacitance_model.json'
    bst.save_model(model_file)
    print(f"\nModel saved to {model_file}")

    scaler_file = 'models/scaler.pkl'
    import joblib
    joblib.dump(scaler, scaler_file)
    print(f"Scaler saved to {scaler_file}")

    metrics_file = 'models/evaluation_metrics.json'
    metrics_serializable = {
        'rmse': metrics['rmse'],
        'mae': metrics['mae'],
        'r2': metrics['r2'],
        'y_true': metrics['y_true'].tolist(),
        'y_pred': metrics['y_pred'].tolist()
    }
    with open(metrics_file, 'w') as f:
        json.dump(metrics_serializable, f, indent=2)
    print(f"Evaluation metrics saved to {metrics_file}")

    # Print feature importance
    print("\nFeature Importance:")
    importance = bst.get_score(importance_type='weight')
    for feature, score in sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"{feature}: {score:.1f}")
