#!/usr/bin/python
import os
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import glob
import argparse
import json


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
    data = []
    for line in data_lines:
        parts = line.strip().split(',')
        if len(parts) == 3:
            try:
                omega, real, im = parts
                data.append([float(real), float(im)])
            except ValueError:
                continue

    if not data:
        raise ValueError(f"No valid data found in file {filepath}")
    n_freq = len(data)
    feature_names = []
    feature_values = []

    for i in range(n_freq):
        feature_names.append(f'real_{i}')
        feature_names.append(f'im_{i}')
        feature_values.append(data[i][0])
        feature_values.append(data[i][1])

    features = pd.DataFrame([feature_values], columns=feature_names)
    return features, target


def calculate_metrics(true_values, pred_values):
    rmse = np.sqrt(np.mean((true_values - pred_values) ** 2))
    mae = np.mean(np.abs(true_values - pred_values))
    r2 = 1 - np.sum((true_values - pred_values) ** 2) / np.sum((true_values - np.mean(true_values)) ** 2)

    return {
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mean_true': np.mean(true_values),
        'mean_pred': np.mean(pred_values),
        'median_true': np.median(true_values),
        'median_pred': np.median(pred_values)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test XGBoost regression model on EIS data')
    parser.add_argument('--dataset', help='Set dataset directory', default='data/zhang')
    args = parser.parse_args()

    # Load the trained model and scaler
    model_file = 'models/xgboost_capacitance_model.json'
    scaler_file = 'models/scaler.pkl'

    if not os.path.exists(model_file):
        print(f"Error: Model file {model_file} not found.")
        exit(1)

    if not os.path.exists(scaler_file):
        print(f"Error: Scaler file {scaler_file} not found.")
        exit(1)

    bst = xgb.Booster()
    bst.load_model(model_file)
    scaler = joblib.load(scaler_file)

    test_dir = args.dataset + '/test'
    print(f"Loading test data from {test_dir}...")
    test_files = glob.glob(os.path.join(test_dir, '*.csv'))

    results = []

    for file in test_files:
        try:
            X_test, true_cap = load_file(file)
            X_test_scaled = scaler.transform(X_test)
            dtest = xgb.DMatrix(X_test_scaled)
            y_pred = bst.predict(dtest)
            results.append({
                'file': os.path.basename(file),
                'true_capacitance': true_cap,
                'predicted_capacitance': y_pred[0]
            })

        except Exception as e:
            print(f"Warning: Could not process {file}: {e}")
            continue

    if not results:
        print("No valid results to save.")
        exit(1)

    results_df = pd.DataFrame(results)
    os.makedirs('results', exist_ok=True)
    output_file = 'results/test_predictions.csv'
    results_df.to_csv(output_file, index=False)
    print(f"\nResults saved to {output_file}")
    true_values = results_df['true_capacitance'].values
    pred_values = results_df['predicted_capacitance'].values

    metrics = calculate_metrics(true_values, pred_values)

    print(f"\nModel Evaluation on Test Set:")
    print(f"RMSE: {metrics['rmse']:.8f}")
    print(f"MAE: {metrics['mae']:.8f}")
    print(f"R^2 Score: {metrics['r2']:.8f}")

    print(f"\nPrediction Summary:")
    print(f"Mean true capacitance: {metrics['mean_true']:.8f}")
    print(f"Mean predicted capacitance: {metrics['mean_pred']:.8f}")
    print(f"Median true capacitance: {metrics['median_true']:.8f}")
    print(f"Median predicted capacitance: {metrics['median_pred']:.8f}")

    for key in metrics:
        metrics[key] = float(metrics[key])

    with open('results/evaluation_metrics.json', 'w') as metrics_file:
        json.dump(metrics, metrics_file)
        print(f"Evaluation metrics saved to results/evaluation_metrics.json")
