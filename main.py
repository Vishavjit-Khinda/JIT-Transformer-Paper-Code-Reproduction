#!/usr/bin/env python3
# -*- coding: utf-8 -*-


"""

Time Series Forecasting using JITrans Model

This source code is related to the paper "Just In Time Transformers", by 
AHMED ALA EDDINE BENALI, MASSIMO CAFARO, ITALO EPICOCO, MARCO PULIMENO and ENRICO JUNIOR SCHIOPPA

This script loads the data, preprocesses it, creates sequences, defines the model,
trains the model, evaluates it, and generates plots. 

Credits:

AHMED ALA EDDINE BENALI wrote the original source code
MASSIMO CAFARO and ITALO EPICOCO revised the source code

In order to train the model, the use of a recent NVIDIA gpu 
is highly recommended to speedup the training process

"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.optim as optim
import os
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.ticker as mticker
from collections import defaultdict

# Import define_model from model.py.
from model import define_model
from model import Transformer

# Set the random seed for reproducibility.
torch.manual_seed(42)
np.random.seed(42)

def load_and_preprocess_data(directory_path):
    """
    Loads and preprocesses time series data, applies smoothing and outlier detection.
    """
    
    # Load data from parquet, apply transformations, and generate additional features.
    data = pd.read_parquet(directory_path)
    data = data.sum(axis=1).to_frame(name='cntr')
    data.rename_axis('Date_Time', inplace=True)
    daily_data = data.resample('D').sum().reset_index()
    daily_data['cntr'] = daily_data['cntr'].round(2)
    
    #Simple moving average and outlier handling.
    window_size = 7
    daily_data['SMA_7'] = daily_data['cntr'].rolling(window=window_size).mean()
    daily_data['SMA_7'] = daily_data['SMA_7'].bfill()
    Q1 = daily_data['cntr'].quantile(0.25)
    Q3 = daily_data['cntr'].quantile(0.75)
    IQR = Q3 - Q1
    outliers_iqr = daily_data[(daily_data['cntr'] < (Q1 - 1.5 * IQR)) | (daily_data['cntr'] > (Q3 + 1.5 * IQR))]
    average_max = daily_data['cntr'].nlargest(window_size).mean()
    daily_data.loc[outliers_iqr.index, 'cntr'] = average_max
    
    # Add contextual features and scale data.
    daily_data['day_of_week'] = daily_data['Date_Time'].dt.dayofweek
    daily_data['month'] = daily_data['Date_Time'].dt.month
    daily_data['year'] = daily_data['Date_Time'].dt.year
    scaler = RobustScaler()
    daily_data['SMA_7'] = scaler.fit_transform(daily_data[['SMA_7']])
    joblib.dump(scaler, 'scaler.pkl')# Save scaler for future use.
    day_of_week_scaler = StandardScaler()
    daily_data['day_of_week'] = day_of_week_scaler.fit_transform(daily_data[['day_of_week']])
    
    # Selecting features for the model.
    features = ['SMA_7', 'day_of_week']
    target_feature = 'SMA_7'
    context_features = ['SMA_7', 'day_of_week', 'month']
    
    # Scale context data.
    context_scaler = StandardScaler()
    context_data = context_scaler.fit_transform(daily_data[context_features])
    
    # Reduce context dimensionality using PCA.
    pca = PCA(n_components=1)
    context_data_reduced = pca.fit_transform(context_data)
    
    # Prepare final data.
    final_data = daily_data[features]
    final_data_context = context_data_reduced

    return final_data, daily_data, final_data_context, scaler, target_feature

def create_encoder_decoder_sequences(input_data, target_data, context_data, encoder_seq_length, decoder_seq_length):
    """
    Generates encoder-decoder sequences for the model.
    """ 
      
    encoder_inputs, decoder_inputs, decoder_targets = [], [], []
    for i in range(len(input_data) - encoder_seq_length - decoder_seq_length):  # To ensure we don't go beyond available data.
        encoder_input = input_data[i: i + encoder_seq_length].values
        context_input = np.tile(context_data[i: i + encoder_seq_length], (1, 1))
        encoder_input = np.concatenate([encoder_input, context_input], axis=1)
        decoder_input = target_data[i + encoder_seq_length - 1: i + encoder_seq_length + decoder_seq_length - 1].values.reshape(-1, 1)
        decoder_target = target_data[i + encoder_seq_length: i + encoder_seq_length + decoder_seq_length].values.reshape(-1, 1)
        encoder_inputs.append(encoder_input)
        decoder_inputs.append(decoder_input)
        decoder_targets.append(decoder_target)
    encoder_inputs = np.array(encoder_inputs)
    decoder_inputs = np.array(decoder_inputs)
    decoder_targets = np.array(decoder_targets)

    return encoder_inputs, decoder_inputs, decoder_targets


def create_sequences(final_data, daily_data, final_data_context, encoder_seq_length, decoder_seq_length, target_feature):
    """
    Wrapper to create input/output sequences for training/testing.
    """
    
    encoder_inputs, decoder_inputs, decoder_targets = create_encoder_decoder_sequences(
        final_data, daily_data[[target_feature]], final_data_context, encoder_seq_length, decoder_seq_length)
    return encoder_inputs, decoder_inputs, decoder_targets


def create_dataloaders(encoder_inputs, decoder_inputs, decoder_targets, batch_size):
    """
    Splits data into training, validation, and test sets, and creates dataloaders.
    """
    
    # Adjust splits and dataset creation.
    total_size = encoder_inputs.shape[0]
    train_size = int(total_size * 0.8)
    val_size = int(total_size * 0.1)
    test_size = total_size - train_size - val_size

    train_encoder_inputs = encoder_inputs[:train_size]
    train_decoder_inputs = decoder_inputs[:train_size]
    train_decoder_targets = decoder_targets[:train_size]

    val_encoder_inputs = encoder_inputs[train_size:train_size+val_size]
    val_decoder_inputs = decoder_inputs[train_size:train_size+val_size]
    val_decoder_targets = decoder_targets[train_size:train_size+val_size]

    test_encoder_inputs = encoder_inputs[train_size+val_size:]
    test_decoder_inputs = decoder_inputs[train_size+val_size:]
    test_decoder_targets = decoder_targets[train_size+val_size:]
    
    # Tensor conversion for PyTorch Dataloader.
    train_enc_inputs_tensor = torch.tensor(train_encoder_inputs).float()
    train_dec_inputs_tensor = torch.tensor(train_decoder_inputs).float()
    train_targets_tensor = torch.tensor(train_decoder_targets).float()

    val_enc_inputs_tensor = torch.tensor(val_encoder_inputs).float()
    val_dec_inputs_tensor = torch.tensor(val_decoder_inputs).float()
    val_targets_tensor = torch.tensor(val_decoder_targets).float()

    test_enc_inputs_tensor = torch.tensor(test_encoder_inputs).float()
    test_dec_inputs_tensor = torch.tensor(test_decoder_inputs).float()
    test_targets_tensor = torch.tensor(test_decoder_targets).float()
    
    # Prepare dataloaders.
    train_dataset = TensorDataset(train_enc_inputs_tensor, train_dec_inputs_tensor, train_targets_tensor)
    val_dataset = TensorDataset(val_enc_inputs_tensor, val_dec_inputs_tensor, val_targets_tensor)
    test_dataset = TensorDataset(test_enc_inputs_tensor, test_dec_inputs_tensor, test_targets_tensor)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_dataloader, val_dataloader, test_dataloader, test_enc_inputs_tensor, test_targets_tensor

def train_model(model, train_dataloader, val_dataloader, num_epochs=50):
    """
    Trains the model for a given number of epochs, using MSE loss and Adam optimizer.
    """
    
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.MSELoss()
    device = model.device
    model.to(device)
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for enc_inputs, dec_inputs, targets in train_dataloader:
            enc_inputs = enc_inputs.to(device)
            dec_inputs = dec_inputs.to(device)
            targets = targets.to(device)
            
            #Inputs require gradients.
            enc_inputs.requires_grad_(True)
            dec_inputs.requires_grad_(True)
            optimizer.zero_grad()
            outputs = model(enc_inputs, dec_inputs)
            targets = targets.squeeze(-1)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # Validation pass.     
        val_loss = 0.0
        model.eval()
        with torch.no_grad():
            for enc_inputs, dec_inputs, targets in val_dataloader:
                enc_inputs = enc_inputs.to(device)
                dec_inputs = dec_inputs.to(device)
                targets = targets.to(device)
                outputs = model(enc_inputs, dec_inputs)
                targets = targets.squeeze(-1)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss/len(train_dataloader):.4f}, Val Loss: {val_loss/len(val_dataloader):.4f}')
        
        
def evaluate_model(test_encoder_inputs, test_targets_tensor, scaler):
    """
    Evaluates the model on the test set and collects predictions and true values.
    """
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    #Lists to collect predictions and true values for each day.
    predictions_per_day = [[] for _ in range(7)]
    true_values_per_day = [[] for _ in range(7)]
    
    # Compute predictions for each sequence in the test dataset.
    for test_index in range(len(test_encoder_inputs) - 7):  # Adjust to avoid incomplete sequences at the end.
        input_sequence = test_encoder_inputs[test_index]
        true_values = test_targets_tensor[test_index].cpu().numpy().reshape(-1)
        
        # Make predictions.
        predicted_values = make_predictions(input_sequence, true_values, device)
        
        # Inverse transform the predictions and true values.
        predicted_values = scaler.inverse_transform(predicted_values.reshape(-1, 1)).flatten()
        true_values = scaler.inverse_transform(true_values.reshape(-1, 1)).flatten()
        
        # Collect the predictions and true values for each day.
        for i in range(7):
            predictions_per_day[i].append(predicted_values[i])
            true_values_per_day[i].append(true_values[i + 6])  # true values start 7 days after the decoder input.
        
    return predictions_per_day, true_values_per_day


def make_predictions(encoder_input, true_values, device):
    input_tensor = encoder_input.clone().detach().float().to(device).unsqueeze(0)
    final_predictions = []
    
    #Initialize the Decoder Input.
    fixed_dec_input = true_values[:7].reshape(-1, 1)#These are the known values for the first part of the prediction.
   
    #Predict Each Future Step.
    for step in range(36, 43):
        dec_input = fixed_dec_input.copy()
        previous_predictions = []#This list will store the predictions made so far for earlier steps (used to refine future predictions).
       
        #Adjust the Decoder Input Based on Previous Predictions.
        """
        Refining predictions: For each future step (beyond step 36), the decoder input is adjusted based on the average of previous predictions.
        This helps provide more accurate predictions for later steps.
        The previous predictions are averaged and appended to the decoder input,
        providing the model with updated information as it makes predictions further into the future.
        """
       
        for prev_step in range(36, step):
            previous_predictions.append(final_predictions[prev_step - 36])
        if step > 36:
            avg_prediction_36 = np.mean(previous_predictions[:step - 36])
            dec_input = np.append(dec_input, np.array([[avg_prediction_36]]), axis=0)
            for i in range(37, step):
                avg_prediction_i = np.mean(previous_predictions[i - 36:step - 36])
                dec_input = np.append(dec_input, np.array([[avg_prediction_i]]), axis=0)
        dec_input_tensor = torch.tensor(dec_input).float().to(device).unsqueeze(0)# The adjusted decoder input is converted into a PyTorch tensor and moved to the correct device (GPU).
        
        # Load the model for the current step.
        model = Transformer(
            device=device,
            in_dim_enc=3,
            in_dim_dec=1,
            d_model=512,
            N_enc=4,
            N_dec=4,
            h_enc=8,
            h_dec=8,
            ff_hidnum=1024,
            hid_pre=16,
            hid_post=8,
            dropout_pre=0.0,
            dropout_post=0.0,
            dropout_model=0.0,
            attn_type='full',
            use_checkpoint=False
        ).to(device)
        model.load_state_dict(torch.load(f'models/model_{step-35}.pth', map_location=device, weights_only=True))
        model.eval()
        with torch.no_grad():
            output = model(input_tensor, dec_input_tensor)
        prediction = output.squeeze(0).cpu().detach().numpy()[-1]
        
        # Clear the model from GPU memory.
        del model
        torch.cuda.empty_cache()
        final_predictions.append(prediction)
        
    return np.array(final_predictions)

def plot_performance_metrics(predictions_per_day, true_values_per_day):
    """
    Plot performance metrics (MAE, RMSE, R²) for each forecast day.
    """
    days = list(range(1, 8))
    maes = []
    rmses = []
    r2s = []
    
    for idx in range(7):
        mae = mean_absolute_error(true_values_per_day[idx], predictions_per_day[idx])
        rmse = np.sqrt(mean_squared_error(true_values_per_day[idx], predictions_per_day[idx]))
        r2 = r2_score(true_values_per_day[idx], predictions_per_day[idx])
        
        maes.append(mae)
        rmses.append(rmse)
        r2s.append(r2)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # MAE
    axes[0].bar(days, maes, color='steelblue', alpha=0.8)
    axes[0].set_xlabel('Forecast Day', fontsize=12)
    axes[0].set_ylabel('Mean Absolute Error (kWh)', fontsize=12)
    axes[0].set_title('MAE by Forecast Day', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].set_xticks(days)
    
    # RMSE
    axes[1].bar(days, rmses, color='coral', alpha=0.8)
    axes[1].set_xlabel('Forecast Day', fontsize=12)
    axes[1].set_ylabel('Root Mean Squared Error (kWh)', fontsize=12)
    axes[1].set_title('RMSE by Forecast Day', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_xticks(days)
    
    # R²
    axes[2].bar(days, r2s, color='mediumseagreen', alpha=0.8)
    axes[2].set_xlabel('Forecast Day', fontsize=12)
    axes[2].set_ylabel('R² Score', fontsize=12)
    axes[2].set_title('R² Score by Forecast Day', fontsize=14, fontweight='bold')
    axes[2].set_ylim([min(r2s) - 0.05, 1.0])
    axes[2].axhline(y=0.95, color='red', linestyle='--', alpha=0.5, label='0.95 threshold')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3, axis='y')
    axes[2].set_xticks(days)
    
    plt.suptitle('Performance Metrics Across Forecast Days', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('performance_metrics.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: performance_metrics.png")
    plt.show()
    
    # Print summary
    print("\n" + "="*80)
    print("PERFORMANCE SUMMARY")
    print("="*80)
    print(f"{'Day':<10} {'MAE (kWh)':<15} {'RMSE (kWh)':<15} {'R² Score':<15}")
    print("-"*80)
    for i, day in enumerate(days):
        print(f"{day:<10} {maes[i]:<15.6f} {rmses[i]:<15.6f} {r2s[i]:<15.6f}")
    print("="*80)
    print(f"{'Average':<10} {np.mean(maes):<15.6f} {np.mean(rmses):<15.6f} {np.mean(r2s):<15.6f}")
    print("="*80 + "\n")

def plot_results(predictions_per_day, true_values_per_day):
    """
    ENHANCED: Plots true vs predicted values for ALL 7 days with metrics.
    Split into 2 figures for better visibility.
    """
    
    plt.rcParams.update({'font.size': 14, 'figure.figsize': (12, 8), 'savefig.dpi': 300})
    
    # ========================================================================
    # FIGURE 1: Days 1-4
    # ========================================================================
    fig1, axs1 = plt.subplots(2, 2, figsize=(20, 16))
    axs1 = axs1.flatten()
    
    for day in range(1, 5):  # Days 1-4
        idx = day - 1
        ax = axs1[idx]
        
        # Calculate metrics
        mae = mean_absolute_error(true_values_per_day[idx], predictions_per_day[idx])
        rmse = np.sqrt(mean_squared_error(true_values_per_day[idx], predictions_per_day[idx]))
        r2 = r2_score(true_values_per_day[idx], predictions_per_day[idx])
        
        # Plot
        ax.plot(true_values_per_day[idx], label='Actual', marker='o', 
                color='red', markersize=5, linewidth=2.5, alpha=0.7)
        ax.plot(predictions_per_day[idx], label='Predicted', linestyle='--', 
                marker='s', color='blue', markersize=4, linewidth=2.5, alpha=0.7)
        
        ax.set_title(f'Day {day} Forecast\nMAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.4f}', 
                    fontsize=16, fontweight='bold')
        ax.set_xlabel('Sample Index', fontsize=14)
        ax.set_ylabel('Consumption (kWh)', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.legend(loc='best', fontsize=12)
        
        # Set y-axis formatting
        ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
        ax.ticklabel_format(axis='y', style='sci', scilimits=(4, 4))
    
    # Add overall title for Figure 1
    fig1.suptitle('7-Day Ahead Electricity Forecasting - Days 1-4', 
                  fontsize=22, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save Figure 1
    plt.savefig('predictions_days_1_to_4.png', format='png', dpi=300, bbox_inches='tight')
    
    print("✓ Saved: predictions_days_1_to_4.png (raster image)")
    plt.show()
    
    # ========================================================================
    # FIGURE 2: Days 5-7
    # ========================================================================
    fig2, axs2 = plt.subplots(2, 2, figsize=(20, 16))
    axs2 = axs2.flatten()
    
    for day in range(5, 8):  # Days 5-7
        idx = day - 1
        subplot_idx = day - 5  # 0, 1, 2 for subplots
        ax = axs2[subplot_idx]
        
        # Calculate metrics
        mae = mean_absolute_error(true_values_per_day[idx], predictions_per_day[idx])
        rmse = np.sqrt(mean_squared_error(true_values_per_day[idx], predictions_per_day[idx]))
        r2 = r2_score(true_values_per_day[idx], predictions_per_day[idx])
        
        # Plot
        ax.plot(true_values_per_day[idx], label='Actual', marker='o', 
                color='red', markersize=5, linewidth=2.5, alpha=0.7)
        ax.plot(predictions_per_day[idx], label='Predicted', linestyle='--', 
                marker='s', color='blue', markersize=4, linewidth=2.5, alpha=0.7)
        
        ax.set_title(f'Day {day} Forecast\nMAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.4f}', 
                    fontsize=16, fontweight='bold')
        ax.set_xlabel('Sample Index', fontsize=14)
        ax.set_ylabel('Consumption (kWh)', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.legend(loc='best', fontsize=12)
        
        # Set y-axis formatting
        ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
        ax.ticklabel_format(axis='y', style='sci', scilimits=(4, 4))
    
    # Hide the 4th subplot (we only have 3 days)
    axs2[3].axis('off')
    
    # Add overall title for Figure 2
    fig2.suptitle('7-Day Ahead Electricity Forecasting - Days 5-7', 
                  fontsize=22, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save Figure 2
    
    plt.savefig('predictions_days_5_to_7.png', format='png', dpi=300, bbox_inches='tight')
    
    print("✓ Saved: predictions_days_5_to_7.png (raster image)")
    plt.show()
    
    
    
    # Generate performance metrics plot
    plot_performance_metrics(predictions_per_day, true_values_per_day)


def main():
    """
    Main function to load data, train the model, and evaluate results.
    """
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Set parameters directly
    directory_path = 'cluster_0.parquet'
    encoder_seq_length = 30
    num_epochs = 80
    batch_size = 32
    model_save_dir = 'models'

    if not os.path.exists(model_save_dir):
        os.makedirs(model_save_dir)
    
    # Load and preprocess data.
    final_data, daily_data, final_data_context, scaler, target_feature = load_and_preprocess_data(directory_path)
    for step in range(36, 43):
        decoder_output_length = step - 29  # Adjust decoder output length based on target step.
       
        # Create sequences for each target step.
        encoder_inputs, decoder_inputs, decoder_targets = create_sequences(
            final_data, daily_data, final_data_context, encoder_seq_length, decoder_output_length, target_feature)
       
        # Split data into train, val, test.
        train_dataloader, val_dataloader, test_dataloader, test_encoder_inputs, test_targets_tensor = create_dataloaders(
            encoder_inputs, decoder_inputs, decoder_targets, batch_size)
       
        # Define model.
        model = define_model(device, use_checkpoint=True)
        
        # Train model.
        train_model(model, train_dataloader, val_dataloader, num_epochs)
       
        # Save model.
        model_save_path = os.path.join(model_save_dir, f'model_{step-35}.pth')
        torch.save(model.state_dict(), model_save_path)
        print(f"Model for target step {step-35} saved as '{model_save_path}'")
        
        # Clear the model from GPU memory.
        del model
        torch.cuda.empty_cache()
    
    # Evaluate models.
    predictions_per_day, true_values_per_day = evaluate_model(test_encoder_inputs, test_targets_tensor, scaler)
    
    # Plot results.
    plot_results(predictions_per_day, true_values_per_day)


if __name__ == '__main__':
    main()