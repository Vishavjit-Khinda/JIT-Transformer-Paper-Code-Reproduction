"""
Simple Script to Convert UCI Household Power CSV to cluster_0.parquet
======================================================================

This script converts the UCI Individual Household Electric Power Consumption
dataset from CSV format to the Parquet format required by JIT-Transformer main.py

Usage:
    python convert_uci_to_parquet.py

Make sure your CSV file is in the same folder as this script.
"""

import pandas as pd
import numpy as np
import os

print("=" * 80)
print("UCI DATASET → PARQUET CONVERTER")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD THE CSV FILE
# ============================================================================

print("\nStep 1: Loading CSV file...")

# Common filenames - adjust if yours is different
possible_filenames = [
    'household_power_consumption.csv',
    
]

# Find the file
csv_file = None
for filename in possible_filenames:
    if os.path.exists(filename):
        csv_file = filename
        break

if csv_file is None:
    print("\n❌ Error: CSV file not found!")
    print("\nPlease ensure your file is named one of:")
    for f in possible_filenames:
        print(f"  - {f}")
    print("\nOr enter the filename manually:")
    csv_file = input("Filename: ").strip()

print(f"✓ Found file: {csv_file}")

# Load the CSV
# UCI dataset uses semicolon (;) as delimiter
try:
    df = pd.read_csv(
        csv_file,
        sep=';',  # UCI uses semicolon
        low_memory=False
    )
    print(f"✓ Loaded! Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
except Exception as e:
    print(f"❌ Error loading with semicolon delimiter: {e}")
    print("\nTrying comma delimiter...")
    df = pd.read_csv(csv_file, low_memory=False)
    print(f"✓ Loaded! Shape: {df.shape}")

# ============================================================================
# STEP 2: COMBINE DATE AND TIME INTO DATETIME INDEX
# ============================================================================

print("\nStep 2: Creating datetime index...")

# UCI format: Date (dd/mm/yyyy) and Time (hh:mm:ss) columns
df['datetime'] = pd.to_datetime(
    df['Date'] + ' ' + df['Time'], 
    format='%d/%m/%Y %H:%M:%S',
    errors='coerce'
)

# Set as index
df = df.set_index('datetime')

# Remove original Date and Time columns
df = df.drop(['Date', 'Time'], axis=1)

print(f"✓ Datetime index created")
print(f"  Date range: {df.index.min()} to {df.index.max()}")

# ============================================================================
# STEP 3: HANDLE MISSING VALUES
# ============================================================================

print("\nStep 3: Cleaning data...")

# Replace '?' with NaN
df = df.replace('?', np.nan)

# Convert to numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop rows with missing values
original_rows = len(df)
df = df.dropna()
dropped_rows = original_rows - len(df)

print(f"✓ Data cleaned")
print(f"  Dropped {dropped_rows} rows with missing values ({dropped_rows/original_rows*100:.1f}%)")
print(f"  Remaining rows: {len(df)}")

# ============================================================================
# STEP 4: RESAMPLE TO HOURLY (main.py expects hourly data)
# ============================================================================

print("\nStep 4: Resampling to hourly intervals...")

# Use Global_active_power column (main consumption metric)
df_hourly = df['Global_active_power'].resample('H').mean()

print(f"✓ Resampled to hourly")
print(f"  Original: {original_rows} minute-level readings")
print(f"  Hourly: {len(df_hourly)} timestamps")

# ============================================================================
# STEP 5: CREATE MULTIPLE CUSTOMERS
# ============================================================================

print("\nStep 5: Creating customer columns...")

# Ask user how many customers
print("\nHow many customers do you want? (Recommended: 500)")
print("  - More customers = more realistic but larger file")
print("  - Fewer customers = faster training but less data")

num_customers = input("Enter number (press Enter for 500): ").strip()
num_customers = int(num_customers) if num_customers else 500

print(f"\nCreating {num_customers} customers...")

# Create customer data
customer_data = {}
base_consumption = df_hourly.values

for i in range(num_customers):
    if i % 100 == 0:
        print(f"  Processing customer {i}/{num_customers}...")
    
    # Create variation for each customer
    # Scale factor: different base consumption levels (0.7x to 1.3x)
    scale_factor = np.random.uniform(0.7, 1.3)
    
    # Add realistic noise
    noise = np.random.normal(0, 0.1, len(base_consumption))
    
    # Create customer data (ensure positive values)
    customer_consumption = np.maximum(base_consumption * scale_factor + noise, 0.01)
    
    customer_data[f'customer_{i}'] = customer_consumption

# Create DataFrame
result_df = pd.DataFrame(customer_data, index=df_hourly.index)

print(f"✓ Created {num_customers} customers")
print(f"  Final shape: {result_df.shape} (timestamps × customers)")

# ============================================================================
# STEP 6: SAVE AS PARQUET
# ============================================================================

print("\nStep 6: Saving as cluster_0.parquet...")

output_file = 'cluster_0.parquet'

try:
    result_df.to_parquet(output_file, compression='snappy')
    file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
    
    print(f"✓ Saved successfully!")
    print(f"  File: {output_file}")
    print(f"  Size: {file_size_mb:.2f} MB")
    
except Exception as e:
    print(f"❌ Error saving Parquet: {e}")
    print("\nTrying to install pyarrow...")
    os.system('pip install pyarrow')
    result_df.to_parquet(output_file, compression='snappy')
    print(f"✓ Saved successfully after installing pyarrow!")

# ============================================================================
# STEP 7: VERIFY THE OUTPUT
# ============================================================================

print("\n" + "=" * 80)
print("VERIFICATION")
print("=" * 80)

# Load and verify
verify_df = pd.read_parquet(output_file)

print(f"\n✓ File loaded successfully: {output_file}")
print(f"✓ Shape: {verify_df.shape} (timestamps × customers)")
print(f"✓ Date range: {verify_df.index.min()} to {verify_df.index.max()}")
print(f"✓ Duration: {(verify_df.index.max() - verify_df.index.min()).days} days")
print(f"✓ Number of customers: {len(verify_df.columns)}")

print(f"\nConsumption statistics (kWh):")
print(f"  Mean: {verify_df.values.mean():.3f}")
print(f"  Std:  {verify_df.values.std():.3f}")
print(f"  Min:  {verify_df.values.min():.3f}")
print(f"  Max:  {verify_df.values.max():.3f}")

print(f"\nSample data (first 5 rows, first 3 customers):")
print(verify_df.iloc[:5, :3])

print("\n" + "=" * 80)
print("✓ CONVERSION COMPLETE!")
print("=" * 80)
print(f"\nYour file is ready: {output_file}")
print("You can now run: python main.py")
print("=" * 80)