"""
Generate synthetic sensor data with MORE SUBTLE anomalies.
"""
import numpy as np
import pandas as pd

def generate_sensor_dataset_hard(n_samples=10000, anomaly_rate=0.1, seed=42):
    """
    Generate sensor data with SUBTLE anomalies (harder to detect).
    """
    np.random.seed(seed)
    
    n_anomalies = int(n_samples * anomaly_rate)
    n_normal = n_samples - n_anomalies
    
    print(f"Generating {n_samples} samples with SUBTLE anomalies:")
    print(f"  Normal: {n_normal}")
    print(f"  Anomalies: {n_anomalies}")
    
    # NORMAL DATA (tighter distributions)
    temp_normal = np.random.normal(25, 1.5, n_normal)      # Tighter: was 25±2
    humidity_normal = np.random.normal(50, 3, n_normal)    # Tighter: was 50±5
    pressure_normal = np.random.normal(1010, 2, n_normal)  # Tighter: was 1010±3
    
    # SUBTLE ANOMALIES (closer to normal range)
    temp_anomaly = np.concatenate([
        np.random.normal(29, 1.8, n_anomalies // 2),   # Subtle high: was 35
        np.random.normal(21, 1.8, n_anomalies // 2)    # Subtle low: was 15
    ])
    
    humidity_anomaly = np.concatenate([
        np.random.normal(65, 3.5, n_anomalies // 2),   # Subtle high: was 80
        np.random.normal(35, 3.5, n_anomalies // 2)    # Subtle low: was 20
    ])
    
    pressure_anomaly = np.concatenate([
        np.random.normal(1018, 2.2, n_anomalies // 2), # Subtle high: was 1030
        np.random.normal(1002, 2.2, n_anomalies // 2)  # Subtle low: was 990
    ])
    
    # Add some OVERLAP between normal and anomaly distributions
    # Make 30% of anomalies even more subtle (within 2.5σ of normal)
    n_overlap = int(n_anomalies * 0.3)
    overlap_indices = np.random.choice(n_anomalies, n_overlap, replace=False)
    
    temp_anomaly[overlap_indices] = np.random.normal(26.5, 1.2, n_overlap)    # Very close to normal
    humidity_anomaly[overlap_indices] = np.random.normal(53, 2.5, n_overlap)  # Very close to normal
    pressure_anomaly[overlap_indices] = np.random.normal(1012, 1.5, n_overlap)# Very close to normal
    
    # Combine normal and anomaly data
    temperature = np.concatenate([temp_normal, temp_anomaly])
    humidity = np.concatenate([humidity_normal, humidity_anomaly])
    pressure = np.concatenate([pressure_normal, pressure_anomaly])
    
    # Create labels
    labels = np.concatenate([np.zeros(n_normal), np.ones(n_anomalies)])
    
    # Shuffle
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    temperature = temperature[indices]
    humidity = humidity[indices]
    pressure = pressure[indices]
    labels = labels[indices]
    
    # Create DataFrame with additional sensors
    df = pd.DataFrame({
        'Temperature': temperature,
        'Humidity': humidity,
        'Pressure': pressure,
        'Label': labels.astype(int)
    })
    
    # Add other sensors with subtle variations
    df['Light'] = np.random.normal(500, 80, n_samples)
    df['Sound'] = np.random.normal(60, 8, n_samples)
    df['Vibration'] = np.random.normal(0.5, 0.15, n_samples)
    
    # Add subtle anomalies to other sensors too
    anomaly_indices = np.where(labels == 1)[0]
    
    # Light anomalies (subtle)
    light_anomalies = np.random.normal(650, 100, len(anomaly_indices)//3)  # Subtle: was 1000
    df.loc[anomaly_indices[:len(anomaly_indices)//3], 'Light'] = light_anomalies
    
    # Sound anomalies (subtle)
    sound_anomalies = np.random.normal(75, 10, len(anomaly_indices)//3)    # Subtle: was 90
    df.loc[anomaly_indices[len(anomaly_indices)//3:2*len(anomaly_indices)//3], 'Sound'] = sound_anomalies
    
    # Vibration anomalies (subtle)
    vib_anomalies = np.random.normal(1.2, 0.3, len(anomaly_indices) - 2*len(anomaly_indices)//3)  # Subtle: was 2.0
    df.loc[anomaly_indices[2*len(anomaly_indices)//3:], 'Vibration'] = vib_anomalies
    
    # Add noise
    for col in df.columns[:-1]:
        noise = np.random.normal(0, 0.02 * df[col].std(), n_samples)
        df[col] = df[col] + noise
    
    print(f"\nDataset statistics (SUBTLE anomalies):")
    print(f"  Shape: {df.shape}")
    print(f"  Normal samples: {(df['Label'] == 0).sum()}")
    print(f"  Anomaly samples: {(df['Label'] == 1).sum()}")
    print(f"  Anomaly rate: {((df['Label'] == 1).sum() / len(df) * 100):.2f}%")
    
    # Show distribution overlap
    print(f"\nDistribution ranges (Normal vs Anomaly):")
    for col in ['Temperature', 'Humidity', 'Pressure']:
        normal_vals = df[df['Label'] == 0][col]
        anomaly_vals = df[df['Label'] == 1][col]
        print(f"  {col}: Normal {normal_vals.mean():.1f}±{normal_vals.std():.1f}, "
              f"Anomaly {anomaly_vals.mean():.1f}±{anomaly_vals.std():.1f}")
    
    return df

if __name__ == "__main__":
    print("="*60)
    print("GENERATING SENSOR DATA WITH SUBTLE ANOMALIES")
    print("="*60)
    
    sensor_data = generate_sensor_dataset_hard(n_samples=10000, anomaly_rate=0.1)
    
    output_path = "data/raw/dataset.csv"
    sensor_data.to_csv(output_path, index=False)
    
    print(f"\nDataset saved to: {output_path}")
    print("\nSample data (first 5 rows):")
    print(sensor_data.head())
    
    print("\n" + "="*60)
    print("READY TO RUN MAIN.PY WITH SUBTLE ANOMALIES")
    print("="*60)