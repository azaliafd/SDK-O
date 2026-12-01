# SDK-O (Sistem Deteksi & Klasifikasi Otomatis Rudal Jelajah) — AI Radar Defense Prototype

An end-to-end Deep Learning production system developed for an undergraduate thesis, implementing a **Hierarchical Classification Approach** via **Stacked Long Short-Term Memory (LSTM)** to automatically detect, track, and classify high-speed aerial threats (Anti-Ship Cruise Missiles / ASCM vs. Non-Threat Civilian Aircraft) from radar trajectory time-series data.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Architecture-Stacked%20LSTM-brightgreen)

---

## Project Architecture & Workflow

1. **Synthetic Data Generation (Monte Carlo Simulation):**
   - Overcame military data scarcity (`classified`) by engineering a Python-based **Trajectory Data Generator**.
   - Generated realistic multi-dimensional trajectory datasets (Speed, Altitude, Maneuver types) based on physical constraints from **CSIS Missile Threat** and **FAA Aircraft Characteristics** databases.
   - Incorporated **0.5% Gaussian White Noise** to simulate real-world radar sensor measurement uncertainty (*sea clutter*).

2. **Data Preprocessing & Normalization:**
   - **Sequencing:** Standardized flight trajectories into uniform 20-second observational windows (`20 timesteps, 3 features`).
   - **Feature Scaling:** Evaluated *Min-Max Scaling* vs. *StandardScaler (Z-Score)*, proving `StandardScaler` effectively treats high-speed supersonic speed spikes as statistical anomalies.

3. **Hierarchical Deep Learning Model (Stacked LSTM):**
   - **Stage 1 (Threat Detection):** Binary classification separating Threats (Missiles) from Non-Threats (Civilian Aircraft) with **1.00 Recall**.
   - **Stage 2 (Missile Type Classification):** Fine-grained classification differentiating *Subsonic Missiles* from *Supersonic Missiles* (Terminal Dash maneuvers).
   - Built with 2-layer Stacked LSTM (64 units), Dropout (0.2), and Softmax output layers (50.627 total parameters).

4. **Interactive Streamlit Deployment (`SDK-O` Prototype):**
   - Developed an interactive web-based radar simulation interface.
   - Features **Historical Data Inspection** (Slider over 6,525 generated trajectories) and **External CSV Upload**.
   - Implemented a **70% Confidence Threshold (Safety Protocol)**: Automatically flags ambiguous or low-confidence data as `UNKNOWN / RAGU-RAGU` to mandate human-in-the-loop manual verification by radar operators.

---

## Model Evaluation Summary
- Evaluated across 6 experimental scenarios ($S_1$ to $S_6$) varying data volume and class balancing.
- **Model S6 (x15 Balanced Volume with StandardScaler):** Selected as the optimal model, achieving perfect metrics ($1.00$ Accuracy, Precision, Recall, and F1-Score) on rigorous test sets while maintaining robust resilience against sensor noise.

---

## Repository Structure
```text
SDK-O/
├── app.py                  # Main Streamlit web application interface
├── requirements.txt        # Python dependencies (TensorFlow, Streamlit, Plotly, Pandas)
├── models/                 # Pre-trained Keras models (model_S1.keras, model_S2.keras, etc.)
│   ├── label_encoder.pkl   # Serialized label encoder
│   └── scaler.pkl          # Serialized StandardScaler pipeline
├── dataset_final.csv       # Processed simulation trajectory dataset
└── .streamlit/             # Streamlit theme configuration

## How to Run Locally
git clone https://github.com/azaliafd/SDK-O.git
cd SDK-O
pip install -r requirements.txt
streamlit run app.py

