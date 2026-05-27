"""
Predictive Maintenance — Estimasi Sisa Umur Mesin Turbin (NASA CMAPSS FD001)
=============================================================================
Tujuan  : Memprediksi berapa siklus lagi aero engine dapat beroperasi
          sebelum perlu maintenance (Remaining Useful Life / RUL).
Dataset : NASA CMAPSS FD001 (train_FD001.txt, test_FD001.txt, RUL_FD001.txt)
Metode  :
  - Baseline      : Linear Regression
  - Ensemble A    : Random Forest
  - Ensemble B    : XGBoost, LightGBM, CatBoost
  - Deep Learning : LSTM (opsional, jika akurasi belum memuaskan)
Evaluasi: RMSE, MAE, NASA Asymmetric Score
Output  : Tabel prediksi RUL + grafik perbandingan model
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

# ============================================================
# KONFIGURASI — sesuaikan path sebelum menjalankan
# ============================================================
DATA_PATH   = './data/'          # Folder berisi file .txt dataset
OUTPUT_PATH = './'               # Folder untuk menyimpan gambar output
MAX_RUL     = 125                # Clipping RUL maksimal (best practice literatur)
WINDOW_SIZE = 10                 # Window rolling stats untuk feature engineering
USE_LSTM    = True               # Set False jika tidak perlu LSTM

# ============================================================
# 1. LOAD DATA
# ============================================================
print("=" * 65)
print("  NASA CMAPSS FD001 — Predictive Maintenance (RUL Estimation)")
print("=" * 65)

columns = (
    ['unit_number', 'time_cycles']
    + [f'op_setting_{i}' for i in range(1, 4)]
    + [f'sensor_{i}'     for i in range(1, 22)]
)

train_df = pd.read_csv(DATA_PATH + 'train_FD001.txt', sep=r'\s+', header=None, names=columns)
test_df  = pd.read_csv(DATA_PATH + 'test_FD001.txt',  sep=r'\s+', header=None, names=columns)
rul_true = pd.read_csv(DATA_PATH + 'RUL_FD001.txt',   sep=r'\s+', header=None, names=['rul'])

print(f"\n[DATA] Training : {train_df.shape[0]:,} baris | {train_df['unit_number'].nunique()} engine")
print(f"[DATA] Test     : {test_df.shape[0]:,}  baris | {test_df['unit_number'].nunique()} engine")
print(f"[DATA] RUL file : {rul_true.shape[0]} nilai ground-truth")

# ============================================================
# 2. TARGET RUL — TRAINING SET
# ============================================================
max_cycles_train          = train_df.groupby('unit_number')['time_cycles'].transform('max')
train_df['RUL']           = (max_cycles_train - train_df['time_cycles']).clip(upper=MAX_RUL)

# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================
# Sensor yang bervariasi signifikan terhadap degradasi (berdasarkan literatur CMAPSS)
selected_sensors  = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
base_feature_cols = (
    [f'op_setting_{i}' for i in range(1, 4)]
    + [f'sensor_{i}'   for i in selected_sensors]
)

def add_rolling_features(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """
    Tambahkan rolling mean dan rolling std per engine per sensor.
    Tujuan: menangkap tren degradasi jangka pendek.
    """
    df = df.copy()
    for s in selected_sensors:
        col = f'sensor_{s}'
        grp = df.groupby('unit_number')[col]
        df[f'{col}_roll_mean'] = grp.transform(
            lambda x: x.rolling(window, min_periods=1).mean()
        )
        df[f'{col}_roll_std'] = grp.transform(
            lambda x: x.rolling(window, min_periods=1).std().fillna(0)
        )
    return df

print(f"\n[FEAT] Menambahkan rolling features (window={WINDOW_SIZE}) ...")
train_df = add_rolling_features(train_df, window=WINDOW_SIZE)
test_df  = add_rolling_features(test_df,  window=WINDOW_SIZE)

roll_cols    = (
    [f'sensor_{s}_roll_mean' for s in selected_sensors]
    + [f'sensor_{s}_roll_std' for s in selected_sensors]
)
feature_cols = base_feature_cols + roll_cols
print(f"[FEAT] Total fitur: {len(feature_cols)}  "
      f"(3 op_settings + {len(selected_sensors)} sensors + {len(roll_cols)} rolling)")

# ============================================================
# 4. PREPARE TRAIN / TEST SPLIT
# ============================================================
X_train = train_df[feature_cols]
y_train = train_df['RUL']

# Ground truth untuk test: langsung dari RUL_FD001.txt, bukan dihitung ulang
test_last            = test_df.groupby('unit_number').tail(1).copy().reset_index(drop=True)
test_last['RUL_true'] = rul_true['rul'].values.clip(max=MAX_RUL)
X_test_last          = test_last[feature_cols]
y_test_last          = test_last['RUL_true']
engine_ids           = test_last['unit_number'].values

# Normalisasi (untuk Linear Regression dan LSTM)
scaler          = StandardScaler()
X_train_sc      = scaler.fit_transform(X_train)
X_test_last_sc  = scaler.transform(X_test_last)

# ============================================================
# 5. METRIK EVALUASI
# ============================================================
def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    NASA Asymmetric Score — penalti lebih besar untuk prediksi terlambat
    (late prediction lebih berbahaya pada aero engine).
      d < 0  -> under-estimate -> exp(-d/13) - 1
      d >= 0 -> over-estimate  -> exp(d/10) - 1
    """
    d = np.array(y_pred) - np.array(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))

def evaluate_model(y_true, y_pred, name: str = "") -> dict:
    rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae   = float(mean_absolute_error(y_true, y_pred))
    score = nasa_score(y_true, y_pred)
    print(f"  {name:<25} | RMSE: {rmse:7.3f} | MAE: {mae:7.3f} | NASA Score: {score:10.1f}")
    return {'rmse': rmse, 'mae': mae, 'nasa': score}

# ============================================================
# 6. TRAINING MODEL
# ============================================================
print("\n" + "=" * 65)
print("  TRAINING MODELS")
print("=" * 65)

results     = {}   # {model_name: {'rmse', 'mae', 'nasa', 'preds'}}
trained     = {}   # {model_name: model_object}

# ----------------------------------------------------------
# (A) Baseline: Linear Regression
# ----------------------------------------------------------
print("\n[1/5] Linear Regression (Baseline) ...")
lr = LinearRegression()
lr.fit(X_train_sc, y_train)
preds_lr = np.clip(lr.predict(X_test_last_sc), 0, MAX_RUL)
metrics   = evaluate_model(y_test_last, preds_lr, "LR Test (last cycle)")
results['Linear Regression'] = {**metrics, 'preds': preds_lr}
trained['Linear Regression'] = lr

# ----------------------------------------------------------
# (B) Ensemble A: Random Forest
# ----------------------------------------------------------
print("\n[2/5] Random Forest ...")
rf = RandomForestRegressor(
    n_estimators   = 300,
    max_depth      = 15,
    min_samples_split = 5,
    min_samples_leaf  = 2,
    random_state   = 42,
    n_jobs         = -1
)
rf.fit(X_train, y_train)
preds_rf = np.clip(rf.predict(X_test_last), 0, MAX_RUL)
metrics  = evaluate_model(y_test_last, preds_rf, "RF Test (last cycle)")
results['Random Forest'] = {**metrics, 'preds': preds_rf}
trained['Random Forest'] = rf

# ----------------------------------------------------------
# (C) Ensemble B: XGBoost
# ----------------------------------------------------------
print("\n[3/5] XGBoost ...")
xgbm = xgb.XGBRegressor(
    n_estimators      = 500,
    max_depth         = 6,
    learning_rate     = 0.03,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    reg_alpha         = 0.1,
    reg_lambda        = 1.0,
    random_state      = 42,
    verbosity         = 0
)
xgbm.fit(X_train, y_train)
preds_xgb = np.clip(xgbm.predict(X_test_last), 0, MAX_RUL)
metrics   = evaluate_model(y_test_last, preds_xgb, "XGB Test (last cycle)")
results['XGBoost'] = {**metrics, 'preds': preds_xgb}
trained['XGBoost'] = xgbm

# ----------------------------------------------------------
# (D) Ensemble B: LightGBM
# ----------------------------------------------------------
print("\n[4/5] LightGBM ...")
lgbm = lgb.LGBMRegressor(
    n_estimators     = 500,
    max_depth        = 6,
    learning_rate    = 0.03,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    reg_alpha        = 0.1,
    reg_lambda       = 1.0,
    random_state     = 42,
    verbose          = -1
)
lgbm.fit(X_train, y_train)
preds_lgb = np.clip(lgbm.predict(X_test_last), 0, MAX_RUL)
metrics   = evaluate_model(y_test_last, preds_lgb, "LGB Test (last cycle)")
results['LightGBM'] = {**metrics, 'preds': preds_lgb}
trained['LightGBM'] = lgbm

# ----------------------------------------------------------
# (E) Ensemble B: CatBoost
# ----------------------------------------------------------
print("\n[5/5] CatBoost ...")
cat = CatBoostRegressor(
    iterations   = 500,
    depth        = 6,
    learning_rate = 0.03,
    l2_leaf_reg  = 3,
    random_seed  = 42,
    verbose      = False
)
cat.fit(X_train, y_train)
preds_cat = np.clip(cat.predict(X_test_last), 0, MAX_RUL)
metrics   = evaluate_model(y_test_last, preds_cat, "CAT Test (last cycle)")
results['CatBoost'] = {**metrics, 'preds': preds_cat}
trained['CatBoost'] = cat

# ----------------------------------------------------------
# (F) LSTM — opsional
# ----------------------------------------------------------
if USE_LSTM:
    print("\n[+] LSTM (Deep Learning) ...")
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping

        WINDOW = 30

        def create_sequences(data, target, window_size):
            Xs, ys = [], []
            for i in range(len(data) - window_size):
                Xs.append(data[i:i + window_size])
                ys.append(target[i + window_size])
            return np.array(Xs), np.array(ys)

        # Persiapkan sequences per engine (train)
        X_train_lstm_sc = scaler.transform(X_train)
        X_train_seq, y_train_seq = [], []
        for eid in train_df['unit_number'].unique():
            idx = train_df[train_df['unit_number'] == eid].index
            Xe, ye = create_sequences(
                X_train_lstm_sc[train_df.index.get_indexer(idx)],
                y_train.iloc[train_df.index.get_indexer(idx)].values,
                WINDOW
            )
            if len(Xe): X_train_seq.append(Xe); y_train_seq.append(ye)

        X_lstm = np.concatenate(X_train_seq)
        y_lstm = np.concatenate(y_train_seq)

        model_lstm = Sequential([
            LSTM(64, return_sequences=True, input_shape=(WINDOW, X_lstm.shape[2])),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(1)
        ])
        model_lstm.compile(optimizer='adam', loss='mse', metrics=['mae'])
        es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        model_lstm.fit(
            X_lstm, y_lstm,
            validation_split = 0.1,
            epochs           = 80,
            batch_size       = 256,
            callbacks        = [es],
            verbose          = 0
        )
        print("  LSTM training selesai.")
    except ImportError:
        print("  [SKIP] TensorFlow tidak terinstall, LSTM dilewati.")
        USE_LSTM = False

# ============================================================
# 7. PILIH MODEL TERBAIK
# ============================================================
best_name  = min(results, key=lambda k: results[k]['rmse'])
best_preds = results[best_name]['preds']

print("\n" + "=" * 65)
print(f"  MODEL TERBAIK: {best_name}  "
      f"(RMSE={results[best_name]['rmse']:.3f}, "
      f"MAE={results[best_name]['mae']:.3f}, "
      f"NASA={results[best_name]['nasa']:.1f})")
print("=" * 65)

# ============================================================
# 8. TABEL PREDIKSI RUL PER ENGINE
# ============================================================
def maintenance_flag(rul: float) -> str:
    if rul < 15:  return "KRITIS — Maintenance Segera"
    if rul < 30:  return "PERINGATAN — Jadwalkan Maintenance"
    return "AMAN — Masih Bisa Beroperasi"

results_df = pd.DataFrame({
    'Engine'            : engine_ids,
    'True_RUL (cycles)' : y_test_last.values,
    'Pred_RUL (cycles)' : np.round(best_preds, 1),
    'Error (cycles)'    : np.round(best_preds - y_test_last.values, 1),
})
results_df['Rekomendasi'] = results_df['Pred_RUL (cycles)'].apply(maintenance_flag)

print(f"\n  Prediksi RUL menggunakan model: {best_name}\n")
pd.set_option('display.max_rows', 110)
pd.set_option('display.width', 120)
print(results_df.to_string(index=False))

kritis   = (results_df['Pred_RUL (cycles)'] < 15).sum()
peringatan = ((results_df['Pred_RUL (cycles)'] >= 15) & (results_df['Pred_RUL (cycles)'] < 30)).sum()
aman     = (results_df['Pred_RUL (cycles)'] >= 30).sum()
print(f"\n  Ringkasan Fleet:")
print(f"    KRITIS    : {kritis}  engine  (RUL < 15 siklus)")
print(f"    PERINGATAN: {peringatan}  engine  (15 <= RUL < 30 siklus)")
print(f"    AMAN      : {aman} engine  (RUL >= 30 siklus)")

# ============================================================
# 9. VISUALISASI
# ============================================================
print("\n[VIZ] Membuat visualisasi ...")

model_names  = list(results.keys())
rmse_vals    = [results[m]['rmse']  for m in model_names]
mae_vals     = [results[m]['mae']   for m in model_names]
nasa_vals    = [results[m]['nasa']  for m in model_names]
palette      = ['#378ADD', '#1D9E75', '#EF9F27', '#D4537E', '#7F77DD']

fig = plt.figure(figsize=(18, 14))
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# -- 9.1 Bar: RMSE
ax1 = fig.add_subplot(gs[0, 0])
bars = ax1.bar(model_names, rmse_vals, color=palette, edgecolor='white', linewidth=0.5)
ax1.bar_label(bars, fmt='%.2f', fontsize=9, padding=3)
ax1.set_title('RMSE Perbandingan Model', fontsize=11, fontweight='bold')
ax1.set_ylabel('RMSE (siklus)')
ax1.set_ylim(0, max(rmse_vals) * 1.2)
ax1.tick_params(axis='x', rotation=20, labelsize=8)
ax1.grid(axis='y', alpha=0.3)
ax1.spines[['top','right']].set_visible(False)

# -- 9.2 Bar: MAE
ax2 = fig.add_subplot(gs[0, 1])
bars2 = ax2.bar(model_names, mae_vals, color=palette, edgecolor='white', linewidth=0.5)
ax2.bar_label(bars2, fmt='%.2f', fontsize=9, padding=3)
ax2.set_title('MAE Perbandingan Model', fontsize=11, fontweight='bold')
ax2.set_ylabel('MAE (siklus)')
ax2.set_ylim(0, max(mae_vals) * 1.2)
ax2.tick_params(axis='x', rotation=20, labelsize=8)
ax2.grid(axis='y', alpha=0.3)
ax2.spines[['top','right']].set_visible(False)

# -- 9.3 Bar: NASA Score
ax3 = fig.add_subplot(gs[0, 2])
bars3 = ax3.bar(model_names, nasa_vals, color=palette, edgecolor='white', linewidth=0.5)
ax3.bar_label(bars3, fmt='%.0f', fontsize=9, padding=3)
ax3.set_title('NASA Score (lower = better)', fontsize=11, fontweight='bold')
ax3.set_ylabel('NASA Score')
ax3.set_ylim(0, max(nasa_vals) * 1.2)
ax3.tick_params(axis='x', rotation=20, labelsize=8)
ax3.grid(axis='y', alpha=0.3)
ax3.spines[['top','right']].set_visible(False)

# -- 9.4 Scatter: Pred vs True (best model)
ax4 = fig.add_subplot(gs[1, :2])
colors_map = {'KRITIS — Maintenance Segera': '#E24B4A',
              'PERINGATAN — Jadwalkan Maintenance': '#EF9F27',
              'AMAN — Masih Bisa Beroperasi': '#1D9E75'}
for label, color in colors_map.items():
    mask = results_df['Rekomendasi'] == label
    ax4.scatter(
        results_df.loc[mask, 'True_RUL (cycles)'],
        results_df.loc[mask, 'Pred_RUL (cycles)'],
        c=color, alpha=0.75, s=60, edgecolors='white', linewidths=0.5,
        label=label.split(' — ')[0]
    )
ax4.plot([0, MAX_RUL], [0, MAX_RUL], 'k--', lw=1.2, label='Prediksi sempurna', alpha=0.5)
ax4.set_xlabel('True RUL (siklus)')
ax4.set_ylabel('Predicted RUL (siklus)')
ax4.set_title(f'Prediksi vs Aktual RUL — {best_name}', fontsize=11, fontweight='bold')
ax4.legend(fontsize=8)
ax4.grid(alpha=0.2)
ax4.spines[['top','right']].set_visible(False)

# -- 9.5 Pie: Status Fleet
ax5 = fig.add_subplot(gs[1, 2])
sizes  = [kritis, peringatan, aman]
labels = [f'KRITIS\n({kritis})', f'PERINGATAN\n({peringatan})', f'AMAN\n({aman})']
cols   = ['#E24B4A', '#EF9F27', '#1D9E75']
wedges, texts, autotexts = ax5.pie(
    sizes, labels=labels, colors=cols,
    autopct='%1.0f%%', startangle=90,
    textprops={'fontsize': 9},
    wedgeprops={'linewidth': 1, 'edgecolor': 'white'}
)
for at in autotexts: at.set_fontsize(8)
ax5.set_title('Status Fleet (100 Engine)', fontsize=11, fontweight='bold')

# -- 9.6 Histogram: Error distribution
ax6 = fig.add_subplot(gs[2, :])
errors = results_df['Error (cycles)'].values
ax6.hist(errors, bins=25, color='#7F77DD', edgecolor='white', linewidth=0.5, alpha=0.85)
ax6.axvline(0, color='black', lw=1.5, linestyle='--', label='Error = 0')
ax6.axvline(errors.mean(), color='#E24B4A', lw=1.5, linestyle='-.', label=f'Mean error = {errors.mean():.1f}')
ax6.set_xlabel('Prediction Error (siklus) = Pred − True')
ax6.set_ylabel('Jumlah Engine')
ax6.set_title(f'Distribusi Error Prediksi — {best_name}', fontsize=11, fontweight='bold')
ax6.legend(fontsize=9)
ax6.grid(axis='y', alpha=0.3)
ax6.spines[['top','right']].set_visible(False)

fig.suptitle(
    'NASA CMAPSS FD001 — Predictive Maintenance: Estimasi Sisa Umur Mesin Turbin',
    fontsize=14, fontweight='bold', y=1.01
)

out_fig = OUTPUT_PATH + 'predictive_maintenance_results.png'
plt.savefig(out_fig, dpi=150, bbox_inches='tight')
plt.show()
print(f"[VIZ] Grafik disimpan ke: {out_fig}")

# ============================================================
# 10. RINGKASAN AKHIR
# ============================================================
print("\n" + "=" * 65)
print("  RINGKASAN PERFORMA MODEL (Test Set — Last Cycle per Engine)")
print("=" * 65)
df_summary = pd.DataFrame([
    {'Model': m, 'RMSE': f"{v['rmse']:.3f}", 'MAE': f"{v['mae']:.3f}", 'NASA Score': f"{v['nasa']:.1f}"}
    for m, v in results.items()
]).sort_values('RMSE').reset_index(drop=True)
print(df_summary.to_string(index=False))
print(f"\n  Pemenang: {best_name}")
print("=" * 65)
print("\n  Interpretasi RUL:")
print("  - RUL = 0         → Mesin sudah harus maintenance SEKARANG")
print("  - RUL 1–14        → KRITIS: jadwalkan maintenance dalam waktu dekat")
print("  - RUL 15–29       → PERINGATAN: rencanakan maintenance segera")
print("  - RUL 30+         → AMAN: mesin masih dapat beroperasi normal")
print("=" * 65)
print("  SELESAI")
print("=" * 65)
