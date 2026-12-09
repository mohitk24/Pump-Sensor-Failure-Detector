# %% Packages
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold, cross_val_score
from xgboost import XGBClassifier
import joblib
from pathlib import Path

# %% Load the sensor data
df = pd.read_csv(r"C:\Users\mohit\Projects\Sensors\sensors.csv", index_col = 0)
df.head()

# %% Identify missing values
pd.DataFrame(df.isnull().sum(), columns = ['Missing Values'])

# %% Drop columns where >30% of data is missing
df.drop(columns = df.columns[(df.isnull().sum()/len(df)*100) > 30].tolist(), inplace = True)

# Handle remaining missing values using forward and backward fill
df.iloc[:, 1:-1] = df.iloc[:, 1:-1].ffill().bfill()

# %% Check the distribution of the target variable
df['machine_status'].value_counts()

# %% Convert timestamp strings to datetime
df['timestamp'] = pd.to_datetime(df['timestamp'])

# List of sensor columns for analysis
df = df.sort_values('timestamp').reset_index(drop = True)
sensor_cols = [col for col in df.columns if col not in ['timestamp', 'machine_status']]

# %% Prepare masks for different machine statuses
idx = np.arange(len(df))
normal = df['machine_status'] == 'NORMAL'
recovering = df['machine_status'] == 'RECOVERING'
broken = df['machine_status'] == 'BROKEN'

n = len(sensor_cols)
fig, axes = plt.subplots(n, 1, figsize = (10, n*2.5))

fig.suptitle('Time-series for each sensor', fontsize = 16, fontweight = 'bold', y = 0.997)

for i, col in enumerate(sensor_cols):
    ax = axes[i]
    y_vals = df[col].values

    # For NORMAL status
    ax.plot(idx[normal], y_vals[normal], color = 'grey', linewidth = 0.6, alpha = 0.85, zorder = 1)

    # For RECOVERING status
    rec_idx = np.where(recovering)[0]
    if len(rec_idx):
        breaks = np.where(np.diff(rec_idx) > 1)[0] + 1
        segments = np.split(rec_idx, breaks)
        for seg in segments:
           if len(seg) > 0:
              ax.plot(seg, y_vals[seg], color = 'black', linewidth = 1.8, zorder = 2)

    # For BROKEN status
    brk_idx = np.where(broken)[0]
    if len(brk_idx):
       ax.scatter(brk_idx, y_vals[brk_idx], marker='x', color = 'red', s = 60, linewidths = 1.5, zorder = 3)

    ax.set_title(f'{col}', fontsize = 10, fontweight = 'bold')
    ax.set_ylabel('Value')
    ax.grid(True, linewidth = 0.3, alpha = 0.4)

# Legend
legend_handles = [
   mlines.Line2D([], [], color = 'grey',  linewidth = 1.0, label = 'NORMAL'),
   mlines.Line2D([], [], color = 'black', linewidth = 2.0, label = 'RECOVERING'),
   mlines.Line2D([], [], color = 'red',   marker = 'x', linestyle = 'None', markersize = 10, label = 'BROKEN'),
]
fig.legend(handles = legend_handles, loc = 'upper right', title = 'Machine Status', bbox_to_anchor = (0.98, 1.0))

# Adjust spacing between subplots
plt.subplots_adjust(top = 0.99, hspace = 0.6)
plt.show()

# %% Encode machine status into numerical labels
status = {'NORMAL': 0, 'RECOVERING': 1, 'BROKEN': 2}
df['machine_status'] = df['machine_status'].map(status).astype(int)

# %% Correlation matrix of the sensor data
corr = df.drop(['timestamp'], axis = 1).corr()
mask = np.triu(np.ones_like(corr, dtype = bool), k = 1) # Displays only lower triangle
fig, ax = plt.subplots(figsize = (18, 18))

sns.heatmap(
   corr, mask = mask, cmap = 'coolwarm', vmin = -1, vmax = 1, annot = True,
   cbar = True, square = True, linewidths = 0.2, ax = ax, fmt = '.1f',
   annot_kws = {'size': 8}
)
plt.tight_layout()

ax.set_title('Correlation Heatmap between pump sensors readings', fontsize = 16)
plt.show()

# %% Warning horizon: warn this many rows (minutes) before a failure
H = 60

# Mark BROKEN rows
broken = (df['machine_status'] == 2).astype(int)

# Target = 1 if a BROKEN row occurs within the next H rows
future_break = broken.shift(-1)[::-1].rolling(H, min_periods = 1).max()[::-1].fillna(0)
df['will_fail'] = future_break.astype(int)

print(df['will_fail'].value_counts())

# %% Features use only past rows, so there is no future leakage
parts = [df[sensor_cols].add_suffix('_now')]

for w in [30, 120]:
    r = df[sensor_cols].rolling(w, min_periods = 1)
    parts.append(r.mean().add_suffix(f'_mean{w}'))
    parts.append(r.std().add_suffix(f'_std{w}'))

# Change compared to 30 rows ago (lag feature)
parts.append(df[sensor_cols].diff(30).add_suffix('_diff30'))

X_all = pd.concat(parts, axis = 1)
print(X_all.shape)

# %% Row positions of the failures
break_idx = df.index[df['machine_status'] == 2].to_numpy()
print("Failures found:", len(break_idx))

# Keep the last 2 failures completely unseen for testing
n_train_fail = len(break_idx) - 2
split_pos = (break_idx[n_train_fail - 1] + break_idx[n_train_fail])//2

# Use only NORMAL rows (we want to warn while the machine still looks normal)
normal_rows = df['machine_status'] == 0
train_mask = normal_rows & (df.index < split_pos - H)
test_mask = normal_rows & (df.index >= split_pos)

X_train, y_train = X_all[train_mask], df.loc[train_mask, 'will_fail']
X_test, y_test = X_all[test_mask], df.loc[test_mask, 'will_fail']

print("Train positives:", y_train.sum(), "| Test positives:", y_test.sum())

# %% Failures are rare, so give the positive class a higher weight
spw = (y_train == 0).sum() / (y_train == 1).sum()

ew_model = XGBClassifier(
   n_estimators = 300, max_depth = 4, learning_rate = 0.05,
   subsample = 0.8, colsample_bytree = 0.5,
   scale_pos_weight = spw, eval_metric = 'aucpr', random_state = 42
)

ew_model.fit(X_train, y_train)

# %% Evaluate the model on the test set
proba = ew_model.predict_proba(X_test)[:, 1]

# Alert threshold: lower = earlier warnings but more false alarms
thr = 0.5
pred = (proba >= thr).astype(int)

print(classification_report(y_test, pred, zero_division = 0))
print(f"PR-AUC: {average_precision_score(y_test, proba):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")

# %% For each failure, find the first alert in the H rows before it
alerts = pd.Series(pred, index = X_test.index)
test_breaks = break_idx[break_idx >= split_pos]

# For each failure, find the first alert in the H rows before it
for b in test_breaks:
   window = alerts.loc[b - H : b - 1]
   hits = window[window == 1]
   if len(hits):
      print(f"Failure at row {b}: first warning {b - hits.index[0]} min before")
   else:
      print(f"Failure at row {b}: MISSED")

false_alarms = ((pred == 1) & (y_test.values == 0)).sum()
print(f"False alarm rows: {false_alarms} of {(y_test == 0).sum()} normal rows")

# %% Normal baseline from training rows
base = df.loc[train_mask, sensor_cols]
mu, sd = base.mean(), base.std().replace(0, 1)

# Abnormality per row = average absolute z-score across all sensors
abn = ((df[sensor_cols] - mu)/sd).abs().mean(axis = 1)

# Average abnormality in time bins before each failure (minutes before)
bins = [(1440, 720), (720, 360), (360, 120), (120, 0)]
rows = []
for b in break_idx:
   row = {'failure_row': b}
   for s, e in bins:
      row[f'{s}-{e} min'] = abn.loc[max(b - s, 0):b - e - 1].mean()
   rows.append(row)

print(pd.DataFrame(rows).round(2))

# %% How abnormal do normal training rows get?
normal_abn = abn[train_mask]
p95, p99 = normal_abn.quantile([0.95, 0.99])
print(f"Normal rows: 95th pct = {p95:.2f}, 99th pct = {p99:.2f}")

# Share of the last 120 min before each failure above those levels
for b in break_idx:
   last = abn.loc[b - 120:b - 1]
   print(f"Failure {b}: {(last > p95).mean()*100:.0f}% above p95, {(last > p99).mean()*100:.0f}% above p99")

# %% Average z-score of each sensor in the last 120 min before each failure
z = (df[sensor_cols] - mu) / sd
tbl = pd.DataFrame({b: z.loc[b - 120:b - 1].mean() for b in break_idx})

# Count in how many failures each sensor shifts by more than 1 std
consistent = (tbl.abs() > 1).sum(axis = 1).sort_values(ascending = False)
print(consistent.head(10))

# %% Average z-score of two sensors in time bins before each failure
bins = [(720, 360), (360, 120), (120, 0)]
for s in ['sensor_01', 'sensor_13']:
   rows = []
   for b in break_idx:
    row = {'failure_row': b}
    for a, e in bins:
       row[f'{a}-{e} min'] = z[s].loc[max(b - a, 0):b - e - 1].mean()
    rows.append(row)
   print(s)
   print(pd.DataFrame(rows).round(2), "\n")

# %% How often do normal training rows look like the pre-failure pattern?
normal_z = z.loc[train_mask]
print("sensor_01 below -1:", f"{(normal_z['sensor_01'] < -1).mean()*100:.1f}% of normal rows")
print("sensor_13 above +1:", f"{(normal_z['sensor_13'] > 1).mean()*100:.1f}% of normal rows")

# %% Block-based split
blk_id = np.arange(len(df))//1000

for offset in range(5):
   is_test = (blk_id%5) == offset
   if df.loc[is_test, 'machine_status'].nunique() == 3:
      break

train_df, test_df = df[~is_test], df[is_test]

X_train, y_train = train_df[sensor_cols], train_df['machine_status']
X_test, y_test = test_df[sensor_cols], test_df['machine_status']

# Normalizing the sensor values
scaler = StandardScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_train), columns = sensor_cols)
X_test = pd.DataFrame(scaler.transform(X_test), columns = sensor_cols)

# %% Extreme Gradient Boosting
xgb_model = XGBClassifier()

sample_weights = compute_sample_weight(class_weight = 'balanced', y = y_train)

xgb_model.fit(X_train, y_train, sample_weight = sample_weights)

# Predictions
y_pred = xgb_model.predict(X_test)
y_prob = xgb_model.predict_proba(X_test)

# Metrics
acc_xgb = accuracy_score(y_test, y_pred)
f1_xgb = f1_score(y_test, y_pred, average = 'weighted')
auc_xgb = roc_auc_score(y_test, y_prob, multi_class = 'ovr', average = 'weighted', labels = [0, 1, 2])

# Classification report
print(f"Classification Report:\n{classification_report(y_test, y_pred)}")

plt.figure(figsize = (6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot = True, fmt = 'd', cmap = 'Blues')
plt.title(f'Confusion Matrix')
plt.show()

print(f"\nAccuracy score: {acc_xgb*100:.4f}%")
print(f"Weighted F1 score: {f1_xgb:.6f}")
print(f"ROC-AUC: {auc_xgb:.8f}")

# %% Feature Selection & Evaluation
top_n = 9

# Feature importances from the trained model (already fitted with sample weights)
scores = xgb_model.feature_importances_

# Top N sensors
importance_data = pd.DataFrame({'Sensor': X_train.columns, 'Score': scores})
df_imp = importance_data.sort_values(by = 'Score', ascending = False).head(top_n)

# Plot the top N sensors
plt.figure(figsize = (10, 6))
sns.barplot(x = 'Score', y = 'Sensor', data = df_imp, hue = 'Sensor', palette = 'viridis', legend = False)
plt.title(f'Top {top_n} sensors (XGBoost)')
plt.show()

# Keep only the top features
top_features = df_imp['Sensor'].tolist()
X_train_top = X_train[top_features]
X_test_top = X_test[top_features]

# Sample weights for the training data
sample_weights_top = compute_sample_weight(class_weight = 'balanced', y = y_train)

# %% Group rows into blocks of 1000 so neighbouring rows stay in the same fold
groups = blk_id[~is_test]
gkf = GroupKFold(n_splits = 5)

cv_model = XGBClassifier(random_state = 42)

cv_acc = cross_val_score(
   cv_model, X_train_top, y_train, cv = gkf, groups = groups,
   scoring = 'accuracy', params = {'sample_weight': sample_weights_top}
)
cv_f1 = cross_val_score(
   cv_model, X_train_top, y_train, cv = gkf, groups = groups,
   scoring = 'f1_weighted', params = {'sample_weight': sample_weights_top}
)

print(f"Cross-validation on top {top_n} sensors")
print(f"Cross-validated Accuracy: {cv_acc.mean()*100:.6f}%")
print(f"Cross-validated weighted F1: {cv_f1.mean():.6f}")

# %% Train and Test Final Model on Top Features
final_xgb = XGBClassifier(random_state = 42)
final_xgb.fit(X_train_top, y_train, sample_weight = sample_weights_top)

# Predictions
y_pred_top = final_xgb.predict(X_test_top)
y_prob_top = final_xgb.predict_proba(X_test_top)

# Metrics
acc_xgb_top = accuracy_score(y_test, y_pred_top)
f1_xgb_top = f1_score(y_test, y_pred_top, average = 'weighted', zero_division = 0)

if len(np.unique(y_test)) == 3:
   auc_xgb_top = roc_auc_score(
      y_test, y_prob_top, multi_class = 'ovr',
      average = 'weighted', labels = [0, 1, 2]
  )
else:
   auc_xgb_top = float('nan')
   print("Warning: test set does not have all 3 classes. ROC-AUC skipped.")

# Classification report
print(f"Classification Report:\n{classification_report(y_test, y_pred_top)}")

# Confusion matrix for top features model
plt.figure(figsize = (6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_top, labels = [0, 1, 2]), annot = True, fmt = 'd', cmap = 'Blues')
plt.title(f'Confusion Matrix (Top {top_n} Sensors)')
plt.show()

print(f"\nTop {top_n} Features Test Accuracy: {acc_xgb_top*100:.4f}%")
print(f"Top {top_n} Features Weighted F1: {f1_xgb_top:.6f}")
print(f"Top {top_n} Features ROC-AUC: {auc_xgb_top}")

# %% Use top features for anomaly detection
features = top_features

# Compute baseline statistics (mean and std) on NORMAL training rows only
normal_tr = train_df.loc[train_df['machine_status'] == 0, features]
base_mu = normal_tr.mean()
base_sd = normal_tr.std().replace(0, 1)

# Function to calculate average absolute z-score anomaly score
def anomaly_score(d):
   return ((d[features] - base_mu) / base_sd).abs().mean(axis=1)

# Calculate abnormality score threshold using the 99th percentile of normal training rows
train_anom_scores = anomaly_score(normal_tr)
anom_thr = train_anom_scores.quantile(0.99)
print(f"99th percentile Anomaly Threshold: {anom_thr:.4f}")

# %% Evaluate the anomaly detector on the complete dataset
df_eval = df.copy()
df_eval['anomaly_score'] = anomaly_score(df_eval)
df_eval['detected_anomaly'] = (df_eval['anomaly_score'] > anom_thr).astype(int)

# Show anomaly detection rate across different machine statuses
for status_name, status_code in {'NORMAL': 0, 'RECOVERING': 1, 'BROKEN': 2}.items():
   sub = df_eval[df_eval['machine_status'] == status_code]
   detection_rate = sub['detected_anomaly'].mean() * 100
   print(f"Status: {status_name:10} | Anomaly Detection Rate: {detection_rate:.2f}% ({sub['detected_anomaly'].sum()} out of {len(sub)} rows)")

# %% Combined alert on test rows: XGBoost status first, then the anomaly flag
labels = {0: 'NORMAL', 1: 'RECOVERING', 2: 'BROKEN'}
test_scores = anomaly_score(test_df).to_numpy()
alert_test = np.where(y_pred_top == 2, 'FAILURE',
             np.where(y_pred_top == 1, 'RECOVERING',
             np.where(test_scores > anom_thr, 'UNUSUAL', 'NORMAL')))
print(pd.crosstab(test_df['machine_status'].map(labels).values, alert_test))

# %% Scaler for the top sensors only
scaler_top = StandardScaler().fit(train_df[top_features])

# Typical values used if a reading is missing
fill_values = train_df[top_features].median().to_dict()

# Test metrics shown in the app sidebar
def clean(v):
   return None if v != v else round(float(v), 4)

metrics = {"accuracy": clean(acc_xgb_top), "weighted_f1": clean(f1_xgb_top), "roc_auc": clean(auc_xgb_top)}

# %% Severe threshold
severe_thr = float(train_anom_scores.quantile(0.999))
print(f"Unusual threshold: {anom_thr:.2f} | Severe threshold: {severe_thr:.2f}")

# Test rows above the severe threshold, by real status
severe_test = test_scores > severe_thr
print(pd.Series(severe_test).groupby(test_df['machine_status'].map(labels).values).agg(['sum', 'count']))

# %% Real example readings stored inside the joblib (picked at random from the test set)
examples = {}
for code, name in labels.items():
    rows = test_df[test_df['machine_status'] == code]
    if len(rows):
        r = rows.sample(1, random_state = 1).iloc[0]
        examples[f"Real {name} reading"] = {f: float(r[f]) for f in top_features}

# %% Save the bundle
OUT = Path(r"C:\Users\mohit\Projects\Sensors")

bundle = {
    "model": final_xgb,
    "scaler": scaler_top,
    "top_features": top_features,
    "baseline_mean": base_mu,
    "baseline_std": base_sd,
    "anomaly_threshold": float(anom_thr),
    "severe_threshold": severe_thr,
    "labels": labels,
    "fill_values": fill_values,
    "metrics": metrics,
    "examples": examples,
}

joblib.dump(bundle, OUT / "model.joblib")

# %% Load the saved bundle and define the detection function
bundle = joblib.load(OUT / "model.joblib")

def run_detection(raw, bundle):
    feats = bundle['top_features']
    X = raw.reindex(columns = feats).astype(float)
    X = X.fillna(pd.Series(bundle['fill_values']))

    # XGBoost status probabilities
    Xs = pd.DataFrame(bundle['scaler'].transform(X), columns = feats)
    proba = bundle['model'].predict_proba(Xs)
    pred = proba.argmax(axis = 1)

    # Anomaly score: distance of the sensors from normal behaviour
    score = ((X - bundle['baseline_mean'])/bundle['baseline_std']).abs().mean(axis = 1).to_numpy()
    unusual = score > bundle['anomaly_threshold']
    severe = score > bundle['severe_threshold']

    # XGBoost recovering first, then BROKEN or a very high score, then the unusual flag
    alert = np.where(pred == 1, 'RECOVERING',
            np.where((pred == 2) | severe, 'FAILURE',
            np.where(unusual, 'UNUSUAL', 'NORMAL')))

    return pd.DataFrame({'alert': alert, 'anomaly_score': score, 'p_normal': proba[:, 0],
                         'p_recovering': proba[:, 1], 'p_broken': proba[:, 2]})

# %% Sample detection
parts = []

for code in [0, 1, 2]:
    rows = test_df[test_df['machine_status'] == code]
    parts.append(rows.sample(min(5, len(rows)), random_state = 1))
sample = pd.concat(parts)

out = run_detection(sample[top_features], bundle)
show = pd.DataFrame({
    'timestamp': sample['timestamp'].values,
    'actual': sample['machine_status'].map(labels).values,
    'alert': out['alert'].values,
    'anomaly_score': out['anomaly_score'].round(2).values,
    'fault_prob': (1 - out['p_normal']).round(3).values,
})
print(show.to_string(index = False))

# %% Plot the detection
broken_pos = test_df.index[test_df['machine_status'] == 2]
if len(broken_pos):
    b = broken_pos[0]
    win = test_df[(test_df.index >= b - 300) & (test_df.index <= b + 300)]
    wout = run_detection(win[top_features], bundle)
    xw = np.arange(len(win))
    alert_w = wout['alert'].to_numpy()
    score_w = wout['anomaly_score'].to_numpy()

    fig, ax = plt.subplots(figsize = (12, 4))
    ax.plot(xw, score_w, color = 'grey', linewidth = 0.8, label = 'Anomaly score')
    ax.axhline(bundle['anomaly_threshold'], color = 'orange', linestyle = '--', label = 'Alert threshold')
    ax.fill_between(xw, 0, 1, where = alert_w == 'FAILURE', transform = ax.get_xaxis_transform(),
                    color = 'red', alpha = 0.3, label = 'Failure detected')
    ax.fill_between(xw, 0, 1, where = alert_w == 'RECOVERING', transform = ax.get_xaxis_transform(),
                    color = 'blue', alpha = 0.2, label = 'Recovering')
    actual = (win['machine_status'] == 2).to_numpy()
    ax.scatter(xw[actual], score_w[actual], marker = 'x', color = 'black', s = 80, label = 'Actual failure')
    ax.set_title('Detection around a real failure (unseen data)')
    ax.set_xlabel('Reading number')
    ax.set_ylabel('Anomaly score')
    ax.legend(loc = 'upper left')
    plt.show()

# %% Try single readings
def detect_one(values):
    r = run_detection(pd.DataFrame([values]), bundle).iloc[0]
    print(f"{r['alert']} | anomaly score {r['anomaly_score']:.2f} | fault probability {1 - r['p_normal']:.1%}")

for name, vals in bundle['examples'].items():
    print(name, '->', end = ' ')
    detect_one(vals)