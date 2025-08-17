#--------------------
#import libraries
#--------------------

import uproot
import awkward as ak
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#-----------------------------
# importing files
#-----------------------------

file1 = "/content/drive/My Drive/Run3Summer22EE_DYJetsToLL_M-50_TuneCP5_13p6TeV_1(1).root"
tree2 = uproot.open(file1)

file = "/content/drive/My Drive/Run3Summer22EE_GluGluHtoZZto4L_M-125_TuneCP5_13p6TeV.root"
tree1 = uproot.open(file)

#-------------------------------------------
#preprocessing files
#---------------------------------------------
raw1 = tree1["Events"].arrays(library = "ak")
raw2 = tree2["Events"].arrays(library = "ak")
selected_features = ['Muon_dxy','Muon_dz','Muon_pfRelIso03_all','nMuon','Muon_pt','Muon_eta','Muon_phi','Muon_mass','Muon_tightId','Muon_mvaId','Muon_nTrackerLayers','Muon_charge']

sig = ak.to_dataframe(raw1[selected_features]).astype(float)
bkg = ak.to_dataframe(raw2[selected_features]).astype(float)
sig["Muon_pt_sum"] = sig.groupby("entry")["Muon_pt"].transform("sum")
sig["Muon_eta_max"] = sig.groupby("entry")["Muon_eta"].transform("max")
sig["nMuon_sum"] = sig.groupby("entry")["nMuon"].transform("sum")

bkg["Muon_pt_sum"] = bkg.groupby("entry")["Muon_pt"].transform("sum")
bkg["Muon_eta_max"] = bkg.groupby("entry")["Muon_eta"].transform("max")
bkg["nMuon_sum"] = bkg.groupby("entry")["nMuon"].transform("sum")

from math import cosh,cos
def calculate_higgs_invariant_mass(sig):
  def to_4vector(pt,eta,phi,mass):
    px = pt*np.cos(phi)
    py = pt*np.sin(phi)
    pz = pt*np.sinh(eta)

    e = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
    return px,py,pz,e
  event_masses = {}
  sig = sig.reset_index()
  for event,group in sig.groupby("entry"):
    total_e = 0
    total_px = 0
    total_py = 0
    total_pz = 0

    for index,row in group.iterrows():
      px,py,pz,e = to_4vector(row["Muon_pt"],row["Muon_eta"],row["Muon_phi"],row["Muon_mass"])
      total_e += e
      total_px += px
      total_py += py
      total_pz += pz
    mass_squared = total_e**2 - (total_px**2 + total_py**2 + total_pz**2)

    if mass_squared < 0 and mass_squared > -1e-10:
      mass_squared = 0

    mass = np.sqrt(mass_squared) if mass_squared >=0 else np.nan

    event_masses[event] = mass
  result_sig = sig.copy()

  result_sig["higgs_mass"] = result_sig["entry"].map(event_masses)
  return result_sig,event_masses

def plot_higgs_mass(event_masses, bins = 100, range = (0,200)):
  plt.figure(figsize = (10,6))
  n,bins,patches = plt.hist(list(event_masses.values()), bins = bins, range = range,alpha = 0.7, color= "skyblue")
  plt.axvline(x = 125, color = 'red',linestyle = '--', label = 'sm higgs (125 gev)')
  plt.xlabel('Invariant Mass ')
  plt.ylabel('Number of Events')
  plt.legend()
  plt.show()

sig_mass, event_masses = calculate_higgs_invariant_mass(sig)

from math import cosh,cos
def calculate_higgs_invariant_mass(bkg):
  def to_4vector(pt,eta,phi,mass):
    px = pt*np.cos(phi)
    py = pt*np.sin(phi)
    pz = pt*np.sinh(eta)

    e = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
    return px,py,pz,e
  event_masses = {}
  bkg = bkg.reset_index()
  for event,group in bkg.groupby("entry"):
    total_e = 0
    total_px = 0
    total_py = 0
    total_pz = 0

    for index,row in group.iterrows():
      px,py,pz,e = to_4vector(row["Muon_pt"],row["Muon_eta"],row["Muon_phi"],row["Muon_mass"])
      total_e += e
      total_px += px
      total_py += py
      total_pz += pz
    mass_squared = total_e**2 - (total_px**2 + total_py**2 + total_pz**2)

    if mass_squared < 0 and mass_squared > -1e-10:
      mass_squared = 0

    mass = np.sqrt(mass_squared) if mass_squared >=0 else np.nan

    event_masses[event] = mass
  result_bkg = bkg.copy()

  result_bkg["higgs_mass"] = result_bkg["entry"].map(event_masses)
  return result_bkg,event_masses

def plot_higgs_mass(event_masses, bins = 100, range = (0,200)):
  plt.figure(figsize = (10,6))
  n,bins,patches = plt.hist(list(event_masses.values()), bins = bins, range = range,alpha = 0.7, color= "skyblue")
  plt.axvline(x = 125, color = 'red',linestyle = '--', label = 'sm higgs (125 gev)')
  plt.xlabel('Invariant Mass ')
  plt.ylabel('Number of Events')
  plt.legend()
  plt.show()

bkg_df, bkg_masses = calculate_higgs_invariant_mass(bkg)

df = {}
df['sig'] = sig_mass
df['bkg'] = bkg_df
df['sig']['label'] = np.ones(len(df['sig']))
df['bkg']['label'] = np.zeros(len(df['bkg']))
df_sig = df["sig"]
df_bkg = df["bkg"]
columns = df_sig.columns
fig,axes = plt.subplots(nrows=5,ncols=4,figsize=(16,12))
axes = axes.flatten()
for i,col in enumerate(columns):
  ax = axes[i]
  ax.hist(df_sig[col],bins = 100, alpha = 0.5, color = "blue",label = "signal",density = True)
  ax.hist(df_bkg[col],bins = 100, alpha = 0.5, color = "red",label = "background",density = True)
  ax.set_title(col)
  ax.set_xlabel("value")
  ax.set_ylabel("Density")
  ax.legend()
plt.tight_layout()
plt.show()

print(df['sig'].isna().sum())
print(df['bkg'].isna().sum())
print(df['sig'].isnull().sum())
print(df['bkg'].isnull().sum())

df_all = pd.concat([df_sig,df_bkg])
df_All = df_all.drop(columns = ['entry','subentry','Muon_mass','Muon_tightId','Muon_mvaId','Muon_nTrackerLayers','Muon_charge'])

NDIM = df_All.shape[1]
dataset = df_All.values
x = dataset[:,0:(NDIM-1)]
y = dataset[:,-1]

from sklearn.model_selection import train_test_split
(x_train,x_val_and_test,y_train,y_val_and_test) = train_test_split(x,y,train_size = 0.5,random_state=42)

print("x_train shape:",x_train.shape)
print("x_val_and_test shape:",x_val_and_test.shape)
print("y_train shape:",y_train.shape)
print("y_val_and_test shape:",y_val_and_test.shape)

(x_test,x_val,y_test,y_val) = train_test_split(x_val_and_test,y_val_and_test,train_size = 0.5,random_state=42)
print("x_train shape:",x_train.shape)
print("x_test shape:",x_test.shape)
print("x_val shape:",x_val.shape)
print("y_train shape:",y_train.shape)
print("y_test shape:",y_test.shape)
print("y_val shape:",y_val.shape)

#--------------------------------------
#standardization
#--------------------------------------
from sklearn.preprocessing import StandardScaler
print("Before standardization:")
print("x_train mean:",x_train.mean(axis = 0).round(2),"std:",x_train.std(axis =0).round(2))
print("x_test mean:",x_test.mean(axis = 0).round(2),"std:",x_test.std(axis =0).round(2))
print("x_val mean:",x_val.mean(axis = 0).round(2),"std:",x_val.std(axis =0).round(2))


scaler = StandardScaler().fit(x_train)
X_train = scaler.transform(x_train)
X_test = scaler.transform(x_test)
X_val = scaler.transform(x_val)

print("After standardization:")
print("After standardization:")
print("x_train mean:",X_train.mean(axis = 0).round(2),"std:",X_train.std(axis =0).round(2))
print("x_test mean:",X_test.mean(axis = 0).round(2),"std:",X_test.std(axis =0).round(2))
print("x_val mean:",X_val.mean(axis = 0).round(2),"std:",X_val.std(axis =0).round(2))

#-------------------------------------------
#weight normalization
#--------------------------------------------
import numpy as np

# Assume all events have equal initial weights
weights_train = np.ones_like(y_train, dtype=float)
weights_val = np.ones_like(y_val, dtype=float)

# Print sums before normalization
print("Sum of training signal weights before normalization:", weights_train[y_train == 1].sum())
print("Sum of training background weights before normalization:", weights_train[y_train == 0].sum())
print("Sum of validation signal weights before normalization:", weights_val[y_val == 1].sum())
print("Sum of validation background weights before normalization:", weights_val[y_val == 0].sum(), "\n")

# Normalize weights to balance signal and background
weights_train[y_train == 0] *= len(weights_train) / weights_train[y_train == 0].sum()
weights_train[y_train == 1] *= len(weights_train) / weights_train[y_train == 1].sum()
weights_val[y_val == 0] *= len(weights_val) / weights_val[y_val == 0].sum()
weights_val[y_val == 1] *= len(weights_val) / weights_val[y_val == 1].sum()

# Print sums after normalization
print("Sum of training signal weights after normalization:", weights_train[y_train == 1].sum())
print("Sum of training background weights after normalization:", weights_train[y_train == 0].sum())
print("Sum of validation signal weights after normalization:", weights_val[y_val == 1].sum())
print("Sum of validation background weights after normalization:", weights_val[y_val == 0].sum())

#-----------------------------------------------
# structure of Neural Networks
#--------------------------------------------
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, LeakyReLU
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# Define Input Layer (12 features as per thesis)
inputs = Input(shape=(12,), name="Input")

# Hidden Layer (1024 units, L2 regularization, BatchNorm, LeakyReLU, Dropout=0.2)
x = Dense(1024, kernel_regularizer=l2(0.0001), name="Hidden")(inputs)
x = BatchNormalization()(x)
x = LeakyReLU()(x)
x = Dropout(0.2)(x)

# Output Layer (1 unit, sigmoid activation for binary classification)
outputs = Dense(1, activation="sigmoid", name="Output")(x)

# Build Model
model = Model(inputs=inputs, outputs=outputs)

# Compile Model
model.compile(
    loss="binary_crossentropy",
    optimizer=Adam(learning_rate=0.001),
    metrics=["accuracy"]
)

model.summary()

# Compute Class Weights (for imbalanced data)
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}

# Early Stopping (patience = 5 as per thesis)
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)

# Train Model
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=64,
    class_weight=class_weight_dict,
    callbacks=[early_stopping]
)
#-------------------------------
# roc auc curve
#-------------------------------
fig, ax = plt.subplots(figsize = (10,6))
ax.plot(history.history["loss"],label = "Training Loss",color = "tab:blue")
ax.plot(history.history["val_loss"],label = "Validation Loss",color = "tab:blue",ls = "--")
ax.set_ylabel("Loss")
ax.set_xlabel("Epochs")
ax.tick_params(width = 2,grid_alpha = 0.5, labelsize = 12,axis = "y", labelcolor = "tab:blue")
ax.tick_params(width = 2,grid_alpha = 0.5, labelsize = 12)
ax.grid(True, axis = "y")

ax2 = ax.twinx()
ax2.set_ylabel("ROC AUC", color = "tab:orange")
ax2.tick_params(width = 2, grid_alpha = 0.5, labelsize = 12, axis = "y",labelcolor = "tab:orange")
ax2.plot(history.history["accuracy"],lw = 2,color = "tab:orange")
ax2.plot(history.history["val_accuracy"],lw = 2,color = "tab:orange",ls = "--")
ax2.plot([],[],color = "black",label = "training set")
ax2.plot([],[],color = "black",ls = "--",label = "validation set")
ax2.legend(loc = "upper right")
fig.tight_layout()
plt.show()

y_pred_test = model.predict(X_test).flatten()
y_pred_train = model.predict(X_train).flatten()

print("y_pred_test:", y_pred_test)
print("y_pred_train:", y_pred_train)

# Convert probabilities to binary predictions (threshold = 0.5)
y_pred_test_binary = (y_pred_test > 0.5).astype(int)
y_pred_train_binary = (y_pred_train > 0.5).astype(int)

print("y_pred_test (binary):", y_pred_test_binary)
print("y_pred_train (binary):", y_pred_train_binary)

#-----------------------------
# confusion matrix
#-----------------------------
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm_test = confusion_matrix(y_test, y_pred_test_binary)
cm_train = confusion_matrix(y_train, y_pred_train_binary)

print("Confusion Matrix (Test):\n", cm_test)
print("Confusion Matrix (Train):\n", cm_train)

import matplotlib.pyplot as plt

# Display Test Set Confusion Matrix
disp_test = ConfusionMatrixDisplay(confusion_matrix=cm_test)
disp_test.plot(cmap='Blues')
plt.title("Confusion Matrix - Test Set")
plt.show()

# Display Train Set Confusion Matrix
disp_train = ConfusionMatrixDisplay(confusion_matrix=cm_train)
disp_train.plot(cmap='Blues')
plt.title("Confusion Matrix - Train Set")
plt.show()

#--------------------------
# roc curve
#--------------------------
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
fpr_test, tpr_test, _ = roc_curve(y_true=y_test, y_score=y_pred_test)
fpr_train, tpr_train, _ = roc_curve(y_true=y_train, y_score=y_pred_train)
plt.plot(fpr_test, tpr_test, color='tab:blue', lw=2, ls="--", label=f"Test set")
plt.plot(fpr_train, tpr_train, color='tab:orange', lw=2, ls=":",label=f"Training set")
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()

#------------------------------
# NN score plot
#------------------------------
from math import sqrt
from math import log

def compare_train_test(
    y_pred_train, y_train, y_pred, y_test, high_low=(0,1),
    bins=30,xlabel="", ylabel="Arbitrary units", title="",
    weights_train=np.array([]), weights_test=np.array([]),
    density=True):

    if weights_train.size != 0:
        weights_train_signal = weights_train[y_train == 1]
        weights_train_background = weights_train[y_train == 0]
    else:
        weights_train_signal = None
        weights_train_background = None
    plt.hist(y_pred_train[y_train == 1],
                 color='r', alpha=0.5, range=high_low, bins=bins,
                 histtype='stepfilled', density=density,
                 label='S (train)', weights=weights_train_signal) # alpha is transparancy
    plt.hist(y_pred_train[y_train == 0],
                 color='b', alpha=0.5, range=high_low, bins=bins,
                 histtype='stepfilled', density=density,
                 label='B (train)', weights=weights_train_background)

    if weights_test.size != 0:
        weights_test_signal = weights_test[y_test == 1]
        weights_test_background = weights_test[y_test == 0]
    else:
        weights_test_signal = None
        weights_test_background = None
    hist, bins = np.histogram(y_pred[y_test == 1],
                                  bins=bins, range=high_low, density=density, weights=weights_test_signal)
    scale = len(y_pred[y_test == 1]) / sum(hist)
    err = np.sqrt(hist * scale) / scale

    center = (bins[:-1] + bins[1:]) / 2
    plt.errorbar(center, hist, yerr=err, fmt='o', c='r', label='S (test)')

    hist, bins = np.histogram(y_pred[y_test == 0],
                                  bins=bins, range=high_low, density=density, weights=weights_test_background)
    scale = len(y_pred[y_test == 0]) / sum(hist)
    err = np.sqrt(hist * scale) / scale

    center = (bins[:-1] + bins[1:]) / 2
    plt.errorbar(center, hist, yerr=err, fmt='o', c='b', label='B (test)')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(loc='best')

# Title of the plot
compare_train_test(
    y_pred_train=y_pred_train,  # Probabilities from training data
    y_train=y_train,            # True labels for training data
    y_pred=y_pred_test,         # Probabilities from test data
    y_test=y_test,              # True labels for test data
    xlabel="NN Score",          # Label for x-axis
    title="Neural Network Output", # Title of the plot
    weights_train=weights_train,         # Pass None if no weights
    weights_test=weights_val          # Pass None if no weights
)
plt.show()  # Show the plot
---------------------------------------------------------------------
