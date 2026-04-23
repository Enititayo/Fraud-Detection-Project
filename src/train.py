#Import Libraries
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from preprocess import streamline_features
import numpy as np
import joblib

#Clean and Separate Data
X, Y = streamline_features("./data/Fraud_Data.csv")

#Split Data
x_train, x_test, y_train, y_test = train_test_split(X, Y, train_size=0.8, random_state=42)

#Create Scaler and Scale Data
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

#Create Sample Weights to penalize minority class
custom_weights = np.where(y_train == 1, 3.0, 1.0)

#Create and Train MLP Model
mlp_model = MLPClassifier(
    hidden_layer_sizes=(160, 80, 40),
    alpha=0.001,
    learning_rate_init=0.0001,
    max_iter=2000,
    random_state=42,
    early_stopping=True
)
mlp_model.fit(x_train_scaled, y_train, sample_weight=custom_weights)

#Create and Train XGB Model
fraud_ratio = (y_train == 0).sum() / (y_train == 1).sum()
xgb_model = XGBClassifier(
    scale_pos_weight=fraud_ratio,
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    random_state=42
)
xgb_model.fit(x_train_scaled, y_train)

#Save Models, Scaler, x_test_scaled, y_test
joblib.dump(mlp_model, "./models/mlp_model.pkl")
joblib.dump(xgb_model, "./models/xgb_model.pkl")
joblib.dump(scaler, "./models/scaler.pkl")
joblib.dump(x_test_scaled, "./models/x_test_scaled.pkl")
joblib.dump(y_test, "./models/y_test.pkl")