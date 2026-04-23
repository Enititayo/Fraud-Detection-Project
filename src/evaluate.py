#Import Libraries
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import joblib

#Load Model and Test Data
mlp_model = joblib.load("./models/mlp_model.pkl")
xgb_model = joblib.load("./models/xgb_model.pkl")
x_test_scaled = joblib.load("./models/x_test_scaled.pkl")
y_test = joblib.load("./models/y_test.pkl")

#Create Evaluation Function
def predictions():
    #Predict Output for Models
    y_pred_mlp = mlp_model.predict_proba(x_test_scaled)[:, 1]
    y_pred_mlp = (y_pred_mlp > 0.35).astype(int)
    y_pred_xgb = xgb_model.predict(x_test_scaled)


    #Compute Evaluate Scores for Models
    score_mlp = f1_score(y_test, y_pred_mlp)
    c_report_mlp = classification_report(y_test, y_pred_mlp)
    c_matrix_mlp = confusion_matrix(y_test, y_pred_mlp)
    score_xgb = f1_score(y_test, y_pred_xgb)
    c_report_xgb = classification_report(y_test, y_pred_xgb)
    c_matrix_xgb = confusion_matrix(y_test, y_pred_xgb)

    #Print Output
    print("MLP Model\n")
    print("Classification Report\n")
    print(c_report_mlp)
    print("Confusion Matrix\n")
    print(c_matrix_mlp)
    print(f"F1 Score: {score_mlp}")
    print("XGB Model\n")
    print("Classification Report\n")
    print(c_report_xgb)
    print("Confusion Matrix\n")
    print(c_matrix_xgb)
    print(f"F1 Score: {score_xgb}")

#Execute Evaluation Function
predictions() 