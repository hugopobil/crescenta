from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

class MLModels:
    def __init__(self, data):
        self.data = data
        self.models = {
            'Random Forest': RandomForestRegressor(),
            'Linear Regression': LinearRegression(),
            'Support Vector Regressor': SVR()
        }
        self.scaler = StandardScaler()

    def preprocess_data(self, target_column):
        X = self.data.drop(columns=[target_column])
        y = self.data[target_column]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, y_train, y_test

    def train_model(self, model_name, target_column):
        X_train, X_test, y_train, y_test = self.preprocess_data(target_column)
        model = self.models[model_name]
        model.fit(X_train, y_train)
        return model

    def predict(self, model_name, input_data):
        model = self.models[model_name]
        input_data_scaled = self.scaler.transform(input_data)
        predictions = model.predict(input_data_scaled)
        return predictions

    def get_model_names(self):
        return list(self.models.keys())