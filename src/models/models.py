from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.base import BaseEstimator
import pandas as pd
import numpy as np
from typing import Any


class ModelTrainer(BaseEstimator):
    def __init__(self, random_state:int = 42) -> None:
        self.random_state = random_state
        self.trained_models: dict[str, BaseEstimator] = {}
        self.results: dict[str, dict[str, float]] = {}

    def train_linear_regression(self, x_train: pd.DataFrame, y_train: pd.DataFrame) -> None:
        linear_regression = LinearRegression()
        linear_regression.fit(x_train, y_train)
        self.trained_models['linear_regression'] = linear_regression
        
    def train_decision_tree_regressor(self, x_train: pd.DataFrame, y_train: pd.DataFrame) -> None:
        decision_tree_regressor = DecisionTreeRegressor()
        decision_tree_regressor.fit(x_train, y_train)
        self.trained_models['decision_tree_regressor'] = decision_tree_regressor
        
    def train_random_forest_regressor(self, x_train: pd.DataFrame, y_train: pd.DataFrame) -> None:
        random_forest_regressor = RandomForestRegressor()
        random_forest_regressor.fit(x_train, y_train)
        self.trained_models['random_forest_regressor'] = random_forest_regressor

    def train(self, x_train: pd.DataFrame, y_train: pd.DataFrame):
        self.train_linear_regression(x_train, y_train)
        self.train_decision_tree_regressor(x_train, y_train)
        self.train_random_forest_regressor(x_train, y_train)
        pass
    
    def evaluate(self, x_test: pd.DataFrame, y_test: pd.DataFrame,) -> None:
        for name, model in self.trained_models.items():
            y_pred = model.predict(x_test)
            self.results[name] = {
                "root_mean_Squared_error": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                "mean_absolute_error": float(mean_absolute_error(y_test, y_pred)),
                "r2_score": float(r2_score(y_test, y_pred)),
            }

