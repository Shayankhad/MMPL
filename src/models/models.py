from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_validate
import pandas as pd
import numpy as np
from typing import Any

class RegressorModels(BaseEstimator):
    def __init__(self) -> None:
        self.trained_models: dict[str, BaseEstimator] = {}
        self.results: dict[str, dict[str, float]] = {}


    def train_linear_regression(
        self, 
        x_train: pd.DataFrame, 
        y_train: pd.DataFrame,
        parameters: dict[str, Any]
    ) -> None:
        
        linear_regression = LinearRegression(
            fit_intercept=parameters['fit_intercept'],
            positive=parameters['positive'],
        )
        y_train = y_train.to_numpy().ravel()
        linear_regression.fit(x_train, y_train)
        self.trained_models['linear_regression'] = linear_regression
        

    def train_decision_tree_regressor(
        self, 
        x_train: pd.DataFrame, 
        y_train: pd.DataFrame,
        parameters: dict[str, Any],
    ) -> None:
        
        decision_tree_regressor = DecisionTreeRegressor(
            max_depth=parameters['max_depth'],
            min_samples_split=parameters['min_samples_split'],
            min_samples_leaf=parameters['min_samples_leaf'],
            max_features=parameters['max_features'],
        )
        y_train = y_train.to_numpy().ravel()
        decision_tree_regressor.fit(x_train, y_train)
        self.trained_models['decision_tree_regressor'] = decision_tree_regressor


    def train_random_forest_regressor(
        self, 
        x_train: pd.DataFrame, 
        y_train: pd.DataFrame,
        parameters: dict[str, Any]
    ) -> None:
        random_forest_regressor = RandomForestRegressor(
            n_estimators=parameters['n_estimators'],
            max_depth=parameters['max_depth'] ,
            min_samples_split=parameters['min_samples_split'],
            min_samples_leaf=parameters['min_samples_leaf'],
            max_features=parameters['max_features'],
            bootstrap=parameters['bootstrap'],
        )
        y_train = y_train.to_numpy().ravel()
        random_forest_regressor.fit(x_train, y_train)
        self.trained_models['random_forest_regressor'] = random_forest_regressor
    
    def _cross_val(model, X, y, cv, scoring):
        scores = cross_validate(
            model, 
            X, y.values.ravel(), 
            cv=cv, 
            scoring=scoring
        )
        return np.mean(scores)

    def _evaluate_model(self, x_test: pd.DataFrame, y_test: pd.DataFrame, model:BaseEstimator ) -> dict[str, float]:
        y_test = y_test.to_numpy().ravel()
        y_pred = model.predict(x_test)
        result = {
            "root_mean_Squared_error": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "mean_absolute_error": float(mean_absolute_error(y_test, y_pred)),
            "r2_score": float(r2_score(y_test, y_pred)),
        }
        return result
    
            
    def _print_model_evaluation(self, model:BaseEstimator, x_test: pd.DataFrame, y_test: pd.DataFrame) -> None:
        result_dict = self._evaluate_model(x_test, y_test, model)
        for method, value in result_dict.items():
            print(f"{method}:")
            print(f"    {value}")