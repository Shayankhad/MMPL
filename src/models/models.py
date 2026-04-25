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
        pass
    
    def train_model(
        self,
        model_name:str,
        x_train: pd.DataFrame, 
        y_train: pd.DataFrame,
        parameters: dict[str, Any]
    ) -> BaseEstimator:
        if model_name == 'linear_regression':
            return self.train_linear_regression(x_train, y_train, parameters)
        if model_name == 'decision_tree_regressor':
            return self.train_decision_tree_regressor(x_train, y_train, parameters)
        if model_name == 'random_forest_regressor':
            return self.train_random_forest_regressor(x_train, y_train, parameters)


    def train_linear_regression(
        self, 
        x_train: pd.DataFrame, 
        y_train: pd.DataFrame,
        parameters: dict[str, Any]
    ) -> LinearRegression:
        
        linear_regression = LinearRegression(
            fit_intercept=parameters['fit_intercept'],
            positive=parameters['positive'],
        )
        y_train = np.asarray(y_train).ravel()
        linear_regression.fit(x_train, y_train)
        return linear_regression
        

    def train_decision_tree_regressor(
        self, 
        x_train: pd.DataFrame, 
        y_train: pd.DataFrame,
        parameters: dict[str, Any],
    ) -> DecisionTreeRegressor:
        
        decision_tree_regressor = DecisionTreeRegressor(
            max_depth=parameters['max_depth'],
            min_samples_split=parameters['min_samples_split'],
            min_samples_leaf=parameters['min_samples_leaf'],
            max_features=parameters['max_features'],
        )
        y_train = np.asarray(y_train).ravel()
        decision_tree_regressor.fit(x_train, y_train)
        return decision_tree_regressor


    def train_random_forest_regressor(
        self, 
        x_train: pd.DataFrame, 
        y_train: pd.DataFrame,
        parameters: dict[str, Any]
    ) -> RandomForestRegressor:
        random_forest_regressor = RandomForestRegressor(
            n_estimators=parameters['n_estimators'],
            max_depth=parameters['max_depth'] ,
            min_samples_split=parameters['min_samples_split'],
            min_samples_leaf=parameters['min_samples_leaf'],
            max_features=parameters['max_features'],
            bootstrap=parameters['bootstrap'],
        )
        y_train = np.asarray(y_train).ravel()
        random_forest_regressor.fit(x_train, y_train)
        return random_forest_regressor
    
    def _cross_val(self, model:BaseEstimator, X:pd.DataFrame, y:pd.DataFrame, cv:int, scoring:list[str]):
        scores = cross_validate(
            model, 
            X, y.values.ravel(), 
            cv=cv, 
            scoring=scoring
        )
        mean_scores = {key: float(np.mean(val)) for key, val in scores.items()}
        return mean_scores

    def _evaluate_model(self, x_test: pd.DataFrame, y_test: pd.DataFrame, model:BaseEstimator ) -> dict[str, float]:
        y_test = np.asarray(y_test).ravel()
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