import os
import sys
from dataclasses import dataclass

from catboost import CatBoostRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.exception import customException
from src.logger import logging
from src.utils import save_object, evaluate_models


@dataclass
class Modeltrainerconfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = Modeltrainerconfig()

    def intiate_model_trainer(self, train_array, test_array, preprocessor_path):
        try:
            logging.info('Splitting training and test input data')                                                                                                                                                                                                                                 

            x_train, y_train, x_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            models = {
                "Random Forest": RandomForestRegressor(),
                "Decision Tree": DecisionTreeRegressor(),
                "Gradient Boosting": GradientBoostingRegressor(),
                "Linear Regression": LinearRegression(),
                "K-Neighbors Regressor": KNeighborsRegressor(),
                "XGB Regressor": XGBRegressor(),
                "CatBoost Regressor": CatBoostRegressor(verbose=0),
                "AdaBoost Regressor": AdaBoostRegressor()
            }          
            param_grids = {
               "Random Forest": {
              "n_estimators": [100, 200],
              "max_depth": [None, 10, 20],
               "min_samples_split": [2, 5],
                                  },
                 "Decision Tree": {
               "max_depth": [None, 10, 20],
                 "min_samples_split": [2, 5],
                     },
              "Gradient Boosting": {
               "n_estimators": [100, 200],
             "learning_rate": [0.01, 0.1],
              "max_depth": [3, 5],
                          },
               "Linear Regression": {
                    "fit_intercept": [True, False]
                },
                "K-Neighbors Regressor": {
                "n_neighbors": [3, 5, 7],
               "weights": ["uniform", "distance"]
                        },
                   "XGB Regressor": {
                   "n_estimators": [100, 200],
                 "learning_rate": [0.01, 0.1],
                  "max_depth": [3, 5]
                      },
                     "CatBoost Regressor": {
                "iterations": [200],
                "learning_rate": [0.01, 0.1],
                   "depth": [4, 6]
                   },
                "AdaBoost Regressor": {
                  "n_estimators": [50, 100],
                "learning_rate": [0.01, 0.1, 1.0]
                         }
                    }

           


            # FIXED: removed wrong keyword arguments (x=, y=, etc.)
            model_report: dict = evaluate_models(
                x_train, y_train, x_test, y_test, models,params=param_grids
            )

            # Find best model score and name
            best_model_score = max(sorted(model_report.values()))
            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]
            best_model = models[best_model_name]

            if best_model_score < 0.6:
                raise customException("No good model found (score < 0.6)")

            logging.info(f"Best model found: {best_model_name} with score {best_model_score}")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            return best_model_name, best_model_score

        except Exception as e:
            raise customException(e, sys)
