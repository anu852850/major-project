import os
import sys
import dill
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV
from src.exception import customException

def save_object(file_path, obj):
    """
    Save a Python object to a file using dill.
    """
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)  # create dirs if not exist
        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
    except Exception as e:
        raise customException(e, sys)


def load_object(file_path):
    """
    Load a Python object from a file using dill.
    """
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)
    except Exception as e:
        raise customException(e, sys)


def evaluate_models(x_train, y_train, x_test, y_test, models, params):
    """
    Train and evaluate multiple models with hyperparameter tuning using GridSearchCV.

    Args:
        x_train, y_train: Training data.
        x_test, y_test: Testing data.
        models: dict of model_name: model_instance
        params: dict of model_name: param_grid (list of dicts)

    Returns:
        report: dict of model_name: test_score (R2 score)
    """
    try:
        report = {}
        for model_name, model in models.items():
            param_grid = params.get(model_name, {})

            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=5,
                scoring='r2',  # Use R2 score for regression
                n_jobs=-1,
                verbose=2
            )

            grid_search.fit(x_train, y_train)
            best_model = grid_search.best_estimator_

            # Train best model on training data
            best_model.fit(x_train, y_train)

            # Predictions
            y_train_pred = best_model.predict(x_train)
            y_test_pred = best_model.predict(x_test)

            train_score = r2_score(y_train, y_train_pred)
            test_score = r2_score(y_test, y_test_pred)

            report[model_name] = {
                "train_score": train_score,
                "test_score": test_score,
                "best_params": grid_search.best_params_
            }

        return report

    except Exception as e:
        raise customException(e, sys)
