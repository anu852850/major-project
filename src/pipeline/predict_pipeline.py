import pandas as pd
import sys
from src.utils import load_object
from src.exception import customException

class CustomData:
    def __init__(self, gender, race_ethnicity, parental_level_of_education,
                 lunch, test_preparation_course, reading_score,
                 writing_score, math_score):
        self.gender = gender
        self.race_ethnicity = race_ethnicity
        self.parental_level_of_education = parental_level_of_education
        self.lunch = lunch
        self.test_preparation_course = test_preparation_course
        self.reading_score = reading_score
        self.writing_score = writing_score
        self.math_score = math_score

    def get_data_as_dataframe(self):
        try:
            data_dict = {
                "gender": [self.gender],
                "race_ethnicity": [self.race_ethnicity],
                "parental_level_of_education": [self.parental_level_of_education],
                "lunch": [self.lunch],
                "test_preparation_course": [self.test_preparation_course],
                "reading_score": [self.reading_score],
                "writing_score": [self.writing_score],
                "math_score": [self.math_score]
            }
            return pd.DataFrame(data_dict)
        except Exception as e:
            raise customException(e, sys)

class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features):
        try:
            model_path = "artifacts/model.pkl"
            preprocessor_path = "artifacts/preprocessor.pkl"

            model = load_object(file_path=model_path)
            preprocessor = load_object(file_path=preprocessor_path)

            # Apply preprocessing
            data_scaled = preprocessor.transform(features)

            # Make prediction
            predictions = model.predict(data_scaled)

            return predictions

        except Exception as e:
            raise customException(e, sys)
