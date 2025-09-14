import sys,os
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn .preprocessing import OneHotEncoder
from src.exception import customException
from src.logger import logging
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.utils import save_object

@dataclass
class DataTransformationconfig:
    preprocessor_obj_file_path=os.path.join("artifacts","preprocessor.pkl")

class DataTranformation:
    def __init__(self):
        self.data_transformation_config=DataTransformationconfig()

    def get_data_transformer_object(self):
        try:
            # ✅ Fixed column names to match StudentsPerformance.csv
            numerical_columns=["writing score","reading score"]
            categorical_columns=[
                "gender",
                "race/ethnicity",
                "parental level of education",
                "lunch",
                "test preparation course"
            ]

            #here handling the missing values with median
            num_pipeline = Pipeline(
               steps=[
                    ("imputer", SimpleImputer(strategy="median")),   # step 1: fill missing values
                    ("scaler", StandardScaler())                     # step 2: scale the data
               ]
            )
  
            #handling categorical
            cat_pipeline=Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder",OneHotEncoder()),
                    ("scaler",StandardScaler(with_mean=False))
                ]
            )
            logging.info("numerical standared scaling happend")
            logging.info("categorical encoding happend")

            preprocessor=ColumnTransformer(
                [
                    ("cat",cat_pipeline,categorical_columns),
                    ("num",num_pipeline,numerical_columns)
                ]
            )
            return preprocessor
        except Exception as e:
            raise customException(e,sys)

    def initiate_data_transformation(self,train_path,test_path):
        try:
            train_df=pd.read_csv(train_path)
            test_df=pd.read_csv(test_path)
            logging.info("reading the train and test data completed")
            logging.info("obtaining preprocessing the object")

            preprocessing_obj=self.get_data_transformer_object()

            # ✅ Fixed target column name
            target_column_name="math score"
            numerical_columns=["writing score","reading score"]

            input_feature_train_df=train_df.drop(columns=[target_column_name],axis=1)
            target_feature_train_df=train_df[target_column_name]

            input_feature_test_df=test_df.drop(columns=[target_column_name],axis=1)
            target_feature_test_df=test_df[target_column_name]

            logging.info("appling the preprocessing on the test data and train data")

            input_feature_train_arr=preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr=preprocessing_obj.transform(input_feature_test_df)

            train_arr=np.c_[input_feature_train_arr,np.array(target_feature_train_df)]
            test_arr=np.c_[input_feature_test_arr,np.array(target_feature_test_df)]

            logging.info(f"saved preprocessing object")
            #saving the pickle file
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )
            return(
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )

        except Exception  as e:
            raise customException(e,sys)
