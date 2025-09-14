import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import os
import sys
from src.exception import customException
from src.logger import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from src.components.data_transform import DataTranformation,DataTransformationconfig
from src.components.model_trainer import ModelTrainer
from src.components.model_trainer import Modeltrainerconfig

# as using the @dataclass there is no need to write def __init__ method
@dataclass
class Dataingestionconfig:
    train_data_path:str=os.path.join("artifacts","train.csv")
    test_data_path:str=os.path.join("artifacts","test.csv")
    raw_data_path:str=os.path.join("artifacts","raw.csv")

class Dataingestion:   # fixed spelling
    def __init__(self):
        self.ingestion_config=Dataingestionconfig()

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method")
        try:
            # ✅ Make sure the path is correct
            df=pd.read_csv("notebooks/data/StudentsPerformance.csv")
            logging.info("Read the dataset into DataFrame")

            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path),exist_ok=True)
            
            df.to_csv(self.ingestion_config.raw_data_path,index=False,header=True)  
            
            logging.info("Train-test split started")
            train_set,test_set=train_test_split(df,random_state=42,test_size=0.2)
            
            train_set.to_csv(self.ingestion_config.train_data_path,index=False,header=True)
            test_set.to_csv(self.ingestion_config.test_data_path,index=False,header=True)
            
            logging.info("Ingestion of data is completed")
            return(
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )
        except Exception as e:
            raise customException(e,sys)

if __name__=="__main__":
    obj=Dataingestion()
    train_data,test_data=obj.initiate_data_ingestion()
    data_transformation=DataTranformation()
    train_arr, test_arr, preprocessor_path = data_transformation.initiate_data_transformation(train_data, test_data)

    modeltrainer=ModelTrainer()
    print(modeltrainer.intiate_model_trainer(train_arr, test_arr, preprocessor_path))

   


