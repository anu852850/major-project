#this prove the function and variable in such a we can manipulate the  python run time  enviornmnent

import sys

from src.logger import logging
# we write error_detail:sys as giving the hint that error_detail is type of sys module

def error_message_detail(error, error_detail: sys):
    # exc_ info has three value-> type of error,value of error and trackback(where the error occur)
    _, _, exc_tb = error_detail.exc_info()
    # file _name of the file where exception occur -> frame of code,object of the code,filename

    file_name = exc_tb.tb_frame.f_code.co_filename
    # 0,1,2 will be replaced by the three values provide below
    error_message = "error in python script [{0}] line number [{1}] error message [{2}]".format(
        file_name, exc_tb.tb_lineno, str(error)
    )
    return error_message
#WE ARE TAKING THE ERROR_MESSAGE FROM THE PARENT JAHA PE ERROR AAYA AND ERROR_DETAIL IS PASSED BY THE USER 


class customException(Exception):
    def __init__(self, error_message, error_detail: sys):
        super().__init__(error_message)
        self.error_meassage = error_message_detail(error_message, error_detail=error_detail)

    def __str__(self):
        return self.error_meassage
