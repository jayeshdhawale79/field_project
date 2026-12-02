import pickle
import numpy as np
import pandas as pd
import config


class FoodDelivery:
    """
    Utility class for loading model and predicting food delivery time
    """

    # Load model only ONCE (class-level variable)
    model = None
    column_names = None

    def __init__(self):
        if FoodDelivery.model is None:
            self.load_model()

    def load_model(self):
        """
        Load trained Linear Regression model
        """
        with open(config.MODEL_FILE_PATH, "rb") as f:
            FoodDelivery.model = pickle.load(f)

        FoodDelivery.column_names = FoodDelivery.model.feature_names_in_
        return FoodDelivery.model

    def create_test_df(
        self,
        Distance_km,
        Preparation_Time_min,
        Courier_Experience_yrs,
        Weather,
        Traffic_Level,
        Time_of_Day,
        Vehicle_Type
    ):
        """
        Create test dataframe for prediction
        """

        # Create empty array
        test_array = np.zeros((1, FoodDelivery.model.n_features_in_))

        # Numeric features
        test_array[0, 0] = Distance_km
        test_array[0, 1] = Preparation_Time_min
        test_array[0, 2] = Courier_Experience_yrs

        # Categorical features
        categorical_features = {
            "Weather": Weather,
            "Traffic_Level": Traffic_Level,
            "Time_of_Day": Time_of_Day,
            "Vehicle_Type": Vehicle_Type
        }

        # One-hot encoding
        for feature_name, value in categorical_features.items():
            col_name = f"{feature_name}_{value}"

            if col_name in FoodDelivery.column_names:
                idx = np.where(FoodDelivery.column_names == col_name)[0][0]
                test_array[0, idx] = 1

        test_df = pd.DataFrame(test_array, columns=FoodDelivery.column_names)
        return test_df

    def predict_time(self, user_input_data: dict):
        """
        Predict food delivery time
        """

        test_df = self.create_test_df(
            Distance_km=user_input_data["Distance_km"],
            Preparation_Time_min=user_input_data["Preparation_Time_min"],
            Courier_Experience_yrs=user_input_data["Courier_Experience_yrs"],
            Weather=user_input_data["Weather"],
            Traffic_Level=user_input_data["Traffic_Level"],
            Time_of_Day=user_input_data["Time_of_Day"],
            Vehicle_Type=user_input_data["Vehicle_Type"]
        )

        prediction = FoodDelivery.model.predict(test_df)[0]
        return round(float(prediction), 2)
