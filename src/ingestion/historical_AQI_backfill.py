# Skipping the AQICN historical backfill for now and continue collecting live AQICN data every hour because AQICN doesnt provide any historical
# API endpoint.

# AQICN allow organizations and developers to request historical data from their webpage. but the problem is there is only one station available
# for historical data. additionally the webpage explicitly mentions that they do not fullfil every request because of small team.

# MY DECISION:
# I would keep station-level raw data, and create a separate city-level AQI dataset during preprocessing.
# changing our existing live AQICN schema just to make it match with a Kaggle dataset would introduce problems.

# PROBLEMS:
# - Kaggle's daily AQI cannot give you genuine hourly AQI values.
# - City-level AQI cannot tell you which monitoring station produced a particular reading.
# - Your current AQICN data may not contain every pollutant available in Kaggle.
# - Converting daily observations into hourly observations by repeating values would create artificial data and mislead your models.

# ---

# We don't need every prediction target to have exactly the same historical coverage.

# weather data ~= 4 years + live data 
# AQI data === hourly live data only.

# our weather models can use four years of observations & AQI models will initially have less historical data.
# As live AQICN collection continues, AQI dataset will grow. we can also use reliable daily Kaggle data for separate daily forecasting experiments.


