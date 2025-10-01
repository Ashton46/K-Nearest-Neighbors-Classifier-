My best test accuracy, was 0.79214 on Kaggle.
Features used for the KNN training:
Age- this helped determine whether the younger or the older passengers were to be more likely to be transported.
RoomService, FoodCourt, ShoppingMall, Spa, VRDeck: all of these spendings helped indicate the passenger’s class in a way.
HomePlanet: this helped indicate where the passenger is originally from which can influence there transportation.
CryoSleep: A binary feature indicating if the passenger was in cryosleep, possibly affecting transportation.
Cabin: this is encoded in a certain way to get the deck and side of the spaceship.
Destination: this is the passenger’s intended destination, which may correlate with transport likelihood.
Methods Applied to Improve Test Accuracy:
Data Preprocessing
Imputed missing values with median for numeric columns and mode for categorical columns.
Converted categorical variables to numeric using one-hot encoding.
Feature Scaling
Standerdized numeric features for equal importance in the KNN algorithm.
Hyperparameter Tuning
Experimented with different values of k and chose the one with the best cross-validation score.
Feature Selection
Experimented with different subsets of features to determine which set gave the best performance.
Handling Imbalanced Data
Ensured that the target variable is balanced to prevent model bias.
Validation and Cross-Validation
Used a train-validation split and cross-validation to validate model performance before submission on Kaggle.
