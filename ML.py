import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

#prepare data

df_red=pd.read_csv("winequality-red.csv",sep=";")
df_red=df_red.drop_duplicates()
X_red=df_red.drop("quality",axis=1)
y_red=df_red["quality"]
X_train_red,X_test_red,y_train_red,y_test_red=train_test_split(X_red,y_red,test_size=0.2,random_state=42)
scaler_red=StandardScaler()
X_train_red_scaled=scaler_red.fit_transform(X_train_red)
X_test_red_scaled=scaler_red.transform(X_test_red)

df_white=pd.read_csv("winequality-white.csv", sep=";")
df_white=df_white.drop_duplicates()
X_white=df_white.drop("quality", axis=1)
y_white=df_white["quality"]
X_train_white,X_test_white,y_train_white,y_test_white=train_test_split(X_white, y_white,test_size=0.2,random_state=42)
scaler_white=StandardScaler()
X_train_white_scaled=scaler_white.fit_transform(X_train_white)
X_test_white_scaled=scaler_white.transform(X_test_white)




#algorithm

param_grid={"max_depth":[None,2,3,4,5],"min_samples_split":[2,3,4,5],"criterion":["squared_error","friedman_mse"]}
model_red=DecisionTreeRegressor(random_state=42)
model_red.fit(X_train_red_scaled,y_train_red)
y_pred_red=model_red.predict(X_test_red_scaled)
print("--- red wine evaluation (decision tree regressor) ---")
print("MSE:",mean_squared_error(y_test_red,y_pred_red))
print("RMSE:",np.sqrt(mean_squared_error(y_test_red,y_pred_red)))
print("MAE:",mean_absolute_error(y_test_red,y_pred_red))
print("R2 score:",r2_score(y_test_red,y_pred_red))

grid_red=GridSearchCV(DecisionTreeRegressor(random_state=42),param_grid,cv=5,scoring="neg_mean_squared_error",n_jobs=-1)
grid_red.fit(X_train_red_scaled,y_train_red)
print("Best parameters from Grid Search:",grid_red.best_params_)
model_red=grid_red.best_estimator_
y_pred_red=model_red.predict(X_test_red_scaled)
print("Red wine tuned RMSE:",np.sqrt(mean_squared_error(y_test_red,y_pred_red)))

model_white=DecisionTreeRegressor(random_state=42)
model_white.fit(X_train_white_scaled,y_train_white)
y_pred_white=model_white.predict(X_test_white_scaled)
print("\n--- white wine evaluation (decision tree regressor) ---")
print("MSE:",mean_squared_error(y_test_white,y_pred_white))
print("RMSE:",np.sqrt(mean_squared_error(y_test_white,y_pred_white)))
print("MAE:",mean_absolute_error(y_test_white,y_pred_white))
print("R2 score:",r2_score(y_test_white,y_pred_white))

grid_white=GridSearchCV(DecisionTreeRegressor(random_state=42),param_grid,cv=5,scoring="neg_mean_squared_error",n_jobs=-1)
grid_white.fit(X_train_white_scaled,y_train_white)
print("Best parameters from Grid Search:",grid_white.best_params_)
model_white=grid_white.best_estimator_
y_pred_white=model_white.predict(X_test_white_scaled)
print("White wine tuned RMSE:",np.sqrt(mean_squared_error(y_test_white,y_pred_white)))

#visualization

plt.figure(figsize=(6, 4))
plt.scatter(y_test_red, y_pred_red, color="red", alpha=0.5)
plt.plot([y_test_red.min(),y_test_red.max()],[y_test_red.min(),y_test_red.max()],"k--",lw=2)
plt.xlabel("actual quality")
plt.ylabel("predicted quality")
plt.title("red wine (decision tree): actual vs predicted")
plt.show()

plt.figure(figsize=(6, 4))
plt.scatter(y_test_white, y_pred_white, color="blue", alpha=0.5)
plt.plot([y_test_white.min(),y_test_white.max()],[y_test_white.min(),y_test_white.max()],"k--",lw=2)
plt.xlabel("actual quality")
plt.ylabel("predicted quality")
plt.title("white wine (decision tree): actual vs predicted")
plt.show()
