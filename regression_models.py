# importing necessary packages
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import tensorflow as tf

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# settings necessary seeds for reproducibility
np.random.seed(123)
tf.random.set_seed(123)

##########

# function using the mean as a dummy output
# takes in train and test X and y
# returns rmse, mae, and r2
def run_dummy(X_train, y_train, X_test, y_test):
    
    # fitting the dummy model
    dummy = DummyRegressor(strategy="mean")
    dummy.fit(X_train, y_train)

    # always predicting the mean
    y_pred = dummy.predict(X_test)

    # getting the rmse, mae, and r2 on the test set 
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # generating the predicted vs actual values and residual plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # predicted vs actual values plot
    axes[0].scatter(y_test, y_pred, alpha=0.6)
    axes[0].plot([y_test.min(), y_test.max()],
                 [y_test.min(), y_test.max()],
                 linestyle="--")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title("Predicted vs Actual")

    # residual plot
    residuals = y_test - y_pred
    axes[1].hist(residuals, bins=30)
    axes[1].set_xlabel("Residuals")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.show()

    # returning the model, rmse, mae, and r2
    return {
        "model": dummy, 
        "rmse": rmse, 
        "mae": mae, 
        "r2": r2}

##########

# function using linear regression to predict continuous outcome
# takes in train and test X and y, as well as feature names
# returns rmse, mae, r2, and top 20 features
def run_linreg(X_train, y_train, X_test, y_test, feature_names):
    
    # building and fitting the linear regression model
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])
    model.fit(X_train, y_train)

    # making predictions on the test set
    y_pred = model.predict(X_test)

    # getting the rmse, mae, and r2 on the test set 
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # generating the predicted vs actual values and residual plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # predicted vs actual values plot
    axes[0].scatter(y_test, y_pred, alpha=0.6)
    axes[0].plot([y_test.min(), y_test.max()],
                 [y_test.min(), y_test.max()],
                 linestyle="--")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title("Predicted vs Actual")

    # residual plot
    residuals = y_test - y_pred
    axes[1].hist(residuals, bins=30)
    axes[1].set_xlabel("Residuals")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.show()
    
    # getting the top 20 most important features
    coefs = model.named_steps["model"].coef_
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs, 
        "abs_importance": np.abs(coefs)
    }).sort_values(by="abs_importance", ascending=False)
    top20 = feature_importance.head(20)
    
    # returning the model, rmse, mae, and r2
    # as well as the top 20 features
    return {
        "model": model, 
        "rmse": rmse, 
        "mae": mae, 
        "r2": r2, 
        "top20_features": top20}

##########

# function using ridge regression to predict continuous outcome
# takes in train and test X and y, as well as feature names
# returns rmse, mae, r2, and top 20 features
def run_ridge(X_train, y_train, X_test, y_test, feature_names):
    
    # building and fitting the ridge regression model
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ])
    model.fit(X_train, y_train)

    # making predictions on the test set
    y_pred = model.predict(X_test)

    # getting the rmse, mae, and r2 on the test set 
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # generating the predicted vs actual values and residual plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # predicted vs actual values plot
    axes[0].scatter(y_test, y_pred, alpha=0.6)
    axes[0].plot([y_test.min(), y_test.max()],
                 [y_test.min(), y_test.max()],
                 linestyle="--")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title("Predicted vs Actual")

    # residual plot
    residuals = y_test - y_pred
    axes[1].hist(residuals, bins=30)
    axes[1].set_xlabel("Residuals")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.show()
    
    # getting the top 20 most important features
    coefs = model.named_steps["model"].coef_
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs, 
        "abs_importance": np.abs(coefs)
    }).sort_values(by="abs_importance", ascending=False)
    top20 = feature_importance.head(20)
    
    # returning the model, rmse, mae, and r2
    # as well as the top 20 features
    return {
        "model": model, 
        "rmse": rmse, 
        "mae": mae, 
        "r2": r2, 
        "top20_features": top20}

##########

# function using lasso regression to predict continuous outcome
# takes in train and test X and y, as well as feature names
# returns rmse, mae, r2, and top 20 features
def run_lasso(X_train, y_train, X_test, y_test, feature_names):
    
    # building and fitting the lasso regression model
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(alpha=0.1))
    ])
    model.fit(X_train, y_train)

    # making predictions on the test set
    y_pred = model.predict(X_test)

    # getting the rmse, mae, and r2 on the test set 
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # generating the predicted vs actual values and residual plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # predicted vs actual values plot
    axes[0].scatter(y_test, y_pred, alpha=0.6)
    axes[0].plot([y_test.min(), y_test.max()],
                 [y_test.min(), y_test.max()],
                 linestyle="--")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title("Predicted vs Actual")

    # residual plot
    residuals = y_test - y_pred
    axes[1].hist(residuals, bins=30)
    axes[1].set_xlabel("Residuals")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.show()
    
    # getting the top 20 most important features
    coefs = model.named_steps["model"].coef_
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs, 
        "abs_importance": np.abs(coefs)
    }).sort_values(by="abs_importance", ascending=False)
    top20 = feature_importance.head(20)
    
    # returning the model, rmse, mae, and r2
    # as well as the top 20 features
    return {
        "model": model, 
        "rmse": rmse, 
        "mae": mae, 
        "r2": r2, 
        "top20_features": top20}

##########

# function using elastic net regression to predict continuous outcome
# takes in train and test X and y, as well as feature names
# returns rmse, mae, r2, and top 20 features
def run_elastic_net(X_train, y_train, X_test, y_test, feature_names):
    
    # building and fitting the elastic net regression model
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000))
    ])
    model.fit(X_train, y_train)

    # making predictions on the test set
    y_pred = model.predict(X_test)

    # getting the rmse, mae, and r2 on the test set 
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # generating the predicted vs actual values and residual plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # predicted vs actual values plot
    axes[0].scatter(y_test, y_pred, alpha=0.6)
    axes[0].plot([y_test.min(), y_test.max()],
                 [y_test.min(), y_test.max()],
                 linestyle="--")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title("Predicted vs Actual")

    # residual plot
    residuals = y_test - y_pred
    axes[1].hist(residuals, bins=30)
    axes[1].set_xlabel("Residuals")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.show()
    
    # getting the top 20 most important features
    coefs = model.named_steps["model"].coef_
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs, 
        "abs_importance": np.abs(coefs)
    }).sort_values(by="abs_importance", ascending=False)
    top20 = feature_importance.head(20)
    
    # returning the model, rmse, mae, and r2
    # as well as the top 20 features
    return {
        "model": model, 
        "rmse": rmse, 
        "mae": mae, 
        "r2": r2, 
        "top20_features": top20}

##########

# function using random forest regression to predict continuous outcome
# takes in train and test X and y, as well as feature names
# returns rmse, mae, r2, and top 20 features
def run_random_forest(X_train, y_train, X_test, y_test, feature_names):
    
    # building and fitting the random forest regression model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        max_features="sqrt",
        random_state=123,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # making predictions on the test set
    y_pred = model.predict(X_test)

    # getting the rmse, mae, and r2 on the test set 
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # generating the predicted vs actual values and residual plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # predicted vs actual values plot
    axes[0].scatter(y_test, y_pred, alpha=0.6)
    axes[0].plot([y_test.min(), y_test.max()],
                 [y_test.min(), y_test.max()],
                 linestyle="--")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title("Predicted vs Actual")

    # residual plot
    residuals = y_test - y_pred
    axes[1].hist(residuals, bins=30)
    axes[1].set_xlabel("Residuals")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.show()
    
    # getting the top 20 most important features
    importances = model.feature_importances_
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)
    top20 = feature_importance.head(20)
    
    # returning the model, rmse, mae, and r2
    # as well as the top 20 features
    return {
        "model": model, 
        "rmse": rmse, 
        "mae": mae, 
        "r2": r2, 
        "top20_features": top20}

##########

# function using xgboost regression to predict continuous outcome
# takes in train and test X and y, as well as feature names
# returns rmse, mae, r2, and top 20 features
def run_xgboost(X_train, y_train, X_test, y_test, feature_names):
    
    # building and fitting the xgboost regression model
    model = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=123,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # making predictions on the test set
    y_pred = model.predict(X_test)

    # getting the rmse, mae, and r2 on the test set 
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # generating the predicted vs actual values and residual plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # predicted vs actual values plot
    axes[0].scatter(y_test, y_pred, alpha=0.6)
    axes[0].plot([y_test.min(), y_test.max()],
                 [y_test.min(), y_test.max()],
                 linestyle="--")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title("Predicted vs Actual")

    # residual plot
    residuals = y_test - y_pred
    axes[1].hist(residuals, bins=30)
    axes[1].set_xlabel("Residuals")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.show()
    
    # getting the top 20 most important features
    importances = model.feature_importances_
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)
    top20 = feature_importance.head(20)
    
    # returning the model, rmse, mae, and r2
    # as well as the top 20 features
    return {
        "model": model, 
        "rmse": rmse, 
        "mae": mae, 
        "r2": r2, 
        "top20_features": top20}

##########

# function to evaluate trained models on external datasets
# takes in a model and an external X and y 
# with the same features and order of features as in training
def evaluate_on_external(model_output, X_ext, y_ext):
  
    # getting the model weights and scaler
    model = model_output["model"]
    scaler = model_output.get("scaler", None)

   # applying scaler to external features if present
    if scaler is not None:
        X_proc = scaler.transform(X_ext)
    else:
        X_proc = X_ext

    # making predictions on the external dataset
    y_pred = model.predict(X_proc)

    # getting the rmse, mae, and r2 on the external set 
    rmse = np.sqrt(mean_squared_error(y_ext, y_pred))
    mae = mean_absolute_error(y_ext, y_pred)
    r2 = r2_score(y_ext, y_pred)

    # the predicted vs actual values and residual plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # predicted vs actual values plot
    axes[0].scatter(y_ext, y_pred, alpha=0.6)
    axes[0].plot([y_ext.min(), y_ext.max()],
                 [y_ext.min(), y_ext.max()],
                 linestyle="--")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title("Predicted vs Actual")

    # residual plot
    residuals = y_ext - y_pred
    axes[1].hist(residuals, bins=30)
    axes[1].set_xlabel("Residuals")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.show()

    # returning the external rmse, mae, and r2
    return {
        "rmse": rmse, 
        "mae": mae, 
        "r2": r2}
