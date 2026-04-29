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

from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline, Pipeline 
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

# settings necessary seeds for reproducibility
np.random.seed(123)
tf.random.set_seed(123)

##########

# function using the majority class as a dummy classifier
# takes in train and test X and y
# returns auc, accuracy, and plots
def run_dummy(X_train, y_train, X_test, y_test):
    
    # fitting the dummy model
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)

    # always predicting the majority class
    y_pred = dummy.predict(X_test)
    y_proba = dummy.predict_proba(X_test)[:, 1]

    # getting the accuracy and auc on the test set 
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    # generating the auc/roc and confusion matrix plots
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # auc/roc plot
    axes[0].plot(fpr, tpr, linestyle="--", label=f"Dummy (AUC = {auc:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle=":")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Dummy ROC Curve")
    axes[0].legend()
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1])
    
    # confusion matrix plot
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("Dummy Confusion Matrix")

    plt.tight_layout()
    plt.show()

    # returning the model, accuracy and auc, as well as the confusion matrix
    return {
        "model": dummy, 
        "accuracy": accuracy, 
        "auc": auc, 
        "confusion_matrix": cm}

##########

# function to classify using liblinear solver with l1 and l2 regularization
# takes in train and test X and y, as well as feature names
# returns auc, accuracy, plots, and top 20 features
def run_liblinear(X_train, y_train, X_test, y_test, feature_names):

    # standardizing before applying logistic regression
    pipeline = Pipeline([
        ("scaler", StandardScaler()),  
        ("model", LogisticRegression(max_iter=1000))  
    ])

    # hyperparameter grid for regularization type and inverse strength
    param_grid = {
        "model__penalty": ["l1", "l2"],    
        "model__C": [0.01, 0.1, 1, 10],    
        "model__solver": ["liblinear"]     
    }

    # conducting cross validation and hyperparameter tuning 
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",  
        n_jobs=-1            
    )
    grid.fit(X_train, y_train)
    
    # getting the best model and predicting
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    # getting the accuracy and auc on the test set 
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    # generating the auc/roc and confusion matrix plots
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # auc/roc plot
    axes[0].plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--")  
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Liblinear ROC Curve")
    axes[0].legend()
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1])

    # confusion matrix plot
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("Liblinear Confusion Matrix")

    plt.tight_layout()
    plt.show()

    # generating the classification report
    report = classification_report(y_test, y_pred)

    # getting the top 20 most important features
    coefs = best_model.named_steps["model"].coef_[0]
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs,
        "abs_importance": np.abs(coefs)
    }).sort_values(by="abs_importance", ascending=False)
    top20 = feature_importance.head(20)

    # returning the model, accuracy and auc, as well as the confusion matrix,
    # classification report, and the top 20 features
    return {
        "model": best_model,
        "best_params": grid.best_params_,
        "accuracy": accuracy,
        "auc": auc,
        "confusion_matrix": cm,
        "classification_report": report,
        "top20_features": top20
    }

##########

# function to classify using lbfgs solver with l2 regularization
# takes in train and test X and y, as well as feature names
# returns auc, accuracy, plots, and top 20 features
def run_lbfgs(X_train, y_train, X_test, y_test, feature_names):
    
    # standardizing, conducting cross validation, and hyperparameter tuning
    model = make_pipeline(
        StandardScaler(),  
        LogisticRegressionCV(
            Cs=10,                 
            cv=5,                  
            penalty="l2",          
            solver="lbfgs",        
            max_iter=1000,
            class_weight=None,
            scoring="roc_auc",      
            n_jobs=-1
        )
    )
    model.fit(X_train, y_train)
    
    # getting the value of inverse strength for the best model
    # and predicting
    best_C = model.named_steps["logisticregressioncv"].C_[0]
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # getting the accuracy and auc on the test set 
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    # generating the auc/roc and confusion matrix plots
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # auc/roc plot
    axes[0].plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Lbfgs ROC Curve")
    axes[0].legend()
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1])

    # confusion matrix plot
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("Lbfgs Confusion Matrix")

    plt.tight_layout()
    plt.show()
    
    # generating the classification report
    report = classification_report(y_test, y_pred)
        
    # getting the top 20 most important features
    coefs = model.named_steps["logisticregressioncv"].coef_[0]
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs,
        "abs_importance": np.abs(coefs)
    }).sort_values(by="abs_importance", ascending=False)
    top20 = feature_importance.head(20)

    # returning the model, accuracy and auc, as well as the confusion matrix,
    # classification report, and the top 20 features
    return {
        "model": model,
        "best_C": best_C,
        "accuracy": accuracy,
        "auc": auc,
        "confusion_matrix": cm,
        "classification_report": report,
        "top20_features": top20
    }

##########

# function to classify using a random forest classifier
# takes in train and test X and y, as well as feature names
# returns auc, accuracy, plots, and top 20 features
def run_random_forest(X_train, y_train, X_test, y_test, feature_names):
   
    # base random forest model
    rf = RandomForestClassifier(
        random_state=123,
        class_weight=None,
        n_jobs=-1
    )

    # hyperparameter grid for number of estimators and maximum tree depth
    param_grid = {
        "n_estimators": [100, 300],
        "max_depth": [None, 10, 20]
    }

    # conducting cross validation and hyperparameter tuning
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=123)
    grid = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1
    )
    grid.fit(X_train, y_train)

    # getting the best model and predicting
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    # getting the accuracy and auc on the test set 
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    # generating the auc/roc and confusion matrix plots
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # auc/roc plot
    axes[0].plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Random Forest ROC Curve")
    axes[0].legend()

    # confusion matrix plot
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("Random Forest Confusion Matrix")

    plt.tight_layout()
    plt.show()

    # generating the classification report
    report = classification_report(y_test, y_pred)
        
    # getting the top 20 most important features
    importances = best_model.feature_importances_
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)
    top20 = feature_importance.head(20)

    # returning the model, accuracy and auc, as well as the confusion matrix,
    # classification report, and the top 20 features
    return {
        "model": best_model,
        "best_params": grid.best_params_,
        "accuracy": accuracy,
        "auc": auc,
        "confusion_matrix": cm,
        "classification_report": report,
        "top20_features": top20
    }

##########

# function to classify using an xgboost classifier
# takes in train and test X and y, as well as feature names
# returns auc, accuracy, plots, and top 20 features
def run_xgboost(X_train, y_train, X_test, y_test, feature_names):
    
    # defining a basic xgboost classifier
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=123,
        eval_metric="auc",
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # making predictions on the test set
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # getting the accuracy and auc on the test set 
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
  
    # generating the auc/roc and confusion matrix plots
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # auc/roc plot
    axes[0].plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("XGBoost ROC Curve")
    axes[0].legend()

    # confusion matrix plot
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("XGBoost Confusion Matrix")

    plt.tight_layout()
    plt.show()

    # generating the classification report
    report = classification_report(y_test, y_pred)
    
    # getting the top 20 most important features
    importances = model.feature_importances_
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)
    top20 = feature_importance.head(20)

    # returning the model, accuracy and auc, as well as the confusion matrix,
    # classification report, and the top 20 features
    return {
        "model": model,
        "accuracy": accuracy,
        "auc": auc,
        "confusion_matrix": cm,
        "classification_report": report,
        "top20_features": top20
    }

##########

# function to classify using a simple MLP model
# takes in train and test X and y 
# returns auc, accuracy, and plots
def run_mlp(X_train, y_train, X_test, y_test):
    
    # standardizing train and test features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # building and compiling a basic MLP model
    model = Sequential([
        Dense(256, activation="relu", input_shape=(X_train_scaled.shape[1],)),
        Dropout(0.4),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["AUC"]
    )

    # incorporating early stopping
    early_stop = EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=10,
        restore_best_weights=True
    )

    # training the MLP
    history = model.fit(
        X_train_scaled,
        y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=64,
        callbacks=[early_stop],
        verbose=0
    )

    # making predictions on the scaled test set
    y_prob = model.predict(X_test_scaled).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    # getting the accuracy and auc on the test set 
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    # generating the auc/roc and confusion matrix plots
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # auc/roc plot
    axes[0].plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--")
    axes[0].set_title("MLP ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    # confusion matrix plot
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_title("MLP Confusion Matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.show()
    
    # generating the classification report
    report = classification_report(y_test, y_pred)
    
    # visualizing the training curve
    plt.figure()
    plt.plot(history.history["auc"], label="Train AUC")
    plt.plot(history.history["val_auc"], label="Val AUC")
    plt.xlabel("Epoch")
    plt.ylabel("AUC")
    plt.title("MLP Training Curve")
    plt.legend()
    plt.show()

    # returning the model, accuracy and auc, as well as the confusion matrix,
    # and classification report
    return {
        "model": model,
        "scaler": scaler,
        "accuracy": accuracy,
        "auc": auc,
        "confusion_matrix": cm,
        "classification_report": report
        
    }

##########

def run_latent_mlp(X_train, y_train, X_test, y_test):

    # standardizing train and test features
    scaler = StandardScaler()
    X_train_enc = scaler.fit_transform(X_train)
    X_test_enc = scaler.transform(X_test)

    # building and compiling a basic MLP model
    # with a latent representation layer
    input_dim = X_train_enc.shape[1]
    inputs = Input(shape=(input_dim,))

    x = Dense(512, activation="relu")(inputs)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    latent = Dense(32, activation="relu", name="latent")(x)

    x = Dense(64, activation="relu")(latent)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["AUC"]
    )

    # incorporating early stopping
    early_stop = EarlyStopping(
        monitor="val_auc",  
        mode="max",
        patience=10,
        restore_best_weights=True
    )

    # training the MLP
    history = model.fit(
        X_train_enc,
        y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=64,
        callbacks=[early_stop],
        verbose=0
    )

    # making predictions on the scaled test set
    y_prob = model.predict(X_test_enc).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    # getting the accuracy and auc on the test set 
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    # generating the auc/roc and confusion matrix plots
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # auc/roc plot
    axes[0].plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--")
    axes[0].set_title("Latent MLP ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    # confusion matrix plot
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_title("Latent MLP Confusion Matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.show()

    # visualizing the training curve
    plt.figure()
    plt.plot(history.history["auc"], label="Train AUC")
    plt.plot(history.history["val_auc"], label="Val AUC")
    plt.xlabel("Epoch")
    plt.ylabel("AUC")
    plt.title("Latent MLP Training Curve")
    plt.legend()
    plt.show()
        
    # generating the classification report
    report = classification_report(y_test, y_pred)

    # returning the model, accuracy and auc, as well as the confusion matrix,
    # and classification report
    return {
        "model": model,
        "scaler": scaler,
        "accuracy": accuracy,
        "auc": auc,
        "confusion_matrix": cm,
        "classification_report": report
    }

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
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_proc)[:, 1]
        y_pred = model.predict(X_proc)

    else:
        y_prob = model.predict(X_proc).ravel()
        y_pred = (y_prob >= 0.5).astype(int)

    # getting the accuracy and auc on the external set 
    accuracy = accuracy_score(y_ext, y_pred)
    auc = roc_auc_score(y_ext, y_prob)

    # generating the auc/roc and confusion matrix plots
    fpr, tpr, _ = roc_curve(y_ext, y_prob)
    cm = confusion_matrix(y_ext, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # auc/roc plot
    axes[0].plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--")
    axes[0].set_title("External Data ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    # confusion matrix plot
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_title("External Data Confusion Matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.show()

    # generating the classification report
    report = classification_report(y_ext, y_pred)
        
    # returning the external accuracy and auc, as well as the confusion matrix,
    # and classification report
    return {
        "accuracy": accuracy,
        "auc": auc,
        "confusion_matrix": cm,
        "classification_report": report
    }
