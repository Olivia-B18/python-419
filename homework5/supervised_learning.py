"""
Olivia Buchanan
Homework 5: Supervised Learning Wrap-Up

To pipe program output to a file:
python supervised_learning.py 2>&1 | tee output.txt
"""

# Spotify songs dataset
import spotifysongs

# Basic Python
import numpy as np
import pandas as pd

# Preparing data
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Regression and classification models
from sklearn.linear_model import ElasticNet, LinearRegression, LogisticRegression
from sklearn.decomposition import PCA # used w/ LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import BaggingRegressor, BaggingClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, \
    AdaBoostRegressor, AdaBoostClassifier
from sklearn.svm import SVR, SVC

# Tuning and evaluation
# from sklearn.metrics import get_scorer_names
from sklearn.model_selection import train_test_split, KFold, GridSearchCV

###################################################################################
# CONSTANTS
###################################################################################

# Check what scorer names are available for CV
# print(get_scorer_names())
# exit()

# Seed
SEED = 17
np.random.seed(SEED)

# Configure pandas DataFrame printing
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)
# Alt option: print(df.to_string())

# Load Spotify songs dataframe
TABLE = spotifysongs.load()
SONGS = TABLE["songs"]

# Cross validation settings
NUM_FOLDS = 5
REFIT_SCORING = {
    "reg": "neg_mean_squared_error",
    "cla": "f1_macro",
}

# Targets (num = numeric, bin = binary [pracitcally categorical])
NUM_TARGET = "tempo"
BIN_TARGET = "explicit"

# Features
NUM_FEATURES = [
    "duration_s",
    "loudness",
    "speechiness",
    "acousticness",
    "valence",
]
BIN_FEATURES = [
    "mode",
]
KEYS = [col for col in SONGS.columns if col.startswith("key_")]

# Dictionaries of regression/classification features
reg_feature_names = {
    "num": NUM_FEATURES,
    "bin": BIN_FEATURES + [BIN_TARGET],
    "passthrough": KEYS,
}
cla_feature_names = {
    "num": NUM_FEATURES + [NUM_TARGET],
    "bin": BIN_FEATURES,
    "passthrough": KEYS,
}

# Schemas for with hyperparameter space to tune on
reg_model_schema = [
    {
        "model_type": "elastic",
        "param_grid": {
            "elastic__alpha": [0.1, 1.0, 10],
            "elastic__l1_ratio": [0.1, 0.5, 0.9],
        },
    },
    {
        "model_type": "pcr",
        "param_grid": {
            "pcr__n_components": [], # filled at runtime
        },
    },
    {
        "model_type": "knn_reg",
        "param_grid": {
            "knn_reg__n_neighbors": [10, 50, 100],
        },
    },
    {
        "model_type": "dt_reg",
        "param_grid": {
            "dt_reg__max_depth": [2, 3, 4],
            "dt_reg__min_samples_leaf": [5, 10, 15],
            "dt_reg__ccp_alpha": [0.0, 0.01, 0.1],
        },
    },
    {
        "model_type": "bag_reg",
        "param_grid": {
            "bag_reg__n_estimators": [10, 50, 100],
            "bag_reg__estimator__max_depth": [2, 3, 4],
            # "bag_reg__estimator__min_samples_leaf": [5, 10, 15],
            "bag_reg__estimator__max_leaf_nodes": [10, 50, 100],
        },
    },
    {
        "model_type": "rf_reg",
        "param_grid": {
            "rf_reg__n_estimators": [100, 200, 300],
            "rf_reg__max_features": ["sqrt", "log2"],
            "rf_reg__max_depth": [2, 3, 4],
            # "rf_reg__min_samples_leaf": [5, 10, 15],
            "rf_reg__max_leaf_nodes": [10, 50, 100],
        },
    },
    {
        "model_type": "boost_reg",
        "param_grid": {
            "boost_reg__n_estimators": [50, 100, 150],
            "boost_reg__learning_rate": [0.01, 0.1, 1.0],
            "boost_reg__estimator__max_depth": [2, 3, 4],
        },
    },
    {
        "model_type": "svr",
        "param_grid": {
            "svr__kernel": ["rbf"],
            "svr__C": [0.1, 1.0, 10.0],
            "svr__gamma": [0.1, 1.0],
            "svr__epsilon": [], # filled at runtime           
        },
    },
]
cla_model_schema = [
    {
        "model_type": "log",
        "param_grid": {
            "log__C": [0.01, 1.0, 10.0],
            "log__l1_ratio": [0.1, 0.9],
            "log__solver": ["saga"],
            "log__max_iter": [1000],
            "log__tol": [0.001],
        },
    },
    {
        "model_type": "pcc",
        "param_grid": {
            "pcc__n_components": [], # filled at runtime
            "log__C": [0.01, 1.0, 100],
        },
    },
    {
        "model_type": "knn_cla",
        "param_grid": {
            "knn_cla__n_neighbors": [10, 50, 100],
        },
    },
    {
        "model_type": "dt_cla",
        "param_grid": {
            "dt_cla__max_depth": [2, 3, 4],
            "dt_cla__min_samples_leaf": [5, 10, 15],
            "dt_cla__ccp_alpha": [0.0, 0.01, 0.1],
        },
    },
    {
        "model_type": "bag_cla",
        "param_grid": {
            "bag_cla__n_estimators": [10, 50, 100],
            "bag_cla__estimator__max_depth": [2, 3, 4],
            # "bag_cla__estimator__min_samples_leaf": [5, 10, 15],
            "bag_cla__estimator__max_leaf_nodes": [10, 50, 100],
        },
    },
    {
        "model_type": "rf_cla",
        "param_grid": {
            "rf_cla__n_estimators": [100, 200, 300],
            "rf_cla__max_features": ["sqrt", "log2"],
            "rf_cla__max_depth": [2, 3, 4],
            # "rf_cla__min_samples_leaf": [5, 10, 15],
            "rf_cla__max_leaf_nodes": [10, 50, 100],
        },
    },
    {
        "model_type": "boost_cla",
        "param_grid": {
            "boost_cla__n_estimators": [50, 100, 150],
            "boost_cla__learning_rate": [0.01, 0.1, 1.0],
            "boost_cla__estimator__max_depth": [2, 3, 4],
        },
    },
    {
        "model_type": "svc",
        "param_grid": {
            "svc__kernel": ["rbf"],
            "svc__C": [0.1, 1.0, 10.0],
            "svc__gamma": [0.01, 1.0],
        },
    },
]

###################################################################################
# FUNCTIONS
###################################################################################

def get_n_components(
        model_schema: dict,
        X_train_raw: pd.DataFrame,
        pipe: Pipeline,
        pca_type: str,
    ) -> None:
    """
    Determines how many n_components to use in a PCA schema.

    Parameters:
        model_schema (dict): schema for the model.
        pipe (Pipeline): pipe created for the model.
        pca_type (str): type of pca being done.
    
    Returns:
        None.
    """

    # Find n_components by fitting prep step
    prep_step = pipe.named_steps["prep"]
    n_components = prep_step.fit_transform(X_train_raw).shape[1]

    # Update model schema with good range of n_components
    model_schema["param_grid"][pca_type + "__n_components"] = \
        np.linspace(1, n_components, 3, dtype=int)

def build_pipeline(
        model_type: str,
        feature_names: dict,
    ) -> Pipeline:
    """
    Build a pipeline given a list of feature names.

    Parameters:
        model_type (str): type of model.
        feature_names (dict): feature names keyed by data type.

    Returns:
        Pipeline.
    """

    # Create feature transformers (multi-class cat vars already one-hot encoded)
    transformers = []
    if feature_names["num"]:
        transformers.append(("num", StandardScaler(), feature_names["num"]))
    if feature_names["bin"]:
        transformers.append(("bin", OneHotEncoder(sparse_output=False,
                                                  handle_unknown="ignore",
                                                  drop="if_binary",
                                                  ),
                                                  feature_names["bin"],
                                                  ))
    if feature_names["passthrough"]:
        transformers.append(("pass", "passthrough", feature_names["passthrough"]))

    # Return Pipeline
    if model_type == "elastic":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("elastic", ElasticNet()),
        ])
    elif model_type == "pcr":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("pcr", PCA()),
            ("lr", LinearRegression()),
        ])
    elif model_type == "knn_reg":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("knn_reg", KNeighborsRegressor()),
        ])
    elif model_type == "dt_reg":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("dt_reg", DecisionTreeRegressor()),
        ])
    elif model_type == "bag_reg":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("bag_reg", BaggingRegressor(
                estimator=DecisionTreeRegressor(),
            )),
        ])
    elif model_type == "rf_reg":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("rf_reg", RandomForestRegressor()),
        ])
    elif model_type == "boost_reg":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("boost_reg", AdaBoostRegressor(
                estimator=DecisionTreeRegressor(),
            )),
        ])
    elif model_type == "svr":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("svr", SVR()),
        ])
    elif model_type == "log":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("log", LogisticRegression()),
        ])
    elif model_type == "pcc":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("pcc", PCA()),
            ("log", LogisticRegression()),
        ])
    elif model_type == "knn_cla":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("knn_cla", KNeighborsClassifier()),
        ])
    elif model_type == "dt_cla":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("dt_cla", DecisionTreeClassifier()),
        ])
    elif model_type == "bag_cla":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("bag_cla", BaggingClassifier(
                estimator=DecisionTreeClassifier(),
            )),
        ])
    elif model_type == "rf_cla":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("rf_cla", RandomForestClassifier()),
        ])
    elif model_type == "boost_cla":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("boost_cla", AdaBoostClassifier(
                estimator=DecisionTreeClassifier(),
            )),
        ])
    elif model_type == "svc":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("svc", SVC()),
        ])
    else:
        return None      

def do_gridsearchcv(
        model_schema: dict,
        X_train_raw: pd.DataFrame,
        feature_names: dict,
        train_target: pd.Series,
        scoring: list,
        refit: str,
    ) -> dict:
    """
    Do GridSearchCV on a model and return grid.

    Parameters:
        model_schema (dict): schema of model names and features.
        X_train_raw (pd.DataFrame): raw training data.
        feature_names (dict): feature names keyed by data type.
        train_target (pd.Series): target data for validation.
        scoring (list): metrics for scoring.
        refit (str): scoring to use for determining best model.

    Returns:
        Dictionary. GridSearchCV as well as training and validation results.
    """

    # Create Pipeline object
    model_pipeline = build_pipeline(model_type=model_schema["model_type"],
                                    feature_names=feature_names,
                                    )

    # Fill some hyperparameters in param_grid of schema at runtime
    if model_schema["model_type"] == "pcr":
        # Calculate n_components for PCR at runtime
        get_n_components(model_schema=model_schema,
                         X_train_raw=X_train_raw,
                         pipe=model_pipeline,
                         pca_type="pcr",
                         )
    elif model_schema["model_type"] == "pcc":
        # Calculate n_components for PCC at runtime
        get_n_components(model_schema=model_schema,
                         X_train_raw=X_train_raw,
                         pipe=model_pipeline,
                         pca_type="pcc",
                         )
    elif model_schema["model_type"] == "svr":
        # Scale epsilon for SVR according to std of target
        model_schema["param_grid"]["svr__epsilon"] = \
            np.array([0.01, 0.1, 1.0]) * train_target.std()
    elif model_schema["model_type"] == "log":
        # Remove key to serve as baseline in LogisiticRegression
        for item in feature_names:
            if item.startswith("key"):
                feature_names.remove(item)
                break

    # Create GridSearchCV
    grid = GridSearchCV(
        model_pipeline,
        param_grid=model_schema["param_grid"],
        cv=KFold(NUM_FOLDS, shuffle=True, random_state=SEED),
        scoring=scoring,
        refit=refit,
        return_train_score=True,
        n_jobs=-1,
    )

    # Fit GridSearchCV
    grid.fit(X_train_raw, train_target)

    # Set up results dictionary to return
    results = {
        "model_type": model_schema["model_type"],
        "grid": grid,
        "best_params": {},
        "scores": {},
    }

    # Store best parameters
    for param, value in grid.best_params_.items():
        results["best_params"][param] = value

    # Store training and validation scores
    for score_type, score in grid.cv_results_.items():
        if "mean_train" in score_type or "mean_test" in score_type:
            results["scores"][score_type] = abs(score[grid.best_index_])

    # Return
    return results

def evaluate_gridsearchcv(
        model_type: str,
        grid: GridSearchCV,
        X_test_raw: pd.DataFrame,
        test_target: pd.Series,
    ) -> dict:
    """
    Test best model from GridSearchCV.

    Parameters:
        model_type (str): type of model.
        grid (GridSearchCV): grid.
        X_test_raw (pd.DataFrame): raw test data.
        test_target (pd.Series): raw test data.
    
    Returns:
        Dictionary. Model type and test scores.
    """

    # Set up results dictionary to return
    results = {
        "model_type": model_type,
        "scores": {},
    }

    # Calculate testing scores
    for key, scorer in grid.scorer_.items():
        results["scores"][key] = abs(scorer(
            grid.best_estimator_,
            X_test_raw,
            test_target,
        ))

    # Return
    return results

###################################################################################
# PART 1 REGRESSION: EIGHT MODEL FAMILIES
###################################################################################

print()
print("=" * 10, "PART 1: REGRESSION", "=" * 10)

# Compile list of training features (include BIN_TARGET)
num_feature_names = NUM_FEATURES
bin_feature_names = BIN_FEATURES + [BIN_TARGET]
all_feature_names = num_feature_names + bin_feature_names + KEYS

# Separate target from features
y_num = SONGS[NUM_TARGET]
X_train = SONGS[all_feature_names]

# Do train-test split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_train, y_num,
                                                            test_size=0.2,
                                                            shuffle=True)

# Set up table for regression results
reg_df = pd.DataFrame(columns=[
    "Model",
    "Best hyperparameters",
    "CV MSE",
    "Training MSE",
    "Test MSE",
])

# GridSearchCV
for schema in reg_model_schema:

    # Train and validate
    train_result = do_gridsearchcv(
        model_schema=schema,
        X_train_raw=X_train_raw,
        feature_names=reg_feature_names,
        train_target=y_train,
        scoring=[REFIT_SCORING["reg"]],
        refit=REFIT_SCORING["reg"]
    )

    # Print train and validate results
    print("Model type:", train_result["model_type"])
    print("Best parameters:")
    for key, value in train_result["best_params"].items():
        print("\t {key} : {value}".format(key=key, value=value))
    print("Training and validation results:")
    for key, value in train_result["scores"].items():
        print("\t {key} : {value}".format(key=key, value=value))

    # Test
    test_result = evaluate_gridsearchcv(
        model_type=train_result["model_type"],
        grid=train_result["grid"],
        X_test_raw=X_test_raw,
        test_target=y_test,
    )

    # Print test results
    print("Testing results (as positives):")
    for key, value in test_result["scores"].items():
        print("\t {key} : {value}".format(key=key, value=value))

    # Add results to table of regression results
    new_row = {
        "Model": test_result["model_type"],
        "Best hyperparameters": train_result["best_params"],
        "CV MSE": train_result["scores"]["mean_test_neg_mean_squared_error"],
        "Training MSE": train_result["scores"]["mean_train_neg_mean_squared_error"],
        "Test MSE": test_result["scores"]["neg_mean_squared_error"],
    }
    reg_df = pd.concat([reg_df, pd.DataFrame([new_row])], ignore_index=True)

    # Visual divider
    print("-" * 15)


###################################################################################
# PART 2 CLASSIFICATION: EIGHT MODEL FAMILIES
###################################################################################

print()
print("=" * 10, "PART 2: CLASSIFICATION", "=" * 10)

# Compile list of training features (include NUM_TARGET)
num_feature_names = NUM_FEATURES + [NUM_TARGET]
bin_feature_names = BIN_FEATURES
all_feature_names = num_feature_names + bin_feature_names + KEYS

# Separate target from features
y_num = SONGS[BIN_TARGET]
X_train = SONGS[all_feature_names]

# Do train-test split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_train, y_num,
                                                            test_size=0.2,
                                                            shuffle=True)

# Set up table for classification results
cla_df = pd.DataFrame(columns=[
    "Model",
    "Best hyperparameters",
    "CV Accuracy",
    "Training Accuracy",
    "Test Accuracy",
    "CV macro-F1",
    "Training macro-F1",
    "Test macro-F1",
])

# GridSearchCV
for schema in cla_model_schema:

    # Train and validate
    train_result = do_gridsearchcv(
        model_schema=schema,
        X_train_raw=X_train_raw,
        feature_names=cla_feature_names,
        train_target=y_train,
        scoring=[REFIT_SCORING["cla"], "accuracy"],
        refit=REFIT_SCORING["cla"]
    )

    # Print train and validate results
    print("Model type:", train_result["model_type"])
    print("Best parameters:")
    for key, value in train_result["best_params"].items():
        print("\t {key} : {value}".format(key=key, value=value))
    print("Training and validation results:")
    for key, value in train_result["scores"].items():
        print("\t {key} : {value}".format(key=key, value=value))

    # Test
    test_result = evaluate_gridsearchcv(
        model_type=train_result["model_type"],
        grid=train_result["grid"],
        X_test_raw=X_test_raw,
        test_target=y_test,
    )

    # Print test results
    print("Testing results (as positives):")
    for key, value in test_result["scores"].items():
        print("\t {key} : {value}".format(key=key, value=value))

    # Add results to table of regression results
    new_row = {
        "Model": test_result["model_type"],
        "Best hyperparameters": train_result["best_params"],
        "CV Accuracy": train_result["scores"]["mean_test_accuracy"],
        "Training Accuracy": train_result["scores"]["mean_train_accuracy"],
        "Test Accuracy": test_result["scores"]["accuracy"],
        "CV macro-F1": train_result["scores"]["mean_test_f1_macro"],
        "Training macro-F1": train_result["scores"]["mean_train_f1_macro"],
        "Test macro-F1": test_result["scores"]["f1_macro"],
    }
    cla_df = pd.concat([cla_df, pd.DataFrame([new_row])], ignore_index=True)

    # Visual divider
    print("-" * 15)

###################################################################################
# PART 3: COMPARE RESULTS
###################################################################################

print()
print("=" * 10, "PART 3: COMPARISON", "=" * 10)

# Print tables of results
print()
print("Regression DataFrame:")
print(reg_df)

print()
print("Classification DataFrame:")
print(cla_df)

# Save tables as CSV
reg_df.to_csv("reg_df.csv", header=False, index=False)
cla_df.to_csv("cla_df.csv", header=False, index=False)
