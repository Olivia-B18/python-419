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
from sklearn.decomposition import PCA # used with LinearRegression and LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import BaggingRegressor, BaggingClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, \
    AdaBoostRegressor, AdaBoostClassifier
from sklearn.svm import SVR, SVC

# Tuning and evaluation
from sklearn.metrics import get_scorer_names
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.model_selection import cross_validate

###################################################################################
# CONSTANTS
###################################################################################

# Check what scorer names are available for CV
# print(get_scorer_names())
# exit()

# Seed
SEED = 17
np.random.seed(SEED)

# Load Spotify songs dataframe
TABLE = spotifysongs.load()
SONGS = TABLE["songs"]

# Cross validation settings
NUM_FOLDS = 5

# Targets
NUM_TARGET = "tempo"
CAT_TARGET = "explicit"

# Numeric features
NUM_FEATURES = [
    "duration_s",
    "loudness",
    "speechiness",
    "acousticness",
    "valence",
]

# Categorical features
CAT_FEATURES = [
    "mode",
]
KEYS = [col for col in SONGS.columns if col.startswith("key_")]

# Create dictionary of regression features
reg_feature_names = {
    "num": NUM_FEATURES,
    "cat": CAT_FEATURES + [CAT_TARGET],
    "passthrough": KEYS,
}

# Regression schemas for with hyperparameter space to tune on
reg_model_schema = [
    {
        "model": "elastic",
        "param_grid": {
            "elastic__alpha": [0.1, 1.0, 10],
            "elastic__l1_ratio": [0.1, 0.5, 0.9],
        },
    },
    {
        "model": "pcr",
        "param_grid": {
            "pcr__n_components": [], # filled at runtime
        },
    },
    {
        "model": "knn_reg",
        "param_grid": {
            "knn_reg__n_neighbors": [10, 50, 100],
        },
    },
    {
        "model": "dt_reg",
        "param_grid": {
            "dt_reg__max_depth": [2, 3, 4],
            "dt_reg__min_samples_leaf": [5, 10, 15],
            "dt_reg__ccp_alpha": [0.0, 0.01, 0.1],
        },
    },
    {
        "model": "bag_reg",
        "param_grid": {
            "bag_reg__n_estimators": [10, 50, 100],
            "bag_reg__estimator__max_depth": [2, 3, 4],
            # "bag_reg__estimator__min_samples_leaf": [5, 10, 15],
            "bag_reg__estimator__max_leaf_nodes": [10, 50, 100],
        },
    },
    {
        "model": "rf_reg",
        "param_grid": {
            "rf_reg__n_estimators": [100, 200, 300],
            "rf_reg__max_features": ["sqrt", "log2"],
            "rf_reg__max_depth": [2, 3, 4],
            # "rf_reg__min_samples_leaf": [5, 10, 15],
            "rf_reg__max_leaf_nodes": [10, 50, 100],
        },
    },
    {
        "model": "boost_reg",
        "param_grid": {
            "boost_reg__n_estimators": [50, 100, 150],
            "boost_reg__learning_rate": [0.01, 0.1, 1.0],
            "boost_reg__estimator__max_depth": [2, 3, 4],
        },
    },
    {
        "model": "svr",
        "param_grid": {
            "svr__kernel": ["rbf"],
            "svr__C": [0.1, 1.0, 10.0],
            "svr__gamma": [0.1, 1.0],
            "svr__epsilon": [], # filled at runtime           
        },
    },
]

# Create dictionary of classification features
cla_feature_names = {
    "num": NUM_FEATURES + [NUM_TARGET],
    "cat": CAT_FEATURES,
    "passthrough": KEYS,
}

# Classification schemas for with hyperparameter space to tune on
cla_model_schema = [
    {
        "model": "log",
        "param_grid": {
            "log__C": [0.01, 1.0, 10.0],
            "log__l1_ratio": [0.1, 0.9],
            "log__solver": ["saga"],
            "log__max_iter": [1000],
        },
    },
    {
        "model": "pcc",
        "param_grid": {
            "pcc__n_components": [], # filled at runtime
            "log__C": [0.01, 1.0, 100],
        },
    },
    {
        "model": "knn_cla",
        "param_grid": {
            "knn_cla__n_neighbors": [10, 50, 100],
        },
    },
    {
        "model": "dt_cla",
        "param_grid": {
            "dt_cla__max_depth": [2, 3, 4],
            "dt_cla__min_samples_leaf": [5, 10, 15],
            "dt_cla__ccp_alpha": [0.0, 0.01, 0.1],
        },
    },
    {
        "model": "bag_cla",
        "param_grid": {
            "bag_cla__n_estimators": [10, 50, 100],
            "bag_cla__estimator__max_depth": [2, 3, 4],
            # "bag_cla__estimator__min_samples_leaf": [5, 10, 15],
            "bag_cla__estimator__max_leaf_nodes": [10, 50, 100],
        },
    },
    {
        "model": "rf_cla",
        "param_grid": {
            "rf_cla__n_estimators": [100, 200, 300],
            "rf_cla__max_features": ["sqrt", "log2"],
            "rf_cla__max_depth": [2, 3, 4],
            # "rf_cla__min_samples_leaf": [5, 10, 15],
            "rf_cla__max_leaf_nodes": [10, 50, 100],
        },
    },
    {
        "model": "boost_cla",
        "param_grid": {
            "boost_cla__n_estimators": [50, 100, 150],
            "boost_cla__learning_rate": [0.01, 0.1, 1.0],
            "boost_cla__estimator__max_depth": [2, 3, 4],
        },
    },
    {
        "model": "svc",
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
    model_schema["param_grid"][pca_type + "__n_components"] = np.linspace(1, n_components, 3, dtype=int)

def build_pipeline(
        model_type: str,
        feature_names: dict,
    ) -> Pipeline:
    """
    Build a pipeline given a list of feature names.

    Parameters:
        model_type (str): knn, pca, or pcr model.
        feature_names (dict): feature names keyed by data type.

    Returns:
        Pipeline.
    """

    # Create feature transformers
    transformers = []
    if feature_names["num"]:
        transformers.append(("num", StandardScaler(), feature_names["num"]))
    if feature_names["cat"]:
        transformers.append(("cat", OneHotEncoder(sparse_output=False,
                                                  handle_unknown="ignore",
                                                  ),
                                                  feature_names["cat"],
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
            ("bag_reg", BaggingRegressor(estimator=DecisionTreeRegressor())),
        ])
    elif model_type == "rf_reg":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("rf_reg", RandomForestRegressor()),
        ])
    elif model_type == "boost_reg":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("boost_reg", AdaBoostRegressor(estimator=DecisionTreeRegressor())),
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
            ("bag_cla", BaggingClassifier(estimator=DecisionTreeClassifier())),
        ])
    elif model_type == "rf_cla":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("rf_cla", RandomForestClassifier()),
        ])
    elif model_type == "boost_cla":
        return Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("boost_cla", AdaBoostClassifier(estimator=DecisionTreeClassifier())),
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
        target: pd.Series,
        scoring: list,
    ) -> GridSearchCV:
    """
    Do GridSearchCV on a model.

    Parameters:
        model_schema (dict): schema of model names and features.
        X_train_raw (pd.DataFrame): raw training data.
        feature_names (dict): feature names keyed by data type.
        target (pd.Series): target data for validation.
        scoring (list): metrics for scoring.

    Returns:
        GridSearchCV.
    """

    # Create Pipeline object
    model_pipeline = build_pipeline(model_type=model_schema["model"],
                                    feature_names=feature_names,
                                    )

    # Fill some hyperparameters in param_grid of schema at runtime
    if model_schema["model"] == "pcr":
        get_n_components(model_schema=model_schema,
                         X_train_raw=X_train_raw,
                         pipe=model_pipeline,
                         pca_type="pcr",
                         )
    elif model_schema["model"] == "pcc":
        get_n_components(model_schema=model_schema,
                         X_train_raw=X_train_raw,
                         pipe=model_pipeline,
                         pca_type="pcc",
                         )
    elif model_schema["model"] == "svr":
        model_schema["param_grid"]["svr__epsilon"] = np.array([0.01, 0.1, 1.0]) * target.std()

    # Create GridSearchCV
    grid = GridSearchCV(
        model_pipeline,
        param_grid=model_schema["param_grid"],
        cv=KFold(NUM_FOLDS, shuffle=True, random_state=SEED),
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
    )

    # Fit GridSearchCV
    grid.fit(X_train_raw, target)

    # Print best parameters
    print("Best parameters:")
    for param, value in grid.best_params_.items():
        print("\t{param} : {value}".format(
            param=param,
            value=value,
        ))

    # Print scores
    print("Scoring results (as positives):")
    print("\tTrain {score_type} : {score:.5f}".format(
        score_type=scoring,
        score=abs(grid.cv_results_["mean_train_score"][grid.best_index_]),
    ))
    print("\tValidation {score_type} : {score:.5f}".format(
        score_type=scoring,
        score=abs(grid.cv_results_["mean_test_score"][grid.best_index_]),
    ))

    print("-" * 15)

    # Return
    return grid

###################################################################################
# PART 1 REGRESSION: EIGHT MODEL FAMILIES
###################################################################################

print()
print("=" * 10, "PART 1: REGRESSION", "=" * 10)

# Compile list of training features (include CAT_TARGET)
num_feature_names = NUM_FEATURES
cat_feature_names = CAT_FEATURES + [CAT_TARGET]
all_feature_names = num_feature_names + cat_feature_names + KEYS

# Separate target from features
y_num = SONGS[NUM_TARGET]
X_train = SONGS[all_feature_names]

# Do train-test split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_train, y_num,
                                                            test_size=0.2,
                                                            shuffle=True)

print()
print("Beginning training and validation...")
print()

# Begin GridSearchCV
reg_grids = []
for schema in reg_model_schema:

    # Training and validation
    reg_grid = do_gridsearchcv(
        model_schema=schema,
        X_train_raw=X_train_raw,
        feature_names=reg_feature_names,
        target=y_train,
        scoring=["neg_mean_squared_error"],
    )

    # Add to list of grids
    reg_grids.append(reg_grid)

print()
print("Evaluating regression models...")
print()

# Begin testing
for grid in reg_grids:
    test_score = grid.best_estimator_.score(X_test_raw, y_test)
    print("Best score:", test_score)

# TODO:
# - Modify do_gridsearchcv to take multiple scoring metrics
# - Make evaluate function
# - Return all results in DataFrames

###################################################################################
# PART 2 CLASSIFICATION: EIGHT MODEL FAMILIES
###################################################################################

print()
print("=" * 10, "PART 2: CLASSIFICATION", "=" * 10)

# Compile list of training features (include CAT_TARGET)
num_feature_names = NUM_FEATURES + [NUM_TARGET]
cat_feature_names = CAT_FEATURES
all_feature_names = num_feature_names + cat_feature_names + KEYS

# Separate target from features
y_num = SONGS[CAT_TARGET]
X_train = SONGS[all_feature_names]

# Do train-test split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_train, y_num,
                                                            test_size=0.2,
                                                            shuffle=True)

print()
print("Beginning training and validation...")
print()

# Begin GridSearchCV
cla_grids = []
for schema in cla_model_schema:

    # Training and validation
    cla_grid = do_gridsearchcv(
        model_schema=schema,
        X_train_raw=X_train_raw,
        feature_names=cla_feature_names,
        target=y_train,
        scoring=["accuracy", "f1_macro"],
    )

    # Add to list of grids
    cla_grids.append(cla_grid)

print()
print("Evaluating classification models...")
print()

# Begin testing


###################################################################################
# PART 3 COMPARISON
###################################################################################

print()
print("=" * 10, "PART 3: COMPARISON", "=" * 10)



