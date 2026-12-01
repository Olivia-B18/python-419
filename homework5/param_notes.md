# Hyperparameter Notes

## Regression Models

`alpha` of ElasticNet
* Description: strength of regularization where higher is stronger,
reducing overfitting
* Values: from 0.1 to 10, often powers of 10
* Sources: https://sklearner.com/sklearn-lasso-alpha-parameter/

`l1_ratio` of ElasticNet
* Description: defines how much to weight towards ridge (0) vs lasso (1) regularization
* Values: [0.1, 0.5, 0.9]
* Sources: https://sklearner.com/sklearn-elasticnet-l1_ratio-parameter/

`n_components` of PCR and PCC
* Description: number of components (axes) to use for prediction
* Values: from 1 to "len(n_components) - 1"
* Sources: convo with Claude indicated that n_components will vary depending on the pipe.
Refer to `homework5/claude_convo.md` for the full conversation.

`n_neighbors` of KNN
* Description: number of neighbors to use where higher reduces variance
* Values: [10, 50, 100]
* Sources: none.

`max_depth` of DTs
* Description: maximum number of levels for a tree.
* Values: from 1 to 10
* Sources: https://sklearner.com/sklearn-decisiontreeregressor-max_depth-parameter/

`min_samples_leaf`ofn DTs
* Description: number of samples needed to be a leaf where higher means smaller tree
with more bias
* Values: from 1 to 20
* Sources: https://sklearner.com/sklearn-decisiontreeregressor-min_samples_leaf-parameter/

`max_leaf_nodes` of DTs
* Description: maximum number of leaf nodes for a tree where higher risks overfitting
* Values: from 10 to 100
* Sources: https://sklearner.com/sklearn-decisiontreeregressor-max_leaf_nodes-parameter/

`ccp_alpha` of DTs
* Description: strength of cost complexity pruning where higher is more pruning,
preventing overfitting
* Values: from 0.0 to 0.1
* Sources: https://sklearner.com/sklearn-decisiontreeregressor-ccp_alpha-parameter/

`n_estimators` of Bagging
* Description: number of estimators (bags) to use where higher reduces variance
* Values: from 10 to 100
* Sources: https://sklearner.com/sklearn-baggingregressor-n_estimators-parameter/

`n_estimators` of RFs
* Description: number of decision trees to use where higher reduces variance
* Values: from 100 to 1000
* Sources: https://sklearner.com/sklearn-randomforestregressor-n_estimators-parameter/

`max_features` of RFs
* Description: how many features considered when looking for best split for a node
where higher is more features, increasing variance
* Values: ints or "sqrt" or "log2" of n_features
* Sources: https://sklearner.com/sklearn-randomforestregressor-max_features-parameter/

`n_estimators` of Booster
* Description: number of estimators (bags) to use where higher reduces variance
but eventually overfits
* Values: from 50 to 500
* Sources: https://sklearner.com/sklearn-adaboostregressor-n_estimators-parameter/

`learning_rate` of Booster
* Description: how fast each weak learner learns where higher is faster but may
destabilize learning
* Values: from 0.01 to 1.0
* Sources: https://sklearner.com/sklearn-adaboostregressor-learning_rate-parameter/

`C` of SVRs
* Description: control model complexity versus training error where higher leads
to high complexity / low training error but risks overfitting
* Values: from 0.1 to 100
* Sources: https://sklearner.com/sklearn-svr-c-parameter/

`gamma` of SVRs
* Description: controls how much an individual sample affects predictions where
higher risks overfitting
* Values: from 0.1 to 100
* Sources: https://sklearner.com/sklearn-svr-gamma-parameter/

`epsilon` of SVRs
* Description: controls tolerance for error up or down where higher results
in fewer support vectors and underfitting
* Values: from 0.01 to 1.0
* Sources: https://sklearner.com/sklearn-svr-epsilon-parameter/

## Classification Models

`C` in LogisticRegression
* Description: inverse of the regularization strength where higher means less regularization and more risk of overfitting
* Values: from 0.01 to 100
* Sources: https://sklearner.com/sklearn-logisticregression-c-parameter/

`l1_ratio` in LogisticRegression
* Description: weights lasso (1) vs ridge (0) regression
* Values: 0.1 and 0.9
* Sources: https://sklearner.com/sklearn-logisticregression-l1_ratio-parameter/