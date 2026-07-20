Welcome to the project files for Machine Learning and Voronoi-Based Decision Boundaries for Bacterial Vaginosis to determine population- specific Microbial Interactions

The following relevant python scripts are included in this GitHub:

joining.py - script used for combining the Ravel study and Srinivasan study datasets together

utils.py - contains utility functions utilized for model training and dataset handling. These functions are mostly called within the main.py script

hyperparams.py - contains necessary functions for hyperparameter tuning via Hyperopt

main.py - main script for training machine learning models

bests.py - script for exploring training results and identifying best performing models for each population group

importances.py - script used for permutation importances of best trained model

decisionboundary.py - script used for creating 2-dimensional voronoi based decision boundaries from the best performing models

validate.py - script used for all things related to testing the decision boundaries on the external datasets

Please contact the paper's corresponding author for any questions and further requests.