""" 
Script for exploration and testing of combined
srinivasan and ravel datasets

"""

import pandas as pd


df = pd.read_csv("data/combined_normalized.csv")

#Simplify Ethnic Groups
ethnic_list = ['Asian', 'White', 'Black']
for i,j in enumerate(df.Ethnic):
    if j in ethnic_list:
        pass
    else:
        df.loc[i,"Ethnic"] = 'Other'
        
del ethnic_list, i, j


from utils import mass_train
import warnings
import argparse
import numpy as np
import pickle


parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()

#
rng = np.random.default_rng(args.seed)
random_state = int(rng.integers(1_000_000))

   
with warnings.catch_warnings():
    warnings.simplefilter("ignore")

    df_fit = df.copy()
    
    THRESHOLD = 7
    df_fit['Nugent score'][df_fit['Nugent score'] < THRESHOLD] = 0
    df_fit['Nugent score'][df_fit['Nugent score'] >= THRESHOLD] = 1
    
    df_White = df_fit[df_fit.Ethnic == 'White']
    df_Black = df_fit[df_fit.Ethnic == 'Black']
    df_Asian = df_fit[df_fit.Ethnic == 'Asian']
    df_Other = df_fit[df_fit.Ethnic == 'Other']
    
    X = df_fit.iloc[:,0:-2]
    X_White = df_White.iloc[:,0:-2]
    X_Black = df_Black.iloc[:,0:-2]
    X_Asian = df_Asian.iloc[:,0:-2]
    X_Other = df_Other.iloc[:,0:-2]
    
    y = df_fit.iloc[:,-1]
    y_White = df_White.iloc[:,-1]
    y_Black = df_Black.iloc[:,-1]
    y_Asian = df_Asian.iloc[:,-1]
    y_Other = df_Other.iloc[:,-1]
    
    results = pd.DataFrame()
    val_results = pd.DataFrame()
        #
    for ethnic_group in ['Total','White','Black','Asian','Other']:
        #
        for feature_test in ['No Test','Gini','Ftest','Ttest','Pbsig','Pbcorr']:
                #
            for set_clf in ['LR','RF','SVM','MLP','XGB']:
                
                print(f'Ethnic group: {ethnic_group}')
                print(f'Feature test: {feature_test}')
                print(f'Model: {set_clf}')
                print(f'Seed: {args.seed}...')
                
                temp_result, clf, important, val_result = mass_train(
                    ethnic_group = ethnic_group,
                    feature_test = feature_test, 
                    set_clf = set_clf, 
                    random_state = random_state
                    )
                
                results = pd.concat([results, temp_result])
                save_to = 'results/model_results'+str(args.seed)+'.csv'
                results.to_csv(save_to)
                
                val_results = pd.concat([val_results, val_result])
                save_to = 'validation_results/validation_results'+str(args.seed)+'.csv'
                val_results.to_csv(save_to)
                
                filename = 'models/' + ethnic_group + set_clf + feature_test + str(args.seed) + '_model.pickle'
                with open(filename, 'wb') as file:
                    pickle.dump(clf, file)
                    
                filename = 'importances/' + ethnic_group + set_clf + feature_test + str(args.seed) + '_important.pickle'
                with open(filename, 'wb') as file:
                    pickle.dump(important, file)
                
    
    print("Successfully Done!")
    
                