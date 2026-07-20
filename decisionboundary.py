# -*- coding: utf-8 -*-
"""
Created on Tue Sep 17 17:39:39 2024

@author: camer
"""
import pandas as pd
import numpy as np
import pickle
import os
import warnings
from utils import get_train_test,generate_grid_points
from sklearn.neighbors import KNeighborsClassifier



#Load data
df = pd.read_csv("data/combined_normalized.csv")

#Simplify Ethnic Groups
ethnic_list = ['Asian', 'White', 'Black']
for i,j in enumerate(df.Ethnic):
    if j in ethnic_list:
        pass
    else:
        df.loc[i,"Ethnic"] = 'Other'
        
del ethnic_list, i, j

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


df_important = pd.read_csv("importances_unpacked/importance_by_ethnic.csv")


cst_bacteria = ["Lactobacillus crispatus", "Lactobacillus gasseri",
                "Lactobacillus iners", "Lactobacillus jensenii",
                "Lactobacillus (Combined)","Lactobacillus vaginalis" ]

non_cst = [bacteria for bacteria in list(df_important["features"]) if bacteria not in cst_bacteria]
df_best = pd.read_csv("bests/best_models.csv").iloc[:,1:]

for i in range(len(df_best)):
    
    ethnic_group = df_best["Ethnic_Group"][i]
    feature_test = df_best["Feature_Test"][i]
    model = df_best["Model"][i]

    for bact_good in cst_bacteria:
        for bact_bad in non_cst:
            bacteria = [bact_good,bact_bad]

            if list(df_important.loc[df_important["features"] == bacteria[0], ethnic_group])[0] == np.nan:
                continue
                
            if list(df_important.loc[df_important["features"] == bacteria[1], ethnic_group])[0] == np.nan:
                continue
            
            for SEED in range(10):

                rng = np.random.default_rng(SEED)
                random_state = int(rng.integers(1_000_000))


                X_train_selected, X_test_selected, y_train, y_test = get_train_test(ethnic_group = ethnic_group, feature_test = feature_test, random_state = random_state)      
                
                X_voronoi = pd.concat([X_train_selected, X_test_selected], axis = 0)
                
                if  bacteria[0] not in list(X_voronoi.columns):
                    continue
                    
                if  bacteria[1] not in list(X_voronoi.columns):
                    continue
                
                filename = 'models/' + ethnic_group + model+feature_test+str(SEED)+'_model.pickle'
                with open(filename,'rb') as openfile:
                     clf = pickle.load(openfile)
                
                X_columns = list(X_voronoi.columns)
                clf_features = list(clf.feature_names_in_)
                
                try:
                    y_voronoi = clf.predict(X_voronoi)
                except:
                    X_voronoi = X_voronoi.loc[:,clf_features]
                    y_voronoi = clf.predict(X_voronoi)
                
                
                X_voronoi = X_voronoi.loc[:, bacteria]
                
                #Voronoi
                
                voronoi = KNeighborsClassifier(n_neighbors=1).fit(X_voronoi, y_voronoi)
                
                save_dir = 'voronoi_models/' + ethnic_group + '/'
                
                path_exist = os.path.exists(save_dir)
                if not path_exist:
                    os.makedirs(save_dir)
                    
                filename = save_dir + bacteria[1] + '_vs_' + bacteria[0] + str(SEED) + '.pickle'
                with open(filename, 'wb') as file:
                    pickle.dump(voronoi, file)
                
                #build grid
                 
                
                grid_points = generate_grid_points(0, 1.1, 0, 1.1)
                print("Grid points: {}".format(grid_points.shape))
                
                #get grid predictions
                
                background_predictions = voronoi.predict(grid_points)
                print("Background predictions: {}".format(background_predictions.shape))
                     
                    
                background_predictions[(grid_points[:,0] + grid_points[:,1] > 1)] = 2
                
                save_dir = 'decision_data/' + ethnic_group + '/' + bacteria[1] + '/'
                
                path_exist = os.path.exists(save_dir)
                if not path_exist:
                    os.makedirs(save_dir)
                   
                savename = save_dir + bacteria[1] + '_vs_' + bacteria[0] + str(SEED) + '.csv'
                
                predict_dict = {
                    "grid": grid_points,
                    "predictions": background_predictions
                    }
                with open(savename,"wb") as savefile:
                    pickle.dump(predict_dict, savefile)
                
                #Plotting
                import matplotlib.pyplot as plt
                from matplotlib.colors import ListedColormap
                
                colors = ['#98d1f1','#ef646b','#d0d0d0']
                
                CMAP = ListedColormap(colors)
                
                fig,ax = plt.subplots(figsize = (5,5))
                #plt.title(f'{ethnic_group} Model Decision Boundary\n{bacteria[1]} vs {bacteria[0]}')
                
                ax.scatter(grid_points[:, 0], grid_points[:, 1], 
                           c=background_predictions, cmap=CMAP, alpha=1, s=35)
                # scatter = ax.scatter(X_train.to_numpy()[:, 0], X_train.to_numpy()[:, 1], 
                #                      c=y_train_pred, s=40, cmap=CMAP)
                # ax.scatter(X_test.to_numpy()[:, 0], X_test.to_numpy()[:, 1], c=y_test_pred, 
                #            marker="x", s=60, cmap=CMAP)
                
                
                #ax.set_xlabel(f'{bacteria[0]} Relative Abundance')
                #ax.set_ylabel(f'{bacteria[1]} Relative Abundance')
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_xlim([0, 1])
                ax.set_ylim([0, 1])
                plt.tight_layout(pad=0.2)
                
                
                
                save_dir = 'plots/decisions/' + ethnic_group + '/' + bacteria[1] + '/'
                
                path_exist = os.path.exists(save_dir)
                if not path_exist:
                    os.makedirs(save_dir)
                   
                savename = save_dir + bacteria[1] + '_vs_' + bacteria[0] + str(SEED) + '.svg'
                plt.savefig(savename, format = 'svg')
                plt.show()

