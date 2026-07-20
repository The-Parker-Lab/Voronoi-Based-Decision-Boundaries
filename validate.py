# -*- coding: utf-8 -*-
"""
Created on Mon Jan 27 22:04:04 2025

@author: camer
"""
### Creating Database

import numpy as np
import pandas as pd
import os


#%% Import ravel mgcst training data
filename = "data/mgcstdata.csv"
data = pd.read_csv(filename, index_col = False )
data_columns = data.columns[1:]
data_columns = data_columns.str.replace("_"," ")

data = pd.read_csv(filename, index_col = 0)
data.index.name = None
data.columns = data_columns
read_counts = data.sum(axis = 1)

data = data.div(read_counts, axis = 0)

filename = "data/mgcstmetadata.csv"
metadata = pd.read_csv(filename, index_col = 0)
metadata.index.name = None


nugent_unlabeled = metadata["Nugent_cat"].isna()
nugent_labeled = np.invert(nugent_unlabeled)

metadata = metadata[nugent_labeled]

metadata = metadata.iloc[:, [7,8,4,9]]

metadata["Nugent_cat"][metadata["Nugent_cat"]!="7-10"] = 0
metadata["Nugent_cat"][metadata["Nugent_cat"]=="7-10"] = 1

races = metadata["Race"].unique()

metadata["Race"][metadata["Race"] == races[0]] = "Black"
metadata["Race"][metadata["Race"] == races[1]] = "White"
metadata["Race"][metadata["Race"] == races[2]] = "Other"
metadata["Race"][metadata["Race"] == races[4]] = "Asian"



df = pd.merge(data, metadata, left_index= True, right_index = True)
list_bact = data_columns

df.to_csv('data/combinedmgcst.csv')

#%%
df = pd.read_csv("data/combinedmgcst.csv", index_col = 0)

cst_count = df.groupby('Race')['CST_Valencia'].value_counts()

cst_count.to_csv('data/combinedmgcst_cstcounts.csv')

# %% Process df to make features match

df_important = pd.read_csv('importances_unpacked/importance_by_ethnic.csv')
cst_bacteria = ["Lactobacillus crispatus", "Lactobacillus gasseri",
                "Lactobacillus iners", "Lactobacillus jensenii",
                "Lactobacillus (Combined)","Lactobacillus vaginalis" ]

non_cst = [bacteria for bacteria in list(df_important["features"]) if bacteria not in cst_bacteria]

mgcstbacteria = df.iloc[:,0:-4].columns


lactobacillus = [bact for bact in mgcstbacteria if bact.startswith("Lactobacillus")]
lactobacillus_exact = set(cst_bacteria)-{"Lactobacillus (Combined)"}
lactobacillus_match = set(lactobacillus).intersection(lactobacillus_exact)
processed_bact = lactobacillus_match

lactobacillus_combine = set(lactobacillus)-lactobacillus_match
processed_bact = processed_bact | lactobacillus_combine

lactobacillus_combine = df.loc[:,list(lactobacillus_combine)]
lactobacillus_combine = lactobacillus_combine.sum(axis = 1)
lactobacillus_combine = pd.DataFrame({"Lactobacillus (Combined)":lactobacillus_combine})

mgcstlactobacillus = df.loc[:,list(lactobacillus_match)].join(lactobacillus_combine)

non_cst_combine = [bact.split(" ")[0] for bact in non_cst]

manual = {"Mycoplasmataceae"}

non_cst_combine = list(set(non_cst_combine) - manual)

###Note no explicit Lactobacillales in dataset)
non_cst_combine = list(set(non_cst_combine) - {"Lactobacillales"})
####

relabels = [bact for bact in non_cst if bact.endswith("(Combined)")]
df_non_cst = pd.DataFrame(index = df.index)

for tax in non_cst_combine:
    combine = [bact for bact in mgcstbacteria if bact.startswith(tax)]
    combine = df.loc[:,combine]
    
    processed_bact = processed_bact | set(combine.columns)
    
    combine = combine.sum(axis = 1)
    
    if tax in [bact.split(" ")[0] for bact in relabels]:
        tax = tax + " (Combined)"
    
    combine = pd.DataFrame({tax:combine})
    df_non_cst = df_non_cst.join(combine)
    
###Checking if any of these are in Mycoplasmataceae or Lactobacillales
manual_checking = pd.DataFrame({"Bacteria":list(set(mgcstbacteria) - processed_bact)})
manual_checking.to_csv("mgcst_manual_check.csv", index = False)

#Note Mycoplasma and Ureaplasma species are in Mycoplasmataceae family
myco_combine = ["Mycoplasma", "Ureaplasma"]

myco = pd.DataFrame(index = df.index)
for tax in myco_combine:
    combine = [bact for bact in mgcstbacteria if bact.startswith(tax)]
    combine = df.loc[:,combine]
    
    processed_bact = processed_bact | set(combine.columns)
    
    combine = combine.sum(axis = 1)
    combine = pd.DataFrame({tax:combine})
    myco = myco.join(combine)

myco = myco.sum(axis = 1)
myco = pd.DataFrame({"Mycoplasmataceae": myco})

#Lactobacillales

lacto_list = ["Aerococcus urinae",
"Aerococcus viridans",
"Eremococcus coleocola",
"Facklamia hominis",
"Enterococcus durans",
"Enterococcus faecalis",
"Enterococcus faecium",
"Granulicatella elegans",
"Granulicatella adiacens",
"Lactococcus lactis"]

lacto = df.loc[:,lacto_list].sum(axis = 1)
lacto = pd.DataFrame({"Lactobacillales (Combined)":lacto})
#Put it all together

df_matched = mgcstlactobacillus.join(df_non_cst) 
df_matched = df_matched.join(myco)
df_matched = df_matched.join(lacto)

df_meta = df.iloc[:,-4:]

df_matched = df_matched.join(df_meta)

df_matched.to_csv("data/mgcst_matched.csv")

#%%

import pickle

predictions = {}
ethnic_group = ['Total','White','Black','Asian','Other']
for ethnic in ethnic_group:
    prediction = {}
    for x_bact in cst_bacteria:
        for y_bact in non_cst:
            
            y_preds = pd.DataFrame()
            for SEED in range(10):
            
                bact = [x_bact,y_bact]
                filename = f"voronoi_models/{ethnic}/{y_bact}_vs_{x_bact}{str(SEED)}.pickle"
                
                try:       
                    with open(filename,'rb') as openfile:
                        clf = pickle.load(openfile)
                except:
                    continue
                    
                df_pred = df_matched.loc[:,bact]
                
                y_pred = clf.predict(df_pred)
                y_pred = pd.DataFrame({SEED:y_pred})
                y_preds = pd.concat([y_preds, y_pred], axis = 1)
                
            dict_label = f"{y_bact}_vs_{x_bact}"
            prediction[dict_label] = y_preds
    
    predictions[ethnic] = prediction


with open("validation_results/predictions.pickle",'wb') as savefile:
    pickle.dump(predictions,savefile)

#%%Testing all models on all predictions
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import balanced_accuracy_score

with open("validation_results/predictions.pickle",'rb') as openfile:
    predictions = pickle.load(openfile)
    
df = pd.read_csv("data/mgcst_matched.csv").iloc[:,1:]

cst_bacteria = ["Lactobacillus crispatus", "Lactobacillus gasseri",
                "Lactobacillus iners", "Lactobacillus jensenii",
                "Lactobacillus (Combined)","Lactobacillus vaginalis" ]

non_cst = [bacteria for bacteria in list(df.iloc[:,0:-4].columns) if bacteria not in cst_bacteria]


y_true = df.iloc[:,-4]

results = pd.DataFrame()
for ethnic in ['Total','White','Black','Asian','Other']:
    for x_bact in cst_bacteria:
        for y_bact in non_cst:

            dict_label = f"{y_bact}_vs_{x_bact}"
            
            preds = predictions[ethnic][dict_label]
            
            scores = []
            for columns in preds:
                
                y_pred = preds.loc[:,columns]
                score = balanced_accuracy_score(y_true, y_pred)
                scores.append(score)
                
            ba = np.mean(scores)
            name = f"{ethnic}_{dict_label}"
            
            result = pd.DataFrame({"Boundary":name,
                                  "BA":[ba] })
            results = pd.concat([results,result])
            
results = results.dropna()

results.to_csv("validation_results/results_averaged.csv", index = False)

#%%Testing only ethnic matched

import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import balanced_accuracy_score

with open("validation_results/predictions.pickle",'rb') as openfile:
    predictions = pickle.load(openfile)
    
df = pd.read_csv("data/mgcst_matched.csv").iloc[:,1:]

cst_bacteria = ["Lactobacillus crispatus", "Lactobacillus gasseri",
                "Lactobacillus iners", "Lactobacillus jensenii",
                "Lactobacillus (Combined)","Lactobacillus vaginalis" ]

non_cst = [bacteria for bacteria in list(df.iloc[:,0:-4].columns) if bacteria not in cst_bacteria]


results = pd.DataFrame()

for ethnic in ['Total','White','Black','Asian','Other']:
    for x_bact in cst_bacteria:
        for y_bact in non_cst:
            y_true = df.iloc[:,-4]
            dict_label = f"{y_bact}_vs_{x_bact}"
            
            preds = predictions[ethnic][dict_label]

            #Filter by ethnic
            if ethnic != "Total":
                mask = df["Race"] == ethnic
            
                y_true = y_true[mask]
                preds = preds[mask]
                
            scores = []
            for columns in preds:
                
                y_pred = preds.loc[:,columns]
                score = balanced_accuracy_score(y_true, y_pred)
                scores.append(score)
                
            ba = np.mean(scores)
            name = f"{ethnic}_{dict_label}"
            
            result = pd.DataFrame({"Boundary":name,
                                  "BA":[ba]})
            results = pd.concat([results,result])
            
            results = results.dropna()

#results.to_csv("validation_results/results_by_ethnic.csv", index = False)
# %% Evaluate results by ethnic

results = pd.read_csv("validation_results/results_by_ethnic.csv")

metas = pd.DataFrame()
for bound in results.loc[:,"Boundary"]:
    split = bound.split("_")
    
    meta = {
        "Population":[split[0]],
        "X_bacteria":[split[3]],
        "Y_bacteria":[split[1]]
        }
    meta = pd.DataFrame(meta)
    metas = pd.concat([metas,meta], ignore_index= True)

results = pd.concat([results,metas], axis = 1)

importances = pd.read_csv("importances_unpacked/importance_by_ethnic.csv")

total_important = importances.loc[importances["Total"].notna() ,"features"]

results["X_important"] = False
results["Y_important"] = False

for population in ["Total","White","Black","Asian","Other"]:
    for bound in results["Boundary"]:
        split = bound.split("_")
        
        if split[0] != population:
            continue
        
        if split[1] in list(importances.loc[importances[population].notna() ,"features"]):
            results.loc[results["Boundary"] == bound, "Y_important"] = True
        if split[3] in list(importances.loc[importances[population].notna() ,"features"]):
            results.loc[results["Boundary"] == bound, "X_important"] = True

results["Both_important"] = results["X_important"] & results["Y_important"]

results["X_important"] = np.where(results["Both_important"],False, results["X_important"])
results["Y_important"] = np.where(results["Both_important"],False, results["Y_important"])

results["Important"] = "Not Important"
results.loc[results["X_important"],"Important"] = "Homeostatic Bacteria"
results.loc[results["Y_important"],"Important"] = "Dysbiotic Bacteria"
results.loc[results["Both_important"],"Important"] = "Both Bacteria"
#results.to_csv("validation_results/results_annotated.csv")

# %% Comparing by CST

import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import balanced_accuracy_score

with open("validation_results/predictions.pickle",'rb') as openfile:
    predictions = pickle.load(openfile)
    
df = pd.read_csv("data/mgcst_matched.csv").iloc[:,1:]

cst_bacteria = ["Lactobacillus crispatus", "Lactobacillus gasseri",
                "Lactobacillus iners", "Lactobacillus jensenii",
                "Lactobacillus (Combined)","Lactobacillus vaginalis" ]

non_cst = [bacteria for bacteria in list(df.iloc[:,0:-4].columns) if bacteria not in cst_bacteria]


results = pd.DataFrame()
for ethnic in ['Total','White','Black','Asian','Other']:
    for x_bact in cst_bacteria:
        for y_bact in non_cst:
            y_true = df.iloc[:,-4]
            dict_label = f"{y_bact}_vs_{x_bact}"
            
            preds = predictions[ethnic][dict_label]
            cst = df.iloc[:,[-2]]        
            preds = pd.concat([preds, cst], axis = 1)

            #Filter by ethnic
            if ethnic != "Total":
                mask = df["Race"] == ethnic
            
                y_true = y_true[mask].reset_index(drop = True)
                preds = preds[mask].reset_index(drop = True)
                
            CSTs = preds["CST_Valencia"].value_counts()
            CSTs = list(CSTs.index)
          
            for CST in CSTs:
                mask = preds["CST_Valencia"] == CST
                y_true_cst = y_true[mask].reset_index(drop = True)
                preds_cst = preds[mask].reset_index(drop = True)
                preds_cst = preds_cst.iloc[:,0:-1]

                

                scores = []
                for columns in preds_cst:
                    
                    y_pred = preds_cst.loc[:,columns]
                    score = balanced_accuracy_score(y_true_cst, y_pred)
                    scores.append(score)
                    
                ba = np.mean(scores)
                name = f"{ethnic}_{dict_label}"
                
                result = pd.DataFrame({"Boundary":name,
                                      "BA":[ba],
                                      "CST":[CST]})
                results = pd.concat([results,result])
                
                results = results.dropna()
      
results = results.reset_index(drop = True)
metas = pd.DataFrame()
for bound in results.loc[:,"Boundary"]:
    split = bound.split("_")
    
    meta = {
        "Population":[split[0]],
        "X_bacteria":[split[3]],
        "Y_bacteria":[split[1]]
        }
    meta = pd.DataFrame(meta)
    metas = pd.concat([metas,meta], ignore_index= True)

results = pd.concat([results,metas], axis = 1)

importances = pd.read_csv("importances_unpacked/importance_by_ethnic.csv")

total_important = importances.loc[importances["Total"].notna() ,"features"]

results["X_important"] = False
results["Y_important"] = False

for population in ["Total","White","Black","Asian","Other"]:
    for bound in results["Boundary"]:
        split = bound.split("_")
        
        if split[0] != population:
            continue
        
        if split[1] in list(importances.loc[importances[population].notna() ,"features"]):
            results.loc[results["Boundary"] == bound, "Y_important"] = True
        if split[3] in list(importances.loc[importances[population].notna() ,"features"]):
            results.loc[results["Boundary"] == bound, "X_important"] = True

results["Both_important"] = results["X_important"] & results["Y_important"]

results["X_important"] = np.where(results["Both_important"],False, results["X_important"])
results["Y_important"] = np.where(results["Both_important"],False, results["Y_important"])

results["Important"] = "Not Important"
results.loc[results["X_important"],"Important"] = "Homeostatic Bacteria"
results.loc[results["Y_important"],"Important"] = "Dysbiotic Bacteria"
results.loc[results["Both_important"],"Important"] = "Both Bacteria"

results.to_csv("validation_results/results_by_CST.csv", index = False)

# %% Boxplots for best performing boundaries for each population
import pandas as pd
import pickle
from sklearn.metrics import balanced_accuracy_score


results = pd.read_csv("validation_results/results_annotated.csv", index_col= 0)
final = pd.DataFrame()

for ethnic in ["Total","White","Black","Asian","Other"]:
    
    search = results.loc[results["Population"] == ethnic,:]
    best = search.loc[search["BA"].idxmax()]
    
    boundary = best["Boundary"].split("_", 1)[1]
    
    with open("validation_results/predictions.pickle",'rb') as openfile:
        predictions = pickle.load(openfile)
    
    df = pd.read_csv("data/mgcst_matched.csv").iloc[:,1:]
    y_true = df.iloc[:,-2]
    preds = predictions[ethnic][boundary]
    
    if ethnic != "Total":
        mask = df["Race"] == ethnic    
        y_true = y_true[mask]
        preds = preds[mask]
        
    
    scores = []
    for columns in preds:
        
        y_pred = preds.loc[:,columns]
        score = balanced_accuracy_score(y_true, y_pred)
        scores.append(score)
    
    data = pd.DataFrame(data = scores, columns = [best["Boundary"]])
    final = pd.concat([final, data], axis = 1)
    
# final.to_csv("validation_results/best_model_results.csv", index = False)

final_boundaries = list(final.columns)
final_annotations = results[results["Boundary"].isin(final_boundaries)]


# %%
### Important bacteria only
import pandas as pd
import pickle
from sklearn.metrics import balanced_accuracy_score


results = pd.read_csv("validation_results/results_annotated.csv", index_col= 0)

results = results[results["Important"] != "Not Important"]

search = results.loc[results["Population"] == "Black",:]
best = search.loc[search["BA"].idxmax()]



#%%
### Gardnerella vs Others

import pandas as pd
import pickle
from sklearn.metrics import balanced_accuracy_score

results = pd.read_csv("validation_results/results_annotated.csv", index_col= 0)
results = results[results["Y_bacteria"] == "Gardnerella (Combined)"]


final = pd.DataFrame()

for result in results["Boundary"]:
    boundary = result.split("_", 1)[1]
    ethnic = result.split("_",1)[0]

    with open("validation_results/predictions.pickle",'rb') as openfile:
        predictions = pickle.load(openfile)

    df = pd.read_csv("data/mgcst_matched.csv").iloc[:,1:]
    y_true = df.iloc[:,-2]

    preds = predictions[ethnic][boundary]

    if ethnic != "Total":
        mask = df["Race"] == ethnic    
        y_true = y_true[mask]
        preds = preds[mask]
        
    
    scores = []
    for columns in preds:
        
        y_pred = preds.loc[:,columns]
        score = balanced_accuracy_score(y_true, y_pred)
        scores.append(score)
    

    data = pd.DataFrame(data = scores, columns = [boundary])
    final = pd.concat([final, data], axis = 1)
    
final_combined = pd.DataFrame()
for boundary in list(set(list(final.columns))):
    stacked = final[boundary].stack().reset_index(drop = True)
    
    data = pd.DataFrame(data = stacked, columns = [boundary] )
    final_combined = pd.concat([final_combined, data], axis = 1)

final_combined.to_csv("validation_results/GV_results.csv", index = False)


### CST Only
drop_list = []
CST = ["Lactobacillus crispatus","Lactobacillus gasseri","Lactobacillus iners","Lactobacillus jensenii"]
for col in list(final_combined.columns):
    if col.split("_")[2] not in CST:
        drop_list = drop_list + [col]
        
final_cst = final_combined.drop(drop_list, axis = 1)

final_cst.to_csv("validation_results/GV_cst_results.csv", index = False)
