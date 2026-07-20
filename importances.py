# -*- coding: utf-8 -*-
"""
Created on Tue Sep 17 17:39:39 2024

@author: camer
"""
import pandas as pd
import pickle
import os



# with open('importances/TotalRFPbsig0_important.pickle','rb') as openfile:
#     test = pickle.load(openfile)



feature_importance = pd.DataFrame()
files = os.listdir("importances")
for file in files:

    meta = file.partition("_")[0]
    random_state = int(meta[-1])
    meta = meta[0:-1]
    uppercase = [index for index, char in enumerate(meta) if char.isupper()]
    ethnic_group = meta[0:uppercase[1]]
    if meta[uppercase[-2]:uppercase[-1]] == "No ":
        model = meta[uppercase[1]:uppercase[-2]]
        feature_test = meta[uppercase[-2]:]
    else:
        model = meta[uppercase[1]:uppercase[-1]]
        feature_test = meta[uppercase[-1]:]
    file = "importances/" + file
    
    with open(file, 'rb') as openfile:
        data = pickle.load(openfile)
    
    if data is None:
        continue
    
    data['Ethnic_Group'] = ethnic_group
    data['Model'] = model
    data['Feature_Test'] = feature_test
    data['N'] = random_state
    
    feature_importance = pd.concat([feature_importance, data], axis = 0)

feature_importance.to_csv('importances_unpacked/all_importances.csv', index = False)

del files, file, meta, random_state, uppercase, ethnic_group, model, feature_test, openfile, data
# %%


bests = pd.read_csv('bests/best_models.csv')


dict_important = dict()
#
for ethnic_group in ["Total","White","Black","Asian","Other"]:
        
    best = bests.loc[bests["Ethnic_Group"] == ethnic_group]
    best = best.reset_index()
    
    model = best["Model"][0]
    feature_test = best["Feature_Test"][0]
    
    mask = (feature_importance["Ethnic_Group"] == ethnic_group)&(feature_importance["Feature_Test"] == feature_test) & (feature_importance["Model"] == model)
    importance = feature_importance[mask]
    importance = importance.reset_index(drop = True)
    
    pivot = pd.DataFrame()

    for N in range(10):
        temp = importance[importance["N"] == N]
        temp = pd.pivot(temp, columns = "N", index = "features",values = "score")
        temp = temp[temp[N] != 0]
        pivot = pd.concat([pivot,temp], axis = 1)
    
    dict_important[ethnic_group] = pivot

del best,model,feature_test,mask,importance,pivot,temp,N,ethnic_group

with pd.ExcelWriter('importances_unpacked/importances.xlsx', engine='xlsxwriter') as writer:
    for sheet_name, data in dict_important.items():
        df = pd.DataFrame(data)
        df.to_excel(writer, sheet_name=sheet_name)


del sheet_name,writer,bests,df, feature_importance,data

# %%

df_important = pd.DataFrame()
for ethnic_group in ["Total","White","Black","Asian","Other"]:
    
    df = dict_important[ethnic_group]
    ###Sparcity tolerance, 10 is least sparse, 0 is most sparce
    mask = df.count(axis = 1) >= 6
    df = df[mask]
    df = pd.DataFrame(abs(df).mean(axis = 1))
    df.columns = [ethnic_group]
    df_important = pd.concat([df_important,df], axis = 1)
    
df_important.to_csv("importances_unpacked/importance_by_ethnic.csv")
    
    

