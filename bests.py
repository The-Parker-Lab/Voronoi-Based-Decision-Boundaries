# -*- coding: utf-8 -*-
"""
Created on Fri Sep 13 12:19:34 2024

@author: celestec
"""
import pandas as pd
import numpy as np
import os

# %% Training val results


files = os.listdir("train_split_results")
df = pd.DataFrame()

for file in files:
    file = "train_split_results/" + file
    temp = pd.read_csv(file)
    df = pd.concat([df,temp], axis = 0)
    
df_train_results = df.iloc[:,1:]
df_train_results.to_csv('results_from_split.csv')
del file, files, temp


#%% Model Results

files = os.listdir("results")
df = pd.DataFrame()

for file in files:
    file = "results/" + file
    temp = pd.read_csv(file)
    df = pd.concat([df,temp], axis = 0)
    
df_results = df.iloc[:,1:]

df_results.to_csv('raw_results.csv')
col_feature = "Feature_Test"
col_model = "Model"
col_ethnic = "Ethnic_Group"
col_index = "Random_State"

del file, files, temp

#%% Baseline Models

df_means = pd.DataFrame()
feature = 'No Test'
ethnic_group = 'Total'
for model in ['LR','RF','SVM','MLP', 'XGB']:
    mask = (df_results[col_feature] == feature) & (df_results[col_model] == model) & (df_results[col_ethnic] == ethnic_group)
    group = df_results[mask].set_index(col_index)
    
    ba = group.iloc[:,0]
    mean = ba.mean(numeric_only = True)
    
    data = {col_ethnic:ethnic_group,
            col_feature:feature,
            col_model:model,
            'BA': [mean]}
    df_temp = pd.DataFrame(data)
    df_means = pd.concat([df_means, df_temp], ignore_index= True)

df_baseline = df_means
del mask, group, ba, mean, data, df_temp, df_means
del ethnic_group, feature, model
#%% Best Models w/o Feature Selection

df_means = pd.DataFrame()
feature = 'No Test'
for model in ['LR','RF','SVM','MLP', 'XGB']:
        for ethnic_group in ['Total','White','Black','Asian','Other']:
            
            mask = (df_results[col_feature] == feature) & (df_results[col_model] == model) & (df_results[col_ethnic] == ethnic_group)
            group = df_results[mask].set_index(col_index)
            
            ba = group.iloc[:,0]
            mean = ba.mean(numeric_only = True)
            
            data = {col_ethnic:ethnic_group,
                    col_feature:feature,
                    col_model:model,
                    'BA': [mean]}
            df_temp = pd.DataFrame(data)
            df_means = pd.concat([df_means, df_temp], ignore_index= True)
       
bests = pd.DataFrame()
for ethnic_group in ['Total','White','Black','Asian','Other']:
    mask = df_means[col_ethnic] == ethnic_group
    group = df_means[mask]
    
    best = group[group['BA'] == group['BA'].max()]
    bests = pd.concat([bests, best])
    
bests.to_csv('bests/best_models_notest.csv')

metric = 'BA'
best_means = bests.reset_index(drop = True)

df_best = pd.DataFrame()

for i in best_means.index:
    temp = bests.iloc[i,:]
    mask = (df_results[col_feature] == temp[col_feature]) & (df_results[col_model] == temp[col_model]) & (df_results[col_ethnic] == temp[col_ethnic])
    best_set = df_results[mask].set_index(col_index)
    best_set = pd.concat([best_set[metric], best_set['Ethnic_Group']], axis = 1)
    best_pivot = best_set.pivot(columns = 'Ethnic_Group', values = 'BA')
    df_best = pd.concat([df_best, best_pivot], axis = 1)
    
import matplotlib.pyplot as plt

fig, ax = plt.subplots()

ax.boxplot(x = df_best, showmeans= True)
ax.set_xticks(ticks = [1,2,3,4,5], labels = df_best.columns, fontsize = 8.5)

ax.set_ylabel('Balanced Accuracy')
ax.set_xlabel('Dataset')
ax.set_title('Performance of Best Model\nw/o Feature Selection for Each Population')
ax.set_ylim(0,1.1)
savename = 'plots/best models no test.svg'
plt.savefig(savename, format='svg')
df_best.to_csv('bests/best_model_results_notest.csv')
#%%% Best overall

df_means = pd.DataFrame()
for feature in ['No Test','Gini','Ftest','Ttest','Pbsig','Pbcorr']:
    for model in ['LR','RF','SVM','MLP', 'XGB']:
        for ethnic_group in ['Total','White','Black','Asian','Other']:
            
            mask = (df_results[col_feature] == feature) & (df_results[col_model] == model) & (df_results[col_ethnic] == ethnic_group)
            group = df_results[mask].set_index(col_index)
            
            ba = group.iloc[:,0]
            mean = ba.mean(numeric_only = True)
            
            data = {col_ethnic:ethnic_group,
                    col_feature:feature,
                    col_model:model,
                    'BA': [mean]}
            df_temp = pd.DataFrame(data)
            df_means = pd.concat([df_means, df_temp], ignore_index= True)
    
bests = pd.DataFrame()
for ethnic_group in ['Total','White','Black','Asian','Other']:
    mask = df_means[col_ethnic] == ethnic_group
    group = df_means[mask]
    
    best = group[group['BA'] == group['BA'].max()]
    bests = pd.concat([bests, best])

doubles = bests["Ethnic_Group"].value_counts() > 1
if any(doubles):
    ethnic_group = list(doubles[doubles == True].index)[0]
    
    feature = list(bests.loc[bests["Ethnic_Group"] == ethnic_group,"Feature_Test"])
    model = list(bests.loc[bests["Ethnic_Group"] == ethnic_group, "Model"])
    
    df_ap = pd.DataFrame()
    for i in range(len(feature)):
        
        mask = (df_results[col_feature] == feature[i]) & (df_results[col_model] == model[i]) & (df_results[col_ethnic] == ethnic_group)
        group = df_results[mask].set_index(col_index)
        
        ap = group.iloc[:,1]
        mean = ap.mean(numeric_only = True)
        
        data = {col_ethnic:ethnic_group,
                col_feature:feature[i],
                col_model:model[i],
                'AP': [mean]}
        df_temp = pd.DataFrame(data)
        df_ap = pd.concat([df_ap, df_temp], ignore_index= True)
        
    best = df_ap[df_ap["AP"] == df_ap["AP"].max()]
    model = list(best["Model"])[0]
    feature = list(best["Feature_Test"])[0]
    
    mask = (bests["Ethnic_Group"] == ethnic_group) & (bests["Model"] == model) & (bests["Feature_Test"] == feature)
    best = bests[mask]
    
    bests = bests[bests["Ethnic_Group"] != ethnic_group]
    bests = pd.concat([bests,best], axis = 0)
    
    bests["Ethnic_Group"] = pd.Categorical(bests["Ethnic_Group"], categories = ("Total","White","Black","Asian","Other"),ordered = True)
    bests = bests.sort_values(by ="Ethnic_Group")
    
#bests.to_csv('bests/best_models.csv')

for metric in ["BA","AP","FPR","FNR"]:
    
    best_means = bests.reset_index(drop = True)
    
    df_best = pd.DataFrame()
    
    for i in best_means.index:
        temp = bests.iloc[i,:]
        mask = (df_results[col_feature] == temp[col_feature]) & (df_results[col_model] == temp[col_model]) & (df_results[col_ethnic] == temp[col_ethnic])
        best_set = df_results[mask].set_index(col_index)
        best_set = pd.concat([best_set[metric], best_set['Ethnic_Group']], axis = 1)
        best_pivot = best_set.pivot(columns = 'Ethnic_Group', values = metric)
        df_best = pd.concat([df_best, best_pivot], axis = 1)
        
        df_best.to_csv(f'bests/best_models_results_{metric}.csv')
       
# import matplotlib.pyplot as plt

# fig,ax = plt.subplots()
# ax.boxplot(x = df_best, showmeans= True)
# ax.set_xticks(ticks = [1,2,3,4,5], labels = df_best.columns, fontsize = 8.5)

# ax.set_ylabel('Balanced Accuracy')
# ax.set_xlabel('Dataset')
# ax.set_title('Performance of Best Model\nw/ Feature Selection for Each Population')
# ax.set_ylim(0,1.1)
# savename = 'plots/best models.svg'
# plt.savefig(savename, format = 'svg')


#%%Differences 
import seaborn as sns
import matplotlib.pyplot as plt
import os
     
df = df_results

df['BA'] = df['BA'].fillna(0)
df['AP'] = df['AP'].fillna(0)
df['FPR'] = df['FPR'].fillna(1)
df['FNR'] = df['FNR'].fillna(1)

#Metric list ['BA','AP','FPR','FNR']
for metric in ['BA','AP','FPR','FNR'] :

    for ethnic_group in ['Total','White','Black','Asian','Other']:

        df_ethnic = df[df['Ethnic_Group'] == ethnic_group]
        df_baseline = df_ethnic[(df_ethnic['Model'] == 'LR') & (df_ethnic['Feature_Test'] == 'No Test')][metric].to_numpy()
        df_baseline = np.average(df_baseline)
        
        df_disparity = pd.DataFrame()
        for model in ['LR','RF','SVM','MLP','XGB']:
            
            baseline = df_ethnic[(df_ethnic['Model'] == model) & (df_ethnic['Feature_Test'] == 'No Test')][metric].to_numpy() - df_baseline
            gini = df_ethnic[(df_ethnic['Model'] == model) & (df_ethnic['Feature_Test'] == 'Gini')][metric].to_numpy() - df_baseline
            ftest = df_ethnic[(df_ethnic['Model'] == model) & (df_ethnic['Feature_Test'] == 'Ftest')][metric].to_numpy() - df_baseline
            ttest = df_ethnic[(df_ethnic['Model'] == model) & (df_ethnic['Feature_Test'] == 'Ttest')][metric].to_numpy() - df_baseline
            pbsig = df_ethnic[(df_ethnic['Model'] == model) & (df_ethnic['Feature_Test'] == 'Pbsig')][metric].to_numpy() - df_baseline
            pbcorr = df_ethnic[(df_ethnic['Model'] == model) & (df_ethnic['Feature_Test'] == 'Pbcorr')][metric].to_numpy() - df_baseline
            
            data = [baseline, gini, ftest, ttest, pbsig, pbcorr]
            
            df_set = pd.DataFrame(data, index = ['Baseline','Gini', 'Ftest','Ttest','Pbsig','Pbcorr']).transpose()
            df_set = pd.melt(df_set, value_vars = ['Baseline','Gini', 'Ftest','Ttest','Pbsig','Pbcorr'])
            df_set['model'] = model
            
            df_disparity = pd.concat([df_disparity, df_set], axis = 0)
        
        df_disparity.rename(columns={'variable':'Feature Test'},inplace=True)
        
        
        fig,ax = plt.subplots(figsize = (7,5))
        plt.title(f'"{ethnic_group}" Group Model Performances')
        
        sns.set(style="darkgrid",font_scale=1)
        ax = sns.barplot(df_disparity,x= 'model' ,y='value',hue='Feature Test',
                    palette="Set1", errorbar = None)
        
        ax.set(xlabel='Ethnicity', 
               ylabel= metric + ' Model - ' + metric + ' Baseline')
        ax.legend(ncols = 2)
        
        plt.tight_layout(pad=1.)
   
        save_dir = 'plots/differences/' + metric + '/'
        
        path_exist = os.path.exists(save_dir)
        if not path_exist:
           os.makedirs(save_dir)
           
        savename = save_dir + ethnic_group + '.svg'
        plt.savefig(savename, format = 'svg')
        
        
        save_dir = 'differences/' + metric + '/'
        
        path_exist = os.path.exists(save_dir)
        if not path_exist:
            os.makedirs(save_dir)
           
        savename = save_dir + ethnic_group + '.csv'
        df_disparity.to_csv(savename)
        
        plt.show()
