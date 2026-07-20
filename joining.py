# -*- coding: utf-8 -*-
"""
Created on Mon Jan 12 14:51:06 2026

@author: Cameron Celeste
"""

import pandas as pd

def check_sparsity(df: pd.Series) -> pd.DataFrame:
    total_rows = df.shape[0]
    return 1- df.astype(bool).sum(axis = 0) / total_rows


ravel = pd.read_csv("data/ravel/BV Dataset copy.csv")
ravel = ravel.drop([394,395,396], axis = 0)
ravel_sparsity = check_sparsity(ravel)
ravel_bacteria = list(ravel.columns[3:-1])
ravel_bacteria.sort()


ravel_bacteria = ["Lactobacillus" + name[2:] if name.startswith("L.") else name for name in ravel_bacteria]
ravel_bacteria = [text.replace("_"," ") for text in ravel_bacteria]
ravel_bacteria = set(ravel_bacteria)

srinivasan = pd.read_csv("data/srinivasan/data_processed.csv",index_col=0)
srinivasan_sparsity = check_sparsity(srinivasan)
srinivasan_bacteria = list(srinivasan.columns[:-2])
srinivasan_bacteria.sort()
srinivasan_bacteria = set(srinivasan_bacteria)


###Exact same
exact_match = ravel_bacteria.intersection(srinivasan_bacteria)
srinivasan_exact_match = srinivasan[list(exact_match)]

exact_match = exact_match - set(['Lactobacillus vaginalis', 'Lactobacillus gasseri', 'Lactobacillus jensenii', 'Lactobacillus crispatus', 'Lactobacillus iners'])
ravel_exact_match = ravel.loc[:, ['L. iners', 'L. crispatus','L. gasseri', 'L. jensenii', 'L. vaginalis']]
ravel_exact_match.columns = ['Lactobacillus vaginalis', 'Lactobacillus gasseri', 'Lactobacillus jensenii', 'Lactobacillus crispatus', 'Lactobacillus iners']
ravel_exact_match = pd.concat([ravel_exact_match, ravel[list(exact_match)]], axis = 1)

exact_match = ravel_bacteria.intersection(srinivasan_bacteria)


###Similar Genus
ravel_non_exact = ravel_bacteria - exact_match
ravel_genus = set([name.split(" ")[0] for name in ravel_non_exact])
srinivasan_non_exact = srinivasan_bacteria - exact_match
srinivasan_genus = set([name.split(" ")[0] for name in srinivasan_non_exact])


similar_genus = ravel_genus.intersection(srinivasan_genus)

ravel_similar = list(ravel.columns[3:-1])
ravel_similar = [name for name in ravel_similar if any(name.startswith(genus) for genus in list(similar_genus))]
ravel_similar.sort()
ravel_similar_data = ravel.loc[:,ravel_similar]
ravel_similar_sparsity = ravel_sparsity[ravel_similar]

srinivasan_similar = list(srinivasan.columns[:-2])
srinivasan_similar = [name for name in srinivasan_similar if any(name.startswith(genus) for genus in list(similar_genus))]
srinivasan_similar.sort()
srinivasan_similar_data = srinivasan.loc[:,srinivasan_similar]
srinivasan_similar_sparsity = srinivasan_sparsity[srinivasan_similar]

def condense_species_to_genus(similar_genus: set, data: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame()
    for genus in list(similar_genus):
        species = [name for name in data.columns if name.startswith(genus)]
        species_data = data.loc[:,species]
        genus_sum = species_data.sum(axis = 1)
        genus_condensed = pd.DataFrame(data = genus_sum, columns = [genus + " (Combined)"])
        
        df = pd.concat([df, genus_condensed], axis = 1)
    return df

ravel_condensed = condense_species_to_genus(similar_genus, ravel_similar_data)
ravel_condensed_sparsity = check_sparsity(ravel_condensed)
srinivasan_condensed = condense_species_to_genus(similar_genus, srinivasan_similar_data)
srinivasan_condensed_sparsity = check_sparsity(srinivasan_condensed)

#Unique species for manual checking
ravel_unique_genus = ravel_genus - srinivasan_genus
srinivasan_unique_genus = srinivasan_genus - ravel_genus

ravel_unique = [name for name in list(ravel.columns[3:-1]) if any(name.startswith(genus) for genus in list(ravel_unique_genus))]
srinivasan_unique = [name for name in list(srinivasan.columns[3:-1]) if any(name.startswith(genus) for genus in list(srinivasan_unique_genus))]
ravel_unique.sort()
srinivasan_unique.sort()

ravel_unique_sparsity = ravel_sparsity[ravel_unique]
srinivasan_unique_sparsity = srinivasan_sparsity[srinivasan_unique]

manual_check_list = pd.concat([
    pd.Series(ravel_unique, name = "Ravel"),
    pd.Series(srinivasan_unique, name = "Srinivasan")],
    axis = 1)

manual_check_list.to_csv("bacterial manual check.csv", index = False)


#Manual Modifications

#TM7
ravel_tm7 = pd.Series(ravel["TM7_genera_incertae_sedis"], name = "TM7")
srinivasan_tm7 = pd.Series(srinivasan["Candidate Division TM7 vaginal"],name = "TM7")

#Mycoplasmataceae
ravel_mycoplasmataceae = pd.Series(ravel["Mycoplasmataceae_1"], name = "Mycoplasmataceae")
srinivasan_mycoplasmataceae = pd.Series(srinivasan[["Mycoplasma", "Mycoplasma hominis"]].sum(axis = 1), name = "Mycoplasmataceae")

#Proteobacteria
proteobacteria_list = ["Proteobacteria_1","Proteobacteria_11","Proteobacteria_12","Proteobacteria_13","Proteobacteria_14","Proteobacteria_15",
                       "Proteobacteria_16","Proteobacteria_2","Proteobacteria_3","Proteobacteria_9"]

ravel_proteobacteria = pd.Series(ravel[proteobacteria_list].sum(axis = 1), name = "Proteobacteria")

srinivasan_proteobacteria = pd.Series(srinivasan["delta/epsilon subdivisions"], name = "Proteobacteria")

#Enterobacteriaceae

enterobacteriaceae_list = ["Enterobacteriaceae_1","Enterobacteriaceae_2","Enterobacteriaceae_5","Enterobacteriaceae_7","Enterobacteriaceae_8"]
ravel_enterobacteriaceae = pd.Series(ravel[enterobacteriaceae_list].sum(axis = 1), name = "Enterobacteriaceae")

srinivasan_enterobacteriaceae = pd.Series(srinivasan[["Escherichia coli", "Raoultella planticola"]].sum(axis = 1), name = "Enterobacteriaceae")

#Moraxellaceae

ravel_moraxellaceae = pd.Series(ravel[["Acinetobacter","Enhydrobacter"]].sum(axis = 1), name = "Moraxellaceae")
srinivasan_moraxellaceae = pd.Series(srinivasan[["Moraxellaceae", "Moraxellaceae/Pseudomonadaceae"]].sum(axis = 1), name = "Moraxellaceae")

#Rhizobiales

ravel_rhizobiales = pd.Series(ravel[["Bradyrhizobium","Rhizobium","Skermanella"]].sum(axis = 1), name = "Rhizobiales")
srinivasan_rhizobiales = pd.Series(srinivasan["Rhizobiales"], name = "Rhizobiales")
#Actinobacteria

actinobacteria_list = [
"Actinobacillus",
"Arthrobacter",
"Dermabacter",
"Dermacoccus",
"Janibacter",
"Kocuria",
"Microbacterium",
"Micrococcus",
"Rhodococcus",
"Rothia",
"Propionibacterium",
"Zimmermannella",
]

ravel_actinobacteria = pd.Series(ravel[actinobacteria_list].sum(axis = 1), name = "Actinobacteria")

actinobacteria_list = [
    "Actinobacteria (class)",
"Actinobacteridae",
"Actinomycetaceae",
"Actinomycineae/Micrococcineae",
]

srinivasan_actinobacteria = pd.Series(srinivasan[actinobacteria_list].sum(axis = 1), name = "Actinobacteria")

#Clostridia
clostridia_list = [
    "Coprococcus",
"Subdoligranulum",
"Clostridiales_1",
"Clostridiales_10",
"Clostridiales_11",
"Clostridiales_15",
"Clostridiales_16",
"Clostridiales_17",
"Clostridiales_18",
"Clostridiales_2",
"Clostridiales_4",
"Clostridiales_5",
"Clostridiales_6",
"Clostridiales_7",
"Clostridiales_8",
"Clostridiales_9",
"Clostridia_2",
]

ravel_clostridia = pd.Series(ravel[clostridia_list].sum(axis = 1), name = "Clostridia")

clostridia_list = [
    "Eubacteriaceae/Lachnospiraceae",
"Eubacteriaceae/Ruminococcaceae",
"Lachnospiraceae/Ruminococcaceae",
"Faecalibacterium prausnitzii",
]

srinivasan_clostridia = pd.Series(srinivasan[clostridia_list].sum(axis = 1), name = "Clostridia")

#Metadata

ravel_meta = ravel[["Ethnic Groupa", "Nugent score" ]]
ravel_meta.columns = ["Ethnic","Nugent score"]

srinivasan_meta = srinivasan[['race', 'Nugent score']]
srinivasan_meta.columns = ["Ethnic", "Nugent score"]
#Put it all together

ravel_modified = pd.concat(
    [
     ravel_exact_match, ravel_condensed,
     ravel_tm7, ravel_mycoplasmataceae, ravel_proteobacteria,
     ravel_enterobacteriaceae, ravel_moraxellaceae, ravel_rhizobiales,
     ravel_actinobacteria, ravel_clostridia
     ],
    axis = 1)


ravel_sums = ravel.iloc[:,3:-1].sum(axis = 1)
ravel_modified_sums = ravel_modified.sum(axis = 1)

ravel_sum_difference = ravel_sums - ravel_modified_sums


ravel_modified_sparsity = check_sparsity(ravel_modified)

ravel_modified = pd.concat([ravel_modified, ravel_meta], axis = 1)

srinivasan_modified = pd.concat(
    [
     srinivasan_exact_match, srinivasan_condensed,
     srinivasan_tm7, srinivasan_mycoplasmataceae, srinivasan_proteobacteria,
     srinivasan_enterobacteriaceae, srinivasan_moraxellaceae, srinivasan_rhizobiales,
     srinivasan_actinobacteria, srinivasan_clostridia
     ],
    axis = 1)


srinivasan_sums = srinivasan.iloc[:,0:-2].sum(axis = 1)
srinivasan_modified_sums = srinivasan_modified.sum(axis = 1)

srinivasan_sum_difference = srinivasan_sums - srinivasan_modified_sums

srinivasan_modified_sparsity = check_sparsity(srinivasan_modified)


srinivasan_modified = pd.concat([srinivasan_modified, srinivasan_meta], axis = 1)

combined = pd.concat([ravel_modified, srinivasan_modified])
# combined.reset_index(drop = True, inplace = True)

# combined.to_csv("data/combined_ravel_srinivasan.csv", index = False)
# %%

data = combined.iloc[:,0:-2]
data_sum = pd.DataFrame(data.sum(axis = 1))
data_normalized = data.iloc[:,:].div(data_sum[0], axis = 0)
normal_check = data_normalized.sum(axis = 1)

normalized = pd.concat([data_normalized, combined.iloc[:,-2:]], axis = 1)

# normalized.to_csv("data/combined_normalized.csv", index = False)

# %% Normalized + amsel

srinivasan_meta = pd.read_csv('data/srinivasan/metadata.csv')
srinivasan_amsel = srinivasan_meta.loc[:,["specimen","amsel"]]
srinivasan_amsel.loc[srinivasan_amsel["amsel"] == 'pos', "amsel"] = 1
srinivasan_amsel.loc[srinivasan_amsel["amsel"] == 'neg', "amsel"] = 0

srinivasan_index = srinivasan_modified.index

amsel_sorted = srinivasan_amsel.set_index('specimen').reindex(srinivasan_index)

amsel_sorted = amsel_sorted.rename(columns = {"amsel":"Amsel"})
srinivasan = pd.concat([srinivasan_modified, amsel_sorted], axis = 1)

ravel = ravel_modified
ravel["Amsel"] = 0

combined = combined = pd.concat([ravel, srinivasan])

data = combined.iloc[:,0:-3]
data_sum = pd.DataFrame(data.sum(axis = 1))
data_normalized = data.iloc[:,:].div(data_sum[0], axis = 0)
normal_check = data_normalized.sum(axis = 1)

normalized = pd.concat([data_normalized, combined.iloc[:,-3:]], axis = 1)

# normalized.to_csv('data/combined_normalized_amsel.csv', index = False)

#%%

"""
Below is decomposisition of the combined dataset to observe differences
and similarity in the data
"""
import numpy as np

df = pd.read_csv('data/combined_ravel_srinivasan.csv')
df_data = df.iloc[:,0:-2]
df_log = np.log(df_data + np.abs(np.min(df_data)) + 1)
df_log = (df_log - np.mean(df_log, axis = 0)) / np.std(df_log, axis = 0)

from sklearn.decomposition import PCA
pca = PCA(n_components= 2)

principal_comps = pca.fit_transform(df_log.iloc[:,0:-2])
print('Explained variation per principal component: {}'.format(pca.explained_variance_ratio_))

principal_comps = pd.DataFrame(principal_comps)
principal_comps['Nugent score'] = df['Nugent score']
principal_comps['Ethnic'] = df['Ethnic']

import seaborn as sns

sns.scatterplot(data = principal_comps, x = 0, y = 1, hue = "Nugent score")
