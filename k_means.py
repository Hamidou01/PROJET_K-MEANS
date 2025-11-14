#!/usr/bin/env python
# coding: utf-8

# **Problématique résolue**
# Cette classification permet de segmenter la clientèle en groupes homogènes distincts,
# facilitant une personnalisation efficace des stratégies marketing, la gestion optimale des stocks,
# et l'amélioration du ciblage commercial en fonction des comportements d'achat spécifiques à chaque segment.

# In[77]:


#importtation des bibliotheques
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.stats import norm
import warnings


# In[78]:


# Configuration pour un affichage propre
warnings.filterwarnings("ignore", category=FutureWarning)
plt.style.use('seaborn-v0_8-whitegrid')
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.2f}'.format) # Formatage des floats
# Colonnes de dépenses (variables continues)
FEATURES_DEPENSES = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']


# In[79]:


# Chargement du jeu de données
df_original = pd.read_csv("Wholesale_customers_data.csv")
# Copie des données avant le traitement
df_process = df_original.copy()


# In[80]:


# Nombre de ligne et de colonne
print(f"\nNombre de lignes (clients) :.......... {len(df_process)}")
print(f"Nombre de colonnes (variables) :...... {df_process.shape[1]}")


# In[81]:


# Les premières lignes du dataset
print("\n--- Premières lignes du dataset ---")
print(df_process.head())


# In[82]:


# Statistiques descriptives
print("\n--- Statistiques Descriptives (Unités Monétaires Annuelles) ---")
print(df_process[FEATURES_DEPENSES].describe())


# In[83]:


# Informations
df_process.info()


# In[84]:


# Gestion des valeurs nulles ou manquantes ---
print("\n  Gestion des Valeurs Manquantes")
missing_values = df_process.isnull().sum()
if missing_values.sum() > 0:
    print("Valeurs manquantes par colonne:")
    print(missing_values[missing_values > 0])
else:
    print("Aucune valeur manquante détectée.")
    df_process.isnull().sum()


# In[85]:


#Confirmation des valeurs manquantes
print("\n   Valeurs Manquantes par variables ")
df_process.isnull().sum()


# In[86]:


# --- Gestion des valeurs catégorielles ---
print("\n Gestion des Valeurs Catégorielles ('Channel' et 'Region') ne seront pas transformées en variables binaire. elles sont utilisées dans le rapport final ")
df_clustering = df_process[FEATURES_DEPENSES].copy()
print(f"Variables utilisées pour le clustering: {FEATURES_DEPENSES}")


# In[87]:


# --Gestion des valeurs aberrantes ---

### Nombre et Boxplots (Avant Transformation)
print("\n Gestion des Valeurs Aberrantes (Outliers) ")

plt.figure(figsize=(15, 8))
plt.suptitle("Visualisation des Outliers - Avant Transformation (Échelle Log)", fontsize=16)
# Affichage des données avant transformation (en utilisant une échelle log pour rendre les boxplots lisibles)
plt.subplot(1, 2, 1)
sns.boxplot(data=df_clustering, orient="v", palette="Set2")
plt.yscale('log')
plt.title("Boxplots des Dépenses (Échelle Log - Données Brutes)")
plt.ylabel("Dépenses (log)")


# In[88]:


# Décompte des outliers par méthode IQR
def count_outliers_iqr(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return ((series < lower_bound) | (series > upper_bound)).sum()
    # 1. Calcul du nombre d'outliers par colonne
outlier_counts = df_clustering.apply(count_outliers_iqr)
print(f"\nNombre d'outliers (IQR) par colonne avant transformation:")
print(outlier_counts)
# 2. calculer le nombre d'observations UNIQUES (lignes) avec au moins un outlier

# Fonction pour créer un masque booléen (True si outlier)
def is_outlier_iqr(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return (series < lower_bound) | (series > upper_bound)

# Appliquer la fonction pour créer un DataFrame de True/False
outlier_mask_df = df_clustering.apply(is_outlier_iqr, axis=0)

# Compter le nombre de lignes (clients) qui ont au moins un True dans n'importe quelle colonne
total_unique_outliers_clients = outlier_mask_df.any(axis=1).sum()

print(f"Total d'observations (clients) ayant au moins une valeur aberrante : {total_unique_outliers_clients}")


# In[89]:


# Transformation Logarithmique (np.log1p)
X_log = np.log1p(df_clustering)

# --- Comparaison des Statistiques : Données Brutes vs Log-Transformées ---

# 1. Calcul des statistiques pour les données brutes
stats_brutes = df_clustering.describe().loc[['mean', 'std', 'min', 'max']]
stats_brutes.loc['skew'] = df_clustering.skew() # Ajout de l'asymétrie

# 2. Calcul des statistiques pour les données Log-Transformées
stats_log = X_log.describe().loc[['mean', 'std', 'min', 'max']]
stats_log.loc['skew'] = X_log.skew() # Ajout de l'asymétrie

# 3. Concaténation et Transposition pour une meilleure lisibilité
stats_comparison_detailed = pd.concat([stats_brutes, stats_log],
                                      keys=['Brutes', 'Log-Transformées'],
                                      axis=1)

# Transposition et formatage pour un affichage clair
stats_comparison_detailed = stats_comparison_detailed.T
stats_comparison_detailed.index.names = ['Transformation', 'Statistique']
stats_comparison_detailed = stats_comparison_detailed.round(2)

print("\n--- Comparaison Détaillée (Transposée) : Brutes vs Log-Transformées ---")
print("Note : L'asymétrie (skew) proche de 0 indique une distribution plus symétrique (Gaussienne).")
print(stats_comparison_detailed)


#  La transformation logarithmique applique la fonction $\log(x)$ à chaque valeur.Elle comprime fortement les grandes valeurs. Elle étire légèrement les petites valeurs.

# In[90]:


# --Préparer les données pour le clustering ---

### Normalisation des données
print("\n Préparation et Normalisation des Données Log-Transformées ")
# Normalisation (StandardScaler) des données après transformation logarithmique.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_log)
X_scaled_df = pd.DataFrame(X_scaled, columns=FEATURES_DEPENSES)

print("Données prêtes : Normalisation effectuée (StandardScaler).")
print(X_scaled_df.head())


# La Normalisation Standard, souvent appelée Standardisation Z-Score, transforme chaque valeur de chaque colonne $x$ en un nouveau score $z$ tel que la colonne résultante ait une moyenne de 0 et un écart-type de 1.

# In[91]:


# -- Déterminer le nombre optimal de clusters ---
print("\n Détermination du K Optimal ")

### Méthode du coude (Elbow Method)
wcss = []
k_range = range(1, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init='auto')
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 5))
plt.plot(k_range, wcss, marker='o', linestyle='--')
plt.title('Méthode du Coude: WCSS vs Nombre de Clusters (K)')
plt.xlabel('Nombre de Clusters (K)')
plt.ylabel('WCSS (Inertie)')
plt.xticks(k_range)
plt.show()
print(f"Observation de la Méthode du Coude: L'inflexion est visible autour de K=3 ou K=4.")


# In[ ]:


### Score de Silhouette (pour validation)
silhouette_scores = {}
k_range_silhouette = range(2, 11)
print("\nScores de Silhouette pour validation:")
for k in k_range_silhouette:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init='auto')
    kmeans.fit(X_scaled)
    score = silhouette_score(X_scaled, kmeans.labels_)
    silhouette_scores[k] = score
    print(f"K={k}: Score de Silhouette = {score:.4f}")
   


# In[ ]:


optimal_k = 3 # Choix basé sur l'équilibre entre les deux méthodes et l'interprétabilité.
print(f"\nChoix final de K optimal : .......... {optimal_k}")


# Bien que le score de silhouette atteigne son maximum pour K=2, la méthode du coude indique un point d’inflexion clair à K=3.
# De plus, K=3 fournit une segmentation plus interprétable du point de vue métier (petits, moyens et gros clients).
# Par conséquent, K=3 a été retenu comme compromis optimal entre qualité du clustering et interprétabilité.

# In[93]:


# --- Appliquer l'algorithme K-Means ---
kmeans_final = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init='auto')
clusters = kmeans_final.fit_predict(X_scaled)

# Ajout des étiquettes de cluster au DataFrame
df_process['Cluster'] = clusters
print(f"\nClustering K-Means effectué avec K={optimal_k} et ajouté au DataFrame.")

# --- Appliquer l'ACP pour réduire les 6 dimensions à 2 ---
pca = PCA(n_components=2)
principal_components = pca.fit_transform(X_scaled)

# Calcul de la variance expliquée avant le graphique
explained_variance = pca.explained_variance_ratio_.sum() * 100

# Création du DataFrame pour visualisation
pca_df = pd.DataFrame(data=principal_components, columns=['Principal_Component_1', 'Principal_Component_2'])
pca_df['Cluster'] = df_process['Cluster'].astype('category')

# --- Graphique de dispersion ---
plt.figure(figsize=(10, 8))
sns.scatterplot(
    x='Principal_Component_1',
    y='Principal_Component_2',
    hue='Cluster',
    data=pca_df,
    palette='viridis',
    s=100,
    alpha=0.7
)
plt.title(f'Répartition des Clusters (K={optimal_k}) via ACP (Variance Expliquée: {explained_variance:.2f}%)', fontsize=14)
plt.xlabel('Composante Principale 1')
plt.ylabel('Composante Principale 2')
plt.legend(title='Segment Client')
plt.grid(True)
plt.show()

# Affichage de la variance expliquée
print(f"Variance Totale Expliquée par les 2 Composantes Principales: {explained_variance:.2f}%")


# **Interprétation de la Variance Expliquée** : L'ACP (Analyse en Composantes Principales) est une technique de réduction de dimensionnalité. Le pourcentage de $71.27\%$ est la métrique clé  signifie que les deux axes que vous utilisez pour tracer votre graphique (Composante 1 et Composante 2) conservent $71.27\%$ de l'information totale contenue dans les six variables de dépenses des clients. **Conclusion**: C'est un pourcentage bon et fiable.

# In[94]:


# --- Évaluer la qualité des clusters ---
print("\n Évaluation de la Qualité des Clusters ")
final_wcss = kmeans_final.inertia_
final_silhouette_score = silhouette_score(X_scaled, clusters)

print(f"WCSS Final pour K={optimal_k}: ......................{final_wcss:.2f}")
print(f"Score de Silhouette Final: .................{final_silhouette_score:.4f}")



# Le **WCSS** mesure la compacité des clusters. 'algorithme K-Means cherche à minimiser le WCSS.
# Le **Score de Silhouette** mesure à la fois la compacité (à quel point un point est proche de son propre cluster) et la séparation (à quel point il est loin des autres clusters). Le score se situe toujours entre -1 et +1. La Valeur$0.2607$ indique une segmentation modérée et acceptable pour des données du monde réel comme le comportement d'achat.

# In[95]:


# --- Visualisation (Profils de cluster) ---
print("\n Visualisation des Profils de Cluster ")
# A. Profils de dépenses (données brutes)
cluster_profiles_raw = df_process.groupby('Cluster')[FEATURES_DEPENSES].mean().reset_index()

# B. Visualisation - Indice de Comparaison (Indice 100 = Dépense Moyenne Globale)
mean_all = df_process[FEATURES_DEPENSES].mean()
cluster_profiles_relative = (cluster_profiles_raw.set_index('Cluster')[FEATURES_DEPENSES] / mean_all) * 100

plt.figure(figsize=(14, 7))
cluster_profiles_relative.T.plot(kind='bar', figsize=(14, 7), ax=plt.gca())
plt.axhline(100, color='red', linestyle='--', linewidth=1, label='Moyenne Globale (Indice 100)')
plt.title(f'Profils de Dépenses par Cluster (Indice de Comparaison, K={optimal_k})', fontsize=16)
plt.ylabel('Dépense Relative (Moyenne Cluster / Moyenne Globale * 100)')
plt.xlabel('Catégorie de Produit')
plt.xticks(rotation=45, ha='right')
plt.legend(title='Cluster', loc='upper right')
plt.grid(axis='y')
plt.show()


# **Explication du graphe**:
# -chaque cluster créé est representé
# -le niveau de dépense pour chaque catégorie de produit (Fresh, Milk, Grocery, Frozen) par rapport à la moyenne globale
# -L’indice 100 représente la dépense moyenne globale.
# > 100 = le cluster dépense plus que la moyenne
# < 100 = le cluster dépense moins que la moyenne
# **Ce graphique permet donc d’identifier les grands profils de clients**.
# A tarvers le graphe les meilleurs clusters par ordre : **2 - 0  - 1**

# In[96]:


# Analyse des variables catégorielles (Channel) par cluster
print("\n--- Répartition des Canaux par Cluster ---")
cluster_channel = df_process.groupby('Cluster')['Channel'].value_counts(normalize=True).mul(100).rename('Pourcentage').reset_index()
print("\nRépartition des Canaux (1=HoReCa, 2=Retail):")
print(cluster_channel.pivot(index='Cluster', columns='Channel', values='Pourcentage').fillna(0).round(1))


# **Cluster 0**: Ce cluster contient deux types de clients, avec une légère dominance du retail. C’est un segment hétérogène, composé à la fois : de petits/moyens commerçants (Retail) mais aussi de restaurants ou hôtels (HoReCa)
# **Cela signifie que leur comportement d’achat n’est pas spécifique à un seul type d’activité.**
# **Cluster 1 **: ce cluster correspond à un segment ultra-spécifique :
# Presque exclusivement des hôtels, restaurants et cafés.
# Cela montre que leurs patterns d’achats sont très caractéristiques du secteur HoReCa.
# le modèle K-means a parfaitement isolé un segment professionnel très homogène.
# Important : Ce cluster aura des besoins très particuliers (frais, surgelés, produits en grande quantité)

# In[97]:


# Analyse des variables catégorielles (Region) par cluster
cluster_region = df_process.groupby('Cluster')['Region'].value_counts(normalize=True).mul(100).rename('Pourcentage').reset_index()
print("\nRépartition des Régions (1=Lisbon, 2=Oporto, 3=Other):")
print(cluster_region.pivot(index='Cluster', columns='Region', values='Pourcentage').fillna(0).round(1))


# **Cluster 0 : Répartition équilibrée, mais “Other” dominant**
# Ce cluster pourrait représenter des clients variés, présents dans tout le pays, avec un certain poids urbain.
# **Cluster 1 : Distribution similaire au Cluster 0**
# Ce cluster montre que les clients HoReCa sont également répartis géographiquement, mais concentrés hors des grandes villes.
# **Cluster 2 : Encore plus rural / périphérique**   
# Cela peut indiquer que les clients de ce segment sont surtout des commerces de proximité en zones non urbaines (petits magasins, épiceries, etc.)

# In[98]:


# --- Interpréter les segments clients sous forme de tableaux ---

# Tableau 1 : Résumé global
summary_data = []

for cluster_id in sorted(df_process['Cluster'].unique()):

    spending_profile = cluster_profiles_raw[cluster_profiles_raw['Cluster'] == cluster_id].iloc[0].drop('Cluster')
    max_feature = spending_profile.idxmax()

    if cluster_id == 0:
        description = "Détaillants / Retail généralistes"
        depense = f"Élevé en {max_feature} (souvent Grocery), Milk, Detergents_Paper"
        canal = "Retail (~58%)"
        region = "Other (~70%)"

    elif cluster_id == 1:
        description = "Petits acheteurs / Faible volume"
        depense = "Faible dans toutes les catégories"
        canal = "HoReCa (98.6%)"
        region = "Other (~69%)"

    elif cluster_id == 2:
        description = "HoReCa / Gros acheteurs de frais"
        depense = f"Très élevé en {max_feature} (souvent Fresh) et Frozen"
        canal = "Retail (64%) mais profil HoReCa"
        region = "Other (~77%)"

    summary_data.append([cluster_id, description, depense, canal, region])

df_summary = pd.DataFrame(summary_data, columns=[
    "Cluster", "Description du Segment", "Dépenses caractéristiques",
    "Canal dominant", "Région dominante"
])

print("\n--- Tableau 1 : Résumé Global des Segments ---")
display(df_summary)



# Tableau 2 : Profil détaillé
details_data = []

for cluster_id in sorted(df_process['Cluster'].unique()):

    spending_profile = cluster_profiles_raw[cluster_profiles_raw['Cluster'] == cluster_id].iloc[0].drop('Cluster')
    max_feature = spending_profile.idxmax()

    if cluster_id == 0:
        type_client = "Magasins, supérettes, mini-markets"
        caracteristiques = "Achats variés, volumes intermédiaires à élevés"

    elif cluster_id == 1:
        type_client = "Petits restaurants, cafés, petits commerçants"
        caracteristiques = "Achats faibles, budgets limités"

    elif cluster_id == 2:
        type_client = "Restaurants, hôtels, food service"
        caracteristiques = "Fortes dépenses en produits frais"

    details_data.append([cluster_id, max_feature, type_client, caracteristiques])

df_details = pd.DataFrame(details_data, columns=[
    "Cluster", "Produit dominant", "Type de clients", "Caractéristiques majeures"
])

print("\n--- Tableau 2 : Profil détaillé des Segments ---")
display(df_details)



# Tableau 3 : Stratégies commerciales
strategy_data = []

for cluster_id in sorted(df_process['Cluster'].unique()):

    if cluster_id == 0:
        strategie = "Promotions volume, packs multi-produits, prix compétitifs"
        produits = "Épicerie, produits ménagers, lait"

    elif cluster_id == 1:
        strategie = "Offres starter, minimum de commande bas, livraison flexible"
        produits = "Petits formats, produits standards"

    elif cluster_id == 2:
        strategie = "Tarifs grossistes, livraison réfrigérée, produits premium"
        produits = "Fresh, Frozen, produits HoReCa"

    strategy_data.append([cluster_id, produits, strategie])

df_strategy = pd.DataFrame(strategy_data, columns=[
    "Cluster", "Produits recommandés", "Stratégie commerciale"
])

print("\n--- Tableau 3 : Stratégies commerciales recommandées ---")
display(df_strategy)


# In[99]:


# --- Proposer des stratégies commerciales adaptées ---
print("\n  Propositions de Stratégies Commerciales Adaptées ")

print("\n--- Segment 1 : Petits Acheteurs / Faible Volume ---")
print("Objectif: Augmenter la Valeur Vie Client (LTV).")
print(" Stratégie (Marketing d'Incitation):  Mettre en place des campagnes de **coupons de volume** ou des remises sur le seuil pour stimuler la première commande conséquente.")

print("\n--- Segment 0 : Détaillants / Produits de Base ---")
print("**Objectif: Sécuriser la fidélité et maximiser le volume.")
print(" Stratégie (Opérations/Prix): Négocier des remises par palier de volume maximal** pour verrouiller le client. Proposer des solutions de logistique optimisée et d'automatisation des commandes (EDI/VMI).")

print("\n--- Segment 2 : HoReCa / Restauration ---")
print("Objectif: Être le fournisseur de référence pour la qualité et le service premium.")
print("Stratégie (Valeur/Produit): Mettre en avant la traçabilité, la **qualité des produits frais et la rapidité de livraison. Introduire des produits gastronomiques exclusifs ou des services de préparation/découpe.")

