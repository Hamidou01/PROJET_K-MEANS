# Projet de Segmentation de Clients - K-Means et ACP

## 1. Contexte et Problématique
Ce projet vise à **segmenter la clientèle d'une entreprise de distribution en groupes homogènes**, afin de :
- Personnaliser les stratégies marketing.
- Optimiser la gestion des stocks.
- Améliorer le ciblage commercial selon les comportements d'achat spécifiques à chaque segment.

La segmentation permet d’identifier différents types de clients et d’adapter les actions commerciales à leurs besoins.

---

## 2. Technologies et Bibliothèques Utilisées
- **Python 3.x**
- **Pandas** : manipulation et analyse des données.
- **NumPy** : calculs numériques.
- **Matplotlib & Seaborn** : visualisations graphiques.
- **Scikit-learn** :  
  - `StandardScaler` pour la normalisation des données.  
  - `KMeans` pour le clustering.  
  - `PCA` pour la réduction de dimensionnalité.  
  - `silhouette_score` pour l’évaluation des clusters.
- **SciPy** : statistiques.
- **Warnings** : suppression des avertissements inutiles pour un affichage propre.

---

## 3. Jeu de Données
- Nom : `Wholesale_customers_data.csv`
- Description : Contient les dépenses annuelles (en unités monétaires) de clients pour six catégories de produits : `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`.
- Variables additionnelles : `Channel` (HoReCa ou Retail), `Region` (Lisbon, Oporto, Other).

---

## 4. Étapes du Projet

### 4.1 Prétraitement des données
- Vérification des valeurs manquantes.
- Identification et gestion des valeurs aberrantes (outliers).
- Transformation logarithmique pour réduire l’impact des grandes valeurs.
- Normalisation des données via `StandardScaler`.

### 4.2 Détermination du nombre optimal de clusters
- Méthode du coude (Elbow Method) pour observer l’inflexion de l’inertie (WCSS).
- Score de Silhouette pour évaluer la qualité de la segmentation.
- Choix final : `K = 3` clusters pour un compromis entre qualité et interprétabilité métier.

### 4.3 Application de K-Means
- Clustering des clients selon leurs habitudes de dépenses.
- Ajout des étiquettes de cluster au DataFrame original.

### 4.4 Réduction de dimensions avec ACP
- Réduction des 6 dimensions à 2 pour visualisation.
- Graphique de dispersion des clusters avec pourcentage de variance expliquée (~71%).

### 4.5 Visualisation et analyse
- Profils de dépenses par cluster (brutes et relatives à la moyenne globale).
- Répartition des clients par canal (`Channel`) et région (`Region`).
- Tableaux synthétiques des segments avec :
  - Description du segment.
  - Dépenses caractéristiques.
  - Canal et région dominants.
  - Stratégies commerciales recommandées.

---

## 5. Résultats et Insights
- **Cluster 0** : Détaillants / Retail généralistes  
  Dépenses élevées en Grocery, Milk, Detergents_Paper. Canal principal : Retail (~58%).  
- **Cluster 1** : Petits acheteurs / Faible volume  
  Dépenses faibles, principalement HoReCa (~98%).  
- **Cluster 2** : HoReCa / Gros acheteurs de frais  
  Très élevées en Fresh et Frozen. Canal mixte mais fortement orienté HoReCa.

- La segmentation permet de proposer des **stratégies commerciales adaptées** pour chaque cluster :
  - Promotions volume pour Cluster 0.
  - Offres starter pour Cluster 1.
  - Tarifs grossistes et livraison premium pour Cluster 2.

---

## 6. Comment exécuter le projet
1. Installer les bibliothèques nécessaires :
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
python K_means.py
