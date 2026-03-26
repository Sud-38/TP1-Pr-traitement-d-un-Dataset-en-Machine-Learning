import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ***** Partie 1 : Introduction au Dataset ***** #

# Charger Titanic dataset
df = pd.read_csv('train.csv')

# Identification les types de données 
print("Structure et types de données:")
print(df.info())

# Classification détaillée des variables
print("Classification des variables:")

# Variables numériques
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print(f"Variables numériques ({len(numerical_cols)}):")
for col in numerical_cols:
    print(f"  - {col}: {df[col].dtype}")

# Variables catégorielles
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
print(f"\nVariables catégorielles ({len(categorical_cols)}):")
for col in categorical_cols:
    print(f"  - {col}: {df[col].dtype}")
"""
# Visualisation les premières lignes du dataset
print(df.head())

# Vérification les valeurs manquantes avec df.isnull().sum()
print(df.isnull().sum())


# ***** Partie 2 : Nettoyage des Données ***** #
#1. Gestion des valeurs manquantes : 
#Identification les colonnes avec des valeurs manquantes
print("Les colonnes avec des valeurs manquants : ") 
for col in df.isnull().sum().loc[lambda x: x>0].index : 
    print(col)

#  remplacez les valeurs manquantes par la moyenne ou la médiane
df['Age'] = df['Age'].fillna(df['Age'].median())

# remplacez les valeurs manquantes par la mode
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# On Supprime la colonne << Cabin >> car elle contenait  687 valeurs manquantes (plus de 40 %))
missing_ratio = df.isnull().mean()
cols_to_drop = missing_ratio[missing_ratio > 0.4].index
df = df.drop(columns=cols_to_drop)

#2. Gestion des valeurs aberrantes : 
# On utilise des boxplots pour détecter des valeurs aberrantes dans les variables numériques
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
for col in num_cols:
    plt.figure()
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot de {col}")
    plt.tight_layout()
    plt.show()

# On Remplacez les valeurs aberrantes par la médiane de la variable
num_cols = df.select_dtypes(include=['int64', 'float64']).columns

for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    median = df[col].median()

    df.loc[(df[col] < lower) | (df[col] > upper), col] = median

#Partie 3 : Transformation des Données
 
#1. Encodage des variables catégorielles : 
#Identifions les colonnes avec des données catégorielles
cat_cols = df.select_dtypes(include=['object', 'category','string']).columns
cat_cols = [col for col in cat_cols if df[col].nunique() < 20]

print("Colonnes catégorielles :")
print(cat_cols)
#Appliquons l'encodage one-hot pour les variables nominales 
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

#2. Normalisation et Standardisation des données : 

"""
