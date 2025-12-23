import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from qda import QDA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from metrics import Metrics

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def plot_correlation_heatmap(X, title, figsize=(12, 10)):
    """
    Génère, affiche et sauvegarde une heatmap de corrélation pour un DataFrame donné.
    
    Args:
        X (pd.DataFrame): Le dataframe contenant les features (variables numériques).
        title (str): Le titre du graphique.
        figsize (tuple): La taille de la figure (largeur, hauteur).
    """
    
    corr_matrix = X.corr()
    
    plt.figure(figsize=figsize)
    sns.heatmap(corr_matrix, 
                cmap='coolwarm', 
                center=0, 
                annot=False, 
                linewidths=0.5,
                square=True,
                cbar_kws={"shrink": .5})

    plt.title(title, fontsize=16)
    plt.tight_layout()
    
    filename = title.replace(" ", "_").replace("(", "").replace(")", "") + ".png"
    plt.savefig(f"graph/{filename}.png", dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()



def standardize_data(X_train, X_test, y_train, y_test):
    """
    Applique la standardisation (StandardScaler) sur les données.
    Suit la règle stricte : fit sur train, transform sur test.
    Convertit le tout en tableaux NumPy.
    
    Args:
        X_train, X_test : DataFrames ou Arrays des features
        y_train, y_test : Series ou Arrays des labels
        
    Returns:
        X_train_np, X_test_np, y_train_np, y_test_np (Toutes en numpy array)
    """

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return (
        np.array(X_train_scaled), 
        np.array(X_test_scaled), 
        np.array(y_train), 
        np.array(y_test)
    )


def plot_decision_boundary(X, y, feature_names, title="Frontière de Décision QDA"):
    #On garde que les 2 premières colonnes pour la visualisation
    X_vis = X[:, :2] # X doit être standardiser
    
    #On ré-entraîne un petit modèle juste pour la visualisation
    model_vis = QDA()
    model_vis.fit(X_vis, y)
    
    #grille
    h = .02
    x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
    y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    #Prédiction
    grid_data = np.c_[xx.ravel(), yy.ravel()] #On doit aplatir xx et yy pour les passer dans predict
    Z = model_vis.predict(grid_data)
    Z = np.array(Z).reshape(xx.shape)
    
    plt.figure(figsize=(10, 6))
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA']) 
    cmap_bold = ListedColormap(['#FF0000', '#00FF00'])
    plt.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.3)
    plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y, cmap=cmap_bold, edgecolor='k', s=20)
    plt.title(title)
    plt.xlabel(f"{feature_names[0]} (Standardisée)")
    plt.ylabel(f"{feature_names[1]} (Standardisée)")
    
    filename = title.replace(" ", "_").replace("(", "").replace(")", "") + ".png"
    plt.savefig(f"graph/{filename}")
    
    plt.show()
    

def run_cross_validation(model_class, X, y, n_splits=5, random_state=10, name="Model"):
    """
    Exécute une validation croisée stratifiée (K-Fold) pour un modèle donné.
    
    Args:
        model_class: La CLASSE du modèle (ex: QDA, pas une instance qda = QDA())
                     Le modèle doit avoir les méthodes .fit() et .predict()
        X: Données (numpy array)
        y: Labels (numpy array)
        n_splits: Nombre de plis (Folds)
        random_state: Seed pour la reproductibilité
        name: Nom pour l'affichage (ex: "QDA Cancer")
        
    Returns:
        dict: Dictionnaire contenant les moyennes et écarts-types
    """
    print(f"\n--- DÉBUT CROSS-VALIDATION : {name} ({n_splits}-Fold) ---")
    
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    accuracies = []
    f1_scores = []
    
    for fold_idx, (train_ix, val_ix) in enumerate(cv.split(X, y)):
        #Création sous-ensembles
        X_sub_train, X_sub_val = X[train_ix], X[val_ix]
        y_sub_train, y_sub_val = y[train_ix], y[val_ix]
        
        #Instanciation et Entraînement (NOUVEAU modèle à chaque tour)
        model = model_class() 
        model.fit(X_sub_train, y_sub_train)
        
        #Prédiction
        preds = model.predict(X_sub_val)
        
        #Calcul des métriques
        m = Metrics(y_sub_val, preds)
        acc = m.accuracy()
        f1 = m.F1_score()
        
        accuracies.append(acc)
        f1_scores.append(f1)
        
        print(f"Fold {fold_idx+1} : Accuracy = {acc:.2%} | F1 = {f1:.2%}")

    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    mean_f1 = np.mean(f1_scores)
    
    print(f"--- RÉSULTATS MOYENS ({name}) ---")
    print(f"Accuracy : {mean_acc:.2%} (+/- {std_acc:.2%})")
    print(f"F1 Score : {mean_f1:.2%}")
    
    return {
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
        "mean_f1": mean_f1
    }