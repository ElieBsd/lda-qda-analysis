import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from qda import QDA
from sklearn.preprocessing import StandardScaler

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
    
    # Sauvegarde de la figure dans le dossier graph
    # On nettoie le titre pour créer un nom de fichier valide
    filename = title.replace(" ", "_").replace("(", "").replace(")", "") + ".png"
    plt.savefig(f"graph/{filename}")
    
    plt.show()