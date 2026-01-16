import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib as mpl
from matplotlib.patches import Ellipse
import matplotlib.colors as colors
from qda import QDA
from lda import LDA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from metrics import Metrics

from scipy.stats import ttest_rel

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def get_graph_path(category, *args):
    def format(text):
        return text.replace(" ", "_").replace("(", "").replace(")", "")

    graph_dir = Path("./graph/", format(category))
    graph_dir.mkdir(parents=True, exist_ok=True)

    filename = "_".join(
        format(arg) for arg in args
    )

    return graph_dir / filename


def plot_correlation_heatmap(X, dataset_name, figsize):
    """
    Génère, affiche et sauvegarde une heatmap de corrélation pour un DataFrame donné.
    
    Args:
        X (pd.DataFrame): Le dataframe contenant les features (variables numériques).
        dataset_name (str): Nom du jeu de données.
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

    plt.title(f"Matrice de Corrélation ({dataset_name})", fontsize=16)
    plt.tight_layout()
    
    plt.savefig(get_graph_path("Correlation Matrix", "CM", dataset_name), dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()



def standardize_data(X_train, X_test, y_train, y_test):
    """
    Applique la standardisation (StandardScaler) sur les données d'entraînement et de test.
    
    Cette fonction suit la règle stricte de non-fuite d'information (data leakage) :
    le scaler est ajusté (fit) uniquement sur le jeu d'entraînement.
    
    Args:
        X_train (pd.DataFrame ou np.ndarray): Features d'entraînement.
        X_test (pd.DataFrame ou np.ndarray): Features de test.
        y_train (pd.Series ou np.ndarray): Labels d'entraînement.
        y_test (pd.Series ou np.ndarray): Labels de test.
        
    Returns:
        tuple: (X_train_np, X_test_np, y_train_np, y_test_np)
               Tous les éléments retournés sont convertis en numpy array.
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
    

def run_cross_validation(model_class, dataset_name, X, y, n_splits=5, random_state=10, **margs):
    """
    Exécute une validation croisée stratifiée (K-Fold) pour un modèle donné et rapporte Accuracy et F1-Score.
    
    Args:
        model_class (class): La classe du modèle (ex: QDA, pas une instance qda = QDA())
                              Le modèle doit avoir les méthodes .fit() et .predict()
        dataset_name (str): Nom du jeu de données.    
        X (np.ndarray): Données d'entrée.
        y (np.ndarray): Labels.
        n_splits(int, optional): Nombre de plis (folds) pour la validation. Défaut 5.
        random_state (int, optional): Seed pour la reproductibilité. Défaut 10.
        **margs: Arguments pour le constructeur du model.
        
    Returns:
        dict: Dictionnaire contenant les moyennes et écarts-types des métriques :
              {'mean_accuracy', 'std_accuracy', 'mean_f1'}.
    """
    print(f"\n=== Cross Validation ({n_splits}-Fold) - {model_class.__name__} ({dataset_name}) ===")
    
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        # Création sous-ensembles
        X_sub_train, X_sub_val = X[train_idx], X[val_idx]
        y_sub_train, y_sub_val = y[train_idx], y[val_idx]
        
        # Instanciation et Entraînement (NOUVEAU modèle à chaque tour)
        model = model_class(**margs) 
        model.fit(X_sub_train, y_sub_train)
        
        # Prédiction
        preds = model.predict(X_sub_val)
        
        # Calcul des métriques
        m = Metrics(y_sub_val, preds)
        acc = m.accuracy()
        prec = m.precision()
        recall = m.recall()
        f1 = m.F1_score()
        
        accuracies.append(acc)
        precisions.append(prec)
        recalls.append(recall)
        f1_scores.append(f1)
        
        print(f"Fold {fold_idx+1} : Accuracy = {acc:.2%} | Precision = {prec:.2%} | Recall = {recall:.2%} | F1 = {f1:.2%}")

    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    mean_prec = np.mean(precisions)
    std_prec = np.std(precisions)
    mean_rec = np.mean(recalls)
    std_rec = np.std(recalls)
    mean_f1 = np.mean(f1_scores)
    std_f1 = np.std(f1_scores)
    
    print(f"\n--- Résultats Moyens {model_class.__name__} ({dataset_name}) ---")
    print(f"Accuracy : {mean_acc:.2%} (+/- {std_acc:.2%})")
    print(f"Precision : {mean_prec:.2%} (+/- {std_prec:.2%})")
    print(f"Recall : {mean_rec:.2%} (+/- {std_rec:.2%})")
    print(f"F1 Score : {mean_f1:.2%} (+/- {std_f1:.2%})")
    
    return {
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
        "mean_precision": mean_prec,
        "mean_recall": mean_rec,
        "mean_f1": mean_f1
    }



# 5) Pour l’Analyse Discriminante Linéaire, donnez l’évolution de ces métriques sur votre jeu de test initial en fonction:
    # a)  du volume de données utilis´ees pour l’apprentissage (différents pourcentages du train set).
def plot_learning_curve(model_class, dataset_name, X_train, y_train, X_test, y_test):
    """
    Étudie l'évolution des performances de la LDA sur un jeu de test fixe
    en fonction du volume de données d'apprentissage.
    
    IMPORTANT : Passer X_train et X_test NON STANDARDISÉS (bruts/DataFrames),
    car la standardisation est refaite à l'intérieur pour éviter le data leakage.
    """

    print(f"\n--- Learning Curve - {model_class.__name__} ({dataset_name}) ---")

    np.random.seed(42)  # Reproductibilité

    # On teste de 10% à 100% du jeu d'entraînement
    percentages = np.linspace(0.1, 1.0, 10)
    train_sizes = []
    accuracies = []
    f1_scores = []

    for p in percentages:
        # Cas particulier pour p=1.0 (100%) car train_test_split n'accepte pas toujours train_size=1.0 parfaitement
        if p == 1.0:
            X_subset, y_subset = X_train, y_train
        else:
            # --- Sous-échantillonnage STRATIFIÉ du train set ---
            X_subset, _, y_subset, _ = train_test_split(
                X_train, y_train,
                train_size=p,
                stratify=y_train, # Garde les proportions de classes
                random_state=42
            )

        train_sizes.append(len(X_subset))

        # --- Standardisation CORRECTE (Fit sur subset, Transform sur test) ---
        scaler = StandardScaler()
        # On convertit en numpy pour éviter les warnings si c'est des DataFrames
        X_subset_scaled = scaler.fit_transform(np.array(X_subset))
        X_test_scaled_fixed = scaler.transform(np.array(X_test))

        # --- Entraînement ---
        model = model_class()
        model.fit(X_subset_scaled, y_subset)

        # --- Évaluation sur le TEST FIXE ---
        preds = model.predict(X_test_scaled_fixed)
        m = Metrics(y_test, preds)

        accuracies.append(m.accuracy())
        f1_scores.append(m.F1_score())

        print(
            f"Train size = {len(X_subset)} ({p:.0%}) | "
            f"Accuracy = {m.accuracy():.2%} | "
            f"F1 = {m.F1_score():.2%}"
        )

    # --- TRACÉ ---
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, accuracies, 'o-', label='Accuracy', linewidth=2, color='blue')
    plt.plot(train_sizes, f1_scores, 's-', label='F1 Score', linewidth=2, color='orange')

    plt.title(f"Influence du volume de données - LDA ({dataset_name})")
    plt.xlabel("Nombre d'échantillons d'entraînement")
    plt.ylabel("Score sur le jeu de test")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    # On ajuste l'échelle Y pour voir les détails (0.5 à 1.0)
    plt.ylim(0.5, 1.01)

    # Sauvegarde
    plt.savefig(get_graph_path("Sensitivity Robustness", "Learning Curve", model_class.__name__, dataset_name))
    plt.show()


    
# b & c)  des pourcentages différents de bruit dans les donnees d’apprentissage et particulièrement dans les variables indépendantes(b), dans les variable dépendantes(c).
def plot_noise_sensitivity(model_class, dataset_name, X_train, y_train, X_test, y_test, noise_mode='features'):
    """
    Étudie la robustesse de la LDA face au bruit introduit UNIQUEMENT
    dans les données d'apprentissage.

    noise_mode = 'features' : bruit gaussien additif sur X_train (proportionnel à l'écart-type de chaque feature)
    noise_mode = 'labels'   : label flipping sur y_train
    """

    print(f"\n=== Analyse de sensibilité au bruit ({noise_mode}) - {model_class.__name__} ({dataset_name}) ===")

    # --- CORRECTION : Conversion immédiate en Numpy pour éviter les erreurs Pandas ---
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    # -------------------------------------------------------------------------------

    np.random.seed(42)  # Reproductibilité

    accuracies = []
    f1_scores = []

    if noise_mode == 'features':
        # On va jusqu'à 2.0 (bruit = 2x l'écart-type naturel du signal)
        noise_levels = np.linspace(0, 2.0, 11)  
        xlabel = "Niveau de bruit (Facteur x Ecart-Type feature)"

    elif noise_mode == 'labels':
        noise_levels = np.linspace(0, 0.5, 11)  # % de labels inversés
        xlabel = "Pourcentage de labels inversés"

    else:
        raise ValueError("Mode inconnu. Choisir 'features' ou 'labels'.")

    # Calcul des écarts-types originaux pour calibrer le bruit (si mode features)
    if noise_mode == 'features':
        # axis=0 calcule l'écart-type pour chaque colonne (feature)
        feature_stds = np.std(X_train, axis=0)

    for level in noise_levels:

        # Copies pour ne pas modifier les données originales
        X_train_noisy = X_train.copy()
        y_train_noisy = y_train.copy()

        # --- (b) Bruit sur les features ---
        if noise_mode == 'features':
            # Génération d'un bruit normal N(0, 1) de même forme que X
            standard_noise = np.random.normal(0, 1, X_train_noisy.shape)
            
            # Mise à l'échelle du bruit : level * sigma_feature * bruit_standard
            # Maintenant que tout est en numpy, le broadcasting (N, 30) * (30,) fonctionne parfaitement
            scaled_noise = standard_noise * feature_stds * level
            
            X_train_noisy += scaled_noise

        # --- (c) Bruit sur les labels ---
        elif noise_mode == 'labels':
            n_samples = len(y_train_noisy)
            n_flip = int(level * n_samples)

            if n_flip > 0:
                flip_indices = np.random.choice(n_samples, n_flip, replace=False)
                # Inversion astucieuse pour 0 et 1 : 1 - y
                y_train_noisy[flip_indices] = 1 - y_train_noisy[flip_indices]

        # --- Standardisation CORRECTE (Fit sur données sales, Transform sur données propres) ---
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_noisy)
        # On transforme le test set avec le scaler "sale" pour voir si le modèle tient le coup
        X_test_scaled = scaler.transform(X_test)

        # --- Entraînement ---
        model = model_class()
        model.fit(X_train_scaled, y_train_noisy)

        # --- Évaluation sur TEST PROPRE ---
        preds = model.predict(X_test_scaled)
        m = Metrics(y_test, preds)

        accuracies.append(m.accuracy())
        f1_scores.append(m.F1_score())

    # --- TRACÉ ---
    plt.figure(figsize=(10, 6))
    plt.plot(noise_levels, accuracies, 'o-', label='Accuracy', linewidth=2, color='blue')
    plt.plot(noise_levels, f1_scores, 's-', label='F1 Score', linewidth=2, color='orange')

    plt.title(f"Robustesse au bruit ({noise_mode}) - LDA ({dataset_name})")
    plt.xlabel(xlabel)
    plt.ylabel("Score sur le jeu de test (propre)")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.ylim(0.1, 1.01) 
    
    plt.savefig(get_graph_path("Sensitivity Robustness", "Noise", noise_mode, model_class.__name__, dataset_name))
    plt.show()



def calculate_log_likelihood(model, X, y):
    """
    Calcule la log-vraisemblance moyenne d'un modèle sur les données (X, y)
    Une valeur plus élevée (moins négative) indique un meilleur ajustement
    
    Args:
        model : LDA ou QDA (doit contenir: model#calculate_score & model#classes_)
        X : Données
        y : Labels
    
    Returns:
        log-likelihood: Log-vraisemblance moyenne (float)
    """
    log_likelihoods = []
    
    for x, true_class in zip(X, y):
        # Calculer les scores discriminants pour toutes les classes
        scores = np.array([model.calculate_score(x, c) for c in model.classes_])
        
        # Normaliser les scores pour obtenir des probabilités (softmax)
        # P(y = k | x) = exp(delta_k(x)) / sum_j exp(delta_j(x))
        max_score = np.max(scores)
        exp_scores = np.exp(scores - max_score)
        probas = exp_scores / np.sum(exp_scores)
        
        # Trouver l'index de la vraie classe
        class_idx = np.where(model.classes_ == true_class)[0][0]
        
        # Log-probabilité de la vraie classe
        log_prob = np.log(probas[class_idx] + 1e-10) # Pour éviter log(0)
        log_likelihoods.append(log_prob)
    
    return np.mean(log_likelihoods)



def run_cross_validation_log_likelihood(model_class, dataset_name, X, y, n_splits=5, random_state=10):
    """
    Effectue une validation croisée stratifiée (K-Fold) pour un modèle donné
    et calcule la log-vraisemblance sur chaque pli 
    pour évaluer la capacité de généralisation et la stabilité (question 7).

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
    print(f"\n=== Cross-Validation Log-Vraisemblance ({n_splits}-Fold) - {model_class.__name__} ({dataset_name}) ===")
    
    # Initialisation du StratifiedKFold
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    log_likelihoods_train = []
    log_likelihoods_val = []
    fold_number = 1
    
    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        # Création sous-ensembles
        X_sub_train, X_sub_val = X[train_idx], X[val_idx]
        y_sub_train, y_sub_val = y[train_idx], y[val_idx]
        
        # ---- REVOIR et PRÉCISER DANS RAPPORT SI UTILISÉ
        # Standardisation par fold (sans leakage)
        # scaler = StandardScaler()
        # X_sub_train = scaler.fit_transform(X_sub_train)
        # X_sub_val = scaler.transform(X_sub_val)
        
        # Instanciation et Entraînement (NOUVEAU modèle à chaque tour)
        model = model_class()
        model.fit(X_sub_train, y_sub_train)
        
        # Calcul de la log-vraisemblance
        ll_train = calculate_log_likelihood(model, X_sub_train, y_sub_train)
        ll_val = calculate_log_likelihood(model, X_sub_val, y_sub_val)
        
        log_likelihoods_train.append(ll_train)
        log_likelihoods_val.append(ll_val)
        
        print(f"Fold {fold_idx + 1} : Log-Vraisemblance Train: {ll_train:.6f} | Log-Vraisemblance Validation: {ll_val:.6f}")
        fold_number += 1
    
    # Calcul des statistiques
    mean_ll_train = np.mean(log_likelihoods_train)
    std_ll_train = np.std(log_likelihoods_train)
    mean_ll_val = np.mean(log_likelihoods_val)
    std_ll_val = np.std(log_likelihoods_val)
    
    print(f"--- Résultats Moyens {model_class.__name__} ({dataset_name}) ---")
    print(f"Log-Vraisemblance Train : {mean_ll_train:.6f} (+/- {std_ll_train:.6f})")
    print(f"Log-Vraisemblance Val. : {mean_ll_val:.6f} (+/- {std_ll_val:.6f})")
    
    return {
        "log_likelihoods_train": log_likelihoods_train,
        "log_likelihoods_val": log_likelihoods_val,
        "mean_ll_train": mean_ll_train,
        "std_ll_train": std_ll_train,
        "mean_ll_val": mean_ll_val,
        "std_ll_val": std_ll_val
    }



def plot_loglikelihood(results, model_class, dataset_name):
    """
    Affiche la log-vraisemblance moyenne ± std en TRAIN et VALIDATION
    pour un modèle donné sur un dataset donné.

    Args:
        results: dict
        model_class: classe du modèle (ex: LDA ou QDA, avec attribut NAME)
        dataset_name: str
    """
    labels = ["Train", "Validation"]

    means = [
        results["mean_ll_train"],
        results["mean_ll_val"]
    ]

    stds = [
        results["std_ll_train"],
        results["std_ll_val"]
    ]

    colors = ["tab:blue", "tab:orange"]

    x = np.arange(len(labels))

    plt.figure(figsize=(6, 4))
    plt.bar(x, means, yerr=stds, capsize=6, color=colors)

    plt.xticks(x, labels)
    plt.ylabel("Log-vraisemblance")
    plt.title(f"Log-vraisemblance - {model_class.__name__} ({dataset_name})")
    plt.axhline(0, linewidth=1)
    plt.tight_layout()

    plt.savefig(get_graph_path("LogLikelihood", "CV", model_class.__name__, dataset_name))

    plt.show()

def plot_ellipse(mean, cov, color, ax):
    v, w = np.linalg.eigh(cov)
    u = w[0] / np.linalg.norm(w[0])
    angle = np.arctan(u[1] / u[0])
    angle = 180 * angle / np.pi  # convert to degrees
    # filled Gaussian at 2 standard deviation
    ell = mpl.patches.Ellipse(
        mean,
        2 * v[0] ** 0.5,
        2 * v[1] ** 0.5,
        angle=180 + angle,
        facecolor=color,
        edgecolor="black",
        linewidth=2,
    )
    ell.set_clip_box(ax.bbox)
    ell.set_alpha(0.4)
    ax.add_artist(ell)


def plot_decision_boundary(estimator, title, X, y, ax):
    cmap = colors.ListedColormap(["tab:red", "tab:blue"])
    DecisionBoundaryDisplay.from_estimator(
        estimator,
        X,
        response_method="predict_proba",
        plot_method="pcolormesh",
        ax=ax,
        cmap="RdBu",
        alpha=0.3,
    )
    DecisionBoundaryDisplay.from_estimator(
        estimator,
        X,
        response_method="predict_proba",
        plot_method="contour",
        ax=ax,
        alpha=1.0,
        levels=[0.5],
    )
    y_pred = estimator.predict(X)
    X_right, y_right = X[y == y_pred], y[y == y_pred]
    X_wrong, y_wrong = X[y != y_pred], y[y != y_pred]
    ax.scatter(X_right[:, 0], X_right[:, 1], c=y_right, s=20, cmap=cmap, alpha=0.5)
    ax.scatter(
        X_wrong[:, 0],
        X_wrong[:, 1],
        c=y_wrong,
        s=30,
        cmap=cmap,
        alpha=0.9,
        marker="x",
    )
    ax.scatter(
        estimator.means_[:, 0],
        estimator.means_[:, 1],
        c="yellow",
        s=200,
        marker="*",
        edgecolor="black",
    )

    if isinstance(estimator, LinearDiscriminantAnalysis):
        covariance = [estimator.covariance_] * 2
    else:
        covariance = estimator.covariance_
    plot_ellipse(estimator.means_[0], covariance[0], "tab:red", ax)
    plot_ellipse(estimator.means_[1], covariance[1], "tab:blue", ax)

    ax.set_title(title)
    ax.set_box_aspect(1)
    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set(xticks=[], yticks=[])

def compare_models_statistical_test(X, y, dataset_name, seeds=[0, 1, 2, 3, 4], test_size=0.2, k_neighbors=5):
    """
    Compare statistiquement les performances de LDA et k-NN
    à l'aide de plusieurs splits train/test et d'un test t apparié.

    Args:
        X (pd.DataFrame ou np.ndarray): Features
        y (pd.Series ou np.ndarray): Labels
        dataset_name (str): Nom du jeu de données
        seeds (list): Liste des seeds aléatoires
        test_size (float): Proportion du jeu de test
        k_neighbors (int): Nombre de voisins pour k-NN

    Returns:
        dict: Résultats contenant les F1-scores et le test statistique
    """
    f1_lda = []
    f1_knn = []

    print(f"\n=== Comparaison statistique LDA vs k-NN ({dataset_name}) ===")

    for seed in seeds:
        print(f"\n--- Seed = {seed} ---")

        # Split stratifié
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=seed
        )

        # Standardisation (fit sur train uniquement)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # LDA
        lda = LDA()
        lda.fit(X_train_scaled, y_train)
        preds_lda = lda.predict(X_test_scaled)
        m_lda = Metrics(y_test, preds_lda)
        f1_lda.append(m_lda.F1_score())

        # k-NN
        knn = KNeighborsClassifier(n_neighbors=k_neighbors)
        knn.fit(X_train_scaled, y_train)
        preds_knn = knn.predict(X_test_scaled)
        m_knn = Metrics(y_test, preds_knn)
        f1_knn.append(m_knn.F1_score())

        print(f"LDA  F1-score : {f1_lda[-1]:.3f}")
        print(f"k-NN F1-score : {f1_knn[-1]:.3f}")

    # Test statistique (t-test apparié) de la lib scipy.stats
    t_stat, p_value = ttest_rel(f1_lda, f1_knn)

    print("\n=== TEST STATISTIQUE (t-test apparié) ===")
    print(f"t-statistic = {t_stat:.4f}")
    print(f"p-value = {p_value:.4f}")

    if p_value < 0.05:
        print("Différence statistiquement significative (p < 0.05)")
    else:
        print("Pas de différence statistiquement significative (p >= 0.05)")

    return {
        "seeds": seeds,
        "f1_lda": f1_lda,
        "f1_knn": f1_knn,
        "mean_f1_lda": np.mean(f1_lda),
        "mean_f1_knn": np.mean(f1_knn),
        "t_statistic": t_stat,
        "p_value": p_value
    }