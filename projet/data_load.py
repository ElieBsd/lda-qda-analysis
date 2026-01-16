import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


# CONSTANTES
# Breast Cancer
CANCER_DATA_NAME = "Breast Cancer"
CANCER_DATA_PATH = Path("../dataset/breast_cancer_wisconsin_diagnostic/breast_cancer_wisconsin_diagnostic.csv")

CANCER_FEATURE_NAMES = [
    'radius', 'texture', 'perimeter', 'area', 'smoothness',
    'compactness', 'concavity', 'concave_points', 'symmetry', 'fractal_dim'
]

CANCER_COLS = ['ID', 'Diagnosis']
CANCER_COLS += [f"{n}_mean" for n in CANCER_FEATURE_NAMES]
CANCER_COLS += [f"{n}_se" for n in CANCER_FEATURE_NAMES]
CANCER_COLS += [f"{n}_worst" for n in CANCER_FEATURE_NAMES]

# Magic Telescope
TELESCOPE_DATA_NAME = "MAGIC Telescope"
TELESCOPE_DATA_PATH = Path("../dataset/MAGIC_Gamma_Telescope/MAGIC_Gamma_Telescope.csv")

TELESCOPE_FEATURES = [
    'fLength', 'fWidth', 'fSize', 'fConc', 'fConc1',
    'fAsym', 'fM3Long', 'fM3Trans', 'fAlpha', 'fDist',
    'class'
]


# LOAD DATA CANCER
def load_cancer_data(path: Path = CANCER_DATA_PATH):
    """
    Charge le dataset du cancer du sein et prépare X et y
    """
    data = pd.read_csv(
        path,
        header=0,
        names=CANCER_COLS,  
        sep=",",
        quotechar=" ",   # Dit à pandas que les " " entourent les données
        skipinitialspace=True, engine="python"
    )

    #Enlever un guillmet qui traine au debut 
    data['ID'] = (
        data['ID']
        .str.replace('"', '', regex=False)
        .astype(int)
    )

    #Enlever un guillmet qui traine à la fin 
    data['fractal_dim_worst'] = (
        data['fractal_dim_worst']
        .str.replace('"', '', regex=False)
        .astype(float)
    )

    # Encodage du label : M = 1, B = 0
    data['Diagnosis_Num'] = data['Diagnosis'].map({'M': 1, 'B': 0})

    X = data.drop(columns=['ID', 'Diagnosis', 'Diagnosis_Num'])
    y = data['Diagnosis_Num']

    return data, X, y



# LOAD DATA TELESCOPE
def load_telescope_data(path: Path = TELESCOPE_DATA_PATH):
    """
    Charge le dataset MAGIC Gamma Telescope
    """
    data = pd.read_csv(
        path, 
        names=TELESCOPE_FEATURES, 
        header=0,  
        sep=",",
        quotechar=' ',   # Dit à pandas que les " " entourent les données
        skipinitialspace=True, engine="python"
    )

    #Enlever un guillmet qui traine au debut 
    data['fLength'] = (
        data['fLength']
        .str.replace('"', '', regex=False)
        .astype(float)
    )

    #Enlever un guillmet qui traine à la fin 
    data['class'] = (
        data['class']
        .str.replace('"', '', regex=False)
        .astype(str)
    )
    
    #Encodage du label
    data['class'] = data['class'].map({'g': 1, 'h': 0})

    # Séparation features / labels
    X = data.drop(columns=['class'], axis=1)
    y = data['class']

    return data, X, y




# SPLIT TRAIN / TEST
def split_data(X, y, test_size=0.2, random_state=10):
    """
    Split les données en train et test
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )


# ANALYSE DESCRIPTIVE
def label_distribution(y):
    """
    Retourne la distribution des labels en pourcentage
    """
    return y.value_counts(normalize=True) * 100


def descriptive_stats(X):
    """
    Retourne les statistiques descriptives du dataset
    """
    return X.describe()