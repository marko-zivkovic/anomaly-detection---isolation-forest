import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import median_abs_deviation
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.neighbors import LocalOutlierFactor

warnings.filterwarnings('ignore')
plt.rcParams["figure.figsize"] = (9,6)
print("Hello main_1")
csv_fajl = 'dataset\AWS_cloudwatch\ec2_cpu_utilization_24ae8d.csv'
print(csv_fajl.split("\\")[2])
print("Pozicije Anomalija;")
#radimo na fajlu ec2_cpu_utilization_24ae8d.csv koji ima dve anomalije
#poseduje dve kolone za datum/vreme i za vrednost snage CPUa u porcentima
df = pd.read_csv(csv_fajl)
anomalies_timestamp = ["2014-02-26 22:05:00","2014-02-27 17:15:00"] #dve anomalije
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['is_anomaly'] = 1
for each in anomalies_timestamp:
        df.loc[df['timestamp'] == each, 'is_anomaly'] = -1
        row_numbers = df.index[df['timestamp'] == each].tolist()
        print(row_numbers)

def prgled_podataka():

    print(df.head())
    anomaly_df = df.loc[df['is_anomaly'] == -1]
    inlier_df = df.loc[df['is_anomaly'] == 1]
    fig, ax = plt.subplots()
    ax.scatter(inlier_df.index, inlier_df['value'], color='blue', s=3, label='Inlier')
    ax.scatter(anomaly_df.index, anomaly_df['value'], color='red', label='Anomaly')
    ax.set_xlabel('Time')
    ax.set_ylabel('CPU usage')
    ax.legend(loc=2)
    plt.grid(False)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.3)
    plt.show()

    df2 = pd.read_csv("dataset\output_data.csv")
    print(df2.head())
    fig, ax = plt.subplots()
    ax.scatter(df2['id'],df2['value'], color='blue', s=3, label='Inlier')
    ax.set_xlabel('Time')
    ax.set_ylabel('CPU usage')
    ax.legend(loc=2)
    plt.grid(False)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.3)
    plt.show()
    return

def MAD_algoritam():

    sns.kdeplot(df['value'])
    plt.grid(False)
    plt.axvline(0.134, 0, 1, c='black', ls='--')
    plt.tight_layout()
    plt.show()

    mad = median_abs_deviation(df['value'])
    median = np.median(df['value'])
    print("\n" + "median:")
    print(median)
    print("mad:")
    print(mad)
    print("\n")

    def compute_robust_z_score(x):
        return .6745*(x-median)/mad
    
    df1 = df
    df1['z-score'] = df1['value'].apply(compute_robust_z_score)
    print(df1.head())

    df1['baseline'] = 1
    df1.loc[df1['z-score'] >= 3.5, 'baseline'] = -1
    df1.loc[df1['z-score'] <=-3.5, 'baseline'] = -1
    #evaluacija
    cm = confusion_matrix(df1['is_anomaly'], df1['baseline'], labels=[1, -1])
    disp_cm = ConfusionMatrixDisplay(cm, display_labels=[1, -1])
    disp_cm.plot()
    plt.grid(False)
    plt.tight_layout()
    plt.show()
    
    return

def Isolation_forest():

    #imamo 4000+ tacaka
    train = df[:3550]
    test = df[3550:]
    contamination = 1/len(train)
    iso_forest = IsolationForest(contamination=contamination, random_state=42)
    X_train = train['value'].values.reshape(-1,1)
    iso_forest.fit(X_train)
    preds_iso_forest = iso_forest.predict(test['value'].values.reshape(-1,1))
    print("\n" + "Predikcija koji podaci su mozda anomalije")
    print(preds_iso_forest)
    #evaluacija
    cm = confusion_matrix(test['is_anomaly'], preds_iso_forest, labels=[1, -1])
    disp_cm = ConfusionMatrixDisplay(cm, display_labels=[1, -1])
    disp_cm.plot()
    plt.grid(False)
    plt.tight_layout()
    plt.show()

    return

def LocalOutlierFactor_LOF():

    train = df[:3550]
    test = df[3550:]
    contamination = 1/len(train)
    X_train = train['value'].values.reshape(-1,1)
    lof = LocalOutlierFactor(contamination=contamination, novelty=True)
    lof.fit(X_train)
    LocalOutlierFactor(contamination=0.00028169014084507044, novelty=True)
    preds_lof = lof.predict(test['value'].values.reshape(-1,1))
    #evaluacija
    cm = confusion_matrix(test['is_anomaly'], preds_lof, labels=[1, -1])
    disp_cm = ConfusionMatrixDisplay(cm, display_labels=[1, -1])
    disp_cm.plot()
    plt.grid(False)
    plt.tight_layout()
    plt.show()

    return

while 1:
    upit = input("Unesite text (prikaz | mad | iforest | lof | exit): ")
    if upit == 'exit':
        break  
    elif upit == 'prikaz':
            prgled_podataka()
    elif upit == 'mad':
            MAD_algoritam()
    elif upit == 'lof':
            LocalOutlierFactor_LOF()
    elif upit == 'iforest':
            Isolation_forest()
    else:
        print("\n"+"Pogresan unos - probajte ponovo" + "\n")