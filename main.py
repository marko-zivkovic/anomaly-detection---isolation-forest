import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
warnings.filterwarnings('ignore')
plt.rcParams["figure.figsize"] = (9,6)
print("Hello main_1")

#odabir dataseta za treniranje
csv_fajl = 'dataset\AWS_cloudwatch\ec2_cpu_utilization_24ae8d.csv'
print("dataset - " + csv_fajl.split("\\")[2])

#radimo na fajlu ec2_cpu_utilization_24ae8d.csv koji ima dve anomalije
#poseduje dve kolone za datum/vreme i za vrednost snage CPUa u porcentima
df = pd.read_csv(csv_fajl) #------glavni dokument
anomalies_timestamp = ["2014-02-26 22:05:00",
                       "2014-02-27 17:15:00",
                       "2014-02-14 17:25:00",
                       "2014-02-15 08:20:00",
                       "2014-02-16 20:25:00",
                       "2014-02-20 04:10:00",
                       "2014-02-22 11:30:00",
                       "2014-02-23 02:50:00",
                       "2014-02-26 05:30:00",
                       "2014-02-27 15:00:00",
                       "2014-02-28 11:40:00",
                       "2014-02-16 14:35:00",
                       "2014-02-14 22:15:00",
                       "2014-02-17 05:45:00",
                       "2014-02-22 06:20:00",
                       "2014-02-26 17:20:00"] #anomalije
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['is_anomaly'] = 1
#ovde dodajemo novu kolonu za indikator anomalija (1 ili -1)
print("Anomalije:")
broj = 0
for each in anomalies_timestamp:
        df.loc[df['timestamp'] == each, 'is_anomaly'] = -1
        row_numbers = df.index[df['timestamp'] == each].tolist()
        broj += 1
        #print(row_numbers)
print("broj anomalija = " + str(broj))
#//////////////////////////////////////////////////////////////////////////////
def prgled_podataka():
    #prikaz dataseta za treniranje modela
    print(df.head())
    anomaly_df = df.loc[df['is_anomaly'] == -1]
    inlier_df = df.loc[df['is_anomaly'] == 1]
    fig, ax = plt.subplots()
    ax.scatter(inlier_df.index, inlier_df['value'], color='blue', s=3, label='Inlier')
    ax.scatter(anomaly_df.index, anomaly_df['value'], color='red', label='Anomaly')
    ax.set_xlabel('Train x')
    ax.set_ylabel('Train y')
    ax.legend(loc=2)
    plt.grid(False)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.3)
    plt.show()
    #prikaz dataseta za testiranje modela
    df2 = pd.read_csv("dataset\output_data.csv")
    print(df2.head())
    fig, ax = plt.subplots()
    ax.scatter(df2['id'],df2['value'], color='blue', s=3, label='Inlier')
    ax.set_xlabel('Test x')
    ax.set_ylabel('Test y')
    ax.legend(loc=2)
    plt.grid(False)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.3)
    plt.show()
    return
#//////////////////////////////////////////////////////////////////////////////
def LocalOutlierFactor_LOF():

    train = df[:3600]
    test = df[3600:]
    contamination = 10/len(train)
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

    joblib.dump(lof, "lof_model.pkl")
    print("Model uspešno sačuvan!")

    return
#//////////////////////////////////////////////////////////////////////////////
def Isolation_forest():

    #imamo 4000+ tacaka
    train = df[:3550]
    test = df[3550:]
    contamination = 10/4000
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

    joblib.dump(iso_forest, "lof_model.pkl")
    print("Model uspešno sačuvan!")

    return
#//////////////////////////////////////////////////////////////////////////////
def UseModel():
    # učitavanje modela
    lof_loaded = joblib.load("lof_model.pkl")
    # učitavanje novog CSV fajla
    new_df = pd.read_csv("dataset\output_data.csv")
    #new_df = pd.read_csv("dataset\AWS_cloudwatch\ec2_cpu_utilization_24ae8d.csv")
    # priprema podataka za predikciju
    X_new = new_df['value'].values.reshape(-1,1)
    preds_new = lof_loaded.predict(X_new)
    new_df['is_anomaly'] = preds_new
    anomalies = new_df[new_df['is_anomaly'] == -1]
    print(anomalies)
    # broj anomalija u novom skupu podataka
    num_anomalies = (new_df['is_anomaly'] == -1).sum()
    print(f"Broj detektovanih anomalija: {num_anomalies}")
    plt.figure(figsize=(12,5))
    plt.plot(new_df['value'], label="Data")
    plt.scatter(anomalies.index, anomalies['value'], marker='o', color='red', label="Anomalije")
    plt.legend()
    plt.show()
    return

def UseModel_2():
    # učitavanje modela
    lof_loaded = joblib.load("model_test.pkl")
    new_df = pd.read_csv("dataset\output_data.csv")
    diffs = np.diff(new_df['value'].values)
    diffs_scaled = (diffs - diffs.min()) / (diffs.max() - diffs.min())

    x_train = diffs_scaled.reshape(-1,1)
    preds = lof_loaded.predict(x_train)
    new_df['is_anomaly'] = np.append([0], preds) 
    anomalies = new_df[new_df['is_anomaly'] == -1]
    print(anomalies)
    # broj anomalija u novom skupu podataka

    num_anomalies = (new_df['is_anomaly'] == -1).sum()
    print(f"Broj detektovanih anomalija: {num_anomalies}")
    plt.figure(figsize=(12,5))
    plt.plot(new_df['value'], label="Data")
    plt.scatter(anomalies.index, anomalies['value'], marker='o', color='red', label="Anomalije")
    plt.legend()
    plt.show()
    return
#//////////////////////////////////////////////////////////////////////////////
def SkaliranjeProba():

    df2 = pd.read_csv(csv_fajl)
    diffs = np.diff(df2['value'].values)
    diffs_scaled = (diffs - diffs.min()) / (diffs.max() - diffs.min())

    iso = IsolationForest(contamination=20/len(diffs), random_state=42)
    x_train = diffs_scaled.reshape(-1,1)
    iso.fit(x_train)
    preds = iso.predict(diffs_scaled.reshape(-1,1))
    df2['is_anomaly'] = np.append([0], preds)  # prvi element nema razliku

    #preds_iso_forest = iso_forest.predict(test['value'].values.reshape(-1,1))
    print("\n" + "Predikcija koji podaci su mozda anomalije")
    print(preds)
    #evaluacija
    y_true = df2['is_anomaly'].values[1:]  # jer diffs pocinje od drugog elementa
    y_pred = preds  # ima isti broj, 4031
    cm = confusion_matrix(y_true, y_pred, labels=[1, -1])
    #cm = confusion_matrix(df2['is_anomaly'], preds, labels=[1, -1])
    disp_cm = ConfusionMatrixDisplay(cm, display_labels=[1, -1])
    disp_cm.plot()
    plt.grid(False)
    plt.tight_layout()
    plt.show()

    new_df = df2
    new_df['is_anomaly'].values[1:] = preds
    anomalies = new_df[new_df['is_anomaly'] == -1]
    print(anomalies)
    # broj anomalija u novom skupu podataka
    num_anomalies = (new_df['is_anomaly'] == -1).sum()
    print(f"Broj detektovanih anomalija: {num_anomalies}")
    plt.figure(figsize=(12,5))
    plt.plot(new_df['value'], label="Data")
    plt.scatter(anomalies.index, anomalies['value'], marker='o', color='red', label="Anomalije")
    plt.legend()
    plt.show()

    joblib.dump(iso, "model_test.pkl")
    print("Model uspešno sačuvan!")

    return
#//////////////////////////////////////////////////////////////////////////////
while 1:
    upit = input("\n"+"Unesite text (prikaz | model | test | exit): ")
    if upit == 'exit':
        break  
    elif upit == 'prikaz':
            prgled_podataka()
    elif upit == 'model':
            #LocalOutlierFactor_LOF()
            #Isolation_forest()
            SkaliranjeProba()
    elif upit == 'test':
            UseModel_2()
    else:
        print("\n"+"Pogresan unos - probajte ponovo" + "\n")