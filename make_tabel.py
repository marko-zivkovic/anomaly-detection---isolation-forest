import csv
import re

# Učitaj fajl
with open("dataset\data.txt", "r") as f:
    lines = f.readlines()

# Lista za čuvanje (id, value) parova
data = []

# Prolazak kroz svaku liniju
for line in lines:
    # Ignoriši prazne linije
    if line.strip():
        # Izvuci id i vrednost pomoću regularnog izraza
        match = re.match(r"(\d+)\)\s+([\d\.]+)", line.strip())
        if match:
            idx = int(match.group(1))
            value = float(match.group(2))
            data.append((idx, value))

# Snimi u CSV fajl
with open("dataset\output_data.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "value"])  # zaglavlje
    writer.writerows(data)

print("CSV fajl je uspešno kreiran: output.csv")
