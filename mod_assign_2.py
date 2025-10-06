import pandas as pd
import numpy as np
import networkx as nx
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import euclidean_distances
import os

#CSV path
csv_path = os.path.join(os.path.dirname(__file__), "menu.csv")
df = pd.read_csv(csv_path)

features = ["Calories", "Total Fat", "Sodium", 'Protein']
data = df[features].copy()

scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)
df_scaled = pd.DataFrame(data_scaled, columns=features, index=df['Item'])

dist_matrix = euclidean_distances(df_scaled.values)

G = nx.Graph()
items = df['Item'].tolist()
G.add_nodes_from(items)

DISTANCE_THRESHOLD = 0.05
edges = []
for i in range(len(items)):
    for j in range(i + 1, len(items)):
        if dist_matrix[i, j] < DISTANCE_THRESHOLD:
            similarity = 1 - dist_matrix[i, j]
            edges.append((items[i], items[j], {'weight': similarity}))

G.add_edges_from(edges)

# Compute degree centrality on the similarity graph
degree_centrality = nx.degree_centrality(G)
df_centrality = pd.DataFrame(list(degree_centrality.items()), columns=['Item', 'Degree Centrality']).sort_values(by='Degree Centrality', ascending=False)

df_results = df_centrality.merge(
    df[['Item', 'Category', 'Calories', 'Total Fat', 'Sodium', 'Protein']],
    on='Item',
    how='left'
).drop_duplicates(subset=['Item'])

print("--- Top 10 Menu Items by Nutritional Degree Centrality")
print(df_results.head(10).to_markdown(index=False, numalign='left', stralign='left'))
