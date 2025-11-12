import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from networkx.algorithms.community import greedy_modularity_communities


print("=" * 60)
print("WEB GRAPH ANALYSIS AND VISUALIZATION PROJECT")
print("=" * 60)


print("\n[1] Generating Web Graph Dataset...")

num_nodes = 500
G = nx.barabasi_albert_graph(num_nodes, 4, seed=42)
print(f"Graph created: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

pos = nx.spring_layout(G, seed=42)


print("\n[2] Graph Construction...")

plt.figure(figsize=(8, 6))
nx.draw(G, pos, node_size=30, node_color='skyblue', edge_color='gray', alpha=0.6, with_labels=False)
plt.title("Figure 2 – Example Graph Construction from Link Data")
plt.tight_layout(pad=1.0)
plt.savefig("figure2_graph_construction.png", dpi=300)
plt.close()
print("✓ Figure 2 saved: figure2_graph_construction.png")


print("\n[3] Calculating Network Metrics...")

degrees = [deg for _, deg in G.degree()]
avg_degree = np.mean(degrees)


betweenness = nx.betweenness_centrality(G)
clustering = nx.clustering(G)
avg_clustering = np.mean(list(clustering.values()))
degree_dict = dict(G.degree()) 

print(f"    Average node degree: {avg_degree:.2f}")
print(f"    Average clustering coefficient: {avg_clustering:.4f}")


plt.figure(figsize=(6, 4))
plt.hist(degrees, bins=20, edgecolor='black', alpha=0.7)
plt.title("Figure 3 – Distribution of Node Degrees")
plt.xlabel("Degree")
plt.ylabel("Frequency")
plt.tight_layout(pad=1.0)
plt.savefig("figure3_degree_distribution.png", dpi=300)
plt.close()
print("✓ Figure 3 saved: figure3_degree_distribution.png")

plt.figure(figsize=(6, 4))
max_degree = max(degrees)
bins = np.arange(0, max_degree + 2) - 0.5
plt.hist(degrees, bins=bins, log=True, edgecolor='black', alpha=0.7)
plt.title("Figure 7 – Degree Distribution Histogram (Log Scale)")
plt.xlabel("Degree")
plt.ylabel("Count (log)")
plt.tight_layout(pad=1.0)
plt.savefig("figure7_degree_histogram.png", dpi=300)
plt.close()
print("✓ Figure 7 saved: figure7_degree_histogram.png")

print("\n[4] Detecting Communities...")

communities = list(greedy_modularity_communities(G))
print(f"    Detected {len(communities)} communities")


node_colors = np.zeros(G.number_of_nodes())
community_map = {}
for i, comm in enumerate(communities):
    for node in comm:
        node_colors[node] = i
        community_map[node] = i

plt.figure(figsize=(8, 6))

nx.draw(G, pos, node_color=node_colors, cmap='tab10', node_size=40, edge_color='gray', with_labels=False)
plt.title("Figure 4 – Community Structure of the Web Graph")
plt.tight_layout(pad=1.0)
plt.savefig("figure4_community_structure.png", dpi=300)
plt.close()
print("✓ Figure 4 saved: figure4_community_structure.png")

plt.figure(figsize=(8, 6))
nx.draw(G, pos, node_size=30, node_color='mediumseagreen', edge_color='gray', alpha=0.6, with_labels=False)
plt.title("Figure 5 – Visualization of the Web Graph with Force-Directed Layout")
plt.tight_layout(pad=1.0)
plt.savefig("figure5_force_directed_layout.png", dpi=300)
plt.close()
print("✓ Figure 5 saved: figure5_force_directed_layout.png")

print("\n[6] Highlighting Key Nodes...")

top_nodes = sorted(betweenness, key=betweenness.get, reverse=True)[:5]

plt.figure(figsize=(8, 6))

nx.draw(G, pos, node_color='lightgray', edge_color='gray', alpha=0.5, with_labels=False)

nx.draw_networkx_nodes(G, pos, nodelist=top_nodes, node_color='red', node_size=150, label="Top 5 Hubs")
plt.legend(loc='lower left')
plt.title("Figure 6 – Highlighted Key Nodes in the Web Graph (by Betweenness Centrality)")
plt.axis("off")
plt.tight_layout(pad=1.0)
plt.savefig("figure6_highlighted_nodes.png", dpi=300)
plt.close()
print("✓ Figure 6 saved: figure6_highlighted_nodes.png")

print("\n[7] Generating Centrality Table (Figure 8)...")

centrality_data = pd.Series(betweenness).sort_values(ascending=False).head(5)
df = pd.DataFrame({
    'Node ID': centrality_data.index.tolist(),
    'Centrality Score': [f"{s:.6f}" for s in centrality_data.values]
})

fig, ax = plt.subplots(figsize=(4, 2)) 
ax.axis('off') 


table = ax.table(
    cellText=df.values,
    colLabels=df.columns,
    loc='center',
    cellLoc='center'
)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.2)
plt.title("Figure 8 – Table of Top Nodes by Betweenness Centrality Score", y=0.95)
plt.tight_layout(pad=1.0)
plt.savefig("figure8_centrality_table.png", dpi=300)
plt.close()
print("✓ Figure 8 saved: figure8_centrality_table.png")

plt.figure(figsize=(11, 5))


plt.subplot(1, 2, 1)
nx.draw(G, pos, node_size=25, node_color='cornflowerblue', with_labels=False)
plt.title("Spring Layout (Force-Directed)")


plt.subplot(1, 2, 2)
nx.draw_circular(G, node_size=25, node_color='lightcoral', with_labels=False)
plt.title("Circular Layout")

plt.suptitle("Figure 9 – Comparison of Visualization Layouts", fontsize=13)
plt.tight_layout(pad=1.0)
plt.savefig("figure9_layout_comparison.png", dpi=300)
plt.close()
print("✓ Figure 9 saved: figure9_layout_comparison.png")

print("\n[9] Exporting Graph Data to CSV for Gephi...")

node_data = []
for node in G.nodes():
    node_data.append({
        'Id': node,
        'Label': f'Node_{node}',
        'Degree': degree_dict.get(node, 0),
        'BetweennessCentrality': betweenness.get(node, 0),
        'ClusteringCoefficient': clustering.get(node, 0),
        'CommunityID': community_map.get(node, -1)
    })
df_nodes = pd.DataFrame(node_data)
df_nodes.to_csv('nodes.csv', index=False)
print("✓ Exported Nodes: nodes.csv")


df_edges = pd.DataFrame(G.edges(), columns=['Source', 'Target'])
df_edges['Type'] = 'Undirected' 
df_edges.to_csv('edges.csv', index=False)
print("✓ Exported Edges: edges.csv")



print("\n" + "=" * 60)
print(" SUMMARY STATISTICS")
print("=" * 60)
print(f"Total Nodes: {G.number_of_nodes()}")
print(f"Total Edges: {G.number_of_edges()}")
print(f"Average Degree: {avg_degree:.2f}")
print(f"Average Clustering Coefficient: {avg_clustering:.4f}")
print(f"Number of Communities Detected: {len(communities)}")
print("=" * 60)
print("\n All operations and exports complete!")