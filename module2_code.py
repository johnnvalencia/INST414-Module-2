import kagglehub
import pandas as pd
import os
import networkx as nx

# Download latest version
path = kagglehub.dataset_download("sherinclaudia/sarcastic-comments-on-reddit")

csv_path = os.path.join(path, "train-balanced-sarcasm.csv")

df = pd.read_csv(csv_path, usecols=["author", "comment", "parent_comment"])

print("rows, Cols:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head(3))

df2 = df.dropna(subset=["author", "comment", "parent_comment"]).copy()
comment_author = df2.drop_duplicates(subset=["comment"]).set_index("comment")["author"]

df2["parent_author"] = df2["parent_comment"].map(comment_author)

edges_df = df2.dropna(subset=["parent_author"]).copy()
edges_df = edges_df[edges_df["author"] != edges_df["parent_author"]]
edges_df = edges_df[["author", "parent_author"]].drop_duplicates()
edges_df.columns = ["source_user", "target_user"]

print("Edges:", edges_df.shape)
print(edges_df.head(5))

edges_df.to_csv("reddit_edges.csv", index = False)
print("saved edge list to reddit_edges.csv")

G = nx.from_pandas_edgelist(
    edges_df,
    source="source_user",
    target="target_user",
    create_using=nx.DiGraph()
)

print("nodes:", G.number_of_nodes())
print("edges:", G.number_of_edges())

in_deg = dict(G.in_degree())
bet = nx.betweenness_centrality(G, k=min(300, G.number_of_nodes()), seed=42)
pr = nx.pagerank(G)

top_pr = sorted(pr.items(), key = lambda x: x[1], reverse=True)[:10]

summary = pd.DataFrame({
    "user":[u for u, _ in top_pr],
    "in_degree": [in_deg.get(u, 0) for u, _ in top_pr],
    "betweenness": [bet.get(u, 0) for u, _ in top_pr],
    "pagerank": [pr.get(u, 0) for u, _ in top_pr],
})

print(summary)
summary.to_csv("top_important_users.csv", index=False)
print("saved top users to top_important_users.csv")