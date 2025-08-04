import os
import requests
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


class PersianWikidataDataset(Dataset):
    """Dataset that queries Persian Wikidata on-the-fly using the public API."""

    def __init__(self, questions=None, cache_dir="dataset/persian_wikidata"):
        super().__init__()
        if questions is None:
            default_path = os.path.join(cache_dir, "questions.txt")
            if os.path.exists(default_path):
                with open(default_path, "r") as f:
                    questions = [line.strip() for line in f if line.strip()]
            else:
                questions = []
        self.questions = questions
        self.prompt = "Please answer the given question."
        self.graph_type = "Persian Wikidata"
        self.cache_dir = cache_dir

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, index):
        question = self.questions[index]
        graph, desc = self._retrieve_graph(question)
        return {
            "id": index,
            "question": f"Question: {question}\nAnswer: ",
            "label": "",
            "graph": graph,
            "desc": desc,
        }

    def _retrieve_graph(self, query_text, limit=20):
        """Fetch a small subgraph from Persian Wikidata around the top entity for the query."""
        search_url = "https://www.wikidata.org/w/api.php"
        params = {
            "action": "wbsearchentities",
            "language": "fa",
            "format": "json",
            "search": query_text,
        }
        resp = requests.get(search_url, params=params, timeout=30)
        resp.raise_for_status()
        results = resp.json().get("search", [])
        if not results:
            data = Data(x=torch.zeros((1, 1)), edge_index=torch.zeros((2, 0), dtype=torch.long))
            return data, ""
        entity_id = results[0]["id"]

        sparql = f"""
        SELECT ?s ?sLabel ?p ?pLabel ?o ?oLabel WHERE {{
          VALUES ?s {{ wd:{entity_id} }}
          ?s ?p ?o .
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "fa". }}
        }} LIMIT {limit}
        """
        headers = {"Accept": "application/sparql-results+json"}
        r = requests.get(
            "https://query.wikidata.org/sparql",
            params={"query": sparql},
            headers=headers,
            timeout=30,
        )
        r.raise_for_status()
        data_json = r.json()

        nodes = {}
        labels = {}
        edges = []
        for row in data_json.get("results", {}).get("bindings", []):
            sid = row["s"]["value"].split("/")[-1]
            oid = row["o"]["value"].split("/")[-1]
            if sid not in nodes:
                nodes[sid] = len(nodes)
                labels[sid] = row.get("sLabel", {}).get("value", sid)
            if oid not in nodes:
                nodes[oid] = len(nodes)
                labels[oid] = row.get("oLabel", {}).get("value", oid)
            edges.append([nodes[sid], nodes[oid]])

        if nodes:
            x = torch.arange(len(nodes)).float().unsqueeze(-1)
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            desc = " ".join(labels[n] for n in nodes)
        else:
            x = torch.zeros((1, 1))
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            desc = ""
        graph = Data(x=x, edge_index=edge_index)
        return graph, desc
