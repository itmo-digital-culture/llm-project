"""Сообщества графа и их сводки. Требование FR-3."""

import json
from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбить ненаправленную проекцию алгоритмом Лувена с фиксированным seed."""
    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph.nodes))
    for a, b, attrs in sorted(graph.edges(data=True)):
        previous = undirected.get_edge_data(a, b, {}).get("weight", 0)
        undirected.add_edge(a, b, weight=previous + attrs.get("weight", 1))
    if not undirected:
        return []
    if undirected.size(weight="weight") == 0:
        groups = [{node} for node in undirected]
    else:
        groups = nx.community.louvain_communities(undirected, weight="weight", seed=7)
    ordered = sorted(sorted(group) for group in groups)
    return [Community(index, nodes) for index, nodes in enumerate(ordered)]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Один вызов модели, готовые числовые агрегаты и максимум 150 слов."""
    subgraph = graph.subgraph(community.nodes)
    failures: Counter[str] = Counter()
    line_failures: Counter[str] = Counter()
    facts = []
    for a, b, attrs in sorted(subgraph.edges(data=True)):
        weight = attrs.get("weight", 1)
        facts.append(f"{a} -{attrs['type']}-> {b}; вес {weight}")
        if attrs["type"] == "FAILED":
            failures[b] += weight
            for _, line, edge in graph.out_edges(a, data=True):
                if edge["type"] == "BELONGS_TO":
                    line_failures[f"{line} / {b}"] += weight
    stats = {
        "nodes": subgraph.number_of_nodes(), "edges": subgraph.number_of_edges(),
        "failures_by_component": dict(failures), "failures_by_line_and_component": dict(line_failures),
    }
    response = llm.chat([
        {"role": "system", "content": (
            "Составь сводку сообщества графа знаний, максимум 150 слов. "
            "Сохрани модели, линейки, узлы, цепочки замен и частоты отказов. "
            "Числа уже подсчитаны кодом: не пересчитывай и не выдумывай их. "
            "Вес FAILED означает число подтверждающих чанков, не обязательно число уникальных поломок."
        )},
        {"role": "user", "content": (
            "Узлы:\n" + "\n".join(sorted(subgraph.nodes)) + "\nФакты:\n" + "\n".join(facts)
            + "\nПодсчитанная статистика:\n" + json.dumps(stats, ensure_ascii=False)
        )},
    ])
    return " ".join(response.content.split()[:150])

