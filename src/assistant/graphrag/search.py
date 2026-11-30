"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

from itertools import combinations, pairwise

import networkx as nx
from pydantic import BaseModel, Field, ValidationError

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

NOT_FOUND = "В базе знаний не найдено."
FACTS_LIMIT = 8000


class _PartialAnswer(BaseModel):
    answer: str = Field(strict=True)
    score: int = Field(strict=True, ge=0, le=10)


def _replacement_edges(graph: nx.DiGraph, parts: set[str]) -> set[tuple[str, str]]:
    pending_parts = list(parts)
    visited_parts = set(parts)
    replacement_edges = set()
    
    while pending_parts:
        part = pending_parts.pop()

        for _, replacement, data in graph.out_edges(part, data=True):
            if data["type"] == "REPLACED_BY":
                replacement_edges.add((part, replacement))

                if replacement not in visited_parts:
                    visited_parts.add(replacement)
                    pending_parts.append(replacement)
    
    return replacement_edges


def _document_id(chunk_id: str) -> str:
    return chunk_id.split("#", 1)[0]


def _is_refusal(text: str) -> bool:
    return text.lower().strip(' .!?«»"') in ("", NOT_FOUND.lower().rstrip("."))


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    # TODO: опорные сущности, отбор фактов, запрос к модели, источники

    graph = kb.graph

    codes = find_codes(question)
    anchors = set()

    for code in codes:
        node_type = code_type(code)
        node_id = f"{node_type}:{code}"
        anchors.add(node_id)

    if not anchors.issubset(graph):
        return Answer(NOT_FOUND, refused=True)
    for kind, name in find_names(question, kb.vocabulary):
        node = f"{kind}:{name}"
        if node in graph:
            anchors.add(node)
    if not anchors:
        return Answer(NOT_FOUND, refused=True)

    undirected = graph.to_undirected(as_view=True)
    replacements = set()
    if len(anchors) == 1:
        distances = nx.single_source_shortest_path_length(undirected, next(iter(anchors)), cutoff=2)
        edges = set(graph.subgraph(distances).edges)
    else:
        edges = set()
        for start, end in combinations(sorted(anchors), 2):
            for path in nx.all_simple_paths(undirected, start, end, cutoff=3):
                for left, right in pairwise(path):
                    if graph.has_edge(left, right):
                        edges.add((left, right))
                    if graph.has_edge(right, left):
                        edges.add((right, left))

        parts = set()
        for edge in edges:
            for node in edge:
                if graph.nodes[node]["type"] == "Part":
                    parts.add(node)
        replacements = _replacement_edges(graph, parts)

    facts = []
    lines = []
    sources = set()
    size = 0

    for source, target in sorted(replacements) + sorted(edges - replacements):
        edge = graph.edges[source, target]
        fact = f"{graph.nodes[source]['name']} -{edge['type']}-> {graph.nodes[target]['name']}"
        line = f"{len(lines) + 1}. {fact}"
        line_size = len(line) + bool(lines)

        if size + line_size > FACTS_LIMIT:
            continue

        size += line_size
        lines.append(line)
        facts.append(fact)

        for chunk_id in edge["sources"]:
            document_id = _document_id(chunk_id)
            sources.add(document_id)

    if not facts:
        return Answer(NOT_FOUND, refused=True)

    context = "\n".join(lines)
    reply = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Отвечай по-русски только по приведённым фактам. Сохраняй точные коды. "
                    "Для упомянутой в ответе заменённой детали проследи REPLACED_BY по направлению стрелок "
                    "до последней детали в цепочке и укажи её как актуальную. "
                    f"Если фактов для ответа недостаточно, напиши: «{NOT_FOUND}»"
                ),
            },
            {"role": "user", "content": f"Факты из графа:\n{context}\n\nВопрос: {question}"},
        ]
    )

    answer = reply.content.strip()
    refused = _is_refusal(answer)

    if refused:
        answer = NOT_FOUND

    return Answer(text=answer, sources=sorted(sources), facts=facts, refused=refused)

    #raise NotImplementedError("Реализуйте local_search")


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    # TODO: частичные ответы по сводкам, объединение

    partial_answers = []
    sources = set()

    for community in kb.communities:
        reply = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Ответь по-русски только по этой сводке. В поле answer запиши частичный ответ, "
                        "в поле score — целую оценку полезности от 0 до 10. Поставь 0, если данных для ответа нет."
                    ),
                },
                {"role": "user", "content": f"Сводка:\n{community.summary}\n\nВопрос: {question}"},
            ],
            json_schema=MAP_SCHEMA,
        )
        try:
            partial_answer = _PartialAnswer.model_validate_json(reply.content)
        except ValidationError:
            continue
        answer = partial_answer.answer.strip()
        
        if partial_answer.score == 0 or _is_refusal(answer):
            continue
        partial_answers.append(f"Полезность {partial_answer.score}/10. {answer}")
        
        for node in community.nodes:
            node_sources = kb.graph.nodes[node]["sources"]
            for chunk_id in node_sources:
                document_id = _document_id(chunk_id)
                sources.add(document_id)

    if not partial_answers:
        return Answer(NOT_FOUND, refused=True)

    context = "\n".join(partial_answers)
    reply = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Объедини частичные ответы в один ответ по-русски. Учитывай оценки полезности, "
                    "сохраняй исходные коды и числа. Используй только сведения из частичных ответов. "
                    f"Если данных недостаточно, напиши: «{NOT_FOUND}»"
                ),
            },
            {"role": "user", "content": f"Вопрос: {question}\n\nЧастичные ответы:\n{context}"},
        ]
    )
    answer = reply.content.strip()
    refused = _is_refusal(answer)

    if refused:
        answer = NOT_FOUND

    return Answer(text=answer, sources=sorted(sources), refused=refused)

    #raise NotImplementedError("Реализуйте global_search")
