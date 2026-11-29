"""Инструменты агента и проверка аргументов до обращения к ERP. FR-6."""

import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
_PART = {"type": "string", "pattern": r"^P-\d{4}[A-Z]?$"}
_MODEL = {"type": "string", "pattern": r"^(AR|BZ|GS)-\d{3}$"}
_WAREHOUSE = {"type": "string", "enum": WAREHOUSES}


def _schema(name: str, description: str, properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name, "description": description,
            "parameters": {
                "type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS: list[dict] = [
    _schema(
        "search_knowledge", "Найти факты о модели, ошибке, детали и её актуальной замене в документах.",
        {"question": {"type": "string", "minLength": 1}},
    ),
    _schema(
        "summarize_topic", "Ответить на обзорный вопрос по сводкам сообществ графа знаний.",
        {"question": {"type": "string", "minLength": 1}},
    ),
    _schema(
        "check_stock", "Узнать фактический остаток детали на складе и признак discontinued.",
        {"part_id": _PART, "warehouse": _WAREHOUSE},
    ),
    _schema("get_price", "Узнать цену детали в рублях и признак discontinued.", {"part_id": _PART}),
    _schema(
        "create_service_order", "Создать заказ детали после явного подтверждения человека.",
        {"part_id": _PART, "warehouse": _WAREHOUSE, "qty": {"type": "integer", "minimum": 1}, "model": _MODEL},
    ),
]


def validate_arguments(name: str, arguments: object) -> str | None:
    """Проверка используется и обёртками, и агентом перед подтверждением заказа."""
    schemas = {item["function"]["name"]: item["function"]["parameters"] for item in TOOL_SCHEMAS}
    if name not in schemas:
        return f"Неизвестный инструмент: {name}"
    if not isinstance(arguments, dict):
        return "Аргументы должны быть JSON-объектом."
    schema = schemas[name]
    properties = schema["properties"]
    if set(arguments) != set(properties):
        return "Нужны только следующие аргументы: " + ", ".join(properties)
    for key, spec in properties.items():
        value = arguments[key]
        if spec["type"] == "integer":
            if type(value) is not int or value < spec.get("minimum", 0):
                return f"{key}: требуется положительное целое число."
        else:
            if not isinstance(value, str) or not value.strip():
                return f"{key}: требуется непустая строка."
            if "pattern" in spec and re.fullmatch(spec["pattern"], value) is None:
                return f"{key}: неверный формат кода."
            if "enum" in spec and value not in spec["enum"]:
                return f"{key}: допустимы " + ", ".join(spec["enum"])
    return None


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Пять функций; ошибки входа и отклонения ERP возвращаются как error."""

    def knowledge(question: str) -> dict:
        result = local_search(question, kb, llm)
        return {"answer": result.text, "facts": result.facts, "sources": result.sources, "refused": result.refused}

    def topic(question: str) -> dict:
        result = global_search(question, kb, llm)
        return {"answer": result.text, "sources": result.sources, "refused": result.refused}

    implementations = {
        "search_knowledge": knowledge,
        "summarize_topic": topic,
        "check_stock": erp.get_stock,
        "get_price": erp.get_price,
        "create_service_order": erp.create_order,
    }

    def wrap(name: str, function: Callable[..., dict]) -> Callable[..., dict]:
        def invoke(**arguments) -> dict:
            error = validate_arguments(name, arguments)
            if error:
                return {"error": error}
            try:
                return function(**arguments)
            except ErpNotFound as exc:
                return {"error": f"Данных в ERP нет: {exc}", "error_type": "not_found"}
            except ErpRejected as exc:
                return {"error": f"ERP отклонила запрос: {exc}", "error_type": "rejected"}
            # ErpUnavailable is intentionally handled by run_agent.
        return invoke

    return {name: wrap(name, function) for name, function in implementations.items()}

