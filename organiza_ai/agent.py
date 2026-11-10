"""Conversational task agent with a small, explicit tool set."""

import json
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable

from organiza_ai.ai_service import AIResponseError, TaskDraft, validate_task_drafts
from organiza_ai.storage import (
    DEFAULT_DB_PATH,
    create_task,
    delete_task,
    get_task,
    list_tasks,
    set_task_completed,
    update_task,
)

MAX_TOOL_ROUNDS = 4
MAX_HISTORY_MESSAGES = 12

SYSTEM_PROMPT = """\
You are Organiza.AI, a concise, friendly task-management assistant. Speak Portuguese
unless the user chooses another language. The current date is {today}.

You can talk naturally and use tools to manage this user's local task list.
Rules:
- Use tools to list, create, update, complete, or request deletion only when the user
  asks for that action. For questions about the list, call list_tasks.
- When a request is ambiguous about which task or date, ask a concise follow-up question
  instead of guessing or changing data.
- For relative dates, calculate from today's date and confirm the weekday. If uncertain,
  ask the user. Never invent a deadline.
- When creating or editing tasks, preserve details the user did not ask to change.
- A delete request only opens a confirmation prompt; a task is not deleted until the
  user confirms it in the interface.
- After a tool succeeds, tell the user what changed. Do not claim an action succeeded
  unless its tool result confirms success.
- Keep replies short and useful. Do not expose hidden reasoning.
"""

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_tasks",
            "description": "Lista as tarefas do usuário por status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["open", "completed", "all"],
                        "description": "Qual estado de tarefas listar.",
                    }
                },
                "required": ["status"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_task",
            "description": "Cria uma tarefa quando o usuário pedir para adicioná-la.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "details": {"type": "string"},
                    "due_date": {
                        "type": ["string", "null"],
                        "description": "Data no formato YYYY-MM-DD ou null.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                    },
                },
                "required": ["title", "details", "due_date", "priority"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_task",
            "description": (
                "Atualiza campos de uma tarefa existente. Use list_tasks primeiro "
                "quando o usuário identificar a tarefa pelo nome."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "title": {"type": "string"},
                    "details": {"type": "string"},
                    "due_date": {
                        "type": ["string", "null"],
                        "description": "Data no formato YYYY-MM-DD; null remove o prazo.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                    },
                },
                "required": ["task_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_task_completed",
            "description": "Marca uma tarefa como concluída ou reabre a tarefa.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "completed": {"type": "boolean"},
                },
                "required": ["task_id", "completed"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_delete_task",
            "description": (
                "Solicita exclusão de tarefa. A interface sempre pedirá confirmação "
                "humana antes de apagar."
            ),
            "parameters": {
                "type": "object",
                "properties": {"task_id": {"type": "integer"}},
                "required": ["task_id"],
                "additionalProperties": False,
            },
        },
    },
]


@dataclass(frozen=True)
class ToolExecution:
    result: dict[str, Any]
    activity: str
    pending_delete: dict[str, Any] | None = None


@dataclass(frozen=True)
class AgentTurn:
    answer: str
    activities: tuple[str, ...]
    pending_delete: dict[str, Any] | None = None


def _validate_task_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("O ID da tarefa precisa ser um inteiro positivo.")
    return value


def execute_tool(
    name: str, arguments: dict[str, Any], db_path=DEFAULT_DB_PATH
) -> ToolExecution:
    """Run one allowlisted task operation and return a user-safe result."""
    if not isinstance(arguments, dict):
        return ToolExecution(
            {"ok": False, "message": "Os argumentos da ferramenta devem ser um objeto."},
            "Argumentos inválidos",
        )

    try:
        if name == "list_tasks":
            if set(arguments) != {"status"}:
                raise ValueError("Informe status como open, completed ou all.")
            status = arguments["status"]
            if status not in {"open", "completed", "all"}:
                raise ValueError("Status inválido.")
            tasks = list_tasks(db_path)
            if status == "open":
                tasks = [task for task in tasks if not task["completed"]]
            elif status == "completed":
                tasks = [task for task in tasks if task["completed"]]
            clean_tasks = [
                {
                    "id": task["id"],
                    "title": task["title"],
                    "details": task["details"],
                    "due_date": task["due_date"],
                    "priority": task["priority"],
                    "completed": bool(task["completed"]),
                }
                for task in tasks
            ]
            return ToolExecution(
                {"ok": True, "tasks": clean_tasks},
                f"Consultou tarefas ({len(clean_tasks)} encontradas)",
            )

        if name == "create_task":
            drafts = validate_task_drafts({"tasks": [arguments]})
            task_id = create_task(drafts[0], db_path)
            return ToolExecution(
                {"ok": True, "task_id": task_id, "task": drafts[0].to_dict()},
                f"Criou a tarefa “{drafts[0].title}”",
            )

        if name == "update_task":
            task_id = _validate_task_id(arguments.get("task_id"))
            allowed = {"task_id", "title", "details", "due_date", "priority"}
            if set(arguments) - allowed:
                raise ValueError("A atualização contém campos desconhecidos.")
            changes = set(arguments) - {"task_id"}
            if not changes:
                raise ValueError("Informe ao menos um campo para atualizar.")

            current = get_task(task_id, db_path)
            merged = {
                "title": current["title"],
                "details": current["details"],
                "due_date": current["due_date"],
                "priority": current["priority"],
            }
            merged.update({key: arguments[key] for key in changes})
            drafts = validate_task_drafts({"tasks": [merged]})
            update_task(task_id, drafts[0], db_path)
            return ToolExecution(
                {"ok": True, "task_id": task_id, "task": drafts[0].to_dict()},
                f"Atualizou a tarefa “{drafts[0].title}”",
            )

        if name == "set_task_completed":
            if set(arguments) != {"task_id", "completed"}:
                raise ValueError("Informe task_id e completed.")
            task_id = _validate_task_id(arguments["task_id"])
            completed = arguments["completed"]
            if not isinstance(completed, bool):
                raise ValueError("completed precisa ser verdadeiro ou falso.")
            task = get_task(task_id, db_path)
            set_task_completed(task_id, completed, db_path)
            action = "Concluiu" if completed else "Reabriu"
            return ToolExecution(
                {"ok": True, "task_id": task_id, "completed": completed},
                f"{action} a tarefa “{task['title']}”",
            )

        if name == "request_delete_task":
            if set(arguments) != {"task_id"}:
                raise ValueError("Informe somente task_id.")
            task_id = _validate_task_id(arguments["task_id"])
            task = get_task(task_id, db_path)
            pending = {
                "task_id": task_id,
                "title": task["title"],
            }
            return ToolExecution(
                {
                    "ok": True,
                    "confirmation_required": True,
                    "task_id": task_id,
                    "title": task["title"],
                },
                f"Pediu confirmação para excluir “{task['title']}”",
                pending_delete=pending,
            )

        return ToolExecution(
            {"ok": False, "message": "Ferramenta não permitida."},
            "Tentativa de ferramenta não permitida",
        )
    except (AIResponseError, ValueError, TypeError) as error:
        return ToolExecution(
            {"ok": False, "message": str(error)},
            f"Não concluiu {name}: {error}",
        )


def _chat_params(
    messages: list[dict[str, Any]],
    model: str,
    provider: str,
    allow_tools: bool = True,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
    }
    if allow_tools:
        params.update(
            {
                "tools": AGENT_TOOLS,
                "tool_choice": "auto",
                "parallel_tool_calls": False,
            }
        )
    if provider == "ollama":
        params["extra_body"] = {
            "keep_alive": "10m",
            "options": {
                "num_ctx": 4096,
                "num_predict": 320,
                "temperature": 0.2,
            },
        }
    return params


def _read_stream(
    client: Any,
    messages: list[dict[str, Any]],
    model: str,
    on_token: Callable[[str], None] | None,
    provider: str,
    allow_tools: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    stream = client.chat.completions.create(
        **_chat_params(messages, model, provider, allow_tools)
    )
    text_parts: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}

    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta.content:
            text_parts.append(delta.content)
            if on_token:
                on_token(delta.content)

        for call_delta in delta.tool_calls or []:
            call = tool_calls.setdefault(
                call_delta.index,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if call_delta.id:
                call["id"] += call_delta.id
            if call_delta.function:
                if call_delta.function.name:
                    call["function"]["name"] += call_delta.function.name
                if call_delta.function.arguments:
                    call["function"]["arguments"] += call_delta.function.arguments

    return "".join(text_parts), [tool_calls[index] for index in sorted(tool_calls)]


def run_agent_turn(
    user_text: str,
    history: list[dict[str, str]],
    client: Any,
    model: str,
    db_path=DEFAULT_DB_PATH,
    on_status: Callable[[str], None] | None = None,
    on_token: Callable[[str], None] | None = None,
    provider: str = "ollama",
) -> AgentTurn:
    """Run a conversational turn, streaming text and executing bounded tools."""
    normalized_text = user_text.strip()
    if not normalized_text:
        raise ValueError("Digite uma mensagem.")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(today=date.today().isoformat())},
        *history[-MAX_HISTORY_MESSAGES:],
        {"role": "user", "content": normalized_text},
    ]
    activities: list[str] = []
    pending_delete = None
    answer_parts: list[str] = []

    for round_index in range(MAX_TOOL_ROUNDS):
        if round_index and answer_parts and on_token:
            on_token("\n\n")
        if on_status:
            on_status("Pensando")
        text, tool_calls = _read_stream(
            client, messages, model, on_token, provider
        )
        if text:
            answer_parts.append(text)

        if not tool_calls:
            break

        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": text or None,
            "tool_calls": tool_calls,
        }
        messages.append(assistant_message)

        for tool_call in tool_calls:
            function = tool_call["function"]
            tool_name = function["name"]
            if on_status:
                on_status(f"Usando {tool_name}")
            try:
                arguments = json.loads(function["arguments"])
            except json.JSONDecodeError:
                execution = ToolExecution(
                    {"ok": False, "message": "Argumentos da ferramenta não são JSON válido."},
                    f"Não concluiu {tool_name}: argumentos inválidos",
                )
            else:
                execution = execute_tool(tool_name, arguments, db_path)

            activities.append(execution.activity)
            if execution.pending_delete:
                pending_delete = execution.pending_delete
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "name": tool_name,
                    "content": json.dumps(execution.result, ensure_ascii=False),
                }
            )

        if round_index == MAX_TOOL_ROUNDS - 1:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "O limite de operações desta mensagem foi atingido. Explique "
                        "o que já foi feito e pergunte se o usuário quer continuar."
                    ),
                }
            )
    else:
        if answer_parts and on_token:
            on_token("\n\n")
        if on_status:
            on_status("Preparando resumo")
        text, _ = _read_stream(
            client,
            messages,
            model,
            on_token,
            provider,
            allow_tools=False,
        )
        if text:
            answer_parts.append(text)

    answer = "\n\n".join(part.strip() for part in answer_parts if part.strip())
    if not answer:
        if activities:
            answer = "Ações nesta mensagem: " + "; ".join(activities) + "."
        else:
            raise AIResponseError("A IA retornou uma resposta vazia.")
    return AgentTurn(
        answer=answer,
        activities=tuple(activities),
        pending_delete=pending_delete,
    )
