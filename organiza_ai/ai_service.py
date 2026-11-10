"""AI-backed extraction and validation of task drafts."""

import json
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any


class AIResponseError(ValueError):
    """Raised when the model response does not match the task schema."""


@dataclass(frozen=True)
class TaskDraft:
    title: str
    details: str = ""
    due_date: str | None = None
    priority: str = "medium"

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


PRIORITIES = {"low", "medium", "high"}
SYSTEM_PROMPT = """\
Você organiza mensagens em tarefas. Responda somente com JSON válido no formato:
{"tasks":[{"title":"...", "details":"...", "due_date":null, "priority":"medium"}]}

Regras:
- Crie uma tarefa separada para cada atividade independente mencionada; não junte
  atividades diferentes numa única tarefa.
- Extraia apenas tarefas explicitamente presentes no texto; não invente compromissos.
- Use due_date no formato YYYY-MM-DD somente quando a data puder ser determinada a
  partir do texto e da data de referência. Caso contrário, use null.
- Para um dia da semana sem data explícita, escolha a próxima ocorrência estritamente
  depois da data de referência. Nunca use a própria data de referência como prazo,
  exceto quando o texto disser explicitamente "hoje".
- Antes de responder, confira se a data calculada corresponde ao dia da semana citado.
- priority deve ser exatamente "low", "medium" ou "high". Use "medium" se não houver
  indicação suficiente.
- title deve ser curto e em português; details pode ser uma string vazia.
- Se não houver tarefas, retorne {"tasks": []}.
"""


def validate_task_drafts(payload: Any) -> list[TaskDraft]:
    """Validate a decoded response or edited rows before they can be stored."""
    if not isinstance(payload, dict) or set(payload) != {"tasks"}:
        raise AIResponseError("A resposta precisa conter somente a chave 'tasks'.")

    tasks = payload["tasks"]
    if not isinstance(tasks, list):
        raise AIResponseError("'tasks' precisa ser uma lista.")

    drafts: list[TaskDraft] = []
    for index, item in enumerate(tasks, start=1):
        if not isinstance(item, dict):
            raise AIResponseError(f"A tarefa {index} não está em formato de objeto.")
        if set(item) - {"title", "details", "due_date", "priority"}:
            raise AIResponseError(f"A tarefa {index} contém campos desconhecidos.")

        title = item.get("title")
        details = item.get("details", "")
        due_date = item.get("due_date")
        priority = item.get("priority", "medium")

        if not isinstance(title, str) or not title.strip():
            raise AIResponseError(f"A tarefa {index} precisa de um título.")
        if not isinstance(details, str):
            raise AIResponseError(f"Os detalhes da tarefa {index} precisam ser texto.")
        if due_date is not None:
            if not isinstance(due_date, str):
                raise AIResponseError(
                    f"A data da tarefa {index} precisa estar no formato YYYY-MM-DD."
                )
            try:
                parsed_date = date.fromisoformat(due_date)
            except ValueError as error:
                raise AIResponseError(
                    f"A data da tarefa {index} precisa estar no formato YYYY-MM-DD."
                ) from error
            if parsed_date.isoformat() != due_date:
                raise AIResponseError(
                    f"A data da tarefa {index} precisa estar no formato YYYY-MM-DD."
                )
        if not isinstance(priority, str) or priority not in PRIORITIES:
            raise AIResponseError(
                f"A prioridade da tarefa {index} deve ser low, medium ou high."
            )

        drafts.append(
            TaskDraft(
                title=title.strip(),
                details=details.strip(),
                due_date=due_date,
                priority=priority,
            )
        )

    return drafts


def parse_task_response(content: str | None) -> list[TaskDraft]:
    """Decode and validate the model's JSON response."""
    if not content:
        raise AIResponseError("A IA retornou uma resposta vazia.")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as error:
        raise AIResponseError("A resposta da IA não é um JSON válido.") from error
    return validate_task_drafts(payload)


def extract_tasks(
    text: str,
    client: Any,
    reference_date: date | None = None,
    model: str = "gpt-4o-mini",
) -> list[TaskDraft]:
    """Ask the configured model to extract task drafts from user-provided text."""
    normalized_text = text.strip()
    if not normalized_text:
        raise ValueError("Digite um texto antes de pedir a análise.")

    today = reference_date or date.today()
    response = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Data de referência: {today.isoformat()}.\n"
                    "Extraia as tarefas desta mensagem:\n"
                    f"{normalized_text}"
                ),
            },
        ],
    )
    content = response.choices[0].message.content
    return parse_task_response(content)
