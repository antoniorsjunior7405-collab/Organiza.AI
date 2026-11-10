import unittest
from datetime import date
from types import SimpleNamespace

from organiza_ai.ai_service import (
    AIResponseError,
    extract_tasks,
    parse_task_response,
    validate_task_drafts,
)


class FakeClient:
    def __init__(self, content):
        self.content = content
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )
        self.request = None

    def create(self, **kwargs):
        self.request = kwargs
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.content)
                )
            ]
        )


class TaskResponseTests(unittest.TestCase):
    def test_parse_valid_tasks(self):
        tasks = parse_task_response(
            '{"tasks":[{"title":"Estudar Python","details":"Revisar listas",'
            '"due_date":"2026-11-20","priority":"high"}]}'
        )
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].title, "Estudar Python")
        self.assertEqual(tasks[0].priority, "high")

    def test_empty_task_list_is_valid(self):
        self.assertEqual(parse_task_response('{"tasks":[]}'), [])

    def test_invalid_date_is_rejected(self):
        with self.assertRaises(AIResponseError):
            validate_task_drafts(
                {
                    "tasks": [
                        {
                            "title": "Entrega",
                            "details": "",
                            "due_date": "sexta",
                            "priority": "medium",
                        }
                    ]
                }
            )

    def test_invalid_priority_is_rejected(self):
        with self.assertRaises(AIResponseError):
            validate_task_drafts(
                {
                    "tasks": [
                        {
                            "title": "Entrega",
                            "details": "",
                            "due_date": None,
                            "priority": "urgent",
                        }
                    ]
                }
            )

    def test_unknown_fields_are_rejected(self):
        with self.assertRaises(AIResponseError):
            validate_task_drafts(
                {"tasks": [{"title": "Tarefa", "unexpected": "value"}]}
            )

    def test_non_iso_date_is_rejected(self):
        with self.assertRaises(AIResponseError):
            validate_task_drafts(
                {
                    "tasks": [
                        {
                            "title": "Entrega",
                            "details": "",
                            "due_date": "20261112",
                            "priority": "medium",
                        }
                    ]
                }
            )

    def test_extract_sends_reference_date_and_returns_drafts(self):
        client = FakeClient(
            '{"tasks":[{"title":"Entregar trabalho","details":"Banco",'
            '"due_date":"2026-11-12","priority":"medium"}]}'
        )
        tasks = extract_tasks(
            "Entregar trabalho de banco quinta",
            client,
            reference_date=date(2026, 11, 10),
        )
        self.assertEqual(tasks[0].title, "Entregar trabalho")
        self.assertIn("Data de referência: 2026-11-10", client.request["messages"][1]["content"])
        self.assertEqual(client.request["response_format"], {"type": "json_object"})
        self.assertEqual(client.request["model"], "gpt-4o-mini")

    def test_configured_model_is_used(self):
        client = FakeClient('{"tasks":[]}')
        extract_tasks("Revisar matemática", client, model="test-model")
        self.assertEqual(client.request["model"], "test-model")

    def test_empty_text_is_rejected_before_api_call(self):
        client = FakeClient('{"tasks":[]}')
        with self.assertRaises(ValueError):
            extract_tasks("   ", client)
        self.assertIsNone(client.request)


if __name__ == "__main__":
    unittest.main()
