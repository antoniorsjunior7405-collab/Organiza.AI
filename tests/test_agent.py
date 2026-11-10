import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from organiza_ai.agent import execute_tool, run_agent_turn
from organiza_ai.storage import get_task, initialize_database, list_tasks


def _chunk(content=None, tool_calls=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


def _list_tool_call(index):
    return SimpleNamespace(
        index=0,
        id=f"call_{index}",
        function=SimpleNamespace(
            name="list_tasks", arguments=json.dumps({"status": "all"})
        ),
    )


class FakeCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return iter(next(self.responses))


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "agent.db"
        initialize_database(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_create_and_update_tools_change_the_task(self):
        created = execute_tool(
            "create_task",
            {
                "title": "Estudar Python",
                "details": "",
                "due_date": None,
                "priority": "medium",
            },
            self.db_path,
        )
        task_id = created.result["task_id"]
        updated = execute_tool(
            "update_task",
            {"task_id": task_id, "title": "Revisar Python"},
            self.db_path,
        )

        self.assertTrue(created.result["ok"])
        self.assertTrue(updated.result["ok"])
        self.assertEqual(get_task(task_id, self.db_path)["title"], "Revisar Python")

    def test_delete_tool_requests_confirmation_without_deleting(self):
        created = execute_tool(
            "create_task",
            {
                "title": "Entregar trabalho",
                "details": "",
                "due_date": None,
                "priority": "high",
            },
            self.db_path,
        )

        result = execute_tool(
            "request_delete_task", {"task_id": created.result["task_id"]}, self.db_path
        )

        self.assertTrue(result.result["confirmation_required"])
        self.assertEqual(len(list_tasks(self.db_path)), 1)

    def test_turn_streams_answer_and_runs_a_tool(self):
        arguments = {
            "title": "Ler capítulo",
            "details": "Capítulo 3",
            "due_date": None,
            "priority": "medium",
        }
        tool_call = SimpleNamespace(
            index=0,
            id="call_1",
            function=SimpleNamespace(
                name="create_task", arguments=json.dumps(arguments)
            ),
        )
        completions = FakeCompletions(
            [
                [_chunk(tool_calls=[tool_call])],
                [_chunk(content="Criei a tarefa.")],
            ]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )
        streamed_tokens = []

        turn = run_agent_turn(
            user_text="Adicione ler o capítulo 3",
            history=[],
            client=client,
            model="test-model",
            db_path=self.db_path,
            on_token=streamed_tokens.append,
        )

        self.assertEqual(turn.answer, "Criei a tarefa.")
        self.assertEqual(streamed_tokens, ["Criei a tarefa."])
        self.assertEqual(turn.activities, ("Criou a tarefa “Ler capítulo”",))
        self.assertEqual(len(list_tasks(self.db_path)), 1)
        self.assertIn("extra_body", completions.calls[0])

    def test_openai_requests_do_not_include_ollama_options(self):
        completions = FakeCompletions([[_chunk(content="Olá!")]])
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )

        run_agent_turn(
            user_text="Oi",
            history=[],
            client=client,
            model="test-model",
            db_path=self.db_path,
            provider="openai",
        )

        self.assertNotIn("extra_body", completions.calls[0])

    def test_tool_limit_is_followed_by_final_response_without_tools(self):
        responses = [
            [_chunk(tool_calls=[_list_tool_call(index)])]
            for index in range(4)
        ]
        responses.append([_chunk(content="Consultei as tarefas.")])
        completions = FakeCompletions(responses)
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )

        turn = run_agent_turn(
            user_text="Liste as tarefas",
            history=[],
            client=client,
            model="test-model",
            db_path=self.db_path,
        )

        self.assertEqual(len(turn.activities), 4)
        self.assertEqual(turn.answer, "Consultei as tarefas.")
        self.assertEqual(len(completions.calls), 5)
        self.assertNotIn("tools", completions.calls[-1])


if __name__ == "__main__":
    unittest.main()
