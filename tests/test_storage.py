import tempfile
import unittest
from pathlib import Path

from organiza_ai.ai_service import TaskDraft
from organiza_ai.storage import (
    create_conversation,
    delete_task,
    delete_conversation,
    load_conversation_messages,
    initialize_database,
    list_tasks,
    save_conversation_message,
    save_tasks,
    set_task_completed,
)


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "nested" / "test.db"
        initialize_database(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_and_list_tasks(self):
        count = save_tasks(
            [
                TaskDraft(
                    title="Estudar Python",
                    details="Revisar funções",
                    due_date="2026-11-20",
                    priority="high",
                )
            ],
            self.db_path,
        )
        tasks = list_tasks(self.db_path)
        self.assertEqual(count, 1)
        self.assertEqual(tasks[0]["title"], "Estudar Python")
        self.assertEqual(tasks[0]["completed"], 0)

    def test_complete_and_delete_task(self):
        save_tasks([TaskDraft(title="Ler capítulo")], self.db_path)
        task_id = int(list_tasks(self.db_path)[0]["id"])
        set_task_completed(task_id, True, self.db_path)
        self.assertEqual(list_tasks(self.db_path)[0]["completed"], 1)
        delete_task(task_id, self.db_path)
        self.assertEqual(list_tasks(self.db_path), [])

    def test_unknown_task_id_raises(self):
        with self.assertRaises(ValueError):
            set_task_completed(999, True, self.db_path)

    def test_conversation_messages_persist_and_cascade_on_delete(self):
        conversation_id = create_conversation(self.db_path)
        save_conversation_message(conversation_id, "user", "Criar tarefa", self.db_path)
        save_conversation_message(
            conversation_id, "assistant", "Qual é o prazo?", self.db_path
        )

        self.assertEqual(
            load_conversation_messages(conversation_id, self.db_path),
            [
                {"role": "user", "content": "Criar tarefa"},
                {"role": "assistant", "content": "Qual é o prazo?"},
            ],
        )
        delete_conversation(conversation_id, self.db_path)
        with self.assertRaises(ValueError):
            load_conversation_messages(conversation_id, self.db_path)


if __name__ == "__main__":
    unittest.main()
