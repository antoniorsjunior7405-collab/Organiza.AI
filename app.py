"""Persistent Streamlit chat for the Organiza.AI task agent."""

import streamlit as st
from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

from organiza_ai.agent import run_agent_turn
from organiza_ai.ai_service import AIResponseError, validate_task_drafts
from organiza_ai.config import (
    get_ai_provider,
    get_api_key,
    get_base_url,
    get_model,
    load_local_env,
)
from organiza_ai.storage import (
    DEFAULT_DB_PATH,
    create_conversation,
    delete_task,
    get_latest_conversation_id,
    initialize_database,
    list_conversations,
    list_tasks,
    load_conversation_messages,
    save_conversation_message,
    update_task,
)


load_local_env()
st.set_page_config(page_title="Organiza.AI", page_icon=":material/checklist:", layout="centered")
initialize_database()

try:
    provider = get_ai_provider()
    model = get_model()
    api_key = get_api_key()
    base_url = get_base_url()
except ValueError as error:
    st.error(str(error))
    st.stop()

if not api_key:
    st.error("Configure a chave do provedor selecionado no arquivo `.env`.")
    st.stop()

client = OpenAI(api_key=api_key, base_url=base_url, timeout=180)

conversations = list_conversations()
conversation_ids = [str(item["id"]) for item in conversations]
if st.session_state.get("conversation_id") not in conversation_ids:
    latest_id = get_latest_conversation_id()
    st.session_state["conversation_id"] = latest_id or create_conversation()

with st.sidebar:
    st.title("Organiza.AI")
    st.caption(f"Agente local · {model}" if provider == "ollama" else f"Agente na nuvem · {model}")

    if st.button("Nova conversa", icon=":material/add_comment:", width="stretch"):
        st.session_state["conversation_id"] = create_conversation()
        st.session_state.pop("selected_conversation", None)
        st.session_state.pop("pending_delete", None)
        st.rerun()

    conversations = list_conversations()
    conversation_ids = [str(item["id"]) for item in conversations]
    titles = {str(item["id"]): str(item["title"]) for item in conversations}
    current_id = str(st.session_state["conversation_id"])
    if conversation_ids:
        selected_id = st.selectbox(
            "Conversas",
            options=conversation_ids,
            index=conversation_ids.index(current_id) if current_id in conversation_ids else 0,
            format_func=lambda conversation_id: titles[conversation_id],
            key="selected_conversation",
        )
        if selected_id != current_id:
            st.session_state["conversation_id"] = selected_id
            st.session_state.pop("pending_delete", None)
            st.rerun()

    st.divider()
    st.caption("As conversas e tarefas ficam neste computador.")
    with st.expander("Minhas tarefas", expanded=False):
        try:
            tasks = list_tasks()
        except OSError as error:
            st.error(f"Não foi possível ler o banco local: {error}")
            tasks = []

        if not tasks:
            st.caption("Ainda não há tarefas salvas.")
        else:
            task_ids = [int(task["id"]) for task in tasks]
            task_labels = {
                int(task["id"]): f"#{task['id']} · {task['title']}" for task in tasks
            }
            selected_task_id = st.selectbox(
                "Escolha uma tarefa para editar",
                options=task_ids,
                format_func=lambda task_id: task_labels[task_id],
                key="selected_task_id",
            )
            selected_task = next(
                task for task in tasks if int(task["id"]) == selected_task_id
            )
            with st.form(f"edit_task_{selected_task_id}"):
                edited_title = st.text_input(
                    "Tarefa", value=str(selected_task["title"])
                )
                edited_details = st.text_area(
                    "Detalhes", value=str(selected_task["details"])
                )
                edited_due_date = st.text_input(
                    "Prazo (AAAA-MM-DD)",
                    value=str(selected_task["due_date"] or ""),
                )
                edited_priority = st.selectbox(
                    "Prioridade",
                    ["low", "medium", "high"],
                    index=["low", "medium", "high"].index(
                        str(selected_task["priority"])
                    ),
                )
                save_edit = st.form_submit_button(
                    "Salvar alterações", width="stretch"
                )
            if save_edit:
                try:
                    draft = validate_task_drafts(
                        {
                            "tasks": [
                                {
                                    "title": edited_title,
                                    "details": edited_details,
                                    "due_date": edited_due_date or None,
                                    "priority": edited_priority,
                                }
                            ]
                        }
                    )[0]
                    update_task(selected_task_id, draft)
                    st.success("Tarefa atualizada.")
                    st.rerun()
                except (AIResponseError, ValueError) as error:
                    st.error(str(error))

st.title("Organiza.AI")
if provider == "ollama":
    st.caption(
        "Converse naturalmente: peça para organizar, consultar, alterar ou concluir "
        "tarefas. A IA roda localmente; confira datas e alterações."
    )
else:
    st.warning(
        "O texto da conversa será enviado ao provedor de IA configurado. "
        "A API pode ter custos."
    )

conversation_id = str(st.session_state["conversation_id"])
messages = load_conversation_messages(conversation_id)
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

pending_delete = st.session_state.get("pending_delete")
if pending_delete:
    with st.container(border=True):
        st.warning(
            f"Confirma a exclusão da tarefa **{pending_delete['title']}**? "
            "Essa ação não pode ser desfeita."
        )
        confirm_col, cancel_col = st.columns(2)
        if confirm_col.button(
            "Excluir tarefa",
            key="confirm_task_delete",
            type="primary",
            icon=":material/delete:",
            width="stretch",
        ):
            try:
                delete_task(int(pending_delete["task_id"]))
                save_conversation_message(
                    conversation_id,
                    "assistant",
                    f"Excluí a tarefa “{pending_delete['title']}”.",
                )
                st.session_state.pop("pending_delete", None)
                st.rerun()
            except ValueError as error:
                st.error(str(error))
        if cancel_col.button(
            "Manter tarefa",
            key="cancel_task_delete",
            width="stretch",
        ):
            save_conversation_message(
                conversation_id,
                "assistant",
                f"Mantive a tarefa “{pending_delete['title']}”.",
            )
            st.session_state.pop("pending_delete", None)
            st.rerun()

if not messages:
    st.info(
        "Exemplos: “adicione estudar matemática para sexta”, "
        "“quais tarefas estão atrasadas?” ou “mude o prazo da tarefa 2 para amanhã”."
    )

prompt = st.chat_input(
    "Peça algo ou continue a conversa",
    submit_mode="disable",
    max_chars=2000,
)

if prompt:
    prior_history = load_conversation_messages(conversation_id)
    save_conversation_message(conversation_id, "user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        streamed_text = [""]
        with st.status(":shimmer[Organizando a conversa]", type="compact") as status:
            def on_status(label: str) -> None:
                status.update(label=f":shimmer[{label}]")

            def on_token(token: str) -> None:
                streamed_text[0] += token
                answer_placeholder.markdown(streamed_text[0])

            try:
                turn = run_agent_turn(
                    user_text=prompt,
                    history=prior_history,
                    client=client,
                    model=model,
                    db_path=DEFAULT_DB_PATH,
                    on_status=on_status,
                    on_token=on_token,
                    provider=provider,
                )
                if turn.pending_delete:
                    st.session_state["pending_delete"] = turn.pending_delete
                if turn.activities:
                    status.write("Ações realizadas:")
                    for activity in turn.activities:
                        status.write(f"- {activity}")
                status.update(label="Conversa atualizada", state="complete")
                if not streamed_text[0]:
                    answer_placeholder.markdown(turn.answer)
                save_conversation_message(
                    conversation_id, "assistant", turn.answer
                )
                st.rerun()
            except AuthenticationError:
                status.update(label="Falha na autenticação", state="error")
                st.error(
                    "O provedor recusou a autenticação. Confira a configuração no `.env`."
                )
            except RateLimitError:
                status.update(label="Limite do provedor", state="error")
                st.error("O provedor atingiu um limite. Tente novamente mais tarde.")
            except APIConnectionError:
                status.update(label="Não foi possível conectar", state="error")
                if provider == "ollama":
                    st.error(
                        "Não foi possível conectar ao Ollama. Confirme se ele está "
                        "aberto e se o modelo está baixado."
                    )
                else:
                    st.error("Não foi possível conectar à API. Verifique a internet.")
            except APIStatusError as error:
                status.update(label="Erro no provedor", state="error")
                st.error(f"O provedor retornou HTTP {error.status_code}.")
            except (AIResponseError, ValueError, RuntimeError) as error:
                status.update(label="Não foi possível completar a ação", state="error")
                st.error(str(error))
            except OSError as error:
                status.update(label="Erro local", state="error")
                st.error(f"Erro ao acessar o banco local: {error}")
