# Organiza.AI

Agente conversacional para organizar tarefas. Converse continuamente para consultar, criar, editar, concluir e reabrir tarefas. As conversas e tarefas ficam em um banco SQLite local.

## Funcionalidades

- Mantém várias conversas e seu histórico entre reinicializações.
- Entende pedidos em linguagem natural para consultar, criar, editar, concluir e reabrir tarefas.
- Permite editar tarefas diretamente pela interface.
- Exige confirmação na interface antes de excluir uma tarefa.
- Transmite as respostas enquanto o agente trabalha e mostra as ações executadas.

## Modo gratuito local (recomendado)

- Python 3.11 ou superior.
- Ollama instalado: <https://ollama.com/download>.
- Espaço em disco e memória suficientes para o modelo local escolhido.

## Executar no Windows

Abra o PowerShell nesta pasta e rode:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Se já existir um `.env`, preserve-o e confira se contém `AI_PROVIDER=ollama`, `AI_MODEL=llama3.2` e `OLLAMA_BASE_URL=http://localhost:11434/v1`.

Instale o Ollama pelo site <https://ollama.com/download> e inicie o aplicativo. Em outro terminal, baixe o modelo configurado:

```powershell
ollama pull llama3.2
```

O `.env.example` já seleciona `AI_PROVIDER=ollama`, sem chave de API. Os modelos rodam no seu computador: não há cobrança por chamada de API, mas o download usa internet e o processamento consome recursos locais.

Inicie o aplicativo:

```powershell
streamlit run app.py
```

O Streamlit abrirá o aplicativo no navegador local.

### Alternativa opcional: OpenAI na nuvem

O uso da API da OpenAI pode ser cobrado e não está incluído automaticamente numa assinatura do ChatGPT. Para selecionar esse modo, edite o `.env`:

```env
AI_PROVIDER=openai
AI_MODEL=gpt-4o-mini
OPENAI_API_KEY=sua_chave
```

Nunca compartilhe nem envie o `.env` ao GitHub.

## Exemplo

Digite, por exemplo:

- “Adicione estudar programação para sexta-feira.”
- “Quais tarefas ainda estão abertas?”
- “Mude o prazo da tarefa de programação para amanhã.”
- “Concluí a tarefa de programação.”

O agente pode interpretar incorretamente datas ou pedidos. Confira as tarefas e alterações; datas ambíguas devem ser esclarecidas antes de serem salvas.

## Dados e privacidade

- No modo Ollama, as mensagens são processadas pelo host indicado em `OLLAMA_BASE_URL` (por padrão, o próprio computador).
- No modo OpenAI, as mensagens da conversa são enviadas ao provedor configurado e a API pode ter custos.
- Não envie senhas, informações pessoais sensíveis, dados de saúde ou conteúdo privado.
- As tarefas salvas ficam em `data/tasks.db` nesta máquina.
- O agente usa ferramentas limitadas para alterar as tarefas locais quando você pede essas ações.
- A exclusão sempre exige confirmação explícita na interface.
- Revise datas e alterações; as respostas dependem do modelo e podem conter erros.

## Testes

Os testes usam dados fictícios, não fazem chamadas à API e não alteram seu banco local:

```powershell
python -m unittest discover -s tests -v
```

## Estrutura

```text
Organiza.AI/
|-- app.py
|-- organiza_ai/
|   |-- ai_service.py
|   |-- agent.py
|   |-- config.py
|   `-- storage.py
|-- tests/
|   |-- test_agent.py
|   |-- test_ai_service.py
|   |-- test_config.py
|   `-- test_storage.py
|-- data/                  # banco SQLite local, ignorado pelo Git
|-- .env.example
|-- .gitignore
`-- requirements.txt
```

## Limitações

- O modelo local `llama3.2` pode ser lento em computadores sem aceleração de IA.
- A interpretação de datas e pedidos não é infalível; confirme o resultado antes de agir.
- O agente mantém um limite de operações por mensagem para evitar ciclos longos.
