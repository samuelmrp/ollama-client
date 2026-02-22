# Ollama Playground

Aplicação Streamlit para enviar prompts ao Ollama local, com suporte a arquivos (upload ou caminho) em modo **contexto direto** (varredura completa) ou **RAG** (trechos relevantes).

## Ambiente virtual (venv)

Use um venv para não instalar as dependências no sistema:

```bash
# Se necessário (Debian/Ubuntu): instale o pacote para criar venv
# sudo apt install python3.12-venv

# Criar o ambiente
python3 -m venv .venv

# Ativar (Linux/macOS)
source .venv/bin/activate

# Ativar (Windows)
# .venv\Scripts\activate

# Instalar dependências
pip install -r requirements.txt
```

## Executar

Com o venv ativado:

```bash
streamlit run app.py
```

Requisitos: [Ollama](https://ollama.com) instalado e rodando. Para o modo RAG, baixe um modelo de embeddings, por exemplo: `ollama pull nomic-embed-text`.
