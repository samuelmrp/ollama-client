"""
Ollama Playground: Streamlit app for prompts with file context (direct or RAG).
"""
import base64
import os
from pathlib import Path

# Garantir que o cliente Ollama use localhost (evita falha quando OLLAMA_HOST=0.0.0.0)
os.environ.setdefault("OLLAMA_HOST", "http://127.0.0.1:11434")

import streamlit as st

import rag

# Accepted file extensions (text + CSV)
ALLOWED_EXTENSIONS = {".txt", ".md", ".py", ".json", ".csv"}
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_TOP_K = 5
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"


def read_uploaded_file(file) -> str | None:
    """Read an uploaded file as UTF-8 text."""
    try:
        return file.read().decode("utf-8", errors="replace")
    except Exception:
        return None


def read_file_from_path(path: str) -> tuple[str | None, str | None]:
    """Read file from local path. Returns (content, error_message)."""
    if not path or not path.strip():
        return None, None
    p = Path(path.strip()).expanduser()
    if not p.exists():
        return None, f"Arquivo não encontrado: {p}"
    if not p.is_file():
        return None, f"Não é um arquivo: {p}"
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
        return text, None
    except Exception as e:
        return None, str(e)


def gather_file_contents(uploaded_files, path_input: str) -> tuple[list[str], list[str]]:
    """Collect text from uploads and path. Returns (list of contents, list of errors)."""
    contents = []
    errors = []
    for f in uploaded_files or []:
        name = getattr(f, "name", "")
        if not name or Path(name).suffix.lower() not in ALLOWED_EXTENSIONS:
            continue
        c = read_uploaded_file(f)
        if c is not None:
            contents.append(c)
        else:
            errors.append(f"Falha ao ler: {name}")
    if path_input:
        c, err = read_file_from_path(path_input)
        if err:
            errors.append(err)
        elif c is not None:
            contents.append(c)
    return contents, errors


def get_ollama_client(
    host: str | None = None,
    username: str | None = None,
    password: str | None = None,
):
    """Return an Ollama client. If username or password is set, adds Basic Auth header."""
    from ollama import Client
    host = host or os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
    headers = None
    if username is not None and username.strip() != "" or password is not None and (password or "").strip() != "":
        user = (username or "").strip()
        pw = (password or "").strip()
        raw = f"{user}:{pw}"
        encoded = base64.b64encode(raw.encode()).decode()
        headers = {"Authorization": f"Basic {encoded}"}
    return Client(host=host, headers=headers)


def get_available_models(
    host: str | None = None,
    username: str | None = None,
    password: str | None = None,
) -> tuple[list[str], str | None]:
    """
    Return (list of Ollama model names, error_message).
    API returns ListResponse with .models; each model has .model (name), not .name.
    """
    try:
        client = get_ollama_client(host=host, username=username, password=password)
        resp = client.list()
        models = getattr(resp, "models", None) or []
        names = []
        for m in models:
            name = getattr(m, "model", None) or getattr(m, "name", None)
            if isinstance(m, dict):
                name = name or m.get("model") or m.get("name")
            if name:
                names.append(str(name))
        return names, None
    except Exception as e:
        return [], str(e)


def build_prompt_with_context(context: str, user_prompt: str) -> str:
    """Build final user message with optional context."""
    if not context or not context.strip():
        return user_prompt
    return f"Contexto dos arquivos:\n\n{context.strip()}\n\n---\n\nPrompt do usuário:\n{user_prompt}"


def stream_chat(client, model: str, messages: list[dict]):
    """Generator that streams chat response from Ollama."""
    stream = client.chat(model=model, messages=messages, stream=True)
    for chunk in stream:
        msg = getattr(chunk, "message", None) or chunk.get("message", {})
        part = getattr(msg, "content", None) or (msg.get("content", "") if isinstance(msg, dict) else "")
        if part:
            yield part


def main():
    st.set_page_config(page_title="Ollama Playground", layout="wide")
    st.title("Ollama Playground")
    st.markdown(
        "Envie um prompt; opcionalmente anexe arquivos ou informe um caminho para incluir como contexto. "
        "Use **contexto direto** para varredura completa (ex.: organizar/categorizar CSV) ou **RAG** para perguntas sobre documentos grandes."
    )

    # Sidebar: Ollama URL, model and RAG options
    with st.sidebar:
        ollama_host = st.text_input(
            "URL do Ollama",
            value=DEFAULT_OLLAMA_HOST,
            key="ollama_host",
            help="Ex.: http://127.0.0.1:11434 (padrão). Use se o Ollama estiver em outra máquina ou porta.",
        )
        st.subheader("Autenticação (opcional)")
        ollama_username = st.text_input(
            "Usuário",
            value="",
            key="ollama_username",
            placeholder="usuário",
        )
        ollama_password = st.text_input(
            "Senha",
            value="",
            type="password",
            key="ollama_password",
            placeholder="••••••••",
        )
        st.subheader("Modelo")
        models, list_error = get_available_models(
            host=ollama_host or DEFAULT_OLLAMA_HOST,
            username=ollama_username or None,
            password=ollama_password or None,
        )
        if list_error:
            st.error(f"Não foi possível listar modelos: {list_error}. Verifique se o Ollama está rodando em {ollama_host or DEFAULT_OLLAMA_HOST}.")
            model = None
        elif not models:
            st.warning("Nenhum modelo encontrado. Instale um com: ollama pull llama3")
            model = None
        else:
            model = st.selectbox(
                "Modelo de chat",
                options=models,
                index=0,
                key="chat_model",
            )
        st.subheader("Modo de contexto")
        use_rag = st.checkbox(
            "Usar índice RAG (em vez de contexto direto)",
            value=False,
            help="Se ativo, o contexto vem dos trechos recuperados do índice RAG. Indexe antes com o botão 'Indexar no RAG'.",
        )
        embed_model = st.text_input(
            "Modelo de embeddings (RAG)",
            value=DEFAULT_EMBED_MODEL,
            key="embed_model",
            help="Ex.: nomic-embed-text. Usado para indexar e para consultar no modo RAG.",
        )
        top_k = st.number_input(
            "Top-k (trechos a recuperar)",
            min_value=1,
            max_value=20,
            value=DEFAULT_TOP_K,
            key="top_k",
        )

    # Main area: files and prompt
    st.subheader("Arquivos (opcional)")
    uploaded = st.file_uploader(
        "Enviar arquivos",
        type=[e.lstrip(".") for e in ALLOWED_EXTENSIONS],
        accept_multiple_files=True,
    )
    path_input = st.text_input(
        "Caminho do arquivo na sua máquina",
        placeholder="/caminho/para/arquivo.txt ou arquivo.csv",
    )
    if path_input:
        st.warning("O conteúdo do arquivo será lido e enviado ao modelo.")

    contents, file_errors = gather_file_contents(uploaded, path_input)
    for err in file_errors:
        st.error(err)

    # Indexar no RAG
    if contents and st.button("Indexar no RAG"):
        embed_model = st.session_state.get("embed_model", DEFAULT_EMBED_MODEL)
        try:
            n, err = rag.index_documents(contents, embed_model)
            if err:
                st.error(f"Erro ao indexar: {err}")
            else:
                st.success(f"Indexados {n} trechos no RAG.")
        except Exception as e:
            st.error(f"Erro ao indexar: {e}")

    st.subheader("Prompt")
    user_prompt = st.text_area("Digite seu prompt", height=120, placeholder="Ex.: Categorize as transações abaixo por tipo de despesa.")

    col1, col2, _ = st.columns([1, 1, 4])
    with col1:
        send = st.button("Enviar")

    if send:
        if not user_prompt or not user_prompt.strip():
            st.warning("Digite um prompt.")
            return
        if model is None:
            st.error("Selecione um modelo de chat (e confira se o Ollama está rodando).")
            return

        context = ""
        if use_rag:
            embed_model = st.session_state.get("embed_model", DEFAULT_EMBED_MODEL)
            k = int(st.session_state.get("top_k", DEFAULT_TOP_K))
            chunks, err = rag.query_rag(user_prompt, embed_model, top_k=k)
            if err:
                st.error(f"Erro RAG: {err}")
                return
            if chunks:
                context = "\n\n".join(chunks)
            # If no chunks (empty index), proceed without context
        else:
            if contents:
                context = "\n\n---\n\n".join(contents)

        final_content = build_prompt_with_context(context, user_prompt)
        messages = [{"role": "user", "content": final_content}]

        st.subheader("Resposta")
        try:
            client = get_ollama_client(
                host=st.session_state.get("ollama_host", DEFAULT_OLLAMA_HOST),
                username=st.session_state.get("ollama_username") or None,
                password=st.session_state.get("ollama_password") or None,
            )
            st.write_stream(stream_chat(client, model, messages))
        except Exception as e:
            st.error(f"Erro ao gerar resposta: {e}")


if __name__ == "__main__":
    main()
