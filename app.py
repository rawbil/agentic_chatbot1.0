import uuid
import json

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from workflow import get_all_threads, get_thread_messages, workflow

st.set_page_config(page_title="Chatbot", page_icon="💬")
st.title("💬 Chatbot")
st.caption("Ask a question to start a conversation.")


def new_thread_id():
    return str(uuid.uuid4())


legacy_thread = st.session_state.get("thread_id")
database_threads = get_all_threads()
database_messages = {
    thread_id: get_thread_messages(thread_id) for thread_id in database_threads
}
if "chat_threads" not in st.session_state:
    st.session_state.chat_threads = database_threads or [
        legacy_thread or new_thread_id()
    ]
else:
    # Include threads created since this Streamlit session started.
    for thread_id in database_threads:
        if thread_id not in st.session_state.chat_threads:
            st.session_state.chat_threads.insert(0, thread_id)
if "current_thread" not in st.session_state:
    st.session_state.current_thread = legacy_thread or st.session_state.chat_threads[0]
if st.session_state.current_thread not in st.session_state.chat_threads:
    st.session_state.chat_threads.insert(0, st.session_state.current_thread)
if "chat_messages" not in st.session_state:
    old_messages = st.session_state.get("messages", [])
    st.session_state.chat_messages = {
        thread_id: old_messages if thread_id == st.session_state.current_thread else []
        for thread_id in st.session_state.chat_threads
    }
if "chat_titles" not in st.session_state:
    st.session_state.chat_titles = {}
for thread_id in st.session_state.chat_threads:
    st.session_state.chat_messages.setdefault(thread_id, [])
    st.session_state.chat_titles.setdefault(thread_id, "New conversation")
    saved = database_messages.get(thread_id, [])
    first_user_message = next(
        (
            message.content
            for message in saved
            if isinstance(message, HumanMessage) and isinstance(message.content, str)
        ),
        None,
    )
    if first_user_message:
        st.session_state.chat_titles[thread_id] = first_user_message[:40] + (
            "…" if len(first_user_message) > 40 else ""
        )


def start_new_chat():
    thread_id = new_thread_id()
    st.session_state.chat_threads.insert(0, thread_id)
    st.session_state.current_thread = thread_id
    st.session_state.chat_messages[thread_id] = []
    st.session_state.chat_titles[thread_id] = "New conversation"


with st.sidebar:
    st.title("Conversations")
    if st.button("＋ New chat", use_container_width=True):
        start_new_chat()
        st.rerun()

    if st.session_state.chat_threads:
        selected_thread = st.radio(
            "Recent chats",
            st.session_state.chat_threads,
            index=st.session_state.chat_threads.index(st.session_state.current_thread),
            format_func=lambda thread_id: st.session_state.chat_titles.get(
                thread_id, "New conversation"
            ),
            label_visibility="collapsed",
        )
        st.session_state.current_thread = selected_thread


thread_id = st.session_state.current_thread

# We have modified the configuration to include metadata and run name, so LangSmith can filter chats by threads, and run name to avoid the default 'LangGraph' run name
config = {
    "configurable": {"thread_id": thread_id},
    "metadata": {"thread_id": thread_id},
    "run_name": "chat_trace",
}

# The checkpointer is the source of truth, so restore this conversation after
# a page reload or when the user switches threads.
saved_messages = database_messages.get(thread_id, [])
messages = [
    {
        "role": "user" if isinstance(message, HumanMessage) else "assistant",
        "content": message.content,
    }
    for message in saved_messages
    if isinstance(message, (HumanMessage, AIMessage))
    and not (isinstance(message, AIMessage) and getattr(message, "tool_calls", None))
    and message.content
]
st.session_state.chat_messages[thread_id] = messages
# Render the checkpoint in its original order so each tool result follows the
# request and approval that produced it.
for message in saved_messages:
    if isinstance(message, (HumanMessage, AIMessage)):
        if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
            continue  # The model's internal tool request is not user-facing.
        if not message.content:
            continue
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.markdown(message.content)
    
    if isinstance(message, ToolMessage) and message.name == "purchase_stock":
        result = message.content
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except (TypeError, ValueError):
                pass
        with st.chat_message("assistant"):
            if isinstance(result, dict):
                if result.get("Symbol"):
                    st.markdown(
                        f"Purchase completed: **{result.get('Amount')} shares of "
                        f"{result.get('Symbol')}**."
                    )
                else:
                    st.markdown(result.get("message", "The purchase was cancelled."))
            else:
                st.markdown(str(result))

# A paused tool call is stored in the checkpoint. Show its approval controls
# whenever this conversation is reopened, not only on the run that interrupted.
snapshot = workflow.get_state(config)
pending_interrupts = [
    interrupt
    for task in snapshot.tasks
    for interrupt in task.interrupts
]
if pending_interrupts:
    interrupt_value = pending_interrupts[0].value
    if isinstance(interrupt_value, dict) and interrupt_value.get("action") == "purchase_stock":
        symbol = interrupt_value.get("symbol", "stock")
        amount = interrupt_value.get("amount", "")
        with st.chat_message("assistant"):
            with st.container(border=True):
                st.markdown("**Confirm stock purchase**")
                st.write(interrupt_value.get(
                    "question", f"Purchase {amount} shares of {symbol}?"
                ))
                yes_col, no_col = st.columns(2)
                if yes_col.button("Yes", type="primary", use_container_width=True):
                    workflow.invoke(Command(resume=True), config)
                    st.rerun()
                if no_col.button("No", use_container_width=True):
                    workflow.invoke(Command(resume=False), config)
                    st.rerun()

prompt = st.chat_input("Type a message...")
if prompt:
    messages.append({"role": "user", "content": prompt})
    if st.session_state.chat_titles[thread_id] == "New conversation":
        st.session_state.chat_titles[thread_id] = prompt[:40] + (
            "…" if len(prompt) > 40 else ""
        )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        interrupted = False
        try:
            answer = ""
            answer_display = st.empty()
            tool_displays = {}
            streamed_calls = {}
            previous_tool_call_ids = {
                message.tool_call_id
                for message in get_thread_messages(thread_id)
                if isinstance(message, ToolMessage)
            }

            def show_tool(tool_id, name, arguments=""):
                if tool_id not in tool_displays:
                    details = st.expander(f"🔧 {name}", expanded=False)
                    tool_displays[tool_id] = {
                        "status": details.empty(),
                        "arguments": details.empty(),
                        "result": details.empty(),
                    }
                details = tool_displays[tool_id]
                details["status"].caption("Running…")
                if arguments:
                    details["arguments"].code(arguments, language="json")
                return details

            for message_chunk, metadata in workflow.stream(
                {"messages": [HumanMessage(content=prompt)]},
                config,
                stream_mode="messages",
            ):
                # Tool call chunks arrive from the model before the ToolNode runs.
                call_chunks = getattr(message_chunk, "tool_call_chunks", []) or []
                for call_chunk in call_chunks:
                    index = call_chunk.get("index", 0)
                    step = metadata.get("langgraph_step", 0)
                    call = streamed_calls.setdefault(
                        (step, index),
                        {"id": "", "name": "", "args": "", "display": None},
                    )
                    call["id"] += call_chunk.get("id") or ""
                    call["name"] += call_chunk.get("name") or ""
                    call["args"] += call_chunk.get("args") or ""
                    if call["name"]:
                        key = f"stream-{step}-{index}"
                        call["display"] = show_tool(key, call["name"], call["args"])
                        if call["id"]:
                            tool_displays[call["id"]] = call["display"]

                if not call_chunks:
                    for index, tool_call in enumerate(
                        getattr(message_chunk, "tool_calls", []) or []
                    ):
                        key = tool_call.get("id") or f"stream-{index}"
                        arguments = json.dumps(tool_call.get("args", {}), default=str)
                        display = show_tool(
                            key,
                            tool_call.get("name") or "Tool",
                            arguments,
                        )
                        if tool_call.get("id"):
                            tool_displays[tool_call["id"]] = display

                if isinstance(message_chunk, ToolMessage):
                    tool_id = message_chunk.tool_call_id or message_chunk.name
                    display = tool_displays.get(tool_id)
                    if display is None:
                        display = show_tool(
                            tool_id,
                            message_chunk.name or "Tool",
                        )
                    display["status"].caption("Completed")
                    display["result"].write(message_chunk.content)
                    continue

                content = getattr(message_chunk, "content", "")
                if isinstance(content, str) and content:
                    answer += content
                    answer_display.markdown(answer)

            # The graph pauses at interrupt() without producing a final model
            # answer. Rerun now so the confirmation dialog opens immediately.
            paused_state = workflow.get_state(config)
            interrupted = bool(paused_state.interrupts) or any(
                task.interrupts for task in paused_state.tasks
            )

            # ToolNode results are graph state updates rather than model tokens;
            # read the checkpoint after the run so their details also appear in
            # the matching collapsed tool expander.
            for tool_message in get_thread_messages(thread_id):
                if (
                    isinstance(tool_message, ToolMessage)
                    and tool_message.tool_call_id not in previous_tool_call_ids
                ):
                    tool_id = tool_message.tool_call_id or tool_message.name
                    display = tool_displays.get(tool_id)
                    if display is None:
                        display = show_tool(tool_id, tool_message.name or "Tool")
                    display["status"].caption("Completed")
                    display["result"].write(tool_message.content)

            messages.append({"role": "assistant", "content": answer})
        except Exception as error:
            st.error(f"I couldn't get a response: {error}")
        if interrupted:
            # Rerun outside the exception handler so Streamlit can open the
            # approval dialog from the checkpointed interrupt immediately.
            st.rerun()
