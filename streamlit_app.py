import streamlit as st

from app import process_pdf, ask_question

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📄",
    layout="wide"
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

st.title("📄 PDF RAG Assistant")

with st.sidebar:

    st.header("Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type="pdf"
    )

    if st.button("Process PDF"):

        if uploaded_file:

            with st.spinner("Processing..."):

                st.session_state.vector_store = process_pdf(
                    uploaded_file
                )

            st.success("PDF Processed Successfully!")

    if st.button("Clear Chat"):

        st.session_state.messages = []

        st.rerun()

if st.session_state.vector_store is None:

    st.info("Upload a PDF to begin.")

else:

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    question = st.chat_input("Ask anything about the PDF")

    if question:

        st.session_state.messages.append(
            {
                "role":"user",
                "content":question
            }
        )

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                response = ask_question(
                    question,
                    st.session_state.vector_store
                )

                st.markdown(
                    response["answer"]
                )

                with st.expander("View Sources"):

                    for i, doc in enumerate(response["sources"], start=1):
                        st.markdown(f"### Source {i}")

                        if "page" in doc.metadata:
                            st.write(f"**Page:** {doc.metadata['page'] + 1}")

                        st.write(doc.page_content)
                        st.divider()

        st.session_state.messages.append(
            {
                "role":"assistant",
                "content":response["answer"]
            }
        )