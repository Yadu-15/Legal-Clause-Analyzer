from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.messages import SystemMessage, HumanMessage

import os


# Optional: set cache folder
os.environ["HF_HOME"] = "D:/huggingface_cache"

# Load model locally
llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2-1.5B-Instruct",
    task="text-generation",
    pipeline_kwargs=dict(
        max_new_tokens=250,
        do_sample=False,
        temperature=0.3,
    
    )
)

# Convert to Chat model
model=ChatHuggingFace(llm=llm)


# Example usage
def result(clauses):
    messages = [
        SystemMessage(content="""
        You are a legal expert.

        Provide output strictly in this format with separate sections:

        Clause Summary (2-3 sentences):

        Key Obligations:
        - bullet points only

        Risk Highlights:
        - bullet points only
        """),
        HumanMessage(content=clauses)
    ]
    response = model.invoke(messages)

    text = response.content

    # keep only assistant response
    if "<|im_start|>assistant" in text:
        text = text.split("<|im_start|>assistant")[-1]

    text = text.replace("<|im_end|>", "").strip()

    return text