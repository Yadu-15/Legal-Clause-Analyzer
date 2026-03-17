from pydantic import BaseModel,Field
from fastapi import FastAPI
from typing import Annotated
from models_ml.chatmodel import result
from fastapi.responses import PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware

app=FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Input(BaseModel):
    
    clauses: Annotated[str,Field(...,description="Legal clause to analyze")]

@app.post("/analyze")
def analyze(data:Input):
    clauses=data.clauses

    output=result(clauses)

    clean_output = output.replace("\\n", "\n")

    return PlainTextResponse(content=clean_output)



