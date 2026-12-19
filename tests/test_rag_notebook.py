import ast
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

NOTEBOOK = Path(__file__).resolve().parents[1] / "1. Tutorials/WorkingWithExternalKnowledge/BuildARetrievalAugmentedGenerationRAGApplication_openai.ipynb"


class RagNotebookTest(unittest.TestCase):
    def test_followups_only_rerun_retrieval_and_answer(self):
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        counts = Counter()

        def count(name, value):
            def run(*args, **kwargs):
                counts[name] += 1
                return value
            return run

        class Stage:
            def __or__(self, other):
                return self

            __ror__ = __or__

            def invoke(self, question):
                counts["answers"] += 1
                return f"offline answer: {question}"

        stage = Stage()
        loader = SimpleNamespace(load=count("load", ["document"]))
        splitter = SimpleNamespace(split_documents=count("split", ["chunk"]))
        index = SimpleNamespace(as_retriever=lambda: stage)
        modules = {}

        def stub(name, **exports):
            modules[name] = ModuleType(name)
            vars(modules[name]).update(exports)

        stub("bs4", SoupStrainer=lambda **_: object())
        stub("langchain", hub=SimpleNamespace(pull=count("prompt", stage)))
        stub("langchain_chroma", Chroma=SimpleNamespace(from_documents=count("index", index)))
        stub("langchain_community.document_loaders", WebBaseLoader=lambda **_: loader)
        stub("langchain_core.output_parsers", StrOutputParser=lambda: stage)
        stub("langchain_core.runnables", RunnablePassthrough=lambda: stage)
        stub("langchain_openai", OpenAIEmbeddings=count("embeddings", object()), ChatOpenAI=lambda: stage)
        stub("langchain_text_splitters", RecursiveCharacterTextSplitter=lambda **_: splitter)

        def answer(namespace, question=None):
            statements = ast.parse(code[-1])
            expression = statements.body.pop().value
            if question is not None:
                expression.args[0] = ast.copy_location(ast.Constant(question), expression.args[0])
            exec(compile(statements, str(NOTEBOOK), "exec"), namespace)
            return eval(compile(ast.Expression(expression), str(NOTEBOOK), "eval"), namespace)

        def session(questions, expected):
            namespace = {}
            for source in code[:-1]:
                exec(source, namespace)
            self.assertEqual([answer(namespace, q) for q in questions],
                             [f"offline answer: {q}" for q in expected])

        with patch.dict(sys.modules, modules):
            session([None, "Follow-up A?", "Follow-up B?"],
                    ["What is Task Decomposition?", "Follow-up A?", "Follow-up B?"])
            self.assertEqual(counts, Counter(load=1, split=1, index=1, embeddings=1, prompt=1, answers=3))
            session([None], ["What is Task Decomposition?"])
            self.assertEqual(counts, Counter(load=2, split=2, index=2, embeddings=2, prompt=2, answers=4))


if __name__ == "__main__":
    unittest.main()
