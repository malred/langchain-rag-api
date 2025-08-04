# -*- coding: utf-8 -*-
from typing import List

import fitz
import langchain, langchain_community, langchain_core, wikipedia
import torch
import torchvision
import transformers
from langchain_community.document_loaders import ArxivLoader

print(langchain.__version__)  # 0.1.20
print(langchain_community.__version__)  # 0.0.38
print(langchain_core.__version__)  # 0.1.53
print(wikipedia.__version__)  # (1, 4, 0)
print(torch.__version__)  # 2.7.1+cpu
print(torchvision.__version__)  # 0.22.1+cpu
print(transformers.__version__)  # 4.51.3
print(fitz.__version__)  # 1.26.0

import dotenv

dotenv.load_dotenv()
import os

os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

# embeddings = HuggingFaceEmbeddings(
#     model_name="./models/huggingface/bge-m3",
#     model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
#     encode_kwargs={"normalize_embeddings": True}
# )


# from langchain.embeddings.base import Embeddings
# import requests
# from langchain.chains.retrieval_qa.base import RetrievalQA
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import Chroma

# from models import llm
#
#
# class OllamaEmbeddings(Embeddings):
#     def __init__(self, api_url: str = "http://localhost:11434/api/embeddings",
#                  model: str = "dengcao/Qwen3-Embedding-8B:Q5_K_M"):
#         self.api_url = api_url
#         self.model = model
#
#     def _generate_embeddings(self, text: str = "", image_b64: str = None) -> List[float]:
#         payload = {
#             "model": self.model,
#             "prompt": text
#         }
#         if image_b64:
#             payload["images"] = [image_b64]  # 假设模型支持 images 参数
#
#         response = requests.post(self.api_url, json=payload)
#         if response.status_code != 200:
#             raise Exception(f"Request failed with status code {response.status_code}: {response.text}")
#         return response.json()["embedding"]
#
#     def embed_documents(self, texts: List[str], images: List[str] = None) -> List[List[float]]:
#         results = []
#         for i, text in enumerate(texts):
#             img = images[i] if images and i < len(images) else None
#             results.append(self._generate_embeddings(text=text, image_b64=img))
#         return results
#
#     def embed_query(self, text: str, image_b64: str = None) -> List[float]:
#         return self._generate_embeddings(text=text, image_b64=image_b64)
#
#
# embeddings = OllamaEmbeddings()
#
# chroma_db = Chroma(persist_directory=f"db/knowledge", embedding_function=embeddings)
# docs = chroma_db.as_retriever(
#     search_type="mmr",
#     search_kwargs={
#         'k': 14,  # 返回更多相关文档
#         'lambda_mult': 0.8  # 更强调多样性
#     }
# ).get_relevant_documents("马克思主义")
#
# print(docs)
#
# qa_chain2 = RetrievalQA.from_chain_type(
#     llm=llm,
#     chain_type="stuff",
#     # chain_type="map_reduce", # bug noneType+=noneType
#     # chain_type="map_rerank",
#     # chain_type="refine",
#     retriever=chroma_db.as_retriever(
#         search_type="mmr",
#         # search_kwargs={'k': 3, 'lambda_mult': 0.75}
#         search_kwargs={
#             'k': 5,  # 返回更多相关文档
#             'lambda_mult': 0.6  # 更强调多样性
#         }
#     ),
#     return_source_documents=True  # 开启文档检索日志
# )
#
# print(qa_chain2.invoke("马克思主义").get('source_documents', []))
# import google.generativeai as genai
#
#
# def test_with_api(apikey, text):
#     # 注意这行代码，官方提供的demo没有transport='rest' 会出现超时问题，因此一点要加上
#     genai.configure(api_key=apikey, transport='rest')
#     model = genai.GenerativeModel('gemini-2.5-flash')
#     response = model.generate_content(text, stream=False)
#     for chunk in response:
#         print(chunk.text, end='', flush=True)
#
#
# if __name__ == '__main__':
#     apikey = "AIzaSyAMWDS_x8CO7Era9s4FojMri9L-xXkT43U"
#     text = "中国土地改革"
#     res = test_with_api(apikey=apikey, text=text)
#     print(res)
# try:
#     loader = ArxivLoader(query='physics', max_docs=2, max_context_length=1000)
#     docs = loader.load()
#
#     if docs:
#         arxiv_context = "\n".join([
#             f"- [{doc.metadata.get('Title', '未知标题')}](https://arxiv.org/abs/{doc.metadata.get('id', '')})"
#             for doc in docs
#         ])
#     else:
#         arxiv_context = "无论文检索结果"
#
#     print(f'Arxiv 查询结果: {arxiv_context}')
# except Exception as e:
#     print(f"Arxiv 查询出错: {e}")
#     arxiv_context = "无论文检索结果"
#
import arxiv

# Construct the default API client
client = arxiv.Client()

# Search for the 10 most recent articles matching the keyword "quantum"
search = arxiv.Search(
    query="quantum",
    max_results=10,
    sort_by=arxiv.SortCriterion.SubmittedDate
)

# Fetch results
results = client.results(search)

# Iterate over the results and print the titles
for result in results:
    print(result.title)
