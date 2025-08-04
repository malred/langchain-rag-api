# 05 - Advanced RAG Flows/local_embedding.py
import requests
from typing import List
from langchain_core.embeddings import Embeddings


class LocalFastAPIEmbeddings(Embeddings):
    def __init__(self, api_url: str = "http://localhost:8080/embeddings", model: str = "xlm-roberta-large"):
        self.api_url = api_url
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        payload = {
            "input": texts,
            "model": self.model
        }
        response = requests.post(self.api_url, json=payload)
        if response.status_code != 200:
            raise Exception(f"API request failed with status {response.status_code}: {response.text}")
        return [item["embedding"] for item in response.json()["data"]]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


from langchain.embeddings.base import Embeddings
import requests


class OllamaEmbeddings(Embeddings):
    def __init__(self, api_url: str = "http://localhost:11434/api/embeddings",
                 model: str = "dengcao/Qwen3-Embedding-8B:Q5_K_M"):
        self.api_url = api_url
        self.model = model

    def _generate_embeddings(self, text: str = "", image_b64: str = None) -> List[float]:
        payload = {
            "model": self.model,
            "prompt": text
        }
        if image_b64:
            payload["images"] = [image_b64]  # 假设模型支持 images 参数

        response = requests.post(self.api_url, json=payload)
        if response.status_code != 200:
            raise Exception(f"Request failed with status code {response.status_code}: {response.text}")
        return response.json()["embedding"]

    def embed_documents(self, texts: List[str], images: List[str] = None) -> List[List[float]]:
        results = []
        for i, text in enumerate(texts):
            img = images[i] if images and i < len(images) else None
            results.append(self._generate_embeddings(text=text, image_b64=img))
        return results

    def embed_query(self, text: str, image_b64: str = None) -> List[float]:
        return self._generate_embeddings(text=text, image_b64=image_b64)

# 初始化自定义的 Embedding
# embeddings = OllamaEmbeddings()
#
# # 查询
# query = "如何在 LangChain 中使用 Ollama？"
# query_vector = embeddings.embed_query(query)
#
# # 输出结果和维度
# print("嵌入向量:", query_vector)
# print("嵌入向量维度:", len(query_vector))  # 4096
#
# import requests
# from PIL import Image
# import base64
# from io import BytesIO
#
#
# def image_to_base64(img: Image.Image, format="PNG") -> str:
#     buffered = BytesIO()
#     img.save(buffered, format=format)  # 手动指定格式
#     return base64.b64encode(buffered.getvalue()).decode("utf-8")
#
#
# # 加载图像
# image_path = "./over/img/7.png"  # 替换为你的图像路径
# image = Image.open(image_path).convert("RGB")
#
# # 转换为 Base64
# image_b64 = image_to_base64(image, format="PNG")  # 推荐 PNG 以保留透明通道
#
# # 构造请求
# url = "http://localhost:11434/api/embeddings"
# payload = {
#     "model": "dengcao/Qwen3-Embedding-8B:Q5_K_M",
#     "prompt": "这是一张风景图片。",
#     "images": [image_b64]  # 如果模型支持图像输入
# }
#
# response = requests.post(url, json=payload)
#
# if response.status_code == 200:
#     embedding = response.json()["embedding"]
#     print("Embedding 向量长度:", len(embedding))
# else:
#     print("Error:", response.status_code, response.text)
#
# print(response.json()['embedding'])
