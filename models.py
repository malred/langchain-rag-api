# %% 讯飞chat模型
import torch
from langchain_community.chat_models import ChatSparkLLM, ChatOpenAI
import dotenv
# from langchain_groq import ChatGroq
# from sentence_transformers import SentenceTransformer

from local_embedding import OllamaEmbeddings

dotenv.load_dotenv()
import os

os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

from langchain_core.tools import tool

# 加载环境变量
# 获取key详见: https://blog.csdn.net/weixin_56649281/article/details/136569427
appid = os.getenv('IFLYTEK_SPARK_APP_ID')
apikey = os.getenv('IFLYTEK_SPARK_API_KEY')
apisecret = os.getenv('IFLYTEK_SPARK_API_SECRET')
apiurl = os.getenv('IFLYTEK_SPARK_API_URL')  # wss://spark-api.xf-yun.com/v1.1/chat
apimodel = os.getenv('IFLYTEK_SPARK_MODEL')  # lite

# 讯飞chat模型
# llm = ChatSparkLLM(
#     request_timeout=180,
#     spark_api_url=apiurl,
#     spark_llm_domain=apimodel,
#     spark_app_id=appid, spark_api_key=apikey, spark_api_secret=apisecret
# )

# 初始化 ChatOpenAI 模型，并配置 API 密钥、基础 URL 和模型名称。
# llm = ChatOpenAI(
#     openai_api_key=os.getenv('GROQ_API_KEY'),
#     openai_api_base='https://api.groq.com/openai/v1/',
#     model_name='gemma2-9b-it'
# )
llm = ChatOpenAI(
    openai_api_key=os.getenv('ZHIPU_API_KEY'),
    openai_api_base=os.getenv('ZHIPU_API_BASE'),
    model_name=os.getenv('ZHIPU_MODEL')
)
zhipu_llm = ChatOpenAI(
    openai_api_key=os.getenv('ZHIPU_API_KEY'),
    openai_api_base=os.getenv('ZHIPU_API_BASE'),
    model_name='glm-4-flash'
)
zhipu_z_llm = ChatOpenAI(
    openai_api_key=os.getenv('ZHIPU_API_KEY'),
    openai_api_base=os.getenv('ZHIPU_API_BASE'),
    model_name='glm-z1-flash'
)
hunyuan_llm = ChatOpenAI(
    openai_api_key=os.getenv('HUNYUAN_API_KEY'),
    openai_api_base=os.getenv('HUNYUAN_API_BASE'),
    model_name=os.getenv('HUNYUAN_MODEL')
)
spark_llm = ChatSparkLLM(
    # request_timeout=180,
    spark_api_url=apiurl,
    spark_llm_domain=apimodel,
    spark_app_id=appid, spark_api_key=apikey, spark_api_secret=apisecret
)

# from langchain_community.chat_models import ChatOllama
# 示例：使用本地运行的 Ollama 模型
# llm = ChatOllama(
#     model="qwen3:8b",  # 使用你想加载的模型名称，如 "mistral" 或其他支持的模型
#     temperature=0.7,  # 可选参数，控制生成文本的随机性
#     base_url="http://localhost:11434"  # 默认值，如果 Ollama 在本地运行可以省略
# )

# %% 使用 Hugging Face Hub 上的嵌入模型
from langchain_community.embeddings import HuggingFaceEmbeddings

# embeddings = HuggingFaceEmbeddings(
#     model_name="BAAI/bge-m3",
#     cache_folder='./models/huggingface/'
# )
# embeddings = HuggingFaceEmbeddings(
#     model_name="./models/huggingface/bge-m3",
#     model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
#     encode_kwargs={"normalize_embeddings": True}
# )
# embeddings = HuggingFaceEmbeddings(
#     model_name="./models/huggingface/Qwen2.5-VL-3B-Instruct-AWQ",
#     model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
#     # encode_kwargs={"normalize_embeddings": True}
# )
embeddings = OllamaEmbeddings()

# embeddings = SentenceTransformer("./models/huggingface/bge-m3")
# from local_embedding import LocalFastAPIEmbeddings
#
# embeddings = LocalFastAPIEmbeddings(model='bge-m3')
# embeddings = LocalFastAPIEmbeddings()
# %% 搜索 agent
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper
from langchain_community.tools.tavily_search import TavilySearchResults

# https://blog.csdn.net/lovechris00/article/details/143053341
tavily_api_key = os.getenv('tavily_api_key')
search = TavilySearchAPIWrapper(tavily_api_key=tavily_api_key)
tavily_tool = TavilySearchResults(api_wrapper=search)
search_agent = llm

import wikipedia

from langchain_core.documents import Document  # 或者使用简单 dict 封装
from langchain_core.pydantic_v1 import BaseModel, Field


# class WikipediaInput(BaseModel):
#     input: str = Field(description="搜索关键词")
#     max_results: int = Field(default=5, description="最大返回结果数")

# @tool(args_schema=WikipediaInput)
# def wikipedia_search(input: str="none", max_results: int = 5) -> Document:
#     """
#     使用维基百科搜索并返回结果，包装成具有 .content 属性的对象。
#     """
#     try:
#         page_titles = wikipedia.search(input, results=max_results)
#         results = []
#         for title in page_titles:
#             try:
#                 page = wikipedia.page(title)
#                 summary = wikipedia.summary(title, sentences=5)
#                 results.append(f"{summary} ({page.url})")
#             except wikipedia.exceptions.PageError:
#                 continue
#         content = "\n\n".join(results)
#         return Document(page_content=content, metadata={})
#     except Exception as e:
#         return Document(page_content=f"搜索出错: {str(e)}", metadata={})

class WikipediaInput(BaseModel):
    title: str = Field(description="维基百科页面标题")
    max_results: int = Field(default=3, description="最大返回结果数")


@tool(args_schema=WikipediaInput)
def wikipedia_search(title: str = '', max_results: int = 3) -> Document:
    """
       使用维基百科搜索并返回结果，包装成具有 .content 属性的对象。

       Args:
           title (str): 维基百科页面标题
           max_results (int): 最大返回结果数，默认为 5

       Returns:
           Document: 包含搜索结果内容的文档对象
       """
    try:
        # 使用 title 参数进行搜索
        page_titles = wikipedia.search(title, results=max_results)
        results = []
        for pt in page_titles:
            try:
                page = wikipedia.page(pt)
                summary = wikipedia.summary(pt, sentences=5)
                results.append(f"{summary} ({page.url})")
            except wikipedia.exceptions.PageError:
                continue
        content = "\n\n".join(results)
        return Document(page_content=content, metadata={})
    except Exception as e:
        return Document(page_content=f"搜索出错: {str(e)}", metadata={})


web_search_tool = wikipedia_search
# %% 优化搜索词
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

optimize_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
    Based on the following context and user question, generate a concise and effective search query that can be used to find relevant information.

    Requirements:
    - Keep it short (within 30 words)
    - Focus on keywords or core intent
    - Avoid unnecessary explanations

    Context: {context}
    Question: {question}

    Optimized Search Query: (in english)
    """
)  # 可以(in chinese), 但是搜索期刊要英文
optimize_chain = LLMChain(llm=llm, prompt=optimize_prompt)
