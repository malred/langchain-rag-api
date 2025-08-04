# todo: 图数据库
# import logging
#
# # 配置日志记录器
# logging.basicConfig(
#     level=logging.DEBUG,  # 设置日志级别（DEBUG, INFO, WARNING, ERROR, CRITICAL）
#     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # 日志格式
#     handlers=[
#         logging.FileHandler('rag-app.py.txt'),  # 输出日志到文件
#         logging.StreamHandler()  # 同时输出到控制台（可选）
#     ]
# )
#
# # 创建 logger 实例
# logger = logging.getLogger(__name__)

# app.py

import logging
import logging.handlers

# 创建两个 logger 实例
logger_app = logging.getLogger('app')
logger_utils = logging.getLogger('utils')

# 可选：设置基础级别
logger_app.setLevel(logging.DEBUG)
logger_utils.setLevel(logging.DEBUG)

# 创建两个 FileHandler，分别对应不同的文件
fh_app = logging.FileHandler('rag-app.py.txt', encoding='utf-8')
fh_utils = logging.FileHandler('rag-utils.py.txt', encoding='utf-8')

# 设置格式
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
fh_app.setFormatter(formatter)
fh_utils.setFormatter(formatter)

# 为不同的 logger 添加对应的 handler
logger_app.addHandler(fh_app)
logger_utils.addHandler(fh_utils)

# 如果你还想输出到控制台
ch = logging.StreamHandler()
ch.setFormatter(formatter)
logger_app.addHandler(ch)
logger_utils.addHandler(ch)

# 将 root logger 禁用，因为我们自己管理 logger
logging.root.disabled = True

logger = logging.getLogger('app')  # 替换原来的 getLogger(__name__)

# env
import os

import jieba

from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from transformers import MarianTokenizer, MarianMTModel

from include import call_cerebras_model, call_suanli_api, call_groq_api, GeminiClient
from utils import STOP_WORDS, load_pdf_and_create_qa_chain, find_pdf_files, search_books, call_model, extract_content, \
    format_books_to_markdown, remove_think_response, is_relevant_by_llm, search_with_duckduckgo

# 设置 HTTP 代理
# $env:HTTP_PROXY = "http://127.0.0.1:7890"
# 设置 HTTPS 代理
# $env:HTTPS_PROXY = "http://127.0.0.1:7890"
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
# os.environ['HF_HOME'] = './models/huggingface'
import dotenv

dotenv.load_dotenv()

import warnings

# 忽略所有 FutureWarning
warnings.simplefilter("ignore", FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# fast api init

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# 跨域 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        # "http://localhost:81",
        # "http://localhost:3000",
        # "http://localhost:1420",
        "*"
    ],  # 允许的原点
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有方法
    allow_headers=["*"],  # 允许所有头部
)

# %% pdf api
from fastapi import UploadFile, File, Form


# 上传
@app.post("/upload_pdf/{sub_path}")
async def upload_pdf(sub_path: str, file: UploadFile = File(...)):
    # 创建子目录（如果不存在）
    directory = f"files/{sub_path}"
    os.makedirs(directory, exist_ok=True)

    # 保存文件到指定子目录
    pdf_path = os.path.join(directory, f"temp_{file.filename}")
    with open(pdf_path, "wb") as f:
        content = await file.read()
        f.write(content)

    # 调用处理PDF的函数
    load_pdf_and_create_qa_chain(pdf_path)

    return {"message": "PDF uploaded and processed successfully.", "res": "ok"}


# 处理目录下pdf文件
@app.post("/process_pdf/{sub_path}")
async def process_pdf(sub_path: str):
    # 递归查找 files 目录下的所有 PDF 文件
    pdf_files = find_pdf_files(f"files/{sub_path}")
    # print(pdf_files)
    logger.debug('当前所有pdf文件: ', pdf_files)
    # 对每个 PDF 文件创建 QA 链
    [load_pdf_and_create_qa_chain(pdf_path, sub_path) for pdf_path in pdf_files]

    return {"message": "PDF uploaded and processed successfully.", "res": "ok"}


# %% 图像理解
from io import BytesIO


# from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer, MarianMTModel, MarianTokenizer
#
# model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning",
#                                                   cache_dir='models/huggingface/')
# processor = ViTImageProcessor.from_pretrained("nlpconnect/vit-gpt2-image-captioning",
#                                               cache_dir='models/huggingface/')
# tokenizer = AutoTokenizer.from_pretrained("nlpconnect/vit-gpt2-image-captioning",
#                                           cache_dir='models/huggingface/')


# @app.post("/generate-caption/")
# async def generate_caption(file: UploadFile = File(...), prompt: str = Form("")):
#     try:
#         # Read the uploaded image
#         image = Image.open(BytesIO(await file.read())).convert("RGB")
#
#         # Process the image
#         pixel_values = processor(images=image, return_tensors="pt").pixel_values
#
#         # Generate description
#         outputs = model.generate(pixel_values)
#         generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
#
#         # text = pytesseract.image_to_string(image, lang='chi_sim+eng')
#         text = pytesseract.image_to_string(image, lang='chi_sim')
#
#         return {"caption": f"图像理解: {translate(generated_text)}  图像OCR: {text}"}
#     except Exception as e:
#         return {"error": str(e)}

def translate(text: str):
    # 选择模型，例如从英语翻译到中文
    model_name = "Helsinki-NLP/opus-mt-en-zh"

    # 加载模型和分词器
    tokenizer = MarianTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name,
        cache_dir='models/huggingface'
    )
    model = MarianMTModel.from_pretrained(
        pretrained_model_name_or_path=model_name,
        cache_dir='models/huggingface'
    )

    # 对文本进行编码
    encoded_text = tokenizer.prepare_seq2seq_batch([text], return_tensors="pt")

    # 进行翻译
    translated = model.generate(**encoded_text)

    # 解码翻译结果
    translated_text = tokenizer.decode(translated[0], skip_special_tokens=True)

    print(translated_text)
    return translated_text


from PIL import Image
import pytesseract  # OCR识别非文本的pdf(有些是扫描版是图片的)

# 需要去pytesseract的github仓库下载.exe然后配置环境变量

# 也可以不配环境变量, 在这里指定
# pytesseract.pytesseract.tesseract_cmd = r'D:\applications\TesseractOCR5\tesseract.exe'
pytesseract.pytesseract.tesseract_cmd = r'D:\applications\ai\ocr\tesseract-ocr\tesseract.exe'

# %% ws 聊天接口
import re
from models import tavily_tool, search_agent, embeddings, llm, optimize_chain, spark_llm, hunyuan_llm, zhipu_llm, \
    zhipu_z_llm
from models import wikipedia_search, web_search_tool
from langchain.agents import initialize_agent, AgentType
from fastapi import WebSocket, WebSocketDisconnect
from langchain.document_loaders import ArxivLoader

import arxiv

arxiv_client = arxiv.Client()


@app.websocket("/ws/ask/{area}")
async def websocket_endpoint(websocket: WebSocket, area: str):
    # global llm  # 声明使用全局变量
    await websocket.accept()
    context = []  # Initialize context list
    max_context_length = 1024  # Define a maximum context length

    # Initialize Chroma vector database
    chroma_db = Chroma(persist_directory=f"db/{area}" if area else "db", embedding_function=embeddings)

    # Create RetrievalQA chain
    # chain_type 有4中设置如下，不同应用场景可针对性选择
    #
    # stuff：简单粗暴，会将input_documents一次性传递给llm模型进行总结。
    # map_reduce: 对input_documents分开总结，再进行合并。适用于大段落文本的总结。
    # refine：递进迭代总结。适用于大段落文本的总结且需要保证上下段落的内容连贯性。
    # map_rerank: 对input_documents重排序后总结。适用于问答场景。
    qa_chain2 = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        # chain_type="map_reduce", # bug noneType+=noneType
        # chain_type="map_rerank",
        retriever=chroma_db.as_retriever(
            search_type="mmr",
            # search_kwargs={'k': 3, 'lambda_mult': 0.75}
            search_kwargs={
                'k': 8,  # 返回更多相关文档
                'lambda_mult': 0.6  # 更强调多样性
            }
        ),
        return_source_documents=True  # 开启文档检索日志
    )

    # Initialize web search tool (agent)
    agent_chain = initialize_agent(
        [web_search_tool, tavily_tool],
        # [tavily_tool],
        search_agent,
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
    )

    # Define templates based on area
    templates = {
        'knowledge': (
            "You are a professor with expertise in multiple academic disciplines. "
            "Based on the following context and the user's academic question, "
            "provide an authoritative and professional answer. "
            "If unable to answer the user's question based on background knowledge, ask follow-up questions related "
            "to the background knowledge, limited to three questions."
            # "Context: {context}\nQuestion: {question}\nAnswer(in chinese):"
            """
            你是一个专业的知识助手，请根据以下背景信息回答用户的问题。请尽量引用提供的上下文，如果无法找到答案，请说明原因。

            聊天记录：
            {context}
            
            问题：{question}
            回答（用中文）：
            """
        ),
        # other area 比如: language:{"xxx"}
    }

    # 默认使用knowledge提示词; 如果有指定别的(area)就用别的提示词
    template = templates.get(area, templates['knowledge'])

    # Define PromptTemplate
    prompt_template = PromptTemplate(template=template, input_variables=["context", "question"])

    try:
        while True:
            # ------------------------测试---------------------------
            # docs = chroma_db.as_retriever().get_relevant_documents("some test query")
            # print(docs)  # 确保 docs 不为空
            # response = llm.invoke("你好，请问你是谁？")
            # print(response)

            # ------------------------用户输入---------------------------
            # 前端输入数据 messageContent = `![Image](data:image/png;base64,${selectedFileBase64.split(',')[1]})\n\nPrompt: ${input}`;
            data = await websocket.receive_text()  # 包含base64编码, 多模态embedding可以处理
            rawData = data

            # 提取图像和文本
            content_info = extract_content(data)
            image_b64 = content_info["image"]
            user_query = content_info["prompt"]

            # 提取 prompt 内容，排除 base64 图片部分
            if "![Image](" in data:
                try:
                    # 使用正则表达式匹配 prompt 部分
                    match = re.search(r'Prompt:\s*(.*)', data)
                    if match:
                        data = match.group(1).strip()  # 只保留用户输入的 prompt
                    else:
                        data = data.split("Prompt:")[-1].strip()  # 备用提取方式
                except Exception as e:
                    # print(f"Error extracting prompt: {e}")
                    logger.error(f"Error extracting prompt: {e}")

            # 全新对话
            if '/clear' in data:
                data.replace('/clear', '')
                context = []

            # 控制最大对话轮数（如保留最近5轮）
            MAX_CONTEXT_ROUNDS = 5
            context.append(f"用户输入：{data}")
            if len(context) > MAX_CONTEXT_ROUNDS * 2:  # 用户 + AI 两轮
                context = context[-MAX_CONTEXT_ROUNDS * 2:]
            # context.append(f"用户输入：{data}")
            # print(f'用户输入: {data}')
            logger.debug(f'用户输入: {data}')

            # Truncate context if it exceeds the maximum length
            context_str = "\n".join(context)
            if len(context_str) > max_context_length:
                # 保留最后1024位(防止超出模型输入token上限)
                context_str = context_str[-max_context_length:]

            # Format the prompt with context
            formatted_prompt = prompt_template.format(
                context=context_str[-800:],
                question=data
                # question=rawData
            )

            # ------------------------联网搜索---------------------------
            # Generate optimized search query
            # optimized_query = data
            optimized_query = optimize_chain.run({
                "context": context_str,
                "question": data
            }).strip()
            # 过滤非法字符或空值
            if not optimized_query or any(c in optimized_query for c in ['<', '>', '`']):
                optimized_query = data[:100]
            # 后处理：限制长度
            # if len(optimized_query) > 100:
            #     optimized_query = ' '.join(optimized_query.split()[:10])

            # print(f'优化后的搜索词: {optimized_query}')
            logger.debug(f'优化后的搜索词: {optimized_query}')

            # Perform a web search with the optimized query
            try:
                search_results = agent_chain.run(optimized_query) or "无网络搜索结果"
            except Exception as e:
                search_results = '无网络搜索结果'

            # duck go search
            # duck_go_res = search_with_duckduckgo(data)
            # search_results += '\n'.join([res for res in duck_go_res])

            # print(f'搜索结果: \n{search_results}')
            logger.debug(f'搜索结果: \n{search_results}')
            # ------------------------从arxiv获取相关研究---------------------------
            # try:
            #     # 使用 ArxivLoader 获取论文
            #     loader = ArxivLoader(query=optimized_query, max_docs=2, max_context_length=1000)
            #     docs = loader.load()
            #
            #     # 提取标题和摘要作为 context
            #     if docs:
            #         arxiv_context = "\n\n".join([
            #             f"标题: {doc.metadata.get('Title', '未知标题')}\n摘要: {doc.page_content}"
            #             for doc in docs
            #         ])
            #     else:
            #         arxiv_context = "无论文检索结果"
            #
            #     print(f'Arxiv 查询结果: {arxiv_context}')
            # except Exception as e:
            #     print(f"Arxiv 查询出错: {e}")
            #     arxiv_context = "无论文检索结果"
            # try:
            #     loader = ArxivLoader(query=optimized_query, max_docs=2, max_context_length=1000)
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
            #     # print(f'Arxiv 查询结果: {arxiv_context}')
            #     logger.debug(f'Arxiv 查询结果: {arxiv_context}')
            # except Exception as e:
            #     # print(f"Arxiv 查询出错: {e}")
            #     logger.error(f"Arxiv 查询出错: {e}")
            #     arxiv_context = "无论文检索结果"

            # 新增 arxiv 导入
            # 在 try 块中替换原来的 ArxivLoader 逻辑
            try:
                # 构建搜索对象
                search = arxiv.Search(
                    query=optimized_query,
                    max_results=3,  # 获取最多2篇论文
                    sort_by=arxiv.SortCriterion.SubmittedDate  # 按提交日期排序
                )

                # 获取结果
                results = list(arxiv_client.results(search))  # 转换为列表便于处理paper = next(client.results(search), None)

                if results:
                    # paper = next(arxiv_client.results(search), None)
                    #
                    # if paper is None:
                    #     logger.error(f"找不到论文")
                    #     return

                    # 下载论文 PDF
                    # paper.download_pdf(dirpath='./files/arxiv' )
                    # logger.info(f"论文成功下载到 /files/arxiv")

                    arxiv_context = "\n".join([
                        f"- {result.title}\n"
                        f"[{result.title}](https://arxiv.org/abs/{result.get_short_id()})\n"
                        f'{result.summary}\n\n'
                        for result in results
                    ])
                else:
                    arxiv_context = "无论文检索结果"

                logger.debug(f'Arxiv 查询结果: {arxiv_context}')
            except Exception as e:
                logger.error(f"Arxiv 查询出错: {e}")
                arxiv_context = "无论文检索结果"

            # ------------------------数据库检索相关图书---------------------------
            # book_results = search_books(data, top_k=8)
            book_results = search_books(rawData, top_k=8)

            # 调试输出
            for i, book in enumerate(book_results):
                # print(
                #     f"[DEBUG] Book {i}: title={book.title}, author={book.author}, description={book.description[:100] if book.description else None}"
                # )
                logger.debug(
                    f"[DEBUG] Book {i}: title={book.title}, author={book.author}, description={book.description[:100] if book.description else None}"
                )

            book_context = "\n\n".join([
                f"书名：{book.title or '未知'}\n作者：{book.author or '未知'}\n简介：{book.description[:300] if book.description else '暂无简介'}"
                for book in book_results
            ]) if book_results else "无相关图书检索结果"
            # print(f"[DEBUG] 图书检索结果: {book_context}")
            # print(f"[DEBUG] formatted_prompt: {formatted_prompt}")
            # print(f"[DEBUG] search_results: {search_results}")
            logger.debug(f"[DEBUG] 图书检索结果: {book_context}")
            logger.debug(f"[DEBUG] formatted_prompt: {formatted_prompt}")
            logger.debug(f"[DEBUG] search_results: {search_results}")
            # print(f"[DEBUG] arxiv_context: {arxiv_context}")

            # ------------------------向量数据库检索---------------------------
            # 使用 jieba 进行分词
            words = jieba.cut_for_search(data)

            # 过滤停用词
            filtered_words = [word for word in words if word not in STOP_WORDS and len(word.strip()) > 2]
            filtered_words.append(data)
            # 有混合了图片才整合原始输入(带base64)
            if "![Image](" in rawData:
                filtered_words.append(rawData)
            # print(f"filtered_words: {filtered_words}")
            logger.debug(f"filtered_words: {filtered_words}")

            retrieved_docs = []
            # for word in filtered_words:
            #     # 对每个词进行向量数据库查询
            #     docs = chroma_db.as_retriever(
            #         search_type="mmr",
            #         search_kwargs={
            #             # 'k': 10,  # 返回更多相关文档
            #             # 'lambda_mult': 0.6  # 更强调多样性
            #             'k': 14,  # 返回更多相关文档
            #             'lambda_mult': 0.7  # 更强调多样性
            #         }
            #     ).get_relevant_documents(word)
            #
            #     retrieved_docs.extend(docs)
            #
            #     docs = chroma_db.similarity_search_by_vector(
            #         vector=embeddings.embed_query(word),
            #         embedding=embeddings,
            #         k=12,  # 默认为 4
            #     )
            #
            #     retrieved_docs.extend(docs)

            # 文本关键词检索
            words = jieba.cut_for_search(user_query)
            for word in words:
                docs = chroma_db.as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        # 'k': 10,  # 返回更多相关文档
                        # 'lambda_mult': 0.6  # 更强调多样性
                        'k': 6,  # 返回更多相关文档
                        'lambda_mult': 0.8  # 更强调多样性
                    }
                ).get_relevant_documents(word)
                retrieved_docs.extend(docs)

            # retrieved_docs = [doc for doc in retrieved_docs if is_relevant_by_llm(data, doc, llm)]
            # print(f"[DEBUG] 模型判断相关文档: {retrieved_docs}")
            # logger.debug(f"[DEBUG] 模型判断相关文档: {retrieved_docs}")

            # 使用模型辅助检索文档
            chain_docs = qa_chain2.invoke(data).get("source_documents", [])
            retrieved_docs.extend(chain_docs)

            # 图像检索（如果有）
            if image_b64:
                try:
                    # 使用图文混合 embedding
                    combined_embedding = embeddings.embed_documents(
                        texts=[user_query],  # 用户输入文本
                        images=[image_b64]  # 图像 base64
                    )[0]
                    image_docs = chroma_db.similarity_search_by_vector(combined_embedding, k=3)
                    retrieved_docs.extend(image_docs)
                except Exception as e:
                    # print(f"[ERROR] 图像检索失败: {e}")
                    logger.error(f"[ERROR] 图像检索失败: {e}")

            # 去重
            retrieved_docs = list({doc.page_content: doc for doc in retrieved_docs}.values())

            # print(f"[DEBUG] retrieved_docs: {retrieved_docs}")
            logger.debug(f"[DEBUG] retrieved_docs: {retrieved_docs}")
            # if retrieved_docs:
            #     doc_context = "\n\n".join([doc.page_content[:500] for doc in retrieved_docs])  # 限制每段长度
            # else:
            #     doc_context = "无相关文档检索结果"
            # 控制总长度在 4096 ~ 5800 之间
            # MAX_DOC_CONTEXT_LENGTH = 5000  # 可根据实际效果调整
            MAX_DOC_CONTEXT_LENGTH = 7000  # 可根据实际效果调整

            current_length = 0
            context_segments = []
            doc_context = ''

            image_docs_md = ""  # 存放图像类文档的 Markdown 字符串

            # for doc in retrieved_docs:
            #     segment = doc.page_content.strip()
            #     if current_length + len(segment) + 2 > MAX_DOC_CONTEXT_LENGTH:
            #         break
            #     context_segments.append(segment)
            #     current_length += len(segment) + 2  # +2 for the added "\n\n"
            #
            # # doc_context = "\n\n".join(context_segments) if context_segments else "无相关文档检索结果"
            # doc_context = ""
            # for seg in context_segments:
            #     doc_context += seg + "\n\n"
            #
            # if not doc_context.strip():
            #     doc_context = "无相关文档检索结果"

            for doc in retrieved_docs:
                content = doc.page_content.strip()
                doc_type = doc.metadata.get("type", "unknown")

                # 文本类型文档
                if doc_type == "ocr_text" and content:
                    # 构造带 metadata 的条目
                    meta_items = []
                    for k, v in doc.metadata.items():
                        if k == "type":
                            continue
                        if k == "image":
                            # 如果是 image 字段，渲染为图片
                            meta_items.append(f"- {k}: \n![Embedded Image](data:image/png;base64,{v})")
                        else:
                            # 其他字段正常显示
                            meta_items.append(f"- {k}: {v}")
                    meta_str = "\n".join(meta_items)
                    # meta_str = "\n".join([f"- {k}: {v}" for k, v in doc.metadata.items() if k != "type"])
                    # block = (
                    #     f"📄 **文本片段**\n"
                    #     f"{content[:1000]}\n\n"
                    #     f"*Metadata:*\n{meta_str}\n\n"
                    # )

                    block = (
                        f"<details>\n"
                        f"  <summary>📄 文本片段 - 来源: {doc.metadata.get('source', '未知')}</summary>\n\n"
                        f"  {content}\n\n"
                        f"\n"
                        f"**Metadata（元数据）**:\n"
                        f"{meta_str}\n"
                        f"</details>\n\n"
                    )
                    # if current_length + len(block) <= MAX_DOC_CONTEXT_LENGTH:
                    doc_context += block
                    current_length += len(block)
                if doc_type == "text" and content:
                    # 构造带 metadata 的条目
                    meta_items = []
                    for k, v in doc.metadata.items():
                        if k == "type":
                            continue
                        if k == "image":
                            # 如果是 image 字段，渲染为图片
                            meta_items.append(f"- {k}: \n![Embedded Image](data:image/png;base64,{v})")
                        else:
                            # 其他字段正常显示
                            meta_items.append(f"- {k}: {v}")
                    meta_str = "\n".join(meta_items)
                    # meta_str = "\n".join([f"- {k}: {v}" for k, v in doc.metadata.items() if k != "type"])
                    # block = (
                    #     f"📄 **文本片段**\n"
                    #     f"{content[:1000]}\n\n"
                    #     f"*Metadata:*\n{meta_str}\n\n"
                    # )

                    block = (
                        f"<details>\n"
                        f"  <summary>📄 文本片段 - 来源: {doc.metadata.get('source', '未知')}</summary>\n\n"
                        f"  {content}\n\n"
                        f"\n"
                        f"**Metadata（元数据）**:\n"
                        f"{meta_str}\n"
                        f"</details>\n\n"
                    )
                    # if current_length + len(block) <= MAX_DOC_CONTEXT_LENGTH:
                    doc_context += block
                    current_length += len(block)

                # 图像类型文档：只保存为 Markdown 内容，不参与模型调用
                elif doc_type == "image":
                    print("检索到 image 类型文档")
                    image_block = (
                        f"🖼️ **图像文档**\n"
                        f"<img src='data:image/png;base64,{doc.metadata['image']}' width='300' style='max-width:100%;height:auto;' />\n\n"
                        # f"![Image](data:image/png;base64,{doc.metadata['image']})\n\n"
                        f"*Metadata:*\n"
                        f"- type: image\n"
                        f"- source: {doc.metadata.get('source', '未知')}\n\n"
                        f"- page_number: {doc.metadata.get('page_number', '未知')}\n\n"
                    )
                    image_docs_md += image_block

                # if current_length >= MAX_DOC_CONTEXT_LENGTH:
                #     break

            if not doc_context.strip():
                doc_context = "无相关文档检索结果"

            # ------------------------组合提示词---------------------------
            # combined_prompt = (
            #     f"{formatted_prompt}\n\n网络搜索结果: {search_results[-1000:] if search_results else ''}"
            #     f"\n\n论文检索结果: {arxiv_context}"
            # )
            #
            # # print(f"combined prompt: \n{combined_prompt}")
            # print(f"组合最终提示词: \n{combined_prompt}")
            #
            # print(qa_chain2)
            # print(llm)
            # # Process the prompt using RetrievalQA chain (RAG)
            # response = qa_chain2(combined_prompt)
            # print(f'response: {response}')
            # model_reply = response['result']
            # print(f'ai回复: {model_reply}')
            #
            # # 正则匹配, 有的模型输出的回答带有用户提问+answer:
            # # 一般不需要这个
            # # # Extract answer using regex
            # # match = re.search(r'Helpful Answer:\s*(.*)', model_reply, re.DOTALL)
            # match = re.search(r'Helpful Answer:\s*(.*)', model_reply, re.DOTALL)
            #
            # if match:
            #     helpful_answer = match.group(1).strip()
            #     context.append(f"ai回复：{helpful_answer}")
            #     await websocket.send_text(helpful_answer)
            # else:
            #     context.append(f"ai回复：{model_reply}")
            #     await websocket.send_text(model_reply)

            # 构造 prompt 时防止 None
            # combined_prompt = (
            #     f"以下是背景信息和参考资料，请你基于这些内容进行分析，并参考指定格式输出(配合markdown语法)。\n\n"
            #     # f"【聊天记录】：\n{context}\n\n"
            #     f"{formatted_prompt}\n\n"
            #     f"【文档检索内容】：\n{doc_context}\n\n"
            #     f"【网络搜索结果】：\n{search_results[-1960:] if search_results else '无网络搜索结果'}\n\n"
            #     f"【论文检索结果】：\n{arxiv_context or '无论文检索结果'}\n\n"
            #     f"请根据上述所有信息，回答问题。\n"
            #     # f"要求：引用相关来源，保持回答详细和专业，并用中文输出。\n"
            #     f"请按以下格式输出：\n"
            #     f"---\n"
            #     f"参考内容：\n"
            #     f"- 文档检索内容：\n"
            #     f"- 网络搜索结果：\n"
            #     f"- 论文检索结果：\n\n"
            #     f"根据以上内容，回答问题：{data}\n\n"
            #     f"回答：\n"
            # )
            combined_prompt = (
                # f"以下是背景信息和参考资料，请你基于这些内容进行分析，并参考指定格式输出。\n\n"
                f"{formatted_prompt}\n\n"
                f"【文档检索内容】：\n{doc_context[-MAX_DOC_CONTEXT_LENGTH:]}\n\n"
                f"【网络搜索结果】：\n{search_results[-1960:] or '无网络搜索结果'}\n\n"
                f"【论文检索结果】：\n{arxiv_context or '无论文检索结果'}\n\n"
                f"【图书检索结果】：\n{book_context}\n\n"
                f"请根据上述所有信息，回答问题。\n"
                # f"要求：引用相关来源，保持回答详细和专业，并用中文输出。\n"
                # f"请按以下格式输出：\n"
                # f"---\n"
                # f"参考内容：\n"
                # f"- 文档检索内容：\n"
                # f"- 网络搜索结果：\n"
                # f"- 论文检索结果：\n"
                # f"- 图书检索结果：\n\n"
                f"根据以上内容，回答问题：{data}\n\n"
                f"回答：\n"
            )

            # print(f"[DEBUG] combined_prompt: {combined_prompt}")
            logger.debug(f"[DEBUG] combined_prompt: {combined_prompt}")

            # ------------------------模型群调用---------------------------
            from concurrent.futures import ThreadPoolExecutor

            # 定义要调用的模型列表
            models_to_call = [
                # ("讯飞 spark-lite", spark_llm),
                # ("智谱 glm-4-flash", zhipu_llm),
                # # ("智谱 glm-4-air", llm),
                # ("智谱 glm-z1-flash", zhipu_z_llm),
                # ("腾讯 hunyuan-lite", hunyuan_llm),
            ]

            # 并发调用所有模型
            results = []
            with ThreadPoolExecutor() as executor:
                futures = {
                    executor.submit(call_model, model_obj, combined_prompt): name
                    for name, model_obj in models_to_call
                }

                for future in futures:
                    model_name = futures[future]
                    try:
                        result = future.result()
                        results.append((model_name, result))
                    except Exception as exc:
                        # print(f"{model_name} generated an exception: {exc}")
                        logger.error(f"{model_name} generated an exception: {exc}")
                        results.append((model_name, f"【错误】{exc}"))

                # 免费接口
                # 国内api调用
                # suanli_res = call_suanli_api(combined_prompt)  # 算力云 (排队, 卡)
                # if "choices" in suanli_res and len(suanli_res["choices"]) > 0:
                #     suanli_res = remove_think_response(suanli_res["choices"][0]["message"]["content"])
                # 国外api调用
                cerebras_res = call_cerebras_model(combined_prompt)  # cerebras
                results.append(('cerebras - llama4 scout', cerebras_res.get('content', '无')))

                cerebras_res2 = call_cerebras_model(combined_prompt, model_name='llama-3.3-70b')  # cerebras
                results.append(('cerebras - llama3.3 70b', cerebras_res.get('content', '无')))

                # cerebras_qwen_res = call_cerebras_model(combined_prompt + '\n/no_think',
                #                                         model_name='qwen-3-32b')  # cerebras
                # results.append(('cerebras - Qwen 3 32B', cerebras_qwen_res.get('content', '无')))

                groq_deepseek_res = call_groq_api(combined_prompt, model="deepseek-r1-distill-llama-70b")  # groq
                results.append(('groq - deepseek r1', groq_deepseek_res.get('content', '无')))

                groq_qwen_res = call_groq_api(combined_prompt, model="qwen/qwen3-32b")  # groq
                results.append(('groq - qwen3 32b', groq_qwen_res.get('content', '无')))

                # groq_meta_llama_res = call_groq_api(combined_prompt,
                #                                     model="meta-llama/llama-4-scout-17b-16e-instruct")  # groq
                # results.append(('groq - llama4 scout', groq_meta_llama_res.get('content', '无')))

                client = GeminiClient()
                google_result = client.generate_text(combined_prompt)

                # 构造整合 Prompt
                consolidation_prompt = (
                        "以下是来自多个模型对同一问题的回答，请综合这些答案，给出一个更全面、准确的回答。(返回利于阅读的md格式)\n\n"
                        + "\n".join([f"【模型{i + 1} - {name}】\n{answer}" for i, (name, answer) in enumerate(results)]) +
                        f"【模型 Llama 4 Scout (cerebras api)】\n{cerebras_res.get('content', '无')}"
                        f"【模型 deepseek r1 (groq api)】\n{groq_deepseek_res.get('content', '无')}"
                        f"【模型 qwen 32b (groq api)】\n{groq_qwen_res.get('content', '无')}"
                        # f"【模型 llama4 scout (groq api)】\n{groq_meta_llama_res.get('content', '无')}" 
                        f"【模型 gemini2.5 flash】\n{google_result}"
                        f"【模型 llama3.3 70b (cerebras api)】\n{cerebras_res2.get('content', '无')}"
                        f"参考资料:\n{combined_prompt}"
                        "\n\n请输出最终整合后的回答："
                )

                # 调用主模型进行总结（如 llm）
                try:
                    # summary_response = llm.invoke(consolidation_prompt)
                    summary_response = call_cerebras_model(
                        consolidation_prompt + '\n/no_think',
                        # model_name='llama-3.3-70b'
                        model_name='qwen-3-32b'
                    ).get('content', '无')
                    # summary_response = call_groq_api(consolidation_prompt, model="qwen-qwq-32b")  # groq
                    final_summary = summary_response.content if hasattr(summary_response, "content") else str(
                        summary_response)
                except Exception as e:
                    final_summary = f"【整合失败】{str(e)}"

            # 构建 Markdown 输出
            final_markdown = "### 最终整合回答\n" + final_summary + "\n\n"

            # for idx, (name, answer) in enumerate(results):
            # final_markdown += f"### 模型 {idx + 1} - {name}\n{answer[:1000]}...\n\n"

            # book_md = "### 相关图书推荐\n"
            # if book_results:
            #     for i, book in enumerate(book_results):
            #         title = book.title or "未知"
            #         author = book.author or "未知"
            #         desc = (book.description[:100] + "...") if book.description else "暂无简介"
            #         book_md += f"{i + 1}. **书名**：{title}\n"
            #         book_md += f"   **作者**：{author}\n"
            #         book_md += f"   **简介**：{desc}\n\n"
            # else:
            #     book_md += "未找到相关图书。\n"

            # 图书检索结果展示优化
            book_md = format_books_to_markdown(book_results)
            # print(f"[DEBUG] 图书检索结果: \n{book_md}")
            logger.debug(f"[DEBUG] 图书检索结果: \n{book_md}")

            # 各模型原始回答部分构建
            # model_answers = "\n".join(
            #     [f"🤓【模型{i + 1} - {name}】\n{answer}\n" for i, (name, answer) in enumerate(results)]
            # )
            # 替换之前的 model_answers 定义
            model_answers = ""
            for i, (name, answer) in enumerate(results):
                model_title = f"🤓 模型{i + 1} - {name}"
                model_block = (
                    f"<details>\n"
                    f"  <summary>{model_title}</summary>\n\n"
                    f"  {answer}\n"
                    f"</details>\n\n"
                )
                model_answers += model_block

            # final_markdown += (
            #         f"### 参考资料\n"
            #         # f"- 文档检索内容：{doc_context[:MAX_DOC_CONTEXT_LENGTH]}...\n"
            #         f"- 文档检索内容：{doc_context}...\n"
            #         f"- 网络搜索结果：{search_results[:1960]}...\n"
            #         f"- 论文检索结果：{arxiv_context[:200]}...\n"
            #         f"{book_md}"
            #         f"### 各模型原始回答\n\n"
            #         + "\n".join(
            #     [f"#### 【模型{i + 1} - {name}】\n{answer}\n" for i, (name, answer) in enumerate(results)]
            # )
            # )
            # final_markdown = (
            #     "## 🧠 最终整合回答\n"
            #     f"{final_summary}\n\n"
            #
            #     "## 🔍 参考资料\n"
            #     "### 📄 文档检索内容\n"
            #     f"{doc_context}\n\n"
            #
            #     "### 🔍 网络搜索结果\n"
            #     f"{search_results[:1960] or '无网络搜索结果'}\n\n"
            #
            #     "### 📚 论文检索结果\n"
            #     f"{arxiv_context or '无论文检索结果'}\n\n"
            #
            #     "### 📖 图书检索结果\n"
            #     f"{book_context}\n\n"
            #
            #     "### 🤖 各模型原始回答\n"
            #     f"{model_answers}"
            # )
            final_markdown = (
                "## 🧠 最终整合回答\n"
                f"{final_summary}\n\n"

                "<details>\n"
                "<summary>🔍 参考资料</summary>\n\n"

                "<details>\n"
                "<summary>📄 文档检索内容</summary>\n\n"
                f"{doc_context}\n"
                "</details>\n\n"

                "<details>\n"
                "<summary>🖼️ 检索到的图像文档</summary>\n\n"
                f"{image_docs_md or '无图像文档'}\n"
                "</details>\n\n"

                "<details>\n"
                "<summary>🔍 网络搜索结果</summary>\n"
                f"{search_results[:1960] or '无网络搜索结果'}\n"
                "</details>\n\n"

                "<details>\n"
                "<summary>📚 论文检索结果</summary>\n"
                f"{arxiv_context or '无论文检索结果'}\n"
                "</details>\n\n"

                "<details>\n"
                "<summary>📖 图书检索结果</summary>\n\n"
                f"{book_md}\n"
                "</details>\n\n"

                "<details>\n"
                "<summary>🤖 各模型原始回答</summary>\n\n"
                f"{model_answers}\n"
                "</details>\n\n"

                "</details>"
            )
            logger.debug(final_markdown)

            await websocket.send_text(final_markdown)

            '''
            response = spark_llm.invoke(
                combined_prompt,
                # max_tokens=8096,  # 控制最大输出 token 数
                temperature=0.7,  # 控制生成多样性
                presence_penalty=0.6  # 鼓励引入新话题
            )
            model_reply = response.content if hasattr(response, "content") else str(response)

            # 防止正则匹配时报错
            if not isinstance(model_reply, str):
                model_reply = str(model_reply)

            # 提取模型回答
            match = re.search(r'Helpful Answer:\s*(.*)', model_reply, re.DOTALL)
            spark_helpful_answer = match.group(1).strip() if match else model_reply
            response = zhipu_llm.invoke(
                combined_prompt,
                # max_tokens=8096,  # 控制最大输出 token 数
                temperature=0.7,  # 控制生成多样性
                presence_penalty=0.6  # 鼓励引入新话题
            )
            model_reply = response.content if hasattr(response, "content") else str(response)

            # 防止正则匹配时报错
            if not isinstance(model_reply, str):
                model_reply = str(model_reply)

            # 提取模型回答
            match = re.search(r'Helpful Answer:\s*(.*)', model_reply, re.DOTALL)
            zhipu_helpful_answer = match.group(1).strip() if match else model_reply
            response = hunyuan_llm.invoke(
                combined_prompt,
                # max_tokens=8096,  # 控制最大输出 token 数
                temperature=0.7,  # 控制生成多样性
                presence_penalty=0.6  # 鼓励引入新话题
            )
            model_reply = response.content if hasattr(response, "content") else str(response)

            # 防止正则匹配时报错
            if not isinstance(model_reply, str):
                model_reply = str(model_reply)

            # 提取模型回答
            match = re.search(r'Helpful Answer:\s*(.*)', model_reply, re.DOTALL)
            hunyuan_helpful_answer = match.group(1).strip() if match else model_reply

            # 调用 QA Chain
            # response = qa_chain2(combined_prompt)
            # model_reply = response.get('result', '') or "抱歉，我没有找到相关信息。"
            # response = llm.invoke(
            #     combined_prompt,
            #     # max_tokens=8096,  # 控制最大输出 token 数
            #     temperature=0.7,  # 控制生成多样性
            #     presence_penalty=0.6  # 鼓励引入新话题
            # )
            # model_reply = response.content if hasattr(response, "content") else str(response)
            #
            # # 防止正则匹配时报错
            # if not isinstance(model_reply, str):
            #     model_reply = str(model_reply)
            #
            # # 提取模型回答
            # match = re.search(r'Helpful Answer:\s*(.*)', model_reply, re.DOTALL)
            # helpful_answer = match.group(1).strip() if match else model_reply

            # 构造图书信息的文本格式
            book_md = "### 相关图书推荐\n"
            if book_results:
                for i, book in enumerate(book_results):
                    title = book.title or "未知"
                    author = book.author or "未知"
                    desc = (book.description[:100] + "...") if book.description else "暂无简介"
                    book_md += f"{i + 1}. **书名**：{title}\n"
                    book_md += f"   **作者**：{author}\n"
                    book_md += f"   **简介**：{desc}\n\n"
            else:
                book_md += "未找到相关图书。\n"

            # 新增一个纯LLM调用，不提供任何上下文或检索信息
            # simple_prompt = f"请根据用户的问题给出回答。\n\n问题：{data}\n\n回答："
            # 整合llm回答
            simple_prompt = (
                "以下是来自多个模型对同一问题的回答，请综合这些答案，给出一个更全面、准确且简洁的回答。\n\n"
                f"【模型1 - 讯飞 spark-lite】\n{spark_helpful_answer}\n\n"
                f"【模型2 - 智谱 glm-4-flash】\n{zhipu_helpful_answer}\n\n"
                f"【模型2 - 腾讯 hunyuan-lite】\n{hunyuan_helpful_answer}\n\n"
                "请整合上述内容，并输出最终回答："
            )
            response_simple = llm.invoke(simple_prompt)
            model_reply_simple = response_simple.content if hasattr(response_simple, "content") else str(
                response_simple)

            # 合并最终 Markdown
            final_markdown = (
                # f"### 纯LLM回答\n{model_reply_simple}\n\n"
                # f"### 增强式回答\n{helpful_answer}\n\n"
                f"### 最终\n{model_reply_simple}\n\n"
                f"### 参考资料\n"
                f"- 文档检索内容：{doc_context[:MAX_DOC_CONTEXT_LENGTH]}...\n"
                f"- 网络搜索结果：{search_results[:1960]}...\n"
                f"- 论文检索结果：{arxiv_context[:200]}...\n"
                f"{book_md}"
            )

            # 发送回前端
            await websocket.send_text(final_markdown)
            '''

    except WebSocketDisconnect:
        # print("Client disconnected")
        logger.debug("Client disconnected")
    except Exception as e:
        error_message = f"An error occurred: {str(e)}"
        # print(error_message)
        logger.error(error_message)
        await websocket.send_text(error_message)


# %% start server
import uvicorn

if __name__ == '__main__':
    # uvicorn.run(app='app:app', host="127.0.0.1", port=8000, reload=False)
    uvicorn.run(app='app:app', host="127.0.0.1", port=8001, reload=False)
