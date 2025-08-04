# langchain
# import logging
#
# # 配置日志记录器
# logging.basicConfig(
#     level=logging.DEBUG,  # 设置日志级别（DEBUG, INFO, WARNING, ERROR, CRITICAL）
#     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # 日志格式
#     handlers=[
#         logging.FileHandler('rag-utils.py.txt'),  # 输出日志到文件
#         logging.StreamHandler()  # 同时输出到控制台（可选）
#     ]
# )
#
# # 创建 logger 实例
# logger = logging.getLogger(__name__)
import logging
import time

logger = logging.getLogger('utils')  # 替换原来的 getLogger(__name__)

import re

import numpy as np
import requests
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_core.prompts import PromptTemplate

from database import SessionLocal, Book
# 从models.py导入定义的模型
from models import embeddings, llm, optimize_chain

vectorstore = None  # 向量存储
qa_chain = None  # langchain调用链

# %% 书籍处理

import pytesseract  # OCR识别非文本的pdf(有些是扫描版是图片的)

# https://digi.bib.uni-mannheim.de/tesseract/
# 需要去pytesseract的github仓库下载.exe然后配置环境变量

# 也可以不配环境变量, 在这里指定
# pytesseract.pytesseract.tesseract_cmd = r'D:\applications\TesseractOCR5\tesseract.exe'
pytesseract.pytesseract.tesseract_cmd = r'D:\applications\ai\ocr\tesseract-ocr\tesseract.exe'

import os


# 找到某个目录下所有pdf文件
def find_pdf_files(directory):
    pdf_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith('.pdf'):
                pdf_files.append(os.path.join(root, file))
            elif file.endswith('.epub'):
                pdf_files.append(os.path.join(root, file))
            elif file.endswith('.txt'):
                pdf_files.append(os.path.join(root, file))
    return pdf_files


from PIL import Image  # pip install pillow
from langchain.schema import Document
import fitz  # PyMuPDF
from PIL import Image
from io import BytesIO
import base64
import pytesseract
from langchain.schema import Document

# 设置调试开关（便于控制输出）
DEBUG = True


def image_to_base64(img: Image.Image, format="PNG") -> str:
    buffered = BytesIO()
    img.save(buffered, format=format)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def extract_images_from_page(page):
    """从 PDF 页面中提取图像并转为 Base64"""
    image_list = page.get_images(full=True)
    images_b64 = []

    if DEBUG:
        # print(f"[DEBUG] 页面 {page.number + 1} 中发现 {len(image_list)} 张图像")
        logger.debug(f"[DEBUG] 页面 {page.number + 1} 中发现 {len(image_list)} 张图像")

    for idx, img in enumerate(image_list):
        xref = img[0]
        try:
            base_image = page.parent.extract_image(xref)
            image_data = base_image["image"]
            image = Image.open(BytesIO(image_data))
            image = image.convert("RGB")
            img_b64 = image_to_base64(image)
            images_b64.append(img_b64)

            if DEBUG:
                # print(f"[DEBUG] 页面 {page.number + 1}, 图像 {idx + 1} 已提取，大小: {len(img_b64)} bytes")
                logger.debug(f"[DEBUG] 页面 {page.number + 1}, 图像 {idx + 1} 已提取，大小: {len(img_b64)} bytes")
        except Exception as e:
            if DEBUG:
                # print(f"[ERROR] 页面 {page.number + 1}, 图像 {idx + 1} 提取失败: {e}")
                logger.debug(f"[ERROR] 页面 {page.number + 1}, 图像 {idx + 1} 提取失败: {e}")

    return images_b64


def is_scanned_page(page, text_threshold=50):
    """
    判断页面是否为扫描件（即主要由图像构成）
    - 方法：若提取的文本长度小于阈值，且存在图像 → 认为是扫描件
    """
    raw_text = page.get_text()
    images = page.get_images()

    if DEBUG:
        # print(f"[DEBUG] 页面 {page.number + 1}: 文本长度={len(raw_text.strip())}, 图像数量={len(images)}")
        logger.debug(f"[DEBUG] 页面 {page.number + 1}: 文本长度={len(raw_text.strip())}, 图像数量={len(images)}")

    if len(raw_text.strip()) < text_threshold and images:
        if DEBUG:
            #             print(f"[INFO] 页面 {page.number + 1} 被判定为扫描版")
            logger.debug(f"[INFO] 页面 {page.number + 1} 被判定为扫描版")
        return True
    return False


def process_pdf_func(pdf_path):
    documents = []
    doc = fitz.open(pdf_path)

    if DEBUG:
        # print(f"[INFO] 正在处理文件: {pdf_path}, 共 {len(doc)} 页")
        logger.debug(f"[INFO] 正在处理文件: {pdf_path}, 共 {len(doc)} 页")

    for page_num, page in enumerate(doc):
        # print(f"Processing page {page_num + 1}/{len(doc)}")
        logger.debug(f"Processing page {page_num + 1}/{len(doc)}")

        # 检查是否为扫描件
        if is_scanned_page(page):
            # print(f"[OCR] 页面 {page_num + 1} 是扫描件，正在执行 OCR...")
            logger.debug(f"[OCR] 页面 {page_num + 1} 是扫描件，正在执行 OCR...")
            try:
                pix = page.get_pixmap()
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                text = pytesseract.image_to_string(img, lang='chi_sim+eng')

                if text.strip():
                    # print(f"[OCR] 页面 {page_num + 1} OCR 结果: {text[:50]}...")
                    logger.debug(f"[OCR] 页面 {page_num + 1} OCR 结果: {text[:50]}...")
                    documents.append(Document(
                        page_content=text.strip(),
                        metadata={
                            "source": pdf_path,
                            "page_number": page_num + 1,
                            "type": "ocr_text"
                        }
                    ))
                else:
                    logger.debug(f"[OCR] 页面 {page_num + 1} OCR 未识别到文字")
                    # print(f"[OCR] 页面 {page_num + 1} OCR 未识别到文字")
            except Exception as e:
                logger.error(f"[ERROR] 页面 {page_num + 1} OCR 出错: {str(e)}")
            #                 print(f"[ERROR] 页面 {page_num + 1} OCR 出错: {str(e)}")
            continue

        # 正常页面 → 提取文本 + 图像
        raw_text = page.get_text()
        images_b64 = extract_images_from_page(page)

        if not raw_text.strip() and not images_b64:
            # print(f"[SKIP] 页面 {page_num + 1} 没有文本也没有图像，跳过")
            logger.debug(f"[SKIP] 页面 {page_num + 1} 没有文本也没有图像，跳过")
            continue

        # 添加文本内容作为一个 Document
        if raw_text.strip():
            documents.append(Document(
                page_content=raw_text.strip(),
                metadata={
                    "source": pdf_path,
                    "page_number": page_num + 1,
                    # "image": images_b64[0] if images_b64 else None,
                    "type": "text"
                }
            ))

        # 为每张图像创建一个独立的 Document
        for idx, img_b64 in enumerate(images_b64):
            # OCR 提取图像文字
            try:
                img = Image.open(BytesIO(base64.b64decode(img_b64)))
                ocr_text = pytesseract.image_to_string(img, lang='chi_sim+eng')
            except Exception as e:
                ocr_text = ""

            # 编码图像 embedding
            image_embedding = embeddings.embed_documents(texts=[""], images=[img_b64])[0]

            documents.append(Document(
                page_content=f"[图像: {idx + 1}]\n图像内容: {ocr_text}",
                metadata={
                    "source": pdf_path,
                    "page_number": page_num + 1,
                    "image": img_b64,
                    "type": "image",
                    # "embedding": image_embedding  # 存储图像 embedding
                }
            ))

    return documents


# def process_pdf_func(pdf_path):
#     documents = []
#     doc = fitz.open(pdf_path)
#     for page in doc:
#         # 尝试直接获取文本
#         text = page.get_text()
#
#         # 如果文本为空，使用 OCR
#         if not text.strip():
#             print('start OCR')
#             # 获取页面的图像
#             pix = page.get_pixmap()
#             img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
#             # text = pytesseract.image_to_string(img)
#             # lang指定OCR的语音版本, 可以多个组合, 'chi_sim+jpn+eng'
#             # text = pytesseract.image_to_string(img, lang='chi_sim')
#             text = pytesseract.image_to_string(img, lang='eng+chi_sim')
#             print(f'new text: {text}')
#
#         if text.strip():
#             documents.append(Document(page_content=text))
#             print(f'new text: {text}')
#             # print(f'new text: {text[:5]}')
#     return documents


from ebooklib import epub
import ebooklib
from bs4 import BeautifulSoup


# 读取epub
def process_epub(epub_path):
    documents = []
    try:
        book = epub.read_epub(epub_path)
    except Exception as e:
        logger.error(f"[ERROR] 无法读取EPUB文件 {epub_path}: {e}")
        # print(f"[ERROR] 无法读取EPUB文件 {epub_path}: {e}")
        return documents

    logger.debug(f"[DEBUG] 开始处理 EPUB 文件: {epub_path}")
    #     print(f"[DEBUG] 开始处理 EPUB 文件: {epub_path}")

    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT:
            # 获取 HTML 内容并解码
            html_content = item.get_body_content()
            if isinstance(html_content, bytes):
                try:
                    html_content = html_content.decode('utf-8')
                    logger.debug(f"[DEBUG] HTML 内容已解码为 UTF-8，长度: {len(html_content)} 字符")
                    # print(f"[DEBUG] HTML 内容已解码为 UTF-8，长度: {len(html_content)} 字符")
                except UnicodeDecodeError as e:
                    logger.error(f"[ERROR] 解码 HTML 内容失败: {e}")
                    #                     print(f"[ERROR] 解码 HTML 内容失败: {e}")
                    continue

            # 使用 BeautifulSoup 解析 HTML
            soup = BeautifulSoup(html_content, 'html.parser')
            logger.debug(f"[DEBUG] 成功使用 BeautifulSoup 解析 HTML")
            # print(f"[DEBUG] 成功使用 BeautifulSoup 解析 HTML")

            # 提取纯文本
            text = soup.get_text()
            if text.strip():
                logger.debug(f"[DEBUG] 提取到纯文本，长度: {len(text.strip())} 字符")
                #                 print(f"[DEBUG] 提取到纯文本，长度: {len(text.strip())} 字符")
                documents.append(Document(
                    page_content=text.strip(),
                    metadata={
                        "source": epub_path,
                        "type": "text"
                    }
                ))
            else:
                logger.debug("[DEBUG] 当前 HTML 页面未提取到有效文本")
                # print("[DEBUG] 当前 HTML 页面未提取到有效文本")

            # 提取所有图片
            img_tags = soup.find_all('img')
            logger.debug(f"[DEBUG] 检测到 {len(img_tags)} 张图片")
            #             print(f"[DEBUG] 检测到 {len(img_tags)} 张图片")

            for idx, img_tag in enumerate(img_tags):
                src = img_tag.get('src')
                if not src:
                    logger.debug(f"[WARNING] 图像 {idx + 1}: 缺少 src 属性，跳过")
                    # print(f"[WARNING] 图像 {idx + 1}: 缺少 src 属性，跳过")
                    continue

                logger.debug(f"[DEBUG] 图像 {idx + 1}: src={src}")
                #                 print(f"[DEBUG] 图像 {idx + 1}: src={src}")

                try:
                    # 获取图像的完整路径（考虑相对路径）
                    image_file = book.get_item_with_href(src)
                    if not image_file:
                        logger.debug(f"[ERROR] 图像 {idx + 1}: 无法找到对应的图像资源，跳过")
                        #                         print(f"[ERROR] 图像 {idx + 1}: 无法找到对应的图像资源，跳过")
                        continue

                    image_data = image_file.get_content()
                    logger.debug(f"[DEBUG] 图像 {idx + 1}: 数据大小 {len(image_data)} 字节")
                    #                     print(f"[DEBUG] 图像 {idx + 1}: 数据大小 {len(image_data)} 字节")

                    img = Image.open(BytesIO(image_data))
                    logger.debug(f"[DEBUG] 图像 {idx + 1}: 格式 {img.format}, 尺寸 {img.size}")
                    #                     print(f"[DEBUG] 图像 {idx + 1}: 格式 {img.format}, 尺寸 {img.size}")

                    img_b64 = image_to_base64(img)

                    # OCR 提取图像文字
                    logger.debug(f"[OCR] 图像 {idx + 1}: 正在进行 OCR 识别...")
                    #                     print(f"[OCR] 图像 {idx + 1}: 正在进行 OCR 识别...")
                    ocr_text = pytesseract.image_to_string(img, lang='chi_sim+eng')

                    logger.debug(f"[OCR] 图像 {idx + 1} OCR 结果: {ocr_text[:50]}...")  # 只打印前50字符
                    #                     print(f"[OCR] 图像 {idx + 1} OCR 结果: {ocr_text[:50]}...")  # 只打印前50字符

                    # 添加图像 Document
                    documents.append(Document(
                        page_content=f"[图像: {idx + 1}]\n图像内容: {ocr_text}",
                        metadata={
                            "source": epub_path,
                            "image": img_b64,
                            "type": "image"
                        }
                    ))

                except Exception as e:
                    logger.error(f"[ERROR] 图像 {idx + 1} 提取或 OCR 失败: {e}")
                    # print(f"[ERROR] 图像 {idx + 1} 提取或 OCR 失败: {e}")

    logger.debug(f"[INFO] 完成 EPUB 文件处理，共生成 {len(documents)} 个 Document")
    #     print(f"[INFO] 完成 EPUB 文件处理，共生成 {len(documents)} 个 Document")
    return documents


def process_txt(file_path):
    documents = []

    if DEBUG:
        logger.debug(f"[INFO] 正在处理 TXT 文件: {file_path}")
        # print(f"[INFO] 正在处理 TXT 文件: {file_path}")

    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()

        if not text.strip():
            logger.debug(f"[WARNING] 文件 {file_path} 内容为空")
            #             print(f"[WARNING] 文件 {file_path} 内容为空")
            return documents

        # 添加纯文本 Document
        documents.append(Document(
            page_content=text.strip(),
            metadata={
                "source": file_path,
                "type": "text"
            }
        ))

        if DEBUG:
            logger.debug(f"[DEBUG] 成功提取 TXT 文本，长度: {len(text.strip())} 字符")
    #             print(f"[DEBUG] 成功提取 TXT 文本，长度: {len(text.strip())} 字符")

    except Exception as e:
        logger.error(f"[ERROR] 读取 TXT 文件失败: {e}")
        #         print(f"[ERROR] 读取 TXT 文件失败: {e}")
        return []


# 总的处理方法
def process_file(file_path):
    if file_path.endswith('.pdf'):
        return process_pdf_func(file_path)
    elif file_path.endswith('.epub'):
        return process_epub(file_path)
    elif file_path.endswith('.txt'):
        return process_txt(file_path)
    else:
        raise ValueError("Unsupported file format")


# ----------------------------------------------------------------------------------
# 加载pdf, 创建langchain链
import shutil


def load_pdf_and_create_qa_chain(file_path: str, sub_path: str = ''):
    logger.debug('enter load and process')
    # print('enter load and process')
    logger.debug(f'开始处理文件: {file_path}')
    #     print(f'开始处理文件: {file_path}')
    # load
    global vectorstore, qa_chain

    # 读取pdf
    documents = process_file(file_path)
    logger.debug('load file documents over!')
    #     print('load file documents over!')

    # 使用文本切分器进行处理
    # text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    # text_splitter = RecursiveCharacterTextSplitter(
    #     chunk_size=1000,  # 根据模型输入限制调整
    #     chunk_overlap=150  # 保证上下文连贯
    # )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,  # 根据模型输入限制调整
        chunk_overlap=200  # 保证上下文连贯
    )

    # 分割文档内容
    split_docs = text_splitter.split_documents(documents)
    logger.debug('split docs over!')
    #     print('split docs over!')

    # 过滤文档中的复杂 metadata
    split_docs = filter_complex_metadata(split_docs)

    # 创建目录（如果不存在）
    db_path = "db"
    # 这个是子目录, 备用, 可以用来区分存放不同的领域的文档编码数据(创建对应的db/sub子文件夹存放.db文件)
    if sub_path:
        db_path = os.path.join(db_path, sub_path)
    # 创建目录（如果不存在）
    os.makedirs(db_path, exist_ok=True)

    # Save document vectors to Chroma database
    logger.debug(f'[DEBUG]: 开始批处理向量编码入库, 当前文件: {file_path}')
    # print(f'[DEBUG]: 开始批处理向量编码入库, 当前文件: {file_path}')
    try:
        # 计算批处理大小
        # batch_size = 35
        batch_size = 30
        logger.debug(f"Recommended batch size: {batch_size}")
        #         print(f"Recommended batch size: {batch_size}")
        # 遍历split_docs, 每次50个
        for i in range(0, len(split_docs), batch_size):
            logger.debug(f'start batch-{i} persist! total: {len(split_docs)}')
            #             print(f'start batch-{i} persist! total: {len(split_docs)}')
            # 本批的数据
            batch_docs = split_docs[i:i + batch_size]
            # 保存文档向量到 Chroma 数据库
            vectorstore = Chroma.from_documents(batch_docs, embeddings, persist_directory=db_path)
            vectorstore.persist()  # 持久化到本地
            logger.debug(f'batch-{i} persisted! total: {len(split_docs)}')
        #             print(f'batch-{i} persisted! total: {len(split_docs)}')
        logger.debug('Vectorstore persist over!')
    #         print('Vectorstore persist over!')
    except Exception as e:
        logger.error(f'Error saving vectors: {e}')
        #         print(f'Error saving vectors: {e}')
        return

    qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever())
    logger.debug(f'embedding {file_path} success')
    # print(f'embedding {file_path} success')

    # Move the processed PDF to the 'over/sub_path' directory
    over_path = os.path.join("over", sub_path)
    os.makedirs(over_path, exist_ok=True)
    # 复制处理完的pdf到over文件夹
    shutil.copy(file_path, over_path)
    logger.debug(f'Moved {file_path} to {over_path}')


#     print(f'Moved {file_path} to {over_path}')


import os
import shutil
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from PIL import Image
from io import BytesIO
import base64
import fitz  # PyMuPDF
import pytesseract
from utils import process_file, extract_images_from_page, is_scanned_page, image_to_base64
from models import embeddings  # 使用你的多模态 embedding 模型

'''
def load_pdf_and_create_qa_chain(file_path: str, sub_path: str = ''):
    print('enter load and process')
    print(f'开始处理文件: {file_path}')

    # Step 1: 加载并处理文档（PDF/EPUB）
    documents = process_file(file_path)
    print('load file documents over!')

    # Step 2: 文本切分器
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    split_docs = text_splitter.split_documents(documents)
    print('split docs over!')

    # Step 3: 创建数据库路径
    db_path = os.path.join("db", sub_path) if sub_path else "db"
    os.makedirs(db_path, exist_ok=True)

    # Step 4: 构建图文混合向量库
    try:
        batch_size = 35
        print(f"Recommended batch size: {batch_size}")

        vectorstore = None
        for i in range(0, len(split_docs), batch_size):
            print(f'start batch-{i} persist! total: {len(split_docs)}')
            batch_docs = split_docs[i:i + batch_size]
            docs_with_embeddings = []

            for doc in batch_docs:
                content = doc.page_content
                metadata = doc.metadata
                doc_type = metadata.get("type", "text")

                if doc_type == "text":
                    vector = embeddings.embed_query(content)
                elif doc_type == "image":
                    # 如果有 base64 图像，使用 embed_documents 编码
                    img_b64 = metadata.get("image")
                    if img_b64:
                        vector = embeddings.embed_documents(texts=[""], images=[img_b64])[0]
                    else:
                        continue  # 跳过无图像数据的 document
                else:
                    continue  # 忽略其他类型

                docs_with_embeddings.append((content, vector))

            # 批量写入向量库
            vectorstore = Chroma.from_documents( 
                text_embeddings=docs_with_embeddings,
                embedding=embeddings,
                persist_directory=db_path
            )
            vectorstore.persist()
            print(f'batch-{i} persisted! total: {len(split_docs)}')

        print('Vectorstore persist over!')

    except Exception as e:
        print(f'Error saving vectors: {e}')
        return

    # Step 5: 归档已处理的文件
    over_path = os.path.join("over", sub_path)
    os.makedirs(over_path, exist_ok=True)
    shutil.copy(file_path, over_path)
    print(f'Moved {file_path} to {over_path}')
'''

# %% 从数据库检索相关图书

# def search_books(query: str, top_k: int = 5):
#     session = SessionLocal()
#     results = session.query(Book).filter(
#         Book.title.ilike(f"%{query}%") |
#         Book.author.ilike(f"%{query}%") |
#         Book.description.ilike(f"%{query}%")
#     ).limit(top_k).all()
#     session.close()
#     return results

import jieba

# 停用词列表
STOP_WORDS = {
    '是', '我', '你', '他', '她', '它', '我们', '你们', '他们', '她们', '它们',
    '的', '了', '在', '上', '下', '里', '外', '这', '那', '哪', '谁', '什么',
    '很', '不', '都', '就', '才', '还', '也', '和', '但', '或', '等', '等',
    '着', '了', '过', '的', '地', '得', '着', '起', '来', '去', '着呢', '而已',
    '吗', '又', '不是', '而', '掉', '会', '不会', '来看', '看', '能', '啊', '阿',
    '哦', '者', '关注', '被', '更', '并非', '划分', '由', '呢', '按照', '如果', '消灭',
    '是的', '的话', '的话', '的话', '而已', '于是', '然后', '因此', '所以', '因为',
    '由于', '至于', '至于', '尽管', '虽然', '但是', '可是', '否则', '如果', '假如',
    '只要', '只有', '即使', '无论', '不论', '不管', '不仅', '不但', '而且', '以及',
    '或者', '还是', '要么', '与其', '不如', '宁可', '否则', '除非', '只要', '即使',
    '不过', '然而', '此外', '总之', '综上所述', '由此可见', '这样', '那样', '如此',
    '这样子', '那样儿', '一样', '不一样', '差不多', '几乎', '完全', '非常', '特别',
    '十分', '极其', '略微', '稍微', '有点', '有些', '很多', '许多', '不少', '全部',
    '部分', '个别', '其他', '另外', '这个', '那个', '这些', '那些', '此处', '那里',
    '这里', '那边', '这边', '所有', '一切', '每个', '各个', '各自', '自己', '他们',
    '她们', '它们', '本人', '本身', '人家', '别人', '大家', '自己人', '自个儿', '说',
    '即', '既', '没', '国家', '情况', '如果', '成功', '失败', '任务', '人物', '认为', '人为',
    '繁荣', '自发', '秩序', '带来', '自由', '繁荣', '设计', '制度', '必然', '那么', '多',
    '人生', '混沌', '随机', '命运', '概率', '分布', '世界', '混沌', '合法', '解释',
    '随机', '走向', '人类', '命', '理学', '科学', '哲学', '思考', '为了', '将',
    '本质', '主义', '谬误', '期', '打破', '过去',
    '心灵', '发展', '分为', '三大', '阶段', '第一', '阶段',
    '类似', '孩童', '时期', '此', '时期', '模仿',
    '他人', '行为', '思想', '没有', '意志', '第二', '二阶', '阶段',
    '则', '偏执', '期', '服从', '于', '特定', '社会', '构建',
    '并', '以此', '为', '真理', '展现', '现出', '展现出', '某种', '虚假',
    '自我', '意识', '第三', '三阶', '阶段', '虚无',
    '坚信', '构建', '知道', '认知', '缺陷', '放下', '偏执', '信念',

    '，', '。', '？', '！', '；', '：', '“', '”', '‘', '’', '【', '】', '《', '》',
    '（', '）', '…', '—', '～', '·', '、', '『', '』', '「', '」', '﹁', '﹂', '﹃', '﹄',
    '〈', '〉', '《', '》', '「', '」', '『', '』', '〖', '〗', '〘', '〙', '〚', '〛',
    '〜', '〝', '〞', '〟', '〰', '〾', '〿', '！', '＂', '＃', '＄', '％', '＆', '＇',
    '（', '）', '＊', '＋', '，', '－', '．', '／', '：', '；', '＜', '＝', '＞', '？',
    '＠', '［', '＼', '］', '＾', '＿', '｀', '｛', '｜', '｝', '～', '｟', '｠', '｡',
    '｢', '｣', '､', '､', '、', '〃', '》', '「', '」', '『', '』', '【', '】', '〔',
    '〕', '〖', '〗', '〘', '〙', '〚', '〛', '〜', '〝', '〞', '〟', '〰', '〾', '〿',
    '–', '—', '‘', '’', '‛', '“', '”', '„', '‟', '…', '‧', '﹏', '、', '︱', '│',
    '—', '－', '～', '￠', '￡', '￥', '‰', '§', '№', '☆', '★', '○', '●', '◇', '◆',
    '□', '■', '△', '▲', '▼', '◀', '▶', '❤', '!', '"', '#', '$', '%', '&', '\'', '(',
    ')', '*', '+', ',', '-', '.', '/', ':', ';', '<', '=', '>', '?', '@', '[', '\\',
    ']', '^', '_', '`', '{', '|', '}', '~',

    '.', ',', '?', '!', ':', ';', '-', '--', '...', '"', "'", '(', ')', '[', ']', '{', '}',
    '#', '@', '$', '%', '^', '&', '*', '+', '=', '_', '\\', '|', '/', '<', '>', '`', '~',

    'the', 'a', 'an', 'and', 'or',
    'but', 'not', 'if', 'in', 'on', 'at', 'to',
    'from', 'by', 'with', 'as', 'is', 'was', 'were', 'be', 'are', 'am', 'been',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'shall', 'should',
    'can', 'could', 'may', 'might', 'must', 'of', 'for', 'up', 'down', 'off', 'out',
    'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when',
    'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most',
    'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
    'too', 'very', 's', 't', 'don', "don't", 'should', "should've", 'now', 'd',
    'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
    'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't",
    'haven', "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't",
    'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't",
    'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
}


def cosine_similarity(vec1, vec2):
    """
    计算两个向量之间的余弦相似度
    """
    if not vec1 or not vec2:
        return -1  # 缺失向量返回最低相似度
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0.0
    return float(dot_product / (norm_vec1 * norm_vec2))


def search_books_by_embedding(query_embedding, top_k=5):
    session = SessionLocal()
    books = session.query(Book).all()
    session.close()

    scored_books = []

    for book in books:
        if book.description_embedding and isinstance(book.description_embedding, list):
            score = cosine_similarity(query_embedding, book.description_embedding)
            scored_books.append((book, score))

    # 按照相似度排序
    scored_books.sort(key=lambda x: x[1], reverse=True)

    # 返回 top_k 个结果
    return [book for book, score in scored_books[:top_k]]


def get_books_by_keywords(query: str):
    session = SessionLocal()

    words = jieba.cut_for_search(query)
    filtered_words = [word for word in words if word not in STOP_WORDS and len(word.strip()) > 2]

    results = []
    for word in filtered_words:
        word_results = session.query(Book).filter(
            Book.title.ilike(f"%{word}%") |
            Book.author.ilike(f"%{word}%") |
            Book.description.ilike(f"%{word}%") |
            Book.category.ilike(f"%{word}%")
        ).all()
        results.extend(word_results)

    session.close()
    return list(set(results))


def deduplicate_books(books):
    seen_titles = set()
    unique_books = []

    for book in books:
        if book.title not in seen_titles:
            seen_titles.add(book.title)
            unique_books.append(book)

    return unique_books


# 从数据库检索相关图书
def search_books(query: str, top_k=5):
    try:
        query_embedding = embeddings.embed_query(query)
        logger.debug(f"[DEBUG] Query Embedding: {len(query_embedding)} dim")
        # print(f"[DEBUG] Query Embedding: {len(query_embedding)} dim")
    except Exception as e:
        logger.error(f"[ERROR] Failed to encode query: {e}")
        #         print(f"[ERROR] Failed to encode query: {e}")
        return []

    if "![Image](" in query:
        try:
            # 使用正则表达式匹配 prompt 部分
            match = re.search(r'Prompt:\s*(.*)', query)
            if match:
                query = match.group(1).strip()  # 只保留用户输入的 prompt
            else:
                query = query.split("Prompt:")[-1].strip()  # 备用提取方式
        except Exception as e:
            # print(f"Error extracting prompt: {e}")
            logger.error(f"Error extracting prompt: {e}")

    semantic_books = search_books_by_embedding(query_embedding, top_k)
    logger.debug(f"[DEBUG] Semantic Results: {len(semantic_books)} books")
    #     print(f"[DEBUG] Semantic Results: {len(semantic_books)} books")

    keyword_books = get_books_by_keywords(query)
    logger.debug(f"[DEBUG] Keyword Results: {len(keyword_books)} books")
    #     print(f"[DEBUG] Keyword Results: {len(keyword_books)} books")

    combined_books = deduplicate_books(semantic_books + keyword_books)
    logger.debug(f"[DEBUG] Combined Results: {len(combined_books)} books")
    #     print(f"[DEBUG] Combined Results: {len(combined_books)} books")

    return combined_books[:top_k]


# def search_books(query: str, top_k: int = 5):
#     session = SessionLocal()
#
#     # Step 1: 编码用户输入
#     try:
#         query_embedding = embeddings.embed_query(query)
#     except Exception as e:
#         print(f"[ERROR] Failed to encode query: {e}")
#         session.close()
#         return []
#
#     # Step 2: 查询数据库中的书籍及其 embedding
#     books = session.query(Book).filter(Book.description_embedding.is_not(None)).all()
#     session.close()
#
#     scored_books = []
#
#     for book in books:
#         if isinstance(book.description_embedding, list) and len(book.description_embedding) > 0:
#             score = cosine_similarity(query_embedding, book.description_embedding)
#             scored_books.append((book, score))
#
#     # Step 3: 排序并取 Top-K
#     scored_books.sort(key=lambda x: x[1], reverse=True)
#     top_books = [book for book, score in scored_books[:top_k]]
#
#     return top_books


# def search_books(query: str, top_k: int = 5):
#     session = SessionLocal()
#
#     # 使用 jieba 进行分词
#     words = jieba.cut_for_search(query)
#
#     # 过滤停用词
#     filtered_words = [word for word in words if word not in STOP_WORDS and len(word.strip()) > 0]
#     print(f"filtered_words: {filtered_words}")
#
#     results = []
#     for word in filtered_words:
#         # 对每个词进行数据库查询
#         word_results = session.query(Book).filter(
#             Book.title.ilike(f"%{word}%") |
#             Book.author.ilike(f"%{word}%") |
#             Book.description.ilike(f"%{word}%") |
#             Book.category.ilike(f"%{word}%")
#         ).all()
#
#         results.extend(word_results)
#
#     session.close()
#
#     # 去重并限制结果数量
#     unique_results = list(set(results))[:top_k]
#
#     return unique_results or []  # 确保不返回 None


# %% 模型调用
def call_model(llm, prompt):
    try:
        response = llm.invoke(
            prompt,
            temperature=0.7,
            presence_penalty=0.6
        )
        content = response.content if hasattr(response, "content") else str(response)

        # 如果是 zhipu_z_llm 或其他带有 XML 风格标记的模型输出
        if isinstance(content, str) and ("<" in content and ">" in content):
            content = remove_think_response(content)

        # 提取 Helpful Answer（可选）
        match = re.search(r'Helpful Answer:\s*(.*)', content, re.DOTALL)
        return match.group(1).strip() if match else content.strip()
    except Exception as e:
        logger.error(f"[Error] Model invoke failed: {e}")
        # print(f"[Error] Model invoke failed: {e}")
        return f"【模型调用失败】{str(e)}"


def remove_think_response(text: str) -> str:
    """
    删除所有 <xxx>...</xxx> 标签及其包裹的内容。

    参数:
        text (str): 原始文本
    返回:
        str: 清洗后的文本
    """
    # 匹配 <xxx>...</xxx> 结构，并删除整段内容
    cleaned = re.sub(r"<[^>]+>.*?</[^>]+>", "", text, flags=re.DOTALL)
    # 如果还有孤立的标签（如 <start> 没有闭合），也一并清除
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    return cleaned.strip()


# %% 用户输入中提取 text img
import re
from PIL import Image
from io import BytesIO
import base64


def extract_content(raw_data):
    image_b64 = None
    text_prompt = raw_data.strip()

    # 检查是否包含图像
    image_match = re.search(r"!\[Image\]\(data:image/[^;]+;base64,([^)]+)\)", raw_data)
    if image_match:
        image_b64 = image_match.group(1)  # 提取 base64 数据
        # 移除图像部分，只保留 prompt
        text_prompt = re.sub(r"!\[Image\]\(data:image/[^)]+\)\s*", "", raw_data)
        # 提取 Prompt 关键词后的内容
        prompt_match = re.search(r"Prompt:\s*(.*)", text_prompt, re.DOTALL)
        if prompt_match:
            text_prompt = prompt_match.group(1).strip()
        else:
            text_prompt = text_prompt.strip()

    return {
        "image": image_b64,
        "prompt": text_prompt
    }


# %% 多模态embedding函数
def embed_documents(self, texts: list[str], images: list = None) -> list[list[float]]:
    payload = {
        "model": self.model_name,
        "prompt": texts if isinstance(texts, list) else [texts]
    }

    if images:
        payload["images"] = images  # 如果有图像传入

    response = requests.post(self.api_url, json=payload)
    if response.status_code != 200:
        raise Exception(f"API request failed with status {response.status_code}: {response.text}")
    return [item["embedding"] for item in response.json()["data"]]


# %% book md 美化
def format_books_to_markdown(books):
    """
    将书籍列表格式化为可读性强的 Markdown 字符串
    :param books: List of Book objects
    :return: str (Markdown)
    """
    if not books:
        return "未找到相关图书。\n"

    # markdown = "### 📖 相关图书推荐\n"
    markdown = "📖 相关图书推荐\n"
    for i, book in enumerate(books, start=1):
        title = book.title or "未知书名"
        author = book.author or "未知作者"
        description = book.description or "暂无简介"
        cover_b64 = book.cover  # 封面 base64 字符串

        # 控制简介长度
        short_desc = (description[:200] + "...") if len(description) > 200 else description

        # 构建图书展示块
        markdown += (
            f"<details>\n"
            f"  <summary><strong>{i}. {title}</strong> —— {author}</summary>\n\n"
            f"  **类别**: {book.category or '未知'}<br>\n"
        )

        # 展示封面图（如果存在）
        if cover_b64:
            #     markdown += f"  ![封面](data:image/png;base64,{cover_b64})<br>\n"
            markdown += f"  ![封面]({cover_b64})<br>\n"

        description1 = description.replace('\n', '<br>')
        # 展示简介（支持展开全文）
        markdown += (
            f"  **简介**: {short_desc}<br>\n"
            f"  <details>\n"
            f"    <summary>展开简介</summary>\n"
            # f"    {description.replace('\n', '<br>')}\n"
            f"    {description1}\n"
            f"  </details>\n"
            f"</details>\n\n"
        )

    return markdown


# %% 判断文档相关性
import json
import re


def is_relevant_by_llm(question: str, doc: Document, llm) -> bool:
    source = doc.metadata.get("source", "unknown")
    content_snippet = doc.page_content[:300]  # 取前300字判断
    prompt = (
        "判断**文档内容**和**问题**是否相关"
        "!!!请严格以 JSON 格式输出结果。\n\n"
        "!!!示例：{'relevant': true}\n\n"
        f"问题：{question}\n"
        f"文档来源：{source}\n"
        f"文档内容片段：{content_snippet}\n\n"
        "!!!输出格式：{'relevant': boolean}"
    )

    try:
        response = llm.invoke(prompt)
        content = response.content.strip() if hasattr(response, "content") else str(response).strip()

        # 清洗内容中的非法字符和注释
        content = re.sub(r'[\u3000-\u303F\uff00-\uffef]', '', content)  # 去除中文标点
        content = re.sub(r'//.*$', '', content, flags=re.MULTILINE)  # 去除单行注释
        content = re.sub(r'/\*.*?\*/', '', content, flags=re.DOTALL)  # 去除多行注释
        content = re.sub(r'<[^>]+>.*?</[^>]+>', '', content, flags=re.DOTALL)  # 去除 XML/HTML 标签
        content = re.sub(r'<[^>]+>', '', content)  # 去除孤立标签

        # 尝试解析 JSON
        result = json.loads(content)
        return result.get("relevant", False)

    except json.JSONDecodeError as je:
        logger.error(f"[ERROR] JSON decode failed: {je}")
        # 返回默认值 False 表示“不相关”
        return False

    except Exception as e:
        logger.error(f"[ERROR] LLM filtering failed: {e}")
        # 返回默认值 False 表示“不相关”
        return False

# %%
import requests
from bs4 import BeautifulSoup

def fetch_web_content(url):
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')

        # 提取正文内容（可根据实际网站结构调整）
        paragraphs = soup.find_all('p')
        content = '\n'.join([p.get_text() for p in paragraphs])

        return content
    except Exception as e:
        logger.error(f"Error fetching web content: {e}")
        return None

from duckduckgo_search import DDGS

def search_with_duckduckgo(query, max_results=5):
    """
    使用 DuckDuckGo 执行搜索，并返回相关网页链接列表。

    :param query: 搜索关键词
    :param max_results: 最多返回多少个结果
    :return: 包含链接的列表
    """
    try:
        results = DDGS().text(query, max_results=max_results)
        time.sleep(2)  # 增加 2 秒延迟，防止触发限流
        urls = [result['href'] for result in results if 'href' in result]
        return urls
    except Exception as e:
        logger.error(f"[ERROR] DuckDuckGo 搜索失败: {e}")
        return []
