```python

def load_pdf_and_create_qa_chain(file_path: str, sub_path: str = ''):
    print('enter load and process')
    # load
    global vectorstore, qa_chain

    # 读取pdf
    documents = process_file(file_path)
    print('load file documents over!')

    # 使用文本切分器进行处理
    # text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    # 分割文档内容
    split_docs = text_splitter.split_documents(documents)
    print('split docs over!')

    # 创建目录（如果不存在）
    db_path = "db"
    # 这个是子目录, 备用, 可以用来区分存放不同的领域的文档编码数据(创建对应的db/sub子文件夹存放.db文件)
    if sub_path:
        db_path = os.path.join(db_path, sub_path)
    # 创建目录（如果不存在）
    os.makedirs(db_path, exist_ok=True)

    # Save document vectors to Chroma database
    try:
        # 计算批处理大小
        batch_size = 50
        print(f"Recommended batch size: {batch_size}")
        # 遍历split_docs, 每次50个
        for i in range(0, len(split_docs), batch_size):
            print(f'start batch-{i} persist! total: {len(split_docs)}')
            # 本批的数据
            batch_docs = split_docs[i:i + batch_size]
            # 保存文档向量到 Chroma 数据库
            vectorstore = Chroma.from_documents(batch_docs, embeddings, persist_directory=db_path)
            vectorstore.persist()  # 持久化到本地
            print(f'batch-{i} persisted! total: {len(split_docs)}')
        print('Vectorstore persist over!')
    except Exception as e:
        print(f'Error saving vectors: {e}')
        return

    qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever())
    print(f'embedding {file_path} success')

    # Move the processed PDF to the 'over/sub_path' directory
    over_path = os.path.join("over", sub_path)
    os.makedirs(over_path, exist_ok=True)
    # 复制处理完的pdf到over文件夹
    shutil.copy(file_path, over_path)
    print(f'Moved {file_path} to {over_path}')

# 总的处理方法
def process_file(file_path):
    if file_path.endswith('.pdf'):
        return process_pdf_func(file_path)
    elif file_path.endswith('.epub'):
        return process_epub(file_path)
    else:
        raise ValueError("Unsupported file format")


# 读取pdf
def process_pdf_func(pdf_path):
    documents = []
    doc = fitz.open(pdf_path)
    for page in doc:
        # 尝试直接获取文本
        text = page.get_text()

        # 如果文本为空，使用 OCR
        if not text.strip():
            print('start OCR')
            # 获取页面的图像
            pix = page.get_pixmap()
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            # text = pytesseract.image_to_string(img)
            # lang指定OCR的语音版本, 可以多个组合, 'chi_sim+jpn+eng'
            text = pytesseract.image_to_string(img, lang='chi_sim')
            print(f'new text: {text}')

        if text.strip():
            documents.append(Document(page_content=text))
            print(f'new text: {text}')
            # print(f'new text: {text[:5]}')
    return documents

```