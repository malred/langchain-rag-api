# database.py

from sqlalchemy import create_engine, Column, Integer, String, Text, JSON
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()

class Book(Base):
    __tablename__ = 'books'
    id = Column(Integer, primary_key=True)
    title = Column(String, nullable=False)
    author = Column(String, nullable=True)  # 允许为空
    description = Column(Text, nullable=True)  # 允许为空
    category = Column(String(100))
    # 添加 embedding 字段 (使用 ARRAY 或 JSON 类型)
    description_embedding = Column(JSON, nullable=True)  # 或者 Float[]

    embedding_model = Column(String, nullable=True)  # 记录使用的 embedding 模型名称
    cover = Column(Text, nullable=True)  # 存储封面 base64 字符串

# 初始化数据库
engine = create_engine('sqlite:///libraries.db')
Base.metadata.create_all(engine)
SessionLocal = sessionmaker(bind=engine)
